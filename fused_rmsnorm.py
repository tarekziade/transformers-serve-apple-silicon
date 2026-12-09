#!/usr/bin/env python3
"""Hand-fused Metal RMSNorm for the int8 Mellum model, to cut per-forward launch count.

LlamaRMSNorm runs ~5 ops (pow, mean, add, rsqrt, mul, cast, mul) = several Metal launches
per call, and Mellum has 61 of them per forward (30 layers x2 + final). This replaces each
with ONE fused Metal kernel (one simdgroup per token row: sum-of-squares -> rsqrt -> scale).

If the prefill forward is dispatch-bound (GPU idling between launches), removing ~4 launches x61
should shave TTFT. If it's compute/bandwidth-bound, it won't -- so this script MEASURES the raw
forward before and after the swap, and verifies correctness first.

    PYTHONPATH=~/Dev/transformers/worktrees/poc-fim-serve/src \
        ~/Dev/transformers/.venv/bin/python bench/fused_rmsnorm.py
"""

import statistics as st
import time

import torch
from transformers import AutoTokenizer
from transformers.cli.serving.mlx_int8 import load_gguf_int8_model

MODEL_DIR = "/Users/tarek/.local/share/llama/models"
GGUF = "Mellum-4b-base-Q8_0.gguf"
PROMPT = "<fim_prefix>def fib(n):\n    if n < 2:\n        return n\n    return <fim_suffix>\n<fim_middle>"

RMSNORM_SRC = r"""
#include <metal_stdlib>
using namespace metal;
// One simdgroup (32 lanes) per row. y[r,:] = x[r,:] * rsqrt(mean(x[r,:]^2) + eps) * w
kernel void rmsnorm(
    device half*         y    [[buffer(0)]],   // [M, H]
    device const half*   x    [[buffer(1)]],   // [M, H]
    device const half*   w    [[buffer(2)]],   // [H]
    constant uint&       H    [[buffer(3)]],
    constant float&      eps  [[buffer(4)]],
    uint tid  [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tid >> 5;                       // tid / 32
    device const half* xr = x + (ulong)row * H;
    device half*       yr = y + (ulong)row * H;
    float ss = 0.0f;
    for (uint j = lane; j < H; j += 32) {
        float v = (float)xr[j];
        ss += v * v;
    }
    ss = simd_sum(ss);
    float rinv = rsqrt(ss / (float)H + eps);
    for (uint j = lane; j < H; j += 32) {
        yr[j] = (half)((float)xr[j] * rinv * (float)w[j]);
    }
}
"""

_LIB = None


class FusedRMSNorm(torch.nn.Module):
    def __init__(self, weight, eps):
        super().__init__()
        self.register_buffer("weight", weight.contiguous(), persistent=False)
        self.eps = float(eps)
        self.H = int(weight.shape[0])

    def forward(self, x):
        if x.dtype != torch.float16:  # the int8 model runs fp16; fall back otherwise
            v = x.to(torch.float32)
            var = v.pow(2).mean(-1, keepdim=True)
            return (self.weight * (v * torch.rsqrt(var + self.eps)).to(x.dtype))
        orig = x.shape
        x2 = x.reshape(-1, self.H).contiguous()
        m = x2.shape[0]
        y = torch.empty_like(x2)
        _LIB.rmsnorm(y, x2, self.weight, self.H, self.eps, threads=m * 32, group_size=32)
        return y.reshape(orig)


def swap_norms(model):
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    n = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, LlamaRMSNorm):
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, FusedRMSNorm(mod.weight.data, mod.variance_epsilon))
            n += 1
    return n


def raw_forward_ms(model, ids, rep=25, warm=3):
    for _ in range(warm):
        with torch.no_grad():
            model(ids, use_cache=True)
    torch.mps.synchronize()
    xs = []
    for _ in range(rep):
        t0 = time.perf_counter()
        with torch.no_grad():
            model(ids, use_cache=True)
        torch.mps.synchronize()
        xs.append((time.perf_counter() - t0) * 1e3)
    return st.median(xs), min(xs)


def main():
    global _LIB
    _LIB = torch.mps.compile_shader(RMSNORM_SRC)

    # --- correctness: fused vs reference LlamaRMSNorm ---
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    H = 3072
    ref = LlamaRMSNorm(H, eps=1e-6).to("mps").half()
    ref.weight.data.normal_(mean=1.0, std=0.1)
    fused = FusedRMSNorm(ref.weight.data, ref.variance_epsilon)
    max_err = 0.0
    for m in (1, 8, 34, 128, 512):
        x = torch.randn(m, H, device="mps", dtype=torch.float16)
        a = ref(x)
        b = fused(x)
        max_err = max(max_err, (a.float() - b.float()).abs().max().item())
    print(f"correctness: max abs err fused vs reference = {max_err:.4e} (fp16)")

    # --- end-to-end: raw forward before vs after swapping all norms ---
    model = load_gguf_int8_model(MODEL_DIR, GGUF, device="mps")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, gguf_file=GGUF)
    base = tok(PROMPT, return_tensors="pt").input_ids.to("mps")

    def ids_of(nt):
        reps = (nt + base.shape[1] - 1) // base.shape[1]
        return base.repeat(1, reps)[:, :nt]

    lens = [34, 128, 512]
    before = {n: raw_forward_ms(model, ids_of(n)) for n in lens}

    # verify the swap doesn't change the logits, then time
    probe = ids_of(34)
    with torch.no_grad():
        logits_before = model(probe, use_cache=True).logits.float().clone()
    n_swapped = swap_norms(model)
    with torch.no_grad():
        logits_after = model(probe, use_cache=True).logits.float()
    logit_err = (logits_before - logits_after).abs().max().item()
    print(f"swapped {n_swapped} RMSNorm modules; max logit diff = {logit_err:.4e}")

    after = {n: raw_forward_ms(model, ids_of(n)) for n in lens}

    print(f"\n{'seq':>5} {'before ms':>10} {'after ms':>10} {'delta':>8} {'speedup':>8}")
    for n in lens:
        b_med, _ = before[n]
        a_med, _ = after[n]
        print(f"{n:>5} {b_med:10.1f} {a_med:10.1f} {b_med - a_med:7.1f}  {b_med / a_med:6.2f}x")


if __name__ == "__main__":
    main()
