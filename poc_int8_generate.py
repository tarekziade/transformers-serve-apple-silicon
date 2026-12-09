#!/usr/bin/env python3
"""Whole-model int8 weight-only decode on MPS, measured through model.generate().

Loads the Mellum GGUF checkpoint as fp16, benches greedy decode, then swaps every
eligible nn.Linear for an affine-quantized layer backed by
`kernels-community/mlx-quantization-metal-kernels` and benches again. No HTTP
server involved: these are raw generate numbers, so any speedup is the matmul
path alone.

    python bench/poc_int8_generate.py
"""

import gc
import statistics
import time
import traceback
from collections import Counter

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "/Users/tarek/.local/share/llama/models"
GGUF = "Mellum-4b-base-Q8_0.gguf"

KERNEL_REPO = "kernels-community/mlx-quantization-metal-kernels"
KERNEL_VERSION = 2
# K is 3072 / 8256 in Mellum: both divisible by 64, not by 128.
GROUP_SIZE = 64
BITS = 8

PROMPT = (
    "<fim_prefix>def fib(n):\n"
    "    if n < 2:\n"
    "        return n\n"
    "    return "
    "<fim_suffix>\n<fim_middle>"
)

SAMPLE_TOKENS = 48
MAX_NEW_TOKENS = 128


def sync():
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def empty_cache():
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def hr(title):
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)


def mem_gib(model):
    """Bytes held by params + buffers, i.e. what the weights cost."""
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    total += sum(b.numel() * b.element_size() for b in model.buffers())
    return total / 2**30


def mps_gib():
    if not torch.backends.mps.is_available():
        return None
    sync()
    cur = getattr(torch.mps, "current_allocated_memory", lambda: 0)() / 2**30
    drv = getattr(torch.mps, "driver_allocated_memory", lambda: 0)() / 2**30
    return cur, drv


_KM = None


def get_km():
    global _KM
    if _KM is None:
        from kernels import get_kernel

        _KM = get_kernel(KERNEL_REPO, version=KERNEL_VERSION)
    return _KM


# -------------------------------------------------------------------------- layers


class MlxQuantLinear(nn.Module):
    """An nn.Linear re-expressed as MLX affine quantized weights + a Metal matmul."""

    def __init__(self, linear, group_size=GROUP_SIZE, bits=BITS):
        super().__init__()
        km = get_km()
        weight = linear.weight.detach()
        self.out_features, self.in_features = weight.shape
        self.group_size = group_size
        self.bits = bits
        wq, scales, biases = km.quantize(weight, group_size, bits)
        self.register_buffer("wq", wq, persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        self.register_buffer("biases", biases, persistent=False)
        bias = linear.bias.detach() if linear.bias is not None else None
        self.register_buffer("bias", bias, persistent=False)

    def forward(self, x):
        km = get_km()
        orig = x.shape
        x2 = x.reshape(-1, self.in_features).to(torch.float16)
        y = km.quantized_matmul(
            x2,
            self.wq,
            self.scales,
            self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )
        y = y.reshape(*orig[:-1], self.out_features)
        if self.bias is not None:
            y = y + self.bias
        return y.to(x.dtype)


def convert_to_mlx_int8(model, group_size=GROUP_SIZE, bits=BITS, skip=()):
    """Swap every eligible nn.Linear in place; returns (n_converted, n_skipped, names)."""
    converted = 0
    skipped_names = []
    # Snapshot first: mutating the module tree while iterating it is not safe.
    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    print(f"  found {len(linears)} nn.Linear modules")

    for name, lin in linears:
        k = lin.in_features
        if any(s in name for s in skip):
            print(f"  skip {name} [{lin.out_features}, {k}]: on the skip list")
            skipped_names.append(name)
            continue
        if k % group_size:
            print(
                f"  skip {name} [{lin.out_features}, {k}]: in_features % {group_size} != 0"
            )
            skipped_names.append(name)
            continue
        try:
            new = MlxQuantLinear(lin, group_size, bits)
        except Exception as exc:
            raise RuntimeError(
                f"quantizing {name} with weight [{lin.out_features}, {k}]"
            ) from exc
        # Drop the fp16 weight before the swap releases `lin`, so peak stays flat.
        lin._parameters.pop("weight", None)
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, new)
        converted += 1
        if converted % 16 == 0:
            gc.collect()
            empty_cache()

    gc.collect()
    return converted, len(skipped_names), skipped_names


def check_layout(model):
    """One converted layer vs torch: kernel must equal x @ dequantize(w).T."""
    for name, mod in model.named_modules():
        if not isinstance(mod, MlxQuantLinear):
            continue
        km = get_km()
        w = km.dequantize(mod.wq, mod.scales, mod.biases, mod.group_size, mod.bits)
        x = torch.randn(3, mod.in_features, dtype=torch.float16, device=w.device)
        y = mod(x)
        want = x @ w.T
        if mod.bias is not None:
            want = want + mod.bias
        err = (y.float() - want.float()).abs().max().item()
        print(
            f"  layout check {name}: w_q {tuple(mod.wq.shape)} dequant {tuple(w.shape)} "
            f"-> y {tuple(y.shape)} vs {tuple(want.shape)}, kernel-vs-torch max err {err:.3e}"
        )
        return


# -------------------------------------------------------------------------- bench


def sample(model, input_ids, n_new):
    with torch.no_grad():
        out = model.generate(input_ids, max_new_tokens=n_new, do_sample=False)
    ids = out[0, input_ids.shape[1] :].tolist()
    return ids


def bench_decode(model, input_ids, tag):
    gen_kwargs = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    with torch.no_grad():
        for i in range(2):
            model.generate(input_ids, **gen_kwargs)
            print(f"  {tag} warmup generate {i + 1}/2")
        rates = []
        for i in range(3):
            sync()
            t0 = time.perf_counter()
            out = model.generate(input_ids, **gen_kwargs)
            sync()
            el = time.perf_counter() - t0
            rates.append((out.shape[1] - input_ids.shape[1]) / el)
            print(
                f"  {tag} run {i + 1}: {out.shape[1] - input_ids.shape[1]} tokens in {el * 1000:.1f} ms -> {rates[-1]:.2f} tok/s"
            )
    return statistics.median(rates)


def load():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, gguf_file=GGUF)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, gguf_file=GGUF, dtype=torch.float16
    ).to("mps")
    model.eval()
    input_ids = tok(PROMPT, return_tensors="pt")["input_ids"].to("mps")
    print(
        f"LOADED fp16: dtype={next(model.parameters()).dtype}, device={next(model.parameters()).device}"
    )
    print(f"  prompt tokens: {input_ids.shape[1]}")
    print(f"  weights: {mem_gib(model):.2f} GiB, mps allocated: {mps_gib()}")
    return tok, model, input_ids


def measure(model, tok, input_ids, tag):
    ids = sample(model, input_ids, SAMPLE_TOKENS)
    text = tok.decode(ids, skip_special_tokens=False)
    tps = bench_decode(model, input_ids, tag)
    print(f"{tag} raw: {tps:.2f} tok/s")
    return {"ids": ids, "text": text, "tps": tps}


def compare(ref, q):
    n = min(len(ref["ids"]), len(q["ids"]))
    prefix = 0
    while prefix < n and ref["ids"][prefix] == q["ids"][prefix]:
        prefix += 1
    total = sum(a == b for a, b in zip(ref["ids"], q["ids"]))
    print(f"  sampled {n} tokens: prefix match {prefix}, total matches {total}")
    print("  first divergence at:" if prefix < n else "  identical token sequences")
    if prefix < n:
        lo = max(0, prefix - 4)
        print(f"    fp16 {ref['ids'][lo : prefix + 4]}")
        print(f"    int8 {q['ids'][lo : prefix + 4]}")
    print("\n  --- fp16 text ---")
    print(ref["text"])
    print("\n  --- int8 text ---")
    print(q["text"])
    return {"prefix": prefix, "total": total, "n": n}


def main():
    res = {}

    def run(key, fn):
        try:
            res[key] = fn()
        except Exception:
            print(f"PHASE FAILED: {key}")
            traceback.print_exc()
            res[key] = None

    try:
        tok, model, input_ids = load()
    except Exception:
        traceback.print_exc()
        return

    hr("1. REFERENCE (fp16 generate)")
    run("fp16", lambda: measure(model, tok, input_ids, "fp16"))

    hr("2. CONVERT LINEARS TO AFFINE INT8")
    run("convert", lambda: convert_phase(model))

    hr("3. INT8 generate")
    run("int8", lambda: measure(model, tok, input_ids, "int8"))

    hr("4. CORRECTNESS (fp16 vs int8 greedy samples)")
    if res.get("fp16") and res.get("int8"):
        run("compare", lambda: compare(res["fp16"], res["int8"]))
    else:
        print("  skipped: a generate phase failed")

    hr("5. SUMMARY")
    fp16 = res.get("fp16")
    int8 = res.get("int8")
    cmp_ = res.get("compare")
    conv = res.get("convert")
    parts = []
    if fp16:
        parts.append(f"fp16 {fp16['tps']:.2f} tok/s")
    if int8:
        parts.append(f"int8 {int8['tps']:.2f} tok/s")
        if fp16:
            parts.append(f"speedup {int8['tps'] / fp16['tps']:.2f}x")
    parts.append(
        f"prefix match {cmp_['prefix']}/{cmp_['n']}, matches {cmp_['total']}/{cmp_['n']}"
        if cmp_
        else "correctness n/a"
    )
    parts.append(
        f"n_converted {conv[0]} (skipped {conv[1]})" if conv else "conversion n/a"
    )
    print("SUMMARY " + "; ".join(parts))


def convert_phase(model):
    before = mem_gib(model)
    census = Counter(
        type(m).__name__ for m in model.modules() if not list(m.children())
    )
    print(
        "  leaf module classes: "
        + ", ".join(f"{k} x{v}" for k, v in sorted(census.items()))
    )
    out = convert_to_mlx_int8(model)
    n_conv, n_skip, skipped = out
    print(f"  converted {n_conv} Linear layers, skipped {n_skip}: {skipped}")
    empty_cache()
    print(
        f"  weights: {before:.2f} GiB -> {mem_gib(model):.2f} GiB, mps allocated: {mps_gib()}"
    )
    check_layout(model)
    return out


if __name__ == "__main__":
    main()
