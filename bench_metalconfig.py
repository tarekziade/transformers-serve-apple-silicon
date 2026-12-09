#!/usr/bin/env python3
"""Benchmark Mellum-4b via the official transformers MetalConfig (metal quantizer), bits=8.

Mirrors investigate.py: memory three ways, raw generate() throughput over 5 runs, and
token-level correctness against the fp16 greedy outputs saved by investigate.py (fp16 mode).

    ~/Dev/transformers/.venv/bin/python bench/bench_metalconfig.py
"""

import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, MetalConfig

MODEL_ID = "JetBrains/Mellum-4b-base"  # bf16 safetensors; MetalConfig can't quantize a GGUF
REF = "/tmp/fp16_greedy.json"  # fp16 greedy from the Q8_0 GGUF, so exact-match is not expected
PROMPTS = [
    "<fim_prefix>def fib(n):\n    if n < 2:\n        return n\n    return <fim_suffix>\n<fim_middle>",
    "<fim_prefix>def quicksort(xs):\n    if len(xs) <= 1:\n        return xs\n    pivot = <fim_suffix>\n<fim_middle>",
    "<fim_prefix>class Stack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, x):\n        <fim_suffix>\n<fim_middle>",
    "<fim_prefix>import os\n\ndef list_py(path):\n    return [f for f in os.listdir(path) if <fim_suffix>]\n<fim_middle>",
]
MAIN = PROMPTS[0]


def sync():
    torch.mps.synchronize()


def mem():
    sync()
    return (torch.mps.current_allocated_memory() / 2**30, torch.mps.driver_allocated_memory() / 2**30)


def wbytes(m):
    b = sum(p.numel() * p.element_size() for p in m.parameters())
    b += sum(x.numel() * x.element_size() for x in m.buffers())
    return b / 2**30


def gen(model, ids, max_new, runs=5, warm=2):
    for _ in range(warm):
        model.generate(ids, max_new_tokens=max_new, do_sample=False)
    out = []
    for _ in range(runs):
        sync()
        t = time.perf_counter()
        o = model.generate(ids, max_new_tokens=max_new, do_sample=False)
        sync()
        dt = time.perf_counter() - t
        n = o.shape[1] - ids.shape[1]
        out.append((n, n / dt))
    return out


def main():
    # MetalConfig pins the kernel at version=1, which has no torch-2.15 build on the Hub.
    # The weight packing is pure-torch (_affine_quantize_tensor); only the matmul uses the
    # kernel, so point it at version=2 (same MLX affine layout) to get a working forward.
    import transformers.integrations.metal_quantization as mq
    from kernels import get_kernel

    mq._metal_kernel = get_kernel("kernels-community/mlx-quantization-metal-kernels", version=2)
    print("[metal8] patched kernel -> version=2")

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=MetalConfig(bits=8, group_size=64),
        device_map="mps",
    ).eval()
    load_s = time.perf_counter() - t0
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    cur, drv = mem()
    print(f"[metal8] loaded in {load_s:.1f}s | weights={wbytes(model):.2f}GB current={cur:.2f}GB driver={drv:.2f}GB")

    ids = tok(MAIN, return_tensors="pt").input_ids.to("mps")
    runs = gen(model, ids, 128)
    print("[metal8] generate(max=128) (ntok, tok/s): " + ", ".join(f"({n},{r:.2f})" for n, r in runs))

    try:
        ref = json.load(open(REF))
        for i, p in enumerate(PROMPTS):
            pid = tok(p, return_tensors="pt").input_ids.to("mps")
            o = model.generate(pid, max_new_tokens=48, do_sample=False)
            got = o[0, pid.shape[1] :].tolist()
            a = ref.get(str(i), [])
            pref = 0
            for x, y in zip(a, got):
                if x != y:
                    break
                pref += 1
            print(f"[metal8] prompt {i}: ref={len(a)} got={len(got)} prefix_match={pref} exact={a == got}")
    except FileNotFoundError:
        print(f"[metal8] no {REF}; run investigate.py fp16 first for correctness compare")


if __name__ == "__main__":
    main()
