#!/usr/bin/env python3
"""Mellum-4b through the official MetalConfig(bits=8) path, compared to the hand-rolled POC.

GGUF + quantization_config is disallowed, so: dequantize the GGUF to a temp fp16 checkpoint,
then from_pretrained(tmp, MetalConfig(bits=8, group_size=64), device_map="mps"). Measure memory,
raw generate() tok/s (median of 5), and token-level correctness vs the fp16 greedy outputs.
"""

import gc
import json
import shutil
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, MetalConfig

MODEL_DIR = "/Users/tarek/.local/share/llama/models"
GGUF = "Mellum-4b-base-Q8_0.gguf"
TMP = "/tmp/mellum-fp16-tmp"
REF = "/tmp/fp16_greedy.json"
PROMPTS = [
    "<fim_prefix>def fib(n):\n    if n < 2:\n        return n\n    return <fim_suffix>\n<fim_middle>",
    "<fim_prefix>def quicksort(xs):\n    if len(xs) <= 1:\n        return xs\n    pivot = <fim_suffix>\n<fim_middle>",
    "<fim_prefix>class Stack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, x):\n        <fim_suffix>\n<fim_middle>",
    "<fim_prefix>import os\n\ndef list_py(path):\n    return [f for f in os.listdir(path) if <fim_suffix>]\n<fim_middle>",
]


def sync():
    torch.mps.synchronize()


def mem():
    sync()
    return (torch.mps.current_allocated_memory() / 2**30, torch.mps.driver_allocated_memory() / 2**30)


def wbytes(m):
    return (sum(p.numel() * p.element_size() for p in m.parameters())
            + sum(x.numel() * x.element_size() for x in m.buffers())) / 2**30


def main():
    # 1) dequantize GGUF -> temp fp16 checkpoint (CPU, then free)
    print("step 1: dequantize GGUF to fp16 checkpoint ...")
    fp16 = AutoModelForCausalLM.from_pretrained(MODEL_DIR, gguf_file=GGUF, dtype=torch.float16)
    fp16.save_pretrained(TMP)
    AutoTokenizer.from_pretrained(MODEL_DIR, gguf_file=GGUF).save_pretrained(TMP)
    del fp16
    gc.collect()
    torch.mps.empty_cache()

    # 2) load through MetalConfig(bits=8)
    print("step 2: load via MetalConfig(bits=8, group_size=64) ...")
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        TMP, quantization_config=MetalConfig(bits=8, group_size=64), device_map="mps"
    ).eval()
    load_s = time.perf_counter() - t0
    tok = AutoTokenizer.from_pretrained(TMP)
    cur, drv = mem()
    print(f"[metal8] loaded in {load_s:.1f}s | weights={wbytes(model):.2f}GB current={cur:.2f}GB driver={drv:.2f}GB")

    ids = tok(PROMPTS[0], return_tensors="pt").input_ids.to("mps")
    for _ in range(2):
        model.generate(ids, max_new_tokens=128, do_sample=False)
    runs = []
    for _ in range(5):
        sync(); t = time.perf_counter()
        o = model.generate(ids, max_new_tokens=128, do_sample=False)
        sync(); dt = time.perf_counter() - t
        n = o.shape[1] - ids.shape[1]
        runs.append((n, n / dt))
    print("[metal8] generate(max=128) (ntok, tok/s): " + ", ".join(f"({n},{r:.2f})" for n, r in runs))

    try:
        ref = json.load(open(REF))
        for i, p in enumerate(PROMPTS):
            pid = tok(p, return_tensors="pt").input_ids.to("mps")
            got = model.generate(pid, max_new_tokens=48, do_sample=False)[0, pid.shape[1]:].tolist()
            a = ref.get(str(i), [])
            pref = next((k for k, (x, y) in enumerate(zip(a, got)) if x != y), min(len(a), len(got)))
            print(f"[metal8] prompt {i}: ref={len(a)} got={len(got)} prefix_match={pref} exact={a == got}")
    except FileNotFoundError:
        print(f"[metal8] no {REF}")

    shutil.rmtree(TMP, ignore_errors=True)
    print(f"cleaned {TMP}")


if __name__ == "__main__":
    main()
