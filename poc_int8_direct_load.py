#!/usr/bin/env python3
"""Validate the direct GGUF-Q8_0 -> int8 streaming loader (no full fp16 materialization).

Run with the transformers POC worktree on the path, e.g.:
    PYTHONPATH=~/Dev/transformers/worktrees/poc-fim-serve/src \
        ~/Dev/transformers/.venv/bin/python bench/poc_int8_direct_load.py

Loads Mellum directly into int8, prints steady memory, and greedy-generates the
fib completion so we can eyeball correctness. Peak memory is sampled externally.
"""

import time

import torch
from transformers import AutoTokenizer
from transformers.cli.serving.mlx_int8 import load_gguf_int8_model

MODEL_DIR = "/Users/tarek/.local/share/llama/models"
GGUF = "Mellum-4b-base-Q8_0.gguf"
PROMPT = (
    "<fim_prefix>def fib(n):\n    if n < 2:\n        return n\n    return "
    "<fim_suffix>\n<fim_middle>"
)


def mps_gb():
    torch.mps.synchronize()
    return (
        torch.mps.current_allocated_memory() / 2**30,
        torch.mps.driver_allocated_memory() / 2**30,
    )


def main():
    t0 = time.perf_counter()
    model = load_gguf_int8_model(MODEL_DIR, GGUF, device="mps")
    load_s = time.perf_counter() - t0
    cur, drv = mps_gb()
    print(f"LOADED int8 direct in {load_s:.1f}s | mps_current={cur:.2f}GB driver={drv:.2f}GB")

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, gguf_file=GGUF)
    ids = tok(PROMPT, return_tensors="pt").input_ids.to("mps")

    # warmup + timed greedy
    for _ in range(2):
        model.generate(ids, max_new_tokens=16, do_sample=False)
    torch.mps.synchronize()
    t = time.perf_counter()
    out = model.generate(ids, max_new_tokens=128, do_sample=False)
    torch.mps.synchronize()
    dt = time.perf_counter() - t
    new = out[0, ids.shape[1] :]
    tok_s = new.shape[0] / dt
    text = tok.decode(new, skip_special_tokens=True)
    print(f"gen: {new.shape[0]} tokens in {dt * 1000:.0f} ms -> {tok_s:.2f} tok/s")
    print("COMPLETION:", repr(text[:200]))


if __name__ == "__main__":
    main()
