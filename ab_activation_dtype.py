#!/usr/bin/env python3
"""A/B int8 decode with float16 vs float32 activations (weights int8 both). Pass 'float16'|'float32'."""

import sys
import time

import torch
from transformers import AutoTokenizer
from transformers.cli.serving.mlx_int8 import load_gguf_int8_model

MODEL_DIR = "/Users/tarek/.local/share/llama/models"
GGUF = "Mellum-4b-base-Q8_0.gguf"
PROMPT = "<fim_prefix>def fib(n):\n    if n < 2:\n        return n\n    return <fim_suffix>\n<fim_middle>"


def main():
    dt = torch.float32 if sys.argv[1] == "float32" else torch.float16
    model = load_gguf_int8_model(MODEL_DIR, GGUF, device="mps", dtype=dt)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, gguf_file=GGUF)
    ids = tok(PROMPT, return_tensors="pt").input_ids.to("mps")
    cur = torch.mps.current_allocated_memory() / 2**30

    with torch.no_grad():
        for _ in range(2):
            model.generate(ids, max_new_tokens=16, do_sample=False)
        torch.mps.synchronize()
        t = time.perf_counter()
        out = model.generate(ids, max_new_tokens=128, do_sample=False)
        torch.mps.synchronize()
        dtm = time.perf_counter() - t
    new = out[0, ids.shape[1] :]
    text = tok.decode(new, skip_special_tokens=True)
    print(
        f"[{sys.argv[1]}] {new.shape[0]} tok in {dtm * 1000:.0f}ms -> {new.shape[0] / dtm:.2f} tok/s "
        f"| mps={cur:.2f}GB | COMPLETION {text[:60]!r}"
    )


if __name__ == "__main__":
    main()
