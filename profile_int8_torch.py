#!/usr/bin/env python3
"""torch.profiler view of int8 decode on MPS: CPU-bound vs GPU-bound, op mix, launches/token.

    PYTHONPATH=~/Dev/transformers/worktrees/poc-fim-serve/src \
        ~/Dev/transformers/.venv/bin/python bench/profile_int8_torch.py
"""

import time

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoTokenizer
from transformers.cli.serving.mlx_int8 import load_gguf_int8_model

MODEL_DIR = "/Users/tarek/.local/share/llama/models"
GGUF = "Mellum-4b-base-Q8_0.gguf"
PROMPT = "<fim_prefix>def fib(n):\n    if n < 2:\n        return n\n    return <fim_suffix>\n<fim_middle>"
N = 32


def main():
    model = load_gguf_int8_model(MODEL_DIR, GGUF, device="mps")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, gguf_file=GGUF)
    ids = tok(PROMPT, return_tensors="pt").input_ids.to("mps")

    with torch.no_grad():
        out = model(ids, use_cache=True)
        past, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)

        # clean wall time (no profiler)
        for _ in range(5):
            o = model(nxt, past_key_values=past, use_cache=True)
            past, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(N):
            o = model(nxt, past_key_values=past, use_cache=True)
            past, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
        torch.mps.synchronize()
        wall_ms = (time.perf_counter() - t0) / N * 1e3

        acts = [ProfilerActivity.CPU]
        try:
            acts.append(ProfilerActivity.MPS)
        except Exception:
            pass
        with profile(activities=acts, record_shapes=False) as prof:
            for _ in range(N):
                o = model(nxt, past_key_values=past, use_cache=True)
                past, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
            torch.mps.synchronize()

    ka = prof.key_averages()
    n_calls = sum(e.count for e in ka)
    cpu_total_ms = sum(e.self_cpu_time_total for e in ka) / 1e3 / N
    print(f"\nclean decode wall: {wall_ms:.2f} ms/token ({1000 / wall_ms:.1f} tok/s)")
    print(f"total op invocations/token: {n_calls / N:.0f}")
    print(f"summed self-CPU dispatch/token: {cpu_total_ms:.2f} ms  (>= wall ==> CPU/launch-bound)")
    print("\ntop ops by self CPU time (per {} steps):".format(N))
    print(ka.table(sort_by="self_cpu_time_total", row_limit=18))


if __name__ == "__main__":
    main()
