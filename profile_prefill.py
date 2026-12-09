#!/usr/bin/env python3
"""Attribute the int8 *prefill* (TTFT) forward to attn / mlp / norm / lm_head on MPS.

The microbench shows the int8 matmul kernel is efficient at M>1, so if TTFT is still
slow the time must be elsewhere: eager per-op dispatch, attention, rope, cache setup,
or first-call kernel warm. This runs a real prefill forward at several prompt lengths,
with synced forward hooks, and reports TTFT plus the category split. It also times a
cold (first) forward vs warm to expose one-time Metal kernel compilation.

    PYTHONPATH=~/Dev/transformers/worktrees/poc-fim-serve/src \
        MTL_CAPTURE_ENABLED=0 ~/Dev/transformers/.venv/bin/python bench/profile_prefill.py
"""

import collections
import time

import torch
from transformers import AutoTokenizer
from transformers.cli.serving.mlx_int8 import load_gguf_int8_model

MODEL_DIR = "/Users/tarek/.local/share/llama/models"
GGUF = "Mellum-4b-base-Q8_0.gguf"
BASE = "<fim_prefix>def fib(n):\n    if n < 2:\n        return n\n    return <fim_suffix>\n<fim_middle>"
SEQ_LENS = [8, 32, 128, 512]
REPEAT = 10


def sync():
    torch.mps.synchronize()


def main():
    model = load_gguf_int8_model(MODEL_DIR, GGUF, device="mps")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, gguf_file=GGUF)

    times = collections.defaultdict(float)

    def mk(name):
        def pre(m, inp):
            sync()
            m._t0 = time.perf_counter()

        def post(m, inp, out):
            sync()
            times[name] += time.perf_counter() - m._t0

        return pre, post

    for layer in model.model.layers:
        for mod, nm in [
            (layer.self_attn, "attn"),
            (layer.mlp, "mlp"),
            (layer.input_layernorm, "norm"),
            (layer.post_attention_layernorm, "norm"),
        ]:
            pre, post = mk(nm)
            mod.register_forward_pre_hook(pre)
            mod.register_forward_hook(post)
    for mod, nm in [(model.model.norm, "norm"), (model.lm_head, "lm_head")]:
        pre, post = mk(nm)
        mod.register_forward_pre_hook(pre)
        mod.register_forward_hook(post)

    # build a long-enough id sequence by tiling the base prompt
    base_ids = tok(BASE, return_tensors="pt").input_ids.to("mps")

    def ids_of_len(n):
        reps = (n + base_ids.shape[1] - 1) // base_ids.shape[1]
        return base_ids.repeat(1, reps)[:, :n]

    # cold vs warm: first forward pays one-time Metal kernel compilation
    cold_ids = ids_of_len(32)
    sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        model(cold_ids, use_cache=True)
    sync()
    cold_ms = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    with torch.no_grad():
        model(cold_ids, use_cache=True)
    sync()
    warm_ms = (time.perf_counter() - t0) * 1e3
    print(f"cold first prefill (seq=32): {cold_ms:7.1f} ms")
    print(f"warm      prefill (seq=32): {warm_ms:7.1f} ms   (one-time compile ~ {cold_ms - warm_ms:.0f} ms)\n")

    for n in SEQ_LENS:
        ids = ids_of_len(n)
        # warm this shape
        with torch.no_grad():
            model(ids, use_cache=True)
        sync()
        times.clear()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(REPEAT):
                model(ids, use_cache=True)
        sync()
        ttft = (time.perf_counter() - t0) / REPEAT * 1e3
        print(f"seq={n:4}  TTFT {ttft:7.1f} ms  ({n / (ttft / 1e3):7.0f} tok/s prefill)")
        acc = 0.0
        for k in ["attn", "mlp", "norm", "lm_head"]:
            ms = times[k] / REPEAT * 1e3
            acc += ms
            print(f"    {k:9} {ms:7.2f} ms  {ms / ttft * 100:4.1f}%")
        print(f"    {'other':9} {ttft - acc:7.2f} ms  {(ttft - acc) / ttft * 100:4.1f}%")
        print()


if __name__ == "__main__":
    main()
