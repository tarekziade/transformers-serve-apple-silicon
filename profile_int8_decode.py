#!/usr/bin/env python3
"""Attribute int8 decode-step time to attention / MLP / norms / lm_head on MPS.

Loads Mellum int8 via the direct loader, prefills once, then times N single-token
decode steps with synced forward hooks so we see where the remaining time goes.

    PYTHONPATH=~/Dev/transformers/worktrees/poc-fim-serve/src \
        ~/Dev/transformers/.venv/bin/python bench/profile_int8_decode.py
"""

import collections
import time

import torch
from transformers import AutoTokenizer
from transformers.cli.serving.mlx_int8 import load_gguf_int8_model

MODEL_DIR = "/Users/tarek/.local/share/llama/models"
GGUF = "Mellum-4b-base-Q8_0.gguf"
PROMPT = "<fim_prefix>def fib(n):\n    if n < 2:\n        return n\n    return <fim_suffix>\n<fim_middle>"
N_DECODE = 64


def sync():
    torch.mps.synchronize()


def main():
    model = load_gguf_int8_model(MODEL_DIR, GGUF, device="mps")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, gguf_file=GGUF)
    ids = tok(PROMPT, return_tensors="pt").input_ids.to("mps")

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

    # prefill (not measured); keep the cache
    with torch.no_grad():
        out = model(ids, use_cache=True)
        past = out.past_key_values
        next_id = out.logits[:, -1:].argmax(-1)

    times.clear()
    sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(N_DECODE):
            out = model(next_id, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_id = out.logits[:, -1:].argmax(-1)
    sync()
    total = time.perf_counter() - t0

    per_tok = total / N_DECODE * 1e3
    print(f"\nint8 decode: {per_tok:.2f} ms/token ({1000 / per_tok:.1f} tok/s) over {N_DECODE} steps")
    print("per-token category breakdown (synced hooks; sums may exceed total due to sync granularity):")
    accounted = 0.0
    for k in ["attn", "mlp", "norm", "lm_head"]:
        ms = times[k] / N_DECODE * 1e3
        accounted += ms
        print(f"  {k:9} {ms:6.2f} ms/token  {ms / per_tok * 100:4.1f}%")
    print(f"  {'other':9} {per_tok - accounted:6.2f} ms/token  {(per_tok - accounted) / per_tok * 100:4.1f}%")


if __name__ == "__main__":
    main()
