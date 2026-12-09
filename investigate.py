#!/usr/bin/env python3
"""Controlled re-measurement for the blog post's disputed numbers.

Modes: fp16 | int8-convert | int8-stream. Each loads the model, reports memory three
ways, measures raw generate() throughput over several runs, and (for int8) compares
greedy token ids against fp16 outputs saved by the fp16 run.

    PYTHONPATH=~/Dev/transformers/worktrees/poc-fim-serve/src \
        ~/Dev/transformers/.venv/bin/python bench/investigate.py <mode>
"""

import json
import sys
import time

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "/Users/tarek/.local/share/llama/models"
GGUF = "Mellum-4b-base-Q8_0.gguf"
OUT = "/tmp/fp16_greedy.json"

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
    return (
        torch.mps.current_allocated_memory() / 2**30,
        torch.mps.driver_allocated_memory() / 2**30,
    )


def weight_bytes(m):
    b = sum(p.numel() * p.element_size() for p in m.parameters())
    b += sum(x.numel() * x.element_size() for x in m.buffers())
    return b / 2**30


def load(mode):
    if mode == "fp16":
        return AutoModelForCausalLM.from_pretrained(MODEL_DIR, gguf_file=GGUF, dtype=torch.float16).to("mps").eval()
    if mode == "int8-convert":
        from transformers.cli.serving.mlx_int8 import convert_to_mlx_int8

        m = AutoModelForCausalLM.from_pretrained(MODEL_DIR, gguf_file=GGUF, dtype=torch.float16).to("mps").eval()
        convert_to_mlx_int8(m)
        return m
    if mode == "int8-stream":
        from transformers.cli.serving.mlx_int8 import load_gguf_int8_model

        return load_gguf_int8_model(MODEL_DIR, GGUF, device="mps", dtype=torch.float16).eval()
    raise SystemExit("mode: fp16 | int8-convert | int8-stream")


def gen_tok_s(model, ids, max_new, runs=5, warm=2):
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
    mode = sys.argv[1]
    model = load(mode)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, gguf_file=GGUF)
    cur, drv = mem()
    print(f"[{mode}] weights={weight_bytes(model):.2f}GB mps_current={cur:.2f}GB mps_driver={drv:.2f}GB")
    n_lin = sum(isinstance(m, nn.Linear) for m in model.modules())
    print(f"[{mode}] nn.Linear remaining={n_lin}")

    ids = tok(MAIN, return_tensors="pt").input_ids.to("mps")
    # natural length (stops at EOS, matches historical scripts) and a fixed 64-token run
    nat = gen_tok_s(model, ids, 128)
    fixed = gen_tok_s(model, ids, 64, runs=3)
    print(f"[{mode}] generate(max=128) runs (ntok, tok/s): " + ", ".join(f"({n},{r:.2f})" for n, r in nat))
    print(f"[{mode}] generate(max=64)  runs (ntok, tok/s): " + ", ".join(f"({n},{r:.2f})" for n, r in fixed))

    # greedy outputs for the prompt set
    outs = {}
    for i, p in enumerate(PROMPTS):
        pid = tok(p, return_tensors="pt").input_ids.to("mps")
        o = model.generate(pid, max_new_tokens=48, do_sample=False)
        outs[str(i)] = o[0, pid.shape[1] :].tolist()
    if mode == "fp16":
        json.dump(outs, open(OUT, "w"))
        print(f"[{mode}] wrote greedy outputs for {len(outs)} prompts -> {OUT}")
    else:
        try:
            ref = json.load(open(OUT))
            for i in outs:
                a, b = ref.get(i, []), outs[i]
                pref = 0
                for x, y in zip(a, b):
                    if x != y:
                        break
                    pref += 1
                print(f"[{mode}] prompt {i}: ref={len(a)} tok, int8={len(b)} tok, prefix_match={pref}, exact={a == b}")
        except FileNotFoundError:
            print(f"[{mode}] no {OUT} (run fp16 first for correctness compare)")


if __name__ == "__main__":
    main()
