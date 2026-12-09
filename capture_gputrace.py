#!/usr/bin/env python3
"""Capture a Metal GPU trace of int8 prefill + a few decode steps (open in Xcode).

Aims to produce `bench/int8_prefill_decode.gputrace` with per-kernel GPU time and
GPU-busy vs idle gaps (dispatch-bound shows as gaps), plus the int8 kernel's M>1 vs
M=1 cost. MUST be launched through the capture wrapper so the Metal capture layer is
inserted (a plain python can't enable it):

    PYTHONPATH=~/Dev/transformers/worktrees/poc-fim-serve/src \
        bench/mps-gputrace.sh bench/capture_gputrace.py

CAVEAT: writing a .gputrace FILE needs full Xcode. On a Command-Line-Tools-only box
MTLCaptureManager.supportsDestination(.gpuTraceDocument) is False, so the capture runs
but no file lands; the script detects and reports this. The TTFT breakdown in
PREFILL-FINDINGS.md was done quantitatively instead and needs none of this.
"""

import ctypes
import ctypes.util
import os
import sys

import torch
import torch.mps.profiler as prof
from transformers import AutoTokenizer
from transformers.cli.serving.mlx_int8 import load_gguf_int8_model

MODEL_DIR = "/Users/tarek/.local/share/llama/models"
GGUF = "Mellum-4b-base-Q8_0.gguf"
PROMPT = "<fim_prefix>def fib(n):\n    if n < 2:\n        return n\n    return <fim_suffix>\n<fim_middle>"
OUT = os.path.join(os.path.dirname(__file__), "int8_prefill_decode.gputrace")


def _supports_gputrace_document() -> bool:
    """True only when a .gputrace file can actually be written (needs full Xcode)."""
    try:
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.objc_msgSend.restype = ctypes.c_void_p
        objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cls = objc.objc_getClass(b"MTLCaptureManager")
        shared = objc.objc_msgSend(cls, objc.sel_registerName(b"sharedCaptureManager"))
        msg = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)(
            objc.objc_msgSend
        )
        return bool(msg(shared, objc.sel_registerName(b"supportsDestination:"), 2))  # 2 = GPUTraceDocument
    except Exception:
        return False


def main():
    if not prof.is_metal_capture_enabled():
        sys.exit(
            "Metal capture layer not inserted. Launch via bench/mps-gputrace.sh, "
            "not a plain python (MTL_CAPTURE_ENABLED alone is not enough)."
        )
    if not _supports_gputrace_document():
        print(
            "WARNING: MTLCaptureManager does not support the .gputrace document destination "
            "(no full Xcode). Capture will run but NO FILE will be written; only live capture "
            "into a running Xcode works. See PREFILL-FINDINGS.md for the file-free method.",
            file=sys.stderr,
        )

    model = load_gguf_int8_model(MODEL_DIR, GGUF, device="mps")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, gguf_file=GGUF)
    ids = tok(PROMPT, return_tensors="pt").input_ids.to("mps")

    # warm once so the capture is steady-state (excludes one-time kernel compile)
    with torch.no_grad():
        out = model(ids, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)
    torch.mps.synchronize()

    with prof.metal_capture(OUT):
        with torch.no_grad():
            out = model(ids, use_cache=True)  # prefill
            past = out.past_key_values
            nxt = out.logits[:, -1:].argmax(-1)
            for _ in range(4):  # a few decode steps
                out = model(nxt, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1:].argmax(-1)
        torch.mps.synchronize()

    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
