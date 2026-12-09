#!/usr/bin/env python3
"""Microbenchmark the MLX int8 `quantized_matmul` kernel at decode (M=1) vs prefill (M>1).

Answers the NEXT-TASK question: is the int8 kernel's prefill path (M>1) as efficient
per-FLOP as its decode path (M=1)? If GFLOP/s collapses or barely rises as M grows,
the kernel is launch/GEMV-bound and prefill pays dearly — which would explain the TTFT gap.

No model load: we quantize random weights of Mellum's real Linear shapes and time
`quantized_matmul` directly on MPS.

    MTL_CAPTURE_ENABLED=0 ~/Dev/transformers/.venv/bin/python bench/microbench_qmm.py
"""

import time

import torch
from kernels import get_kernel

KERNEL_REPO = "kernels-community/mlx-quantization-metal-kernels"
KERNEL_VERSION = 2
GROUP_SIZE = 64
BITS = 8

# Mellum-4b real Linear shapes: (in_features, out_features, label)
SHAPES = [
    (3072, 3072, "attn q/o   (3072->3072)"),
    (3072, 1024, "attn kv    (3072->1024)"),
    (3072, 8256, "mlp gate/up(3072->8256)"),
    (8256, 3072, "mlp down   (8256->3072)"),
    (3072, 32768, "lm_head   (3072->32768)"),
]
MS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
ITERS = 50
WARMUP = 10


def sync():
    torch.mps.synchronize()


def main():
    km = get_kernel(KERNEL_REPO, version=KERNEL_VERSION)
    dev = "mps"
    print(f"kernel {KERNEL_REPO} v{KERNEL_VERSION}  group_size={GROUP_SIZE} bits={BITS}")
    print(f"{'shape':24} {'M':>5} {'us/call':>9} {'GFLOP/s':>9} {'GB/s':>8}")

    for in_f, out_f, label in SHAPES:
        w = torch.randn(out_f, in_f, device=dev, dtype=torch.float16)
        wq, scales, biases = km.quantize(w, GROUP_SIZE, BITS)
        # int8 weight bytes actually moved by the kernel (packed 8-bit + fp16 scales/biases)
        wbytes = wq.numel() * wq.element_size() + (scales.numel() + biases.numel()) * 2
        base = None
        for M in MS:
            x = torch.randn(M, in_f, device=dev, dtype=torch.float16)

            def run():
                return km.quantized_matmul(
                    x, wq, scales, biases, transpose=True, group_size=GROUP_SIZE, bits=BITS
                )

            for _ in range(WARMUP):
                run()
            sync()
            t0 = time.perf_counter()
            for _ in range(ITERS):
                run()
            sync()
            dt = (time.perf_counter() - t0) / ITERS
            flops = 2 * M * in_f * out_f
            gflops = flops / dt / 1e9
            # decode is weight-bandwidth bound: weight bytes dominate when M small
            gbps = wbytes / dt / 1e9
            us = dt * 1e6
            tag = ""
            if M == 1:
                base = gflops
            elif base:
                tag = f"  {gflops / base:4.1f}x vs M=1"
            print(f"{label:24} {M:>5} {us:9.1f} {gflops:9.1f} {gbps:8.1f}{tag}")
        print()


if __name__ == "__main__":
    main()
