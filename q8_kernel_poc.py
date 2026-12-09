#!/usr/bin/env python3
"""GGUF-Q8_0-native Metal GEMV kernel (decode) via torch.mps.compile_shader.

Q8_0 = per-block (32 weights) fp16 scale `d` + 32 signed int8 `q`; dequant = d*q
(symmetric, no bias). We store the tensor as q int8 [N, K] + scales fp16 [N, K/32]
and compute y = x @ dequant(W).T for M=1 (the decode case). Validates correctness
vs an fp16 reference and times it vs fp16 matmul and the MLX affine int8 kernel.
"""

import time

import torch

DEV = "mps"
SRC = r"""
#include <metal_stdlib>
using namespace metal;
// y[n] = sum_k x[k] * q[n,k] * scales[n, k/32]   (Q8_0, symmetric)
kernel void q8_0_gemv(
    device float*        y       [[buffer(0)]],   // [N]
    device const half*   x       [[buffer(1)]],   // [K]
    device const char*   q       [[buffer(2)]],   // [N*K] int8
    device const half*   scales  [[buffer(3)]],   // [N * K/32] fp16
    constant uint&       K       [[buffer(4)]],
    uint n [[thread_position_in_grid]])
{
    uint nb = K >> 5;                 // K/32
    device const char* qrow = q + (ulong)n * K;
    device const half* srow = scales + (ulong)n * nb;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        float d = (float)srow[b];
        uint base = b << 5;
        float psum = 0.0f;
        for (uint i = 0; i < 32; ++i) {
            psum += (float)qrow[base + i] * (float)x[base + i];
        }
        acc += d * psum;
    }
    y[n] = acc;
}
"""


# Optimized: one simdgroup (32 lanes) per output row, strided blocks, char4/half4
# vectorized loads, simd_sum reduction. Dispatched with threads=N*32, group_size=256.
SRC_SIMD = r"""
#include <metal_stdlib>
using namespace metal;
kernel void q8_0_gemv_simd(
    device float*        y       [[buffer(0)]],   // [N]
    device const half*   x       [[buffer(1)]],   // [K]
    device const char*   q       [[buffer(2)]],   // [N*K] int8
    device const half*   scales  [[buffer(3)]],   // [N*K/32]
    constant uint&       K       [[buffer(4)]],
    uint tid  [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tid >> 5;                 // tid/32
    uint nb = K >> 5;
    device const char* qrow = q + (ulong)row * K;
    device const half* srow = scales + (ulong)row * nb;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        float d = (float)srow[b];
        uint base = b << 5;
        device const char4* q4 = (device const char4*)(qrow + base);
        device const half4* x4 = (device const half4*)(x + base);
        float psum = 0.0f;
        for (uint j = 0; j < 8; ++j) {
            char4 qc = q4[j];
            half4 xc = x4[j];
            psum += (float)qc.x * (float)xc.x + (float)qc.y * (float)xc.y
                  + (float)qc.z * (float)xc.z + (float)qc.w * (float)xc.w;
        }
        acc += d * psum;
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}
"""


def quantize_q8_0(W):
    """W [N,K] fp32 -> (q int8 [N,K], scales fp16 [N,K/32], W_dequant fp16 ref)."""
    N, K = W.shape
    nb = K // 32
    Wb = W.reshape(N, nb, 32)
    d = Wb.abs().amax(dim=2, keepdim=True) / 127.0  # [N,nb,1]
    d = d.clamp(min=1e-12)
    q = torch.clamp(torch.round(Wb / d), -127, 127).to(torch.int8)
    deq = (q.float() * d).reshape(N, K).to(torch.float16)
    return q.reshape(N, K).contiguous(), d.squeeze(2).to(torch.float16).contiguous(), deq


def bench(fn, iters=50, warm=10):
    for _ in range(warm):
        fn()
    torch.mps.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.mps.synchronize()
    return (time.perf_counter() - t) / iters * 1e3


def main():
    lib = torch.mps.compile_shader(SRC)
    lib_simd = torch.mps.compile_shader(SRC_SIMD)
    try:
        from kernels import get_kernel

        km = get_kernel("kernels-community/mlx-quantization-metal-kernels", version=2)
    except Exception:
        km = None

    shapes = {
        "qkv/o 3072x3072": (3072, 3072),
        "gate/up 8256x3072": (8256, 3072),
        "down 3072x8256": (3072, 8256),
        "lm_head 98304x3072": (98304, 3072),
    }
    print(f"{'shape':22} {'fp16 ms':>8} {'q8 ms':>8} {'spd':>5} {'maxErr':>8} {'mlx ms':>8}")
    for name, (N, K) in shapes.items():
        W = (torch.randn(N, K) * 0.02)
        q, scales, deq = quantize_q8_0(W)
        q = q.to(DEV)
        scales = scales.to(DEV)
        deq = deq.to(DEV)
        x = torch.randn(1, K, device=DEV, dtype=torch.float16)

        y = torch.empty(N, device=DEV, dtype=torch.float32)

        def run_q8():
            lib.q8_0_gemv(y, x[0], q, scales, K)

        run_q8()
        torch.mps.synchronize()
        ref = (x @ deq.t()).float().flatten()
        err = (y - ref).abs().max().item()

        t_fp = bench(lambda: x @ deq.t())
        t_q8 = bench(run_q8)
        t_mlx = float("nan")
        if km is not None:
            wq, sc, bi = km.quantize(deq, group_size=64, bits=8)
            t_mlx = bench(
                lambda: km.affine_qmv(x, wq, sc, bi, output_features=N, group_size=64, bits=8)
            )
        def run_simd():
            lib_simd.q8_0_gemv_simd(y, x[0], q, scales, K, threads=N * 32, group_size=256)

        run_simd()
        torch.mps.synchronize()
        err_s = (y - ref).abs().max().item()
        t_simd = bench(run_simd)
        print(
            f"{name:22} fp16={t_fp:7.4f} naive={t_q8:7.4f} simd={t_simd:7.4f} "
            f"mlx={t_mlx:7.4f} | simd_vs_mlx={t_mlx / t_simd:4.2f}x err_naive={err:.4f} err_simd={err_s:.4f}"
        )


if __name__ == "__main__":
    main()
