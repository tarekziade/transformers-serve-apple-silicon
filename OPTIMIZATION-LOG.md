# Closing the FIM serving gap: transformers serve vs llama-server

Goal: make `transformers serve` competitive with `llama-server` for single-user
FIM completion of **Mellum-4b-base** on Apple Silicon (M-series, MPS). Step-by-step
engineering log. Each step: hypothesis → change → measured result.

- Bench harness + methodology: `bench/fim_bench.py`, `bench/RESULTS.md`.
- transformers POC branch: **`poc/fim-serve-perf`** in `~/Dev/transformers`
  (worktree `~/Dev/transformers/worktrees/poc-fim-serve`, off `origin/main`).
- Same GGUF served both sides (`Mellum-4b-base-Q8_0.gguf`). transformers runs it
  dequantized to fp16 on MPS (no int8 runtime on Metal — `bnb-8bit` is CUDA-only).

## Baseline (phase 1–2)

16 req/phase, `max_tokens=128`, concurrency 1 and 4. Memory = macOS phys_footprint.

| config | C=1 gen tok/s | C=1 TTFT | C=4 agg tok/s | footprint |
|---|---|---|---|---|
| **llama-server** Q8_0 Metal | **29.9** | **66 ms** | **68** (4 slots) | **4.9 GB** |
| transformers fp16, no CB | 14.6 | 162 ms | 13.6 (serialized, TTFT 10.5 s) | 12.3 GB |
| transformers fp16, CB (sdpa) | 13.4 | 158 ms | 33.1 | 17 GB |

Gap to close: single-stream **~2× slower**, **~2.5× memory**; concurrency needs CB.

---

## Step 1 — Why did continuous batching fail to load `metal-flash-sdpa`?

**Symptom.** `transformers serve --continuous-batching` on MPS wants
`kernels-community/metal-flash-sdpa`; it aborted with
`ImportError: cannot import name 'BaseHTTPResponse' from 'urllib3'`. Worked around
earlier with `--attn-implementation sdpa`.

**Root cause (not Metal at all — a dependency conflict).**
Import chain when `kernels` loads the kernel:
```
kernels → signature verification (sigstore installed ⇒ has_sigstore=True)
  → sigstore.models → python-tuf → tuf.ngclient.urllib3_fetcher
  → from urllib3 import BaseHTTPResponse   # added in urllib3 2.0
```
The venv had **urllib3 1.26.20**. It's pinned low by **transformers' own
`dev`/`quality`/`testing` extras (`urllib3<2.0.0`)** — tooling-only pins — while the
installed `tuf` (via `sigstore`, via `kernels`) needs urllib3 ≥ 2. Hard conflict.

**Fix.** Bump urllib3 to 2.x (runtime deps all allow it: requests 2.34, tuf,
PyGithub, blobfile; only transformers' lint/test extras cap it):
```
.venv/bin/pip install 'urllib3>=2,<3'   # installed 2.8.0
# rollback if needed: pip install 'urllib3==1.26.20'
```
Verified: transformers imports, `sigstore.models` imports, requests works, and
`metal-flash-sdpa` loads with no error.

**Result — small.** The kernel loads but prints: *"does not support block tables,
so the full performance of continuous batching will not be achieved, only the
varlen path will be used."*

| transformers CB | C=1 gen tok/s | C=4 agg tok/s | footprint |
|---|---|---|---|
| sdpa fallback | 13.4 | 33.1 | 17 GB |
| metal-flash-sdpa | 14.1 | **37.3** (+12%) | 18 GB |

**Takeaway.** Fixing the kernel helps C=4 throughput ~12% but does **nothing** for
single-stream (~14 tok/s), which is the metric that matters for an editor (one
user, one request, no batching). So the dominant gap is **not** attention-kernel-
bound.

**Next lead.** The GGUF load path warns: with `--dtype float16` the packed weights
"compute in float32, so every matmul casts its input and output — pass
`dtype=torch.float32` to avoid it; weights stay quantized regardless, no extra
memory." So fp16 may be *paying a cast tax per matmul*. Step 2: try
`--dtype float32` and measure single-stream tok/s.

---

## Step 2 — `--dtype float32`: infeasible on 32 GB (OOM)

**Result: aborted.** Contrary to the load-time hint ("weights stay quantized, no
extra memory"), `--dtype float32` materialized ~16 GB of fp32 weights during load
and the model process was OOM-killed mid-load (`RuntimeError: The model's process
stopped while loading the model`), driving the 32 GB laptop into heavy swap
(swap used jumped to ~5 GB, system nearly froze). The fp16 path's "no extra
memory" packed-weights behavior does **not** hold for fp32 here.

**Conclusion.** fp32 is not viable on this 32 GB machine — the per-matmul cast tax
can't be bought back with fp32 weights without more RAM. The fp16 path
(~12 GB) stays the working config. To test the cast-tax hypothesis we'd need a
machine with ≥48 GB, or a path that keeps weights packed AND computes in fp32
without a full dequant.

**Guardrail added.** `bench/mem-watchdog.sh` now runs during experiments: kills
`transformers serve` if a worker's phys_footprint exceeds a cap (16 GB) or system
free memory drops below 10%, polling every 2 s. Logs to `/tmp/mem-watchdog.log`.
```
bash bench/mem-watchdog.sh --cap-gb 16 --min-free-pct 10 &   # stop: pkill -f mem-watchdog.sh
```

---

## Step 3 — Profile: the gap is memory bandwidth, not overhead (`bench/fim_profile.py`)

Raw `model.generate()` (no HTTP) = **13.45 tok/s**, essentially identical to the
server's 14.6 — so the serve loop is NOT the bottleneck. Split:
- prefill (34 tok): 112 ms
- decode steady state: **73 ms/token = 13.66 tok/s**

The CPU-only op table is dominated by `aten::_local_scalar_dense` (92.9% self CPU) —
that's just the per-step scalar sync where the CPU blocks on async MPS work, a
profiler artifact, not a real hotspot (MPS activity tracing unavailable here).

**The real story is arithmetic:** decode at batch 1 reads all weights once per token.
At fp16 that's ~8 GB/token; 8 GB / 73 ms ≈ 110 GB/s effective. Decode is
**memory-bandwidth bound on weight bytes.** Therefore halving weight bytes (int8)
should ~halve decode time — the single biggest lever, and exactly why llama.cpp's
int8 is ~2× faster. compile/kernel/dtype couldn't touch this; precision can.

## Step 4 — int8 on Metal: the kernel already exists on the Hub

Before writing a Metal kernel, checked the Hub. `torch.mps.compile_shader` exists
(torch 2.15) so writing one is feasible — but **`kernels-community/mlx-quantization-
metal-kernels` already provides it**: affine int4/int8 (+ mxfp4) quantized matmul
Metal kernels, with a **`torch215` build** that loads on our torch via
`get_kernel(repo, version=2)`. API: `quantize(w, group_size, bits)` →
`(w_q uint32, scales, biases)`; `affine_qmv/affine_qmm_t` = `x @ dequantize(w).T`
(an nn.Linear forward). Q8_0 is just affine-8bit/group-32, so no GGUF-specific
kernel is needed. (A GGUF-Q8_0-*native* kernel is the one gap on the Hub —
publishable later, but not required.)

**Microbench, int8 Metal vs fp16 matmul, M=1 (decode), bits=8 group=64:**

| Linear | fp16 | int8 Metal | speedup | max err |
|---|---|---|---|---|
| qkv/o_proj 3072² | 0.215 ms | 0.075 ms | **2.9×** | 0.025 |
| gate/up 8256×3072 | 0.411 ms | 0.252 ms | 1.6× | 0.024 |
| down 3072×8256 | 0.404 ms | 0.249 ms | 1.6× | 0.031 |
| lm_head 98304×3072 | 4.81 ms | 2.63 ms | 1.8× | 0.028 |

**Decision: reuse this kernel.** Projected decode 13.5 → ~22–25 tok/s and weight
memory 8 → 4 GB.

## Step 5 — Whole-model POC: int8 Metal matmul via `generate()` (validated)

`bench/poc_int8_generate.py`: load Mellum fp16 from GGUF → swap every `nn.Linear`
for `MlxQuantLinear` (weights packed once via `km.quantize(W, 64, 8)`, forward via
`km.quantized_matmul(x, wq, scales, biases, transpose=True, 64, 8)`) → re-run
`generate()`. Confirms the per-matmul win survives across the full model (attention,
norms, sampling in the loop).

| | raw decode tok/s |
|---|---|
| fp16 (baseline) | 15.3 |
| **int8 Metal (this POC)** | **24.8** |
| speedup | **1.63×** |
| llama-server Q8_0 (target) | ~28–30 |

- **211/211** Linear layers converted, 0 skipped (group_size=64 divides every K).
- **Correctness: greedy output identical** to the fp16 reference (22/22 tokens match)
  — 8-bit affine is lossless for greedy decode on this prompt.
- Gap to llama collapsed from **2× → ~1.2×**, at matched precision.

Memory note: the fp16 **load** transiently peaks ~18 GB (watchdog cap had to go
16→24 GB); the int8 end-state should be ~4–5 GB — measured next, under serve.

## Step 6 — Wired into `transformers serve`, benched over HTTP

transformers change on branch `poc/fim-serve-perf` (commit 8786c7a090):
- `src/transformers/cli/serving/mlx_int8.py` — `MlxQuantLinear` + `convert_to_mlx_int8`.
- `model_manager.load_model` — post-load hook, opt-in via `TRANSFORMERS_SERVE_MLX_INT8=1`.

Run (worktree code via PYTHONPATH; the editable install points at the main checkout):
```
cd ~/Dev/transformers/worktrees/poc-fim-serve
PYTHONPATH=src TRANSFORMERS_SERVE_MLX_INT8=1 transformers serve \
  "/Users/tarek/.local/share/llama/models:Mellum-4b-base-Q8_0.gguf" \
  --device mps --dtype float16 --port 8013
# log: "MLX int8: converted 211 Linear layers (0 skipped)"
```

**Served single-stream (C=1, p50 gen tok/s, same `fim_bench.py`):**

| engine | precision | tok/s | phys_footprint | vs llama |
|---|---|---|---|---|
| transformers fp16 | fp16 | 14.6 | 12.3 GB | 0.49× speed |
| **transformers + MLX int8** | int8 | **25.8** | **9.0 GB** | **0.86× speed** |
| llama-server | Q8_0 | 29.9 | 4.9 GB | 1.0 |

- Speed: **1.77×** over fp16; gap to llama **2× → 1.16×**.
- Memory: 12.3 → 9.0 GB. Partial — the model still **loads fp16 first** then converts in
  place, and MPS doesn't fully reclaim the freed fp16 pool. Still 1.8× llama's 4.9 GB.
- C=4 still serializes (no CB) — orthogonal; CB + this kernel compose later.

**Remaining work (ranked):**
1. **Direct GGUF-Q8_0 → MLX-affine load** (skip fp16 materialization): kills the ~18 GB
   load peak and should land steady memory at ~5 GB, matching llama. Biggest open win.
2. Compose with `--continuous-batching` for the C>1 throughput axis.
3. Publish a **GGUF-Q8_0-native** Metal kernel (the one Hub gap) to drop the
   requantization-from-fp16 step entirely.

## Step 7 — Memory re-measured: the win is already real (no direct loader needed)

The 9 GB `phys_footprint` for int8 was misleading — same macOS trap as the baseline
(it counts the mmap'd GGUF ~4 GB, file-backed/reclaimable, plus the MPS driver's
cached pool). torch's **actual live allocation** (`torch.mps.current_allocated_memory`):

| | weight bytes | mps_current (live) | mps_driver (pool) | phys_footprint |
|---|---|---|---|---|
| fp16 | 7.49 GB | 7.54 GB | 8.13 GB | 12.3 GB |
| **int8** | **4.24 GB** | **4.27 GB** | 6.77 GB | 9.0 GB |

So real model RAM drops **7.5 → 4.3 GB**, matching llama.cpp's ~4.9 GB weight
footprint. **The memory goal is met at steady state** — int8 weights 4.0 GB +
scales/biases 0.5 GB + fp16 embeddings 0.6 GB ≈ 4.3 GB. The planned GGUF→affine
direct loader is now **optional**: it only removes the transient ~18 GB fp16 load
peak (relevant on <24 GB machines), not steady-state usage.

## Current scoreboard (single-stream decode, Mellum-4b, MPS)

| engine | precision | tok/s | model RAM (live) | load peak |
|---|---|---|---|---|
| transformers fp16 | fp16 | 14.6 | 7.5 GB | ~18 GB |
| **transformers + MLX int8 (this work)** | int8 | **25.8** | **4.3 GB** | ~18 GB* |
| llama-server | Q8_0 int8 | 29.9 | ~4.9 GB | low (mmap) |

*int8 still loads fp16 first then converts → same load peak; steady state is 4.3 GB.

**Result: from 2× slower + ~2× memory → ~1.16× slower + ~0.9× memory**, at matched
precision, reusing a Hub kernel (zero custom Metal written). Speed and steady-state
memory both essentially match llama.cpp.

## Step 8 — Direct GGUF→int8 streaming loader: killed the fp16 load spike

`load_gguf_int8_model` (in `mlx_int8.py`): build the model on the **meta** device
(`init_empty_weights` — Mellum has 0 meta buffers, rotary `inv_freq` is already
materialized, `tie_word_embeddings=False`), then stream the GGUF **one tensor at a
time**: dequantize that tensor, run the arch `TensorProcessor` (llama q/k
un-permute — required, else attention breaks), and either affine-int8-quantize it
(eligible `nn.Linear` weights) or keep it fp16 (embeddings, norms). Never builds the
full fp16 state dict. Wired into serve's `_load_model` under the same env var
(GGUF + MPS); falls back to post-hoc convert otherwise.

| path | load peak (phys_footprint) | steady | single-stream | output |
|---|---|---|---|---|
| post-hoc convert (step 6) | ~18 GB | 9.0 GB / 4.3 GB real | 25.8 tok/s | correct |
| **direct load (step 8)** | **~11 GB** | 8.2 GB / 5.1 GB real | 23.4 tok/s | correct ('fib(n-1)+fib(n-2)') |

**Load peak 18 → 11 GB.** The remaining ~4 GB is the GGUF **mmap** (file-backed,
reclaimable — the OS evicts it under pressure, no swap), so true committed peak is
~7 GB, and the dangerous 2×-fp16 anonymous spike is **eliminated**. Serve log:
`MLX int8 direct load: 211 Linear layers quantized, 62 tensors kept fp16`.
Commit `3740728504` on `poc/fim-serve-perf`.

Optional further peak trim: `madvise(MADV_DONTNEED)` on GGUF pages after each tensor
read would drop the mmap residency to ~one tensor (peak → ~6 GB) — not needed for
safety on ≥16 GB machines.

## Final scoreboard (single-stream decode, Mellum-4b, MPS, matched int8)

| engine | tok/s | steady RAM (real) | load peak |
|---|---|---|---|
| transformers fp16 (start) | 14.6 | 7.5 GB | ~18 GB |
| **transformers + MLX int8, direct load** | **~23–26** | **~5 GB** | **~11 GB** |
| llama-server Q8_0 | 29.9 | ~4.9 GB | low (mmap) |

**Outcome: 2× slower + 2× memory → ~1.2× slower + on-par memory + no load spike**,
at matched precision, reusing a Hub kernel (zero custom Metal written).

### Done since
- CB (`--continuous-batching`): **dropped** — irrelevant for single-user neovim FIM.
- **Published** a GGUF-Q8_0-native Metal kernel: https://huggingface.co/tarekziade/metal-q8_0-gemv
  (decode GEMV, `compile_shader`, on par with MLX affine, 1.06× on lm_head, exact).

## Step 9 — Profile the remaining ~1.2×: it's eager-mode op overhead, no hotspot

`bench/profile_int8_decode.py`: int8 model, prefill once, time 64 decode steps with
synced forward hooks. Synced hooks over-serialize (per-token total inflates 43→70 ms),
so trust the **split**, not the absolutes.

| category | perturbed share | note |
|---|---|---|
| MLP | 37% | int8 matmuls (gate/up/down) |
| attention | 25% | int8 q/k/v/o matmuls + sdpa core |
| norm | 17% | mostly sync artifact — RMSNorm is cheap |
| lm_head | 4% | one int8 matmul |
| other | 17% | rotary, residuals, sampling, Python loop, per-step sync |

Clean decomposition (unperturbed total 43 ms/token; matmul-sum from the microbench):
- **matmuls ≈ 33 ms/token (~77%)** — already int8, bandwidth-optimal; same weight bytes
  as llama, so ~same cost. Not the lever.
- **non-matmul ≈ 10 ms/token (~23%)** — dozens of tiny MPS ops/token (RMSNorms, rotary,
  residual adds, softmax) each a separate kernel launch, plus the Python generate loop
  and a per-step GPU→CPU sync (`argmax().item()`/cache).

llama.cpp does the same matmuls in ~33 ms **total** (its non-matmul overhead ≈ 3 ms),
because it fuses everything in C++/Metal. **Our remaining ~1.2× is death-by-many-small-
ops / eager-mode launch overhead — there is no single hotspot to cut.**

**Conclusion: the big levers are spent.** Remaining options, all diminishing-returns
and real engineering, none "low-hanging":
1. Fuse RMSNorm into the following matmul (fewer launches).
2. A fused flash-attention Metal kernel for decode (metal-flash-sdpa exists but is
   varlen-only, no block tables — see step 1).
3. Graph capture to amortize launch/Python overhead (torch.compile didn't help on MPS
   in step 3; would need a working MPS graph-capture path).

We went **2× slower + 2× memory + 18 GB spike → 1.16× slower + on-par memory + no spike**
at matched precision, reusing a Hub kernel and publishing a native one. Good stopping point.

## Step 10 — Deeper profile (`torch.profiler`) + a tested-and-rejected lever

`bench/profile_int8_torch.py` (operator view, CPU+MPS activities):
- clean decode **40.6 ms/token (24.6 tok/s)**, **5860 op invocations/token**.
- summed self-CPU dispatch/token = 38 ms ≈ wall → CPU is busy/blocked the whole step.
- **`aten::copy_`/`aten::_to_copy` = 94% of self-CPU**, ~189/token at ~190 µs each;
  the MLX kernel op itself is only 2.3 µs/call. Looked like removable fp16↔fp32 casts.

**Hypothesis:** the kernel computes in float32, so float16 activations force a
fp16↔fp32 cast per matmul (the `copy_`s). Microbench agreed: affine_qmv at M=1 is
**73.8 µs (float32 x) vs 117.6 µs (float16 x)** — 1.6×. So float32 *activations* (int8
weights unchanged) should be faster.

**Tested — and REJECTED.** `bench/ab_activation_dtype.py`, full-model decode:

| activations | tok/s | mps |
|---|---|---|
| float16 | **22.5** | 4.27 GB |
| float32 | 21.6 | 5.13 GB |

float32 is slightly *slower* and +0.9 GB. So the `copy_` dominance is **async
attribution** — the CPU blocks *inside* the cast waiting for the async matmul kernel;
the time is the matmul GPU time surfacing at the sync point, not removable cast cost.
The per-matmul microbench win doesn't translate because float32 also makes norms /
attention / residuals heavier (2× bandwidth), cancelling it.

**Confirmed bottleneck:** decode is **GPU-bound on int8 weight bandwidth** (~4.3 GB/
token), same floor as llama. llama hits ~129 GB/s effective (30 tok/s); we hit
~103 GB/s (24 tok/s) — the ~1.25× is **kernel/launch efficiency**, not a dtype or a
single op. No cheap lever found; float32 ruled out by measurement. Levers left are the
same hard ones (fused norm+matmul, fused decode attention, graph capture).
