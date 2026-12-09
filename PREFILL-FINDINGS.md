# Prefill / TTFT investigation (int8 transformers on Apple Silicon)

Date 2026-12-09, M5 / 32 GB. Follows the STATE.md "NEXT TASK": break down the
TTFT gap (transformers int8 155 ms *served* vs llama-server 58 ms) and check the
int8 kernel's M>1 (prefill) path.

## TL;DR

The int8 quant matmul is **not** the TTFT problem — that kernel is most efficient
exactly in the prefill (M>1) regime. The *raw warm* prefill forward at FIM prompt
lengths is only ~50–74 ms, already close to llama's 58 ms. Two real costs remain:
(1) a one-time **~387 ms Metal kernel compile** on the very first forward, and
(2) everything between the ~74 ms raw forward and the 155 ms *served* number is
**server-side** (tokenize / schedule / detokenize / HTTP / sampling), not the model.

## 1. The int8 kernel's M>1 path is efficient (`microbench_qmm.py`)

`quantized_matmul` on Mellum's real Linear shapes, decode (M=1) vs prefill (M>1), GFLOP/s:

| shape | M=1 | M=64 | M=512 | peak |
|---|---|---|---|---|
| attn q/o 3072→3072 | 125 | 3092 | 12988 | ~13 TFLOP/s |
| mlp gate/up 3072→8256 | 248 | 9678 | 13489 | ~13 TFLOP/s |
| lm_head 3072→32768 | 230 | 10266 | 13672 | ~14 TFLOP/s |

GFLOP/s scales ~linearly with M up to M≈64 and plateaus at 13–14 TFLOP/s — the kernel
reuses each weight read across rows, so prefill (M>1) is where it is *most* efficient.
At M=1 it is bandwidth-bound (~66–132 GB/s), the decode regime. **Not the prefill bottleneck.**

## 2. Raw warm prefill is fast; a one-time compile is the first-request cost

Clean timing, no profiling hooks (hooks add a per-module sync and inflate TTFT ~40%):

| seq | warm TTFT | prefill tok/s |
|---|---|---|
| 8 | 49.9 ms | 160 |
| 32 | 74.1 ms | 432 |
| 128 | 111.9 ms | 1144 |
| 512 | 389.7 ms | 1314 |

Least-squares fit (seq ≤ 128, the FIM regime): **TTFT = 51.7 ms + 0.48 ms/token**; across
all points 42.1 ms + 0.67 ms/token. The ~42–52 ms fixed intercept is per-forward dispatch
(hundreds of small MPS launches), and it sits *below* llama's 58 ms. At real FIM prompt
lengths (≈8–32 tokens) raw warm prefill is 50–74 ms — the model forward is not the gap.

**Cold vs warm:** first prefill 459 ms, warm 72.8 ms → **~387 ms one-time Metal kernel
compile**. A cold server pays this on the first completion. Warming the model at startup
removes it from the user path — the single highest-leverage fix.

## 3. Served path adds ~nothing; the 155 ms was the cold compile (MEASURED)

Implemented a startup warm-up (one throwaway prefill+decode at load) and benchmarked the
actual int8 server (port 8013, 34-token FIM prompt), same session back-to-back:

| | ms |
|---|---|
| raw warm forward (34 tok, offline) | ~92 |
| served steady-state TTFT (requests 2–8) | ~96 |
| **server overhead** | **~4 ms (negligible)** |
| served first request (warm-up ON) | 165 |
| warm-up logged at load | 448 |
| llama-server TTFT | 58 |

**Corrections to earlier guesses:** (a) there is NO ~80 ms server tax — served TTFT ≈ raw
forward within a few ms. (b) The earlier 155 ms served figure was the ~390 ms one-time compile
bleeding into the first request, not steady state. (c) With warm-up the first request is 165 ms
(vs a projected ~550 cold) and steady-state is ~96 ms. The whole TTFT budget is the model
forward; the gap to llama (92 vs 58 ms) is the forward itself (eager per-op dispatch).

**Category split** (directional; from `profile_prefill.py` synced hooks, shares only): mlp ~39%,
attn ~33%, norm ~13%, other ~12%, lm_head ~4%. `norm`/`other` (fixed-count small launches) shrink
from ~30% combined at seq=8 to ~15% at seq=512 — the dispatch-bound fingerprint.

## 4. Hand-fused Metal RMSNorm: correct, but not the FIM-length lever (MEASURED)

`fused_rmsnorm.py`: one Metal kernel per RMSNorm (simdgroup/row: sum-sq -> rsqrt -> scale),
swapped for all 61 `LlamaRMSNorm` modules. Correct — identical greedy completion, max logit
diff 6e-2 (no argmax change), fused-vs-ref max abs err 3.9e-3 (fp16).

| seq | before | after | speedup |
|---|---|---|---|
| **34 (FIM)** | 92.7 | 91.4 | **1.01x (noise)** |
| 128 | 112.9 | 104.7 | 1.08x |
| 512 | 386.6 | 356.2 | 1.09x |

**The absolute saving GROWS with seq (1.4 -> 8.2 -> 30.4 ms)** — so the win is activation
bandwidth (fewer full passes over `[M,H]`), NOT launch count. If it were dispatch savings the
delta would be constant and the % would shrink with length. At FIM lengths (seq~34) it's ~1%
(noise). Removing ~244 launches/forward bought nothing there — MPS likely already auto-fuses the
pointwise RMSNorm chain, and the short-prompt forward is dominated by the matmul/attention launch
sequence, not pointwise glue. **Hand-fusing norms is a real ~9% win for LONG prefills (pasted
context) but not for short FIM completion.** The TTFT lever would be q/k/v matmul fusion or
whole-graph capture — much larger surgery. Not wired into serve (FIM prompts are short).

## What to do (ordered by leverage)

1. **Warm at server startup** — DONE. One throwaway prefill+decode at load (poc-fim-serve:
   `mlx_int8.warm_up`, called from `model_manager`). Moves ~390 ms compile off the first request.
2. **Per-op dispatch / fusion** — the forward IS the gap (92 vs 58 ms). torch.compile / graph
   capture / fused RMSNorm+projections is the only lever left; fewer, bigger Metal launches.
3. The quant matmul needs no prefill work — leave it.
4. Served-path overhead is ~4 ms — nothing to chase there (was a wrong guess).
5. First-request is still ~70 ms above steady (165 vs 96) — the generate/sampling/streamer path
   isn't covered by the raw-forward warm-up; warming via a real `generate()` would close it.
   Minor.

## Warm-up code (poc-fim-serve branch)

- `mlx_int8.warm_up(model, processor)`: one no-grad prefill+decode on `[[1,2,3,4]]`, logs ms.
- `model_manager`: called after the runner is built, before `writer.send(None)`, gated on
  `TRANSFORMERS_SERVE_MLX_INT8==1 and model._mlx_int8_loaded`. Both int8 load paths now set
  `_mlx_int8_loaded=True`. Wrapped in try/except — warm-up never blocks serving.
- Verified live: `MLX int8 warm-up: 448 ms (kernel compile moved off the first request)`.

Run: `PYTHONPATH=src TRANSFORMERS_SERVE_MLX_INT8=1 ~/Dev/transformers/.venv/bin/transformers serve
"/Users/tarek/.local/share/llama/models:Mellum-4b-base-Q8_0.gguf" --device mps --dtype float16
--port 8013`. Client: drop the `n` field (serve 400s) and use the full `path:gguf` as the model id.

## Artifacts

- `microbench_qmm.py` — kernel M=1 vs M>1 sweep (no model load).
- `profile_prefill.py` — prefill category attribution + cold/warm compile (hook-synced; TTFT
  there is inflated, shares are valid — use `/tmp/clean_ttft.py`-style timing for absolute TTFT).
- `capture_gputrace.py` + `mps-gputrace.sh` — reusable Metal-capture harness. The wrapper
  codesigns a copy of the venv python with the debug + dyld entitlements and force-inserts the
  system `GPUToolsCapture` dylib, so `torch._C._mps_isCaptureEnabled()` becomes True (a plain
  python can't). **But writing a `.gputrace` file needs full Xcode:**
  `MTLCaptureManager.supportsDestination(.gpuTraceDocument)` is False with only the Command Line
  Tools, so capture runs but no file lands (only live capture into a running Xcode works). The
  conclusions above were reached quantitatively without it.
