# FIM serving bench: llama-server vs transformers serve

Model: JetBrains **Mellum-4b-base** (FIM-native code model). Same prompts, same
client (`fim_bench.py`), OpenAI `/v1/completions` streaming. Client-side
latency/throughput; server RSS sampled externally via `ps`.

Host: macOS, 32 GB unified memory, Apple GPU (Metal).

Workload: 6 round-robin FIM code prompts, `max_tokens=128`, `temperature=0`,
16 requests/phase, 2 warmup. Concurrency 1 and 4. (Empty `stop` is omitted —
transformers serve rejects `stop: []`.)

## Phase 1 — llama-server (llama.cpp 0.9.0)

- Quant: **Q8_0 GGUF** (4.27 GB on disk), `-c 2048 -ngl 99 -fa on`, 4 slots.
- Endpoint: `127.0.0.1:8012`.

| C | p50 TTFT (ms) | p50 gen tok/s (per req) | agg throughput (tok/s) | phys_footprint (mlock) | errors |
|---|---|---|---|---|---|
| 1 | 66.3 | 29.88 | 28.12 | 4.9 GB | 0 |
| 4 | 105.6 | 22.73 | 68.08 | 4.9 GB | 0 |

16 req/phase. Raw: `results-llama.json`.

## Phase 2 — transformers serve (5.27.0.dev0), same GGUF, fp16 on MPS

Served the **same GGUF** via `transformers serve "<dir>:Mellum-4b-base-Q8_0.gguf"
--device mps --dtype float16`. transformers loads GGUF with weights packed but
computes in float (fp16 here) on MPS — **not** an int8 runtime. True int8 in
`transformers serve` is only `--quantization bnb-8bit` = bitsandbytes = CUDA-only,
unavailable on Apple Silicon. So this is *same weights, two engines*, not matched
precision.

16 req/phase (vs 32 in phase 1 — per-request stats unaffected).

| run | C | p50 TTFT (ms) | p50 gen tok/s | agg tok/s | errors |
|---|---|---|---|---|---|
| default (no CB) | 1 | 162 | 14.6 | 14.2 | 0 |
| default (no CB) | 4 | **10502** | 14.1 | 13.6 | 0 |
| --continuous-batching | 1 | 158 | 13.4 | 12.9 | 0 |
| --continuous-batching | 4 | 314 | 11.2 | 33.1 | 0 |

Without CB, concurrent requests **serialize** (TTFT balloons to 10.5 s, zero
throughput gain). CB fixes the serialization (C=4 → 33 tok/s, ~2.6×) but single-
stream stays ~13–15 tok/s. CB on MPS needed `--attn-implementation sdpa` to dodge
a kernel-download failure (see note below).
Raw: `results-tserve.json`, `results-tserve-cb.json`.

## Head-to-head

| metric | llama-server (Q8_0, Metal) | transformers serve (fp16, MPS) | ratio |
|---|---|---|---|
| single-stream gen tok/s | **29.9** | 14.6 | **2.0× faster** |
| single-stream TTFT | **66 ms** | 162 ms | 2.5× lower |
| C=4 agg throughput | **68 tok/s** (4 slots) | 13.6 (no CB) / 33 (CB) | 2.1–5× |
| memory, phys_footprint* | **4.9 GB** | 12.3 GB (17 GB w/ CB) | **2.5× less** |

*Memory is measured as macOS `phys_footprint` for both (llama forced resident via
`--load-mode mlock` so its mmap'd GGUF counts; by default llama mmaps, so plain
`ps` RSS ≈ 4.9 GB and phys_footprint ≈ 1.5 GB — the mlock number is the honest
all-in figure). transformers' weights are anonymous/MPS, caught by phys_footprint
but invisible to `ps` RSS (~0.3 GB, misleading).

**Bottom line.** For single-user FIM on Apple Silicon, llama-server is ~2× faster,
lower latency, and ~2.5× lighter — llama.cpp's Metal int8 path vs transformers
dequantizing to fp16 on MPS. transformers serve only scales under concurrency
with `--continuous-batching`, and can't do an int8 runtime here at all.

### Known issue (to fix later)
`transformers serve --continuous-batching` on MPS auto-fetches
`kernels-community/metal-flash-sdpa`, which fails in the venv with
`ImportError: cannot import name 'BaseHTTPResponse' from 'urllib3'` (urllib3
too old). Worked around with `--attn-implementation sdpa`. Fix = bump urllib3,
then re-bench CB with the real flash-attn kernel.

### Reproduce
```
# llama-server already on :8012 (launchd com.tarek.llama-fim)
python3 bench/fim_bench.py --base-url http://127.0.0.1:8012 --model Mellum-4b-base-Q8_0 \
  --pid <llama_pid> --max-tokens 128 --concurrency 1,4 --requests 16 --label llama-server

# transformers serve
cd ~/Dev/transformers && .venv/bin/transformers serve \
  "/Users/tarek/.local/share/llama/models:Mellum-4b-base-Q8_0.gguf" \
  --device mps --dtype float16 --port 8013 [--continuous-batching --attn-implementation sdpa]
python3 bench/fim_bench.py --base-url http://127.0.0.1:8013 \
  --model "/Users/tarek/.local/share/llama/models:Mellum-4b-base-Q8_0.gguf" \
  --max-tokens 128 --concurrency 1,4 --requests 16 --label transformers-serve
# memory sampled out-of-band: footprint -p <worker_pid> (phys_footprint)
```
