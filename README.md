# transformers serve on Apple Silicon — benchmark scripts

Scripts and measurements behind the blog post **[Running transformers serve for local code
completion on Apple Silicon](https://huggingface.co/blog/tarekziade/transformers-serve-apple-silicon)**.

Single-user fill-in-the-middle code completion (JetBrains Mellum-4b-base, Q8_0 GGUF) compared
between `llama-server` and `transformers serve` on an Apple M5 / 32 GB / macOS, MPS backend.
This is a case study on one machine at batch size one, not a general benchmark.

## Caveats

- **Machine-specific.** Scripts hardcode local paths (`/Users/tarek/.local/share/llama/models`,
  `Mellum-4b-base-Q8_0.gguf`) and a port. Edit them for your setup.
- **The int8 serve path needs the draft PR.** The `transformers.cli.serving.mlx_int8` imports and
  the `TRANSFORMERS_SERVE_MLX_INT8=1` serve flag come from
  [huggingface/transformers#51932](https://github.com/huggingface/transformers/pull/51932) on top
  of transformers `d563f054f4`. Run those scripts with `PYTHONPATH=<that checkout>/src`.
- Numbers are from a single session; expect a few percent of run-to-run variation.

## Scripts

| script | what it does |
|---|---|
| `fim_bench.py` | served OpenAI `/v1/completions` client — TTFT, decode tok/s, memory |
| `microbench_qmm.py` | MLX int8 `quantized_matmul` GFLOP/s across M (decode M=1 vs prefill M>1) |
| `profile_prefill.py` | prefill TTFT + per-category attribution, cold vs warm compile |
| `profile_int8_decode.py` | decode-step attribution (attn / mlp / norm / lm_head) |
| `fused_rmsnorm.py` | hand-fused Metal RMSNorm — correctness + before/after TTFT |
| `q8_kernel_poc.py` | native Q8_0 Metal GEMV via `compile_shader`, vs MLX and fp16 |
| `capture_gputrace.py`, `mps-gputrace.sh` | Metal GPU-capture harness (`.gputrace` file export needs full Xcode) |
| `bench_metalconfig.py`, `bench_metalconfig_mellum.py` | `MetalConfig(bits=8)` run + correctness vs fp16 |
| `investigate.py` | offline memory + generation + correctness |
| `poc_int8_generate.py`, `poc_int8_direct_load.py` | hand-rolled int8 linear swap and direct GGUF→int8 load |
| `profile_int8_torch.py` | `torch.profiler` over int8 decode |
| `ab_activation_dtype.py` | fp16 vs fp32 activation A/B |
| `fim_profile.py` | prefill / decode timing |
| `mem-watchdog.sh` | kills the server if its footprint crosses a cap (fp32 weights OOM a 32 GB box) |

## Notes and findings

- `PREFILL-FINDINGS.md` — the time-to-first-token breakdown (prefill vs cold-start compile vs
  serving overhead; the RMSNorm-fusion result).
- `OPTIMIZATION-LOG.md` — step-by-step log of the int8 work.
- `RESULTS.md`, `repro-2026-12-09.md` — headline numbers with provenance.
- `data/` — raw benchmark JSON output.

The native Q8_0 Metal kernel is published separately at
[`tarekziade/metal-q8_0-gemv`](https://huggingface.co/tarekziade/metal-q8_0-gemv).
