#!/usr/bin/env python3
"""Profile where time goes for a single FIM generation on Apple Silicon MPS.

Loads a GGUF checkpoint exactly the way `transformers serve` does, then separates
server-loop overhead from compute-path cost: raw generate throughput, a
prefill/decode split, and a torch.profiler op breakdown of the decode steady
state. Run with the transformers dev venv:

    python bench/fim_profile.py
"""

import statistics
import time
import traceback

import torch
from torch.profiler import ProfilerActivity, profile, record_function
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "/Users/tarek/.local/share/llama/models"
GGUF = "Mellum-4b-base-Q8_0.gguf"

PROMPT = (
    "<fim_prefix>def fib(n):\n"
    "    if n < 2:\n"
    "        return n\n"
    "    return "
    "<fim_suffix>\n<fim_middle>"
)

MAX_NEW_TOKENS = 128
DECODE_STEPS = 64
PROFILE_STEPS = 20


def sync():
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def timed(fn):
    """Run fn() with MPS sync on both sides; return (result, elapsed_seconds)."""
    sync()
    t0 = time.perf_counter()
    result = fn()
    sync()
    return result, time.perf_counter() - t0


def hr(title):
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)


def load():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, gguf_file=GGUF)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, gguf_file=GGUF, dtype=torch.float16
    ).to("mps")
    model.eval()
    p = next(model.parameters())
    print(f"LOADED, model dtype={p.dtype}, device={p.device}")
    input_ids = tok(PROMPT, return_tensors="pt")["input_ids"].to("mps")
    print(f"prompt tokens: {input_ids.shape[1]}")
    return tok, model, input_ids


# -------------------------------------------------------------------------- 1


def section_raw_throughput(model, input_ids):
    hr("1. RAW THROUGHPUT (no HTTP server)")
    gen_kwargs = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=False)

    for i in range(2):
        model.generate(input_ids, **gen_kwargs)
        print(f"  warmup generate {i + 1}/2 done (primes MPS kernel caches)")

    rates = []
    for i in range(3):
        out, el = timed(lambda: model.generate(input_ids, **gen_kwargs))
        new_tokens = out.shape[1] - input_ids.shape[1]
        rates.append(new_tokens / el)
        print(
            f"  run {i + 1}: {new_tokens} new tokens in {el * 1000:.1f} ms -> {rates[-1]:.2f} tok/s"
        )

    med = statistics.median(rates)
    print(f"  median raw throughput: {med:.2f} tok/s  (compare vs server ~14.6 tok/s)")
    print(f"  spread: min {min(rates):.2f} / max {max(rates):.2f} tok/s")
    return {"raw_tps": med}


# -------------------------------------------------------------------------- 2


def decode_step(model, token_id, cache, seq_len):
    return model(
        input_ids=token_id,
        attention_mask=torch.ones(1, seq_len, dtype=torch.long, device=token_id.device),
        past_key_values=cache,
        use_cache=True,
    )


def section_prefill_decode(model, input_ids):
    hr("2. PREFILL vs DECODE SPLIT")
    out = None
    with torch.no_grad():
        out, prefill_s = timed(
            lambda: model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                use_cache=True,
            )
        )
        cache = out.past_key_values
        print(f"  prefill ({input_ids.shape[1]} tokens): {prefill_s * 1000:.2f} ms")

        seq_len = input_ids.shape[1]
        token_id = out.logits[:, -1:, :].argmax(dim=-1)
        step_ms = []
        for _ in range(DECODE_STEPS):
            step_out, el = timed(lambda: decode_step(model, token_id, cache, seq_len))
            step_ms.append(el * 1000.0)
            # Some versions return a fresh Cache; some mutate in place.
            cache = step_out.past_key_values
            seq_len += 1
            token_id = step_out.logits[:, -1:, :].argmax(dim=-1)

        mean_ms = statistics.mean(step_ms)
        med_ms = statistics.median(step_ms)
        print(
            f"  decode steps: n={len(step_ms)} mean {mean_ms:.2f} ms  median {med_ms:.2f} ms"
        )
        print(f"  implied decode throughput: {1000.0 / mean_ms:.2f} tok/s")
        print(f"  first step {step_ms[0]:.2f} ms / last step {step_ms[-1]:.2f} ms")
    return {
        "prefill_ms": prefill_s * 1000.0,
        "decode_ms": mean_ms,
        "decode_tps": 1000.0 / mean_ms,
    }


# -------------------------------------------------------------------------- 3


def _profile_activities():
    """Prefer an MPS/device activity if this torch exposes one; else CPU only."""
    cpu = [ProfilerActivity.CPU]
    for name in ("MPS", "XPU", "CUDA"):
        act = getattr(ProfilerActivity, name, None)
        if act is None:
            continue
        try:
            with profile(activities=[cpu[0], act]):
                pass
            return [cpu[0], act]
        except Exception:
            continue
    return cpu


def section_profiler(model, input_ids):
    hr("3. TORCH.PROFILER OP BREAKDOWN (decode steady state)")
    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            use_cache=True,
        )
        cache = out.past_key_values
        seq_len = input_ids.shape[1]
        token_id = out.logits[:, -1:, :].argmax(dim=-1)

        for _ in range(5):
            out = decode_step(model, token_id, cache, seq_len)
            cache = out.past_key_values
            seq_len += 1
            token_id = out.logits[:, -1:, :].argmax(dim=-1)

        acts = _profile_activities()
        print(f"  activities: {[str(a) for a in acts]}, steps: {PROFILE_STEPS}")
        with profile(activities=acts, record_shapes=False) as prof:
            for _ in range(PROFILE_STEPS):
                with record_function("decode_step"):
                    out = decode_step(model, token_id, cache, seq_len)
                    cache = out.past_key_values
                    seq_len += 1
                    token_id = out.logits[:, -1:, :].argmax(dim=-1)
            sync()

        ka = prof.key_averages()
        print("\n  --- sorted by self_cpu_time_total ---")
        print(ka.table(sort_by="self_cpu_time_total", row_limit=20))
        print("\n  --- sorted by cpu_time_total ---")
        print(ka.table(sort_by="cpu_time_total", row_limit=20))

        total = sum(e.self_cpu_time_total for e in ka) or 1.0
        top = sorted(ka, key=lambda e: e.self_cpu_time_total, reverse=True)[:5]
        top5 = [(e.key, 100.0 * e.self_cpu_time_total / total) for e in top]
        for key, pct in top5:
            print(f"  {pct:5.1f}%  {key}")
    return {"top5": top5, "steps": PROFILE_STEPS}


# -------------------------------------------------------------------------- 4


def section_summary(res):
    hr("4. SUMMARY")
    raw = res.get("raw")
    pd = res.get("prefill_decode")
    prof = res.get("profiler")

    parts = []
    parts.append(
        f"raw generate {raw['raw_tps']:.2f} tok/s"
        if raw and raw.get("raw_tps")
        else "raw generate n/a"
    )
    if pd:
        parts.append(
            f"prefill {pd['prefill_ms']:.1f} ms for the prompt, then a steady state of "
            f"{pd['decode_ms']:.2f} ms/token = {pd['decode_tps']:.2f} tok/s"
        )
    else:
        parts.append("prefill/decode split unavailable")
    if prof:
        top = ", ".join(f"{key} {pct:.1f}%" for key, pct in prof["top5"])
        parts.append(f"decode op breakdown (top 5 by self CPU time): {top}")
    else:
        parts.append("profiler breakdown unavailable")

    print("  " + "; ".join(parts) + ".")
    if raw and pd:
        gap = pd["decode_tps"] - raw["raw_tps"]
        print(
            f"  decode-only {pd['decode_tps']:.2f} tok/s vs end-to-end generate {raw['raw_tps']:.2f} tok/s "
            f"(delta {gap:+.2f} tok/s): the gap is sampling/logits/cache-management work per step, "
            "not the transformer forward."
        )


def main():
    tok, model, input_ids = load()
    res = {}

    def run(name, fn):
        try:
            res[name] = fn()
        except Exception:
            traceback.print_exc()
            res[name] = None

    run("raw", lambda: section_raw_throughput(model, input_ids))
    run("prefill_decode", lambda: section_prefill_decode(model, input_ids))
    run("profiler", lambda: section_profiler(model, input_ids))
    section_summary(res)


if __name__ == "__main__":
    main()
