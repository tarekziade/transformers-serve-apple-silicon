#!/usr/bin/env python3
"""Benchmark a FIM code model behind an OpenAI-compatible /v1/completions server.

Backend-agnostic: the same script drives llama.cpp's llama-server and
`transformers serve`. Client-side latency/throughput only; server RSS is sampled
externally from --pid.
"""

import argparse
import json
import queue
import statistics
import subprocess
import threading
import time
import urllib.request

FIM_PREFIX = "<fim_prefix>"
FIM_SUFFIX = "<fim_suffix>"
FIM_MIDDLE = "<fim_middle>"


def fim_prompt(code_before, code_after):
    return FIM_PREFIX + code_before + FIM_SUFFIX + code_after + FIM_MIDDLE


# Round-robin across these so every phase exercises the same mixed prompt mix.
PROMPTS = [
    # 1. short: one-line accessor.
    fim_prompt(
        "class Counter:\n"
        "    def __init__(self):\n"
        "        self.n = 0\n\n"
        "    def increment(self, step=1):\n",
        "\n        return self.n\n",
    ),
    # 2. short: missing return in a tiny helper.
    fim_prompt(
        "def clamp(value, lo, hi):\n"
        "    if value < lo:\n"
        "        return lo\n"
        "    if value > hi:\n",
        "\n\nassert clamp(5, 0, 3) == 3\n",
    ),
    # 3. medium: dict-building loop over a config mapping.
    fim_prompt(
        "import os\n\n"
        "DEFAULTS = {\n"
        '    "host": "127.0.0.1",\n'
        '    "port": 8012,\n'
        '    "threads": 4,\n'
        "}\n\n\n"
        'def load_config(path="config.json"):\n'
        "    cfg = dict(DEFAULTS)\n"
        "    if not os.path.exists(path):\n"
        "        return cfg\n"
        "    with open(path) as fh:\n"
        "        raw = json.load(fh)\n"
        "    for key in DEFAULTS:\n",
        "\n    return cfg\n",
    ),
    # 4. medium: streaming SSE parser with a cursor into a rolling buffer.
    fim_prompt(
        "def iter_sse(chunks):\n"
        '    """Yield the payload of every \'data: \' line across chunk boundaries."""\n'
        '    buf = ""\n'
        "    for chunk in chunks:\n"
        "        buf += chunk\n"
        "        while True:\n"
        '            nl = buf.find("\\n")\n'
        "            if nl < 0:\n"
        "                break\n"
        "            line, buf = buf[:nl], buf[nl + 1:]\n"
        '            line = line.rstrip("\\r")\n',
        '\n    if buf.startswith("data: "):\n        yield buf[6:]\n',
    ),
    # 5. long: percentile/summary helper with sorting and edge cases.
    fim_prompt(
        "import math\n\n\n"
        "def describe(samples, percentiles=(50, 90, 99)):\n"
        '    """Return a dict of count/min/max/mean/stddev/requested percentiles."""\n'
        '    out = {"count": len(samples)}\n'
        "    if not samples:\n"
        "        for p in percentiles:\n"
        '            out["p%d" % p] = None\n'
        "        return out\n"
        "    ordered = sorted(samples)\n"
        '    out["min"] = ordered[0]\n'
        '    out["max"] = ordered[-1]\n'
        "    mean = sum(ordered) / len(ordered)\n"
        '    out["mean"] = mean\n'
        "    if len(ordered) > 1:\n"
        "        var = sum((x - mean) ** 2 for x in ordered) / (len(ordered) - 1)\n"
        '        out["stddev"] = math.sqrt(var)\n'
        "    else:\n"
        '        out["stddev"] = 0.0\n'
        "    for p in percentiles:\n",
        "\n    return out\n",
    ),
    # 6. long: worker pool draining a shared queue, with lock-protected counters.
    fim_prompt(
        "import queue\nimport threading\n\n\n"
        "class Pool:\n"
        "    def __init__(self, job_q, worker_count=4):\n"
        "        self.job_q = job_q\n"
        "        self.worker_count = worker_count\n"
        "        self.lock = threading.Lock()\n"
        "        self.done = 0\n"
        "        self.failed = 0\n"
        "        self.threads = []\n\n"
        "    def _run(self):\n"
        "        while True:\n"
        "            try:\n"
        "                job = self.job_q.get_nowait()\n"
        "            except queue.Empty:\n"
        "                return\n"
        "            try:\n"
        "                job()\n"
        "            except Exception:\n"
        "                with self.lock:\n"
        "                    self.failed += 1\n"
        "            else:\n"
        "                with self.lock:\n"
        "                    self.done += 1\n"
        "            finally:\n"
        "                self.job_q.task_done()\n\n"
        "    def run(self):\n"
        "        for _ in range(self.worker_count):\n",
        "\n        for t in self.threads:\n"
        "            t.join()\n"
        "        self.job_q.join()\n"
        "        return self.done, self.failed\n",
    ),
]


class MemorySampler:
    """Polls `ps -o rss= -p <pid>` for the server's peak resident set size."""

    def __init__(self, pid):
        self.pid = pid
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self.peak_kb = 0

    def _poll(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["ps", "-o", "rss=", "-p", str(self.pid)],
                    capture_output=True,
                    text=True,
                    timeout=5,
                ).stdout.strip()
            except Exception:
                out = ""
            if out:
                try:
                    rss = int(float(out))
                except ValueError:
                    rss = 0
                if rss:
                    with self._lock:
                        if rss > self.peak_kb:
                            self.peak_kb = rss
            self._stop.wait(0.1)

    def reset(self):
        with self._lock:
            self.peak_kb = 0

    def start(self):
        self.reset()
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        with self._lock:
            peak_kb = self.peak_kb
        return peak_kb / 1024.0


def one_request(base_url, model, prompt, max_tokens, timeout=600):
    """Run one streaming completion; returns a metrics dict or {"error": ...}."""
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "n": 1,
    }
    # NOTE: do not send an empty "stop": [] — transformers serve rejects it
    # ("unable to identify tokens matching the stop string"); llama-server ignores it.
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )

    t_start = time.perf_counter()
    ttft_ms = None
    text_chunks = 0
    usage_completion_tokens = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                choices = chunk.get("choices") or []
                piece = choices[0].get("text", "") if choices else ""
                if piece:
                    text_chunks += 1
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t_start) * 1000.0
                usage = chunk.get("usage")
                if usage and usage.get("completion_tokens") is not None:
                    cpt = usage["completion_tokens"]
                    if usage_completion_tokens is None or cpt > usage_completion_tokens:
                        usage_completion_tokens = cpt
    except Exception as exc:  # keep the phase alive; record and move on
        return {"error": "%s: %s" % (type(exc).__name__, exc)}

    total_ms = (time.perf_counter() - t_start) * 1000.0
    completion_tokens = (
        usage_completion_tokens if usage_completion_tokens is not None else text_chunks
    )
    gen_ms = total_ms - (ttft_ms if ttft_ms is not None else 0.0)
    gen_tok_s = (
        completion_tokens / (gen_ms / 1000.0)
        if gen_ms > 0 and completion_tokens
        else None
    )
    return {
        "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
        "total_ms": total_ms,
        "completion_tokens": completion_tokens,
        "gen_tok_s": gen_tok_s,
    }


def percentile(values, q):
    """q in [0, 100]; None for an empty set, small N falls back to nearest rank."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    try:
        cut = statistics.quantiles(ordered, n=100, method="inclusive")
        return cut[min(len(cut) - 1, max(0, q - 1))]
    except statistics.StatisticsError:
        idx = int(round((q / 100.0) * (len(ordered) - 1)))
        return ordered[max(0, min(len(ordered) - 1, idx))]


def stats_block(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"p50": None, "p90": None, "min": None, "max": None}
    return {
        "p50": round(percentile(values, 50), 2),
        "p90": round(percentile(values, 90), 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
    }


def summary_block(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"p50": None, "p90": None}
    return {
        "p50": round(percentile(values, 50), 2),
        "p90": round(percentile(values, 90), 2),
    }


def run_phase(args, concurrency, sampler):
    job_q = queue.Queue()
    for i in range(args.requests):
        job_q.put(PROMPTS[i % len(PROMPTS)])

    results = []
    results_lock = threading.Lock()

    def worker():
        while True:
            try:
                prompt = job_q.get_nowait()
            except queue.Empty:
                return
            res = one_request(args.base_url, args.model, prompt, args.max_tokens)
            with results_lock:
                results.append(res)
            job_q.task_done()

    if sampler is not None:
        sampler.start()

    phase_start = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    phase_wall_s = time.perf_counter() - phase_start

    peak_rss_mb = sampler.stop() if sampler is not None else None

    ok = [r for r in results if "error" not in r]
    errors = len(results) - len(ok)
    completion_tokens = [r["completion_tokens"] for r in ok]
    total_tokens = sum(completion_tokens)

    return {
        "concurrency": concurrency,
        "requests": len(results),
        "errors": errors,
        "ttft_ms": stats_block([r["ttft_ms"] for r in ok]),
        "total_ms": summary_block([r["total_ms"] for r in ok]),
        "gen_tok_s": summary_block([r["gen_tok_s"] for r in ok]),
        "phase_wall_s": round(phase_wall_s, 2),
        "throughput_tok_s": round(total_tokens / phase_wall_s, 2)
        if phase_wall_s > 0
        else None,
        "peak_rss_mb": round(peak_rss_mb, 2) if peak_rss_mb is not None else None,
        "completion_tokens": {
            "p50": round(percentile(completion_tokens, 50), 2)
            if completion_tokens
            else None,
            "sum": total_tokens,
        },
        "requests_detail": results,
    }


def print_summary(phases, label, base_url):
    print()
    print("== %s @ %s ==" % (label, base_url))
    header = "%-4s %10s %10s %12s %12s %8s" % (
        "C",
        "p50 ttft",
        "p50 gen",
        "agg tok/s",
        "peak RSS",
        "errors",
    )
    print(header)
    print("-" * len(header))
    for ph in phases:
        print(
            "%-4s %10s %10s %12s %12s %8s"
            % (
                ph["concurrency"],
                _fmt(ph["ttft_ms"]["p50"]),
                _fmt(ph["gen_tok_s"]["p50"]),
                _fmt(ph["throughput_tok_s"]),
                _fmt(ph["peak_rss_mb"]),
                ph["errors"],
            )
        )
    print("(ttft ms, gen tok/s per request, agg tok/s phase throughput, RSS MB)")


def _fmt(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return "%.2f" % value
    return str(value)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-url", default="http://127.0.0.1:8012")
    p.add_argument("--model", default="Mellum-4b-base-Q8_0")
    p.add_argument(
        "--pid", type=int, default=None, help="server PID to sample RSS from"
    )
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument(
        "--concurrency", default="1,4", help="comma list, one phase per level"
    )
    p.add_argument("--requests", type=int, default=32, help="requests per phase")
    p.add_argument(
        "--warmup", type=int, default=3, help="unmeasured requests before each phase"
    )
    p.add_argument("--out", default="bench/results.json")
    p.add_argument("--label", default="llama-server")
    return p.parse_args()


def warmup(args):
    for i in range(args.warmup):
        res = one_request(
            args.base_url, args.model, PROMPTS[i % len(PROMPTS)], args.max_tokens
        )
        status = (
            "err %s" % res["error"] if "error" in res else "%.0f ms" % res["total_ms"]
        )
        print("warmup %d/%d: %s" % (i + 1, args.warmup, status), flush=True)


def main():
    args = parse_args()
    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
    sampler = MemorySampler(args.pid) if args.pid else None

    print(
        "model=%s base_url=%s max_tokens=%d requests=%d concurrency=%s warmup=%d memory=%s"
        % (
            args.model,
            args.base_url,
            args.max_tokens,
            args.requests,
            levels,
            args.warmup,
            "pid %d" % args.pid if sampler else "off",
        ),
        flush=True,
    )

    warmup(args)

    phases = []
    for c in levels:
        print("-- phase concurrency=%d ..." % c, flush=True)
        phase = run_phase(args, c, sampler)
        phases.append(phase)
        print(
            "   done: %d ok, %d errors, wall %.2fs, %.2f tok/s"
            % (
                phase["requests"] - phase["errors"],
                phase["errors"],
                phase["phase_wall_s"],
                phase["throughput_tok_s"] or 0.0,
            ),
            flush=True,
        )

    out = {
        "label": args.label,
        "base_url": args.base_url,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "timestamp_unix": int(time.time()),
        "phases": phases,
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print_summary(phases, args.label, args.base_url)
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
