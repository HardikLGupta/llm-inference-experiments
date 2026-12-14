"""A small load tool for any OpenAI-compatible server: vLLM, SGLang, or anything else that speaks /v1/completions.

Lecture 5 builds it and the Lecture 6 lab imports it, so both labs measure with exactly the same code.
Only the Python standard library and requests are needed.

    results = run_load("http://localhost:8000", "Qwen/Qwen2.5-1.5B-Instruct", rate=4, num_requests=60)
    summarize(results)          # one row: p50 and p99 TTFT, TPOT, ITL, throughput, goodput
"""
import json
import random
import threading
import time

import requests

TOKEN_IDS = (1000, 100000)   # random prompt tokens are drawn from here: ordinary vocabulary, no special tokens


def one_request(url: str, model: str, prompt: list, output_len: int) -> dict:
    """Send one streamed request. Return when it started and ended, when each piece of text arrived, and the token count."""
    body = {"model": model, "prompt": prompt, "max_tokens": output_len, "temperature": 0,
            "ignore_eos": True,                                 # keep writing to exactly output_len tokens
            "stream": True, "stream_options": {"include_usage": True}}
    start = time.perf_counter()
    arrivals, tokens, error = [], 0, None
    try:
        with requests.post(f"{url}/v1/completions", json=body, stream=True, timeout=600) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith(b"data: ") or line == b"data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                if chunk.get("choices") and chunk["choices"][0].get("text"):
                    arrivals.append(time.perf_counter())        # one piece of the answer, usually one token
                if chunk.get("usage"):
                    tokens = chunk["usage"]["completion_tokens"]
    except Exception as e:                                      # a request that errors is counted, never dropped
        error = f"{type(e).__name__}: {e}"[:200]
    end = time.perf_counter()
    if not arrivals and error is None:
        error = "no text came back"
    return {"start": start, "end": end, "arrivals": arrivals, "tokens": tokens, "error": error}


def run_load(url: str, model: str, rate: float, num_requests: int, input_len: int = 512, output_len: int = 128,
             seed: int | None = None, warmup: int = 1, prompts: list | None = None) -> list:
    """Open loop: requests arrive at `rate` per second on average, with random gaps, whether or not the server keeps up.

    The same seed gives the same prompts and arrival times; use a new seed for every run on one server, or the
    prefix cache will find prompts it has already seen. seed=None picks fresh random prompts.
    Returns one dict per request: ttft, itl (the gaps between pieces), e2e and tpot in seconds, tokens, error.
    prompts: your own num_requests + warmup prompts as token-id lists, sent instead of random ones.
    """
    rng = random.Random(seed)
    if prompts is None:
        prompts = [[rng.randint(*TOKEN_IDS) for _ in range(input_len)] for _ in range(num_requests + warmup)]
    warm = [threading.Thread(target=one_request, args=(url, model, p, output_len)) for p in prompts[:warmup]]
    for th in warm:                                             # warm-up: sent together first, never counted
        th.start()
    for th in warm:
        th.join()
    raw = [None] * num_requests

    def send(i: int) -> None:
        raw[i] = one_request(url, model, prompts[warmup + i], output_len)

    threads, t0, at = [], time.perf_counter(), 0.0
    for i in range(num_requests):
        time.sleep(max(0.0, t0 + at - time.perf_counter()))     # wait for this request's arrival time
        threads.append(threading.Thread(target=send, args=(i,)))
        threads[-1].start()
        at += rng.expovariate(rate)                             # random gap with mean 1 / rate (a Poisson process)
    for th in threads:
        th.join()

    results = []
    for r in raw:
        a = r["arrivals"]
        ttft = a[0] - r["start"] if a else None
        e2e = r["end"] - r["start"]
        tpot = (a[-1] - a[0]) / (r["tokens"] - 1) if a and r["tokens"] > 1 else None
        results.append({"sent": r["start"] - t0, "ttft": ttft, "itl": [y - x for x, y in zip(a, a[1:])],
                        "e2e": e2e, "tpot": tpot, "tokens": r["tokens"], "error": r["error"],
                        "end": r["end"] - t0})
    return results


def pct(values: list, p: float) -> float:
    """The p-th percentile, with linear interpolation between the two nearest values."""
    v = sorted(values)
    k = (len(v) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def summarize(results: list, ttft_target: float = 0.5, tpot_target: float = 0.05) -> dict:
    """One row of numbers for one run. Targets in seconds; a request is good only if it meets both."""
    ok = [r for r in results if r["error"] is None]
    duration = max(r["end"] for r in results)                   # from the first send to the last answer
    good = [r for r in ok if r["ttft"] <= ttft_target and (r["tpot"] or 0) <= tpot_target]
    ttft = [r["ttft"] for r in ok]
    tpot = [r["tpot"] for r in ok if r["tpot"]]
    gaps = [g for r in ok for g in r["itl"]]

    def ms(values: list, p: float) -> float | None:
        return round(pct(values, p) * 1000, 1) if values else None

    return {"requests": len(results), "errors": len(results) - len(ok), "seconds": round(duration, 1),
            "req/s": round(len(ok) / duration, 2),
            "out tok/s": round(sum(r["tokens"] for r in ok) / duration),
            "TTFT p50 ms": ms(ttft, 50), "TTFT p99 ms": ms(ttft, 99),
            "TPOT p50 ms": ms(tpot, 50), "TPOT p99 ms": ms(tpot, 99),
            "ITL p50 ms": ms(gaps, 50), "ITL p99 ms": ms(gaps, 99),
            "goodput req/s": round(len(good) / duration, 2),
            "met targets": round(len(good) / len(results), 3)}


def passes(row: dict, share: float = 0.99) -> bool:
    """The pass rule: no request errors, and at least `share` of all requests met both targets."""
    return row["errors"] == 0 and row["met targets"] >= share
