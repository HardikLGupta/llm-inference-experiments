"""Run the Lecture 5 harness against vLLM and SGLang, each on its own Modal A100, at the same time.

    modal run bench.py                  # the smoke run
    modal run bench.py --mode probe     # a quick sweep to find where each engine bends
    modal run bench.py --mode full      # the full sweep: 3 seeds x 8 arrival rates
    modal run bench.py --mode wide --graph-batch 128   # the same, CUDA graphs up to batch 128, rates up to 96

Inside each GPU container the engine and the harness run side by side and talk over localhost, as in the lab.
The results come back to this machine and are saved in results/.
"""
import importlib.metadata
import json
import re
import subprocess
import time
from pathlib import Path

import modal

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"   # one fixed commit of the model, for both engines
GPU = "A100-40GB"
ENGINES = {"vllm": "vllm==0.33.0", "sglang": "sglang==0.5.23"}   # the versions the lab used

# The lab's matched settings: each engine gets the same values, each with its own flag name
MEMORY_SHARE = 0.6    # share of GPU memory for the weights plus the KV cache
MAX_RUNNING = 128     # the most requests in one batch
CHUNK = 2048          # the most prompt tokens in one step
GRAPH_BATCH = 64      # CUDA graphs are recorded for batches up to this size (the default; --graph-batch changes it)
CONTEXT = 4096        # longest prompt + answer, in tokens

TTFT_TARGET = 0.5     # seconds
TPOT_TARGET = 0.05    # seconds

KV_PATTERN = {"vllm": r"GPU KV cache size: ([\d,]+) tokens", "sglang": r"max_total_num_tokens=(\d+)"}   # from the lab


def plan(seeds, rates, seconds):
    """One run per seed and arrival rate: a full sweep for each seed. Each rate sends for about `seconds`,
    with at most 1,000 requests (the assignment asks for 100 to 1,000 per arrival rate)."""
    return [{"seed": s, "rate": r, "n": min(1000, int(r * seconds))} for s in seeds for r in rates]


PLANS = {"smoke": plan(seeds=[1], rates=[1, 4], seconds=10),
         "probe": plan(seeds=[1], rates=[8, 16, 32, 48, 64, 96, 128], seconds=10),   # where does each engine bend?
         "full": plan(seeds=[1, 2, 3], rates=[16, 28, 32, 36, 40, 44, 48, 64], seconds=15),   # packed around the bend
         # for --graph-batch 128: with CUDA graphs for full batches the bend may move up, so the rates go higher
         "wide": plan(seeds=[1, 2, 3], rates=[16, 32, 40, 48, 56, 64, 80, 96], seconds=15)}


def server_command(engine, graph_batch):
    if engine == "vllm":
        return ["vllm", "serve", MODEL, "--revision", REVISION, "--port", "8000",
                "--gpu-memory-utilization", str(MEMORY_SHARE), "--max-num-seqs", str(MAX_RUNNING),
                "--max-num-batched-tokens", str(CHUNK), "--max-cudagraph-capture-size", str(graph_batch),
                "--max-model-len", str(CONTEXT), "--attention-backend", "FLASHINFER"]
    return ["python", "-m", "sglang.launch_server", "--model-path", MODEL, "--revision", REVISION, "--port", "8000",
            "--mem-fraction-static", str(MEMORY_SHARE), "--max-running-requests", str(MAX_RUNNING),
            "--chunked-prefill-size", str(CHUNK), "--cuda-graph-max-bs-decode", str(graph_batch),
            "--context-length", str(CONTEXT), "--attention-backend", "flashinfer"]


def image(engine):
    """Linux with the CUDA 13 compiler (FlashInfer compiles some kernels on first use), Python 3.12, one engine,
    the model weights (downloaded while the image is built, so not on GPU time) and harness.py."""
    return (modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
            .uv_pip_install(ENGINES[engine], "requests")
            .run_commands(f"hf download {MODEL} --revision {REVISION}")
            .add_local_python_source("harness"))


def bench(engine, runs, graph_batch):
    """Runs inside the GPU container: start the engine, warm it up, do every run, return the numbers and the log."""
    import random

    import requests
    from harness import TOKEN_IDS, passes, run_load, summarize

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    server = subprocess.Popen(server_command(engine, graph_batch), stdout=open("/tmp/server.log", "w"), stderr=subprocess.STDOUT)
    url, start = "http://localhost:8000", time.time()
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"{engine} did not start. End of its log:\n{open('/tmp/server.log').read()[-3000:]}")
        try:
            requests.get(f"{url}/v1/models", timeout=2)
            break
        except requests.ConnectionError:
            time.sleep(5)
    log = open("/tmp/server.log").read()
    info = {"engine": engine, "version": importlib.metadata.version(engine),
            "torch": importlib.metadata.version("torch"), "gpu": gpu, "startup s": round(time.time() - start),
            "command": " ".join(server_command(engine, graph_batch)),
            "kv cache tokens": re.findall(KV_PATTERN[engine], log)[-1:],
            "backend lines": [line for line in log.splitlines() if "backend" in line.lower()][:10]}
    print(json.dumps(info, indent=1))

    run_load(url, MODEL, rate=8, num_requests=40, warmup=8, seed=999)   # warm-up run, as in the lab: not counted
    # A second warm-up run: 41 prompts that share their first 256 tokens, so the prefix cache finds a match and the
    # engine builds its "prefill with a cached prefix" kernel now. Otherwise SGLang compiles it during a measured run.
    rng = random.Random(998)
    head = [rng.randint(*TOKEN_IDS) for _ in range(256)]
    run_load(url, MODEL, rate=8, num_requests=40, prompts=[head + [rng.randint(*TOKEN_IDS) for _ in range(256)]
                                                           for _ in range(41)])
    rows = []
    for r in runs:
        cpu, wall = time.process_time(), time.perf_counter()
        results = run_load(url, MODEL, r["rate"], r["n"], seed=100 * r["seed"] + r["rate"])   # new prompts every run
        # CPU the harness used, in cores. Its threads share one core (Python's GIL), so near 1.0 means the client,
        # not the engine, may be what limits the run.
        client_cpu = round((time.process_time() - cpu) / (time.perf_counter() - wall), 2)
        row = {"engine": engine, **r, **summarize(results, TTFT_TARGET, TPOT_TARGET), "client cpu": client_cpu,
               "error texts": sorted({x["error"] for x in results if x["error"]})}   # what went wrong, if anything
        row["pass"] = passes(row)
        print(f"{engine}, seed {r['seed']}, arrival rate {r['rate']} req/s, {r['n']} requests: "
              f"TTFT p99 {row['TTFT p99 ms']} ms, TPOT p99 {row['TPOT p99 ms']} ms, "
              f"finished {row['req/s']} req/s, met targets {row['met targets']:.0%}, client cpu {client_cpu}")
        rows.append(row)
    return {"info": info, "rows": rows, "log": open("/tmp/server.log").read()}


app = modal.App("assignment7-bench")


@app.function(image=image("vllm"), gpu=GPU, cpu=8, timeout=3600)
def bench_vllm(runs, graph_batch):
    return bench("vllm", runs, graph_batch)


@app.function(image=image("sglang"), gpu=GPU, cpu=8, timeout=3600)
def bench_sglang(runs, graph_batch):
    return bench("sglang", runs, graph_batch)


@app.local_entrypoint()
def main(mode: str = "smoke", graph_batch: int = GRAPH_BATCH):
    """Runs on this machine: start both GPU containers at once, wait for each, save what comes back."""
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    name = mode if graph_batch == GRAPH_BATCH else f"{mode}-graph{graph_batch}"   # e.g. wide-graph128
    calls = {"vllm": bench_vllm.spawn(PLANS[mode], graph_batch),
             "sglang": bench_sglang.spawn(PLANS[mode], graph_batch)}
    for engine, call in calls.items():
        try:
            result = call.get()
        except Exception as e:                  # one engine failing should not lose the other's results
            print(f"{engine} failed: {e}")
            continue
        (out / f"{name}_{engine}.log").write_text(result.pop("log"))
        (out / f"{name}_{engine}.json").write_text(json.dumps(result, indent=1))
        print(f"saved results/{name}_{engine}.json and .log")
