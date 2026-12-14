# vLLM vs SGLang on one A100, with one harness

Assignment 7 of the vLLM & SGLang Engineering course: a like-for-like comparison of vLLM 0.33.0 and SGLang 0.5.23
serving Qwen/Qwen2.5-1.5B-Instruct on an A100-40GB, both with FlashInfer attention.

Result (CUDA graphs up to batch 128, 3 seeds): vLLM's last passing arrival rate was 64 req/s and SGLang's
56 req/s, on every seed, with TTFT ≤ 500 ms and TPOT ≤ 50 ms for at least 99% of requests.

- `harness.py`: the load tool from the Lecture 5 lab, unchanged. It sends open-loop streamed requests and works out
  TTFT, TPOT, ITL, throughput, goodput and the pass rule.
- `bench.py`: the Modal app. It builds one image per engine, starts both GPU containers at the same time, runs the
  engine and the harness inside each one, and saves the results in `results/`.
- `analyze.py`: runs on your machine after the sweeps. It draws four charts of the batch-128 sweep (p99 TTFT,
  p99 TPOT, throughput and goodput, share that met both targets) as `results/*.png`, and writes the
  tables and last passing arrival rates of both sweeps to `results/summary.md`.
- `how_it_works.md`: a step-by-step walkthrough of the code.

## Getting started

Prerequisites: git, Python 3.12 and a Modal account.

```
git clone https://github.com/HardikLGupta/llm-inference-experiments.git
cd llm-inference-experiments/vllm-vs-sglang-benchmark
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
modal token new                 # once: links this machine to your Modal account
```

## Running it

```
modal run bench.py              # smoke run: two warm-up runs, then arrival rates 1 and 4 req/s on each engine
modal run bench.py --mode probe # one seed at 8 to 128 req/s, about 10 s each: where does each engine bend?
modal run bench.py --mode full  # seeds 1 to 3, each a sweep of 16 to 64 req/s, about 15 s per rate
modal run bench.py --mode wide --graph-batch 128   # the same with CUDA graphs up to batch 128, 16 to 96 req/s
```

After `full` and `wide --graph-batch 128` have both finished:

```
python analyze.py               # charts and summary.md in results/ (no GPU)
```

For the long sweeps, put `caffeinate -i` in front of the command (for example
`caffeinate -i modal run bench.py --mode full`) and keep the lid open. If the Mac sleeps, the Modal client
disconnects and Modal stops the app, and every result of that run is lost.

The first run builds the two images on Modal's servers (no GPU), which takes several minutes. Later runs reuse them.
Each GPU container stops by itself when its runs finish, and after one hour at the most.
