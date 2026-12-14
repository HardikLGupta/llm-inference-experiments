# How the code works

This folder compares vLLM and SGLang the way the Lecture 5 lab did: the same model, the same settings and the same requests, measured by the same client. The only difference from the lab is where it runs. Here it runs on two Modal A100s started from a laptop, not on the lab's notebook machine.

There are three code files. The first two do the measuring, on the GPU; the third turns the results into charts and tables, on the laptop.

- `harness.py` is the load tool from the lab, copied without changes. It sends requests, records when every piece of the answer arrives, and turns those times into numbers.
- `bench.py` is the Modal app. It builds a machine image for each engine, starts a GPU container for each one, starts the engine inside it, points the harness at it, and brings the results back.
- `analyze.py` reads the saved results and draws the charts for the report. It uses no GPU.

## 1. The big picture

You type one command on your laptop:

```
modal run bench.py
```

From there:

1. **Your laptop signs in to Modal.** The Modal client reads the token saved in `~/.modal.toml` and uses Modal's API to run the app in your Modal account. The laptop never opens a connection to the GPU itself: there is no tunnel, port or URL.
2. **Modal builds two images** on its own servers. An image is a ready-made copy of a machine's disk, and building one uses CPU only, so no GPU is billed. One image has vLLM in it and the other has SGLang. They have to be separate because the two engines want different builds of PyTorch (2.14.0 and 2.14.1) and different helper packages. Modal caches each image after the first build, so later runs start quickly.
3. **Two A100 containers start at the same time**, one from each image. The laptop sends each one the list of runs to do.
4. **Each container starts its engine** as a background process listening on `localhost:8000`. The harness, running in the same container, sends requests to that address. This is the same layout as the lab, where the notebook and the server were on one machine. The requests never cross the internet, so network delay cannot enter TTFT.
5. **Live output.** Everything a container prints shows up in your terminal while it runs.
6. **The results come back.** When a container finishes, its function returns a Python dictionary (the numbers and the engine's log). Modal sends it to the laptop, and `bench.py` saves it in `results/`.
7. **The GPUs stop.** A container ends when its function returns, and billing stops with it. If the laptop disconnects, Modal stops the app, and each container also has a one-hour limit.

## 2. bench.py, from top to bottom

### The constants

- `MODEL` and `REVISION`. The model is Qwen2.5-1.5B-Instruct, pinned to one commit on Hugging Face. Both engines therefore load the same weights, even if the model is updated later.
- `GPU = "A100-40GB"`. On an A100 both engines can run the same attention kernel, FlashInfer. On the lab's T4 they could not: vLLM had to use its Triton kernel there.
- `ENGINES`: the exact versions the lab used, vLLM 0.33.0 and SGLang 0.5.23.
- The five matched settings, with the lab's values:
  - `MEMORY_SHARE = 0.6`: share of GPU memory for the weights plus the KV cache.
  - `MAX_RUNNING = 128`: the most requests in one batch.
  - `CHUNK = 2048`: the most prompt tokens processed in one step; a longer prompt is split into pieces.
  - `GRAPH_BATCH = 64`: CUDA graphs are recorded for batch sizes up to 64. This is the default; `--graph-batch` changes it for one run.
  - `CONTEXT = 4096`: the longest prompt plus answer, in tokens.
- `TTFT_TARGET = 0.5` and `TPOT_TARGET = 0.05` seconds: the targets used by the pass rule.
- `KV_PATTERN`: the two text patterns, taken from the lab, that find the KV cache size in each engine's startup log.

### `plan()` and `PLANS`: what to run

A run means one seed and one arrival rate. `plan()` builds the list of runs: for each seed, one run at every arrival rate (a full sweep). Each run sends for about `seconds`, so the number of requests is rate × seconds. For example, 4 req/s × 10 s gives 40 requests.

There are three plans:

- **Smoke:** one seed with arrival rates of 1 and 4 req/s, so 10 and 40 requests. It checks that everything works.
- **Probe:** one seed with arrival rates of 8, 16, 32, 48, 64, 96 and 128 req/s, so 80 to 1,280 requests. It finds roughly where each engine stops keeping up. In the probe, both engines passed at 32 req/s and failed at 48.
- **Full:** seeds 1, 2 and 3, each a sweep over 16, 28, 32, 36, 40, 44, 48 and 64 req/s, sending for about 15 s at each rate, so 240 to 960 requests per rate. Most rates sit between 28 and 48, where the probe found the bend. 16 is a rate that clearly passes, and 64 one that clearly fails.

- **Wide:** the same as full, but at 16, 32, 40, 48, 56, 64, 80 and 96 req/s. It's meant to be used with `--graph-batch 128` (below), where the engines may keep up at higher rates.

No run sends more than 1,000 requests, the top of the assignment's 100 to 1,000 range, so at 80 and 96 req/s a run sends for a little less than 15 s.

You choose a plan with `--mode`, for example `modal run bench.py --mode full`.

`--graph-batch` sets the CUDA graph batch size on both engines. It defaults to the lab's 64. The full sweep showed why it matters. With 64, SGLang's decode step goes from about 9 ms to about 34 ms once more than 64 requests are running, because those batches have no CUDA graph. Running `--mode wide --graph-batch 128` repeats the comparison with graphs covering the whole batch on both engines. Its results are saved as `wide-graph128_<engine>.json`, so they don't overwrite the main sweep.

### `server_command()`: the two launch commands

This function returns the command line that starts each engine. Reading the two branches side by side shows that every setting is matched:

- Memory share: vLLM `--gpu-memory-utilization`, SGLang `--mem-fraction-static`.
- Most requests in a batch: vLLM `--max-num-seqs`, SGLang `--max-running-requests`.
- Prompt tokens per step: vLLM `--max-num-batched-tokens`, SGLang `--chunked-prefill-size`.
- CUDA graph batch sizes: vLLM `--max-cudagraph-capture-size`, SGLang `--cuda-graph-max-bs-decode`.
- Context length: vLLM `--max-model-len`, SGLang `--context-length`.
- Attention kernel: vLLM `--attention-backend FLASHINFER`, SGLang `--attention-backend flashinfer`.
- Model and port: `--revision` pins the same commit on both, and both listen on port 8000. They can share the port number because each engine has a container to itself.

The lab's SGLang command also had three flags that were there only for the T4 or for the lab page: `--sampling-backend pytorch`, `--cuda-graph-backend-prefill disabled` and `--enable-metrics`. They are left out here.

### `image()`: what goes into each machine

Each image is built in four layers:

1. **`nvidia/cuda:13.0.2-devel-ubuntu24.04` with Python 3.12.** Both engines are built for CUDA 13. The image has to be a "devel" one because it includes the CUDA compiler (`nvcc`): FlashInfer compiles some of its kernels the first time they are used, and it needs the compiler for that.
2. **The engine and `requests`.** `requests` is what the harness uses to send HTTP requests.
3. **The model weights.** `hf download` saves them in the image while it is built. That way the GPU, which is billed by the second, does not wait for a download.
4. **`harness.py`**, added with `add_local_python_source`.

### `bench()`: what happens inside a GPU container

This function runs on the GPU machine. It follows the same steps as the lab's cells:

1. **Record which GPU we got**, using `nvidia-smi`.
2. **Start the engine** with `subprocess.Popen`, which runs it in the background, and send all of its output to `/tmp/server.log`.
3. **Wait until it answers.** Every 5 seconds it tries `GET /v1/models`. While the engine is still loading, the connection is refused and it tries again. If the engine process exits instead, the function stops and raises an error with the end of the log, so we can see why.
4. **Read the startup facts** and print them:
   - the engine version, read from the package that is installed;
   - the PyTorch version, the GPU name and the startup time;
   - the exact command line;
   - the KV cache size in tokens, which the engine prints when it starts;
   - every log line that mentions "backend", which is where each engine says which attention kernel it chose.

   These are the facts the report needs, and the last item is how we confirm that FlashInfer is really in use.
5. **Two warm-up runs**, whose numbers are thrown away. A fresh engine does one-time work the first time it meets a new situation, such as compiling a GPU kernel the first time a request needs it. The warm-up runs make that happen before anything is measured.
   - **The lab's warm-up:** 40 requests at 8 req/s with seed 999. Its prompts are fully random.
   - **The shared-prefix warm-up:** 41 prompts with the same first 256 tokens and different last 256 tokens. Because they share a beginning, the prefix cache finds a match, and the engine has to use its "prefill with a cached prefix" kernel.

   The second run was added after the first smoke run. In that run, two random prompts happened to start with the same token. SGLang compiled the cached-prefix kernel right then, in the middle of the measured run at 4 req/s, and stalled for 11 seconds. vLLM compiles its kernels while it starts up, so it didn't have this problem. Both engines get both warm-up runs, so the comparison stays fair.
6. **The runs.** For each run in the plan:
   - call `run_load`, using the harness seed 100 × seed + rate (for example 104 for seed 1 at 4 req/s);
   - turn the results into one row of numbers with `summarize`;
   - check the row against the pass rule with `passes`;
   - record the **client CPU**: the CPU time the harness used during the run ÷ the run's wall-clock time, measured in cores. The harness's threads take turns on one core, because of Python's global interpreter lock (GIL). At high arrival rates it has to read thousands of streamed pieces a second, so a value near 1.0 means the client, not the engine, may be setting the limit. Runs like that can't be trusted;
   - keep the **error texts**: each different error message from the run, if there were any. This was added after the full sweep had one failed request at vLLM seed 3, 44 req/s, and we couldn't tell what went wrong;
   - print a one-line summary.

   Giving each run its own harness seed means the server never sees the same prompt twice, so the prefix cache cannot make a run look better than it is. Both engines get the same seeds, so they get exactly the same prompts and arrival times.
7. **Return** the startup facts, the rows and the full engine log.

### The Modal app and its two functions

`app = modal.App("assignment7-bench")` names the app, and it shows under that name on the Modal dashboard.

`bench_vllm` and `bench_sglang` are thin wrappers around `bench()`. There are two of them only because a Modal function is tied to one image. Each one asks for:

- `gpu=GPU`: one A100-40GB;
- `cpu=8`: the same CPU for both engines (the harness threads and the engine's own processes share these cores);
- `timeout=3600`: a hard stop after one hour.

### `main()`: what runs on the laptop

`@app.local_entrypoint()` marks the function that `modal run` calls on the laptop. It:

1. Starts both containers with `.spawn()`. This returns at once instead of waiting, so the two A100s run at the same time. The total time is about halved, and the cost is the same.
2. Waits for each one with `.get()` and saves two files per engine:
   - `results/<mode>_<engine>.json`: the startup facts and the table of rows;
   - `results/<mode>_<engine>.log`: the engine's full log, which is the evidence for the versions, the kernel and the KV cache size.
3. If one engine fails, prints the error and carries on with the other, so a failure on one side does not lose the other side's results.

## 3. harness.py, from top to bottom

This is the lab's file, without changes. It has five functions.

### `one_request()`: one streamed request

- **What it sends:** a request to `/v1/completions` with a prompt of token IDs, `max_tokens = output_len`, `temperature = 0`, `ignore_eos = True` and `stream = True`.
  - `ignore_eos` makes the model write exactly `output_len` tokens, so every request does the same amount of work on both engines.
  - `stream = True` makes the server send the answer piece by piece as it is generated.
- **What it records:**
  - the clock time just before sending (`start`);
  - the clock time of every piece of text that arrives (`arrivals`), which is usually one token per piece;
  - the clock time after the last piece (`end`);
  - the number of tokens, from the `usage` field at the end of the stream.
- **Errors:** if anything goes wrong (a timeout, a dropped connection, no text at all), the error is kept in the result. A failed request is never silently dropped, and the pass rule counts it.

### `run_load()`: the open loop

1. **Prompts.** It makes `num_requests + warmup` prompts, each a list of `input_len` (512) random token IDs. They come from a random generator set by `seed`, so the same seed always gives the same prompts. Random tokens mean no two prompts share a beginning, so the prefix cache never helps.
2. **Warm-up requests.** It sends the `warmup` requests (1 by default) all at once and waits for them. They are not counted.
3. **Arrival times.** For each real request it waits until that request's arrival time and then starts it in its own thread. It does not wait for earlier requests to finish, which is what makes it an open loop: requests keep arriving whether or not the server keeps up. The gap to the next arrival is drawn with `expovariate(rate)`, a random gap with an average of 1 ÷ rate seconds. Gaps drawn this way make a Poisson process, which is a good model of independent users.
4. **Finish.** It waits for every thread to finish.
5. **Per-request numbers.** For each request it works out:
   - TTFT = first arrival − send time;
   - ITL = the gaps between consecutive arrivals;
   - TPOT = (last arrival − first arrival) ÷ (tokens − 1);
   - end to end = end time − send time.

### `pct()`

Returns a percentile, using linear interpolation between the two nearest values. p50 is the median; p99 is the value that 99 of every 100 requests were at or below.

### `summarize()`: one row per run

- **Duration:** from the first send to the last answer.
- **Finished req/s:** requests without errors ÷ duration.
- **Output tok/s:** all output tokens ÷ duration (the throughput).
- **Percentiles:** p50 and p99 of TTFT, TPOT and ITL, in milliseconds.
- **Goodput:** requests that met both targets ÷ duration.
- **Met targets:** requests that met both targets ÷ all requests, including the ones that errored.

### `passes()`: the pass rule

A run passes when there were no request errors and at least 99% of the requests met both targets. Over a sweep, the answer for each engine is its last passing arrival rate: the highest rate that passes before the first one that fails.

## 4. analyze.py, from top to bottom

This file runs on the laptop once the sweeps have finished. It reads two pairs of result files:

- `results/wide-graph128_<engine>.json`: the sweep the report uses, with CUDA graphs up to batch 128. That covers the largest batch the engines may run (128), so no batch runs without a CUDA graph.
- `results/full_<engine>.json`: the same comparison with the lab's CUDA graph limit of 64. The report mentions it in one sentence. Its numbers are in `summary.md`, but it has no charts.

Its functions:

- **`load()`** reads one result file.
- **`by_rate()`** groups a sweep's rows by arrival rate. For each rate it returns the mean of the three seeds, the lowest seed and the highest seed. The mean becomes the line on a chart, and the lowest and highest become the shaded band, which shows how much the result moved between seeds.
- **`last_pass()`** uses the lab's rule. It goes up the arrival rates for one seed and stops at the first one that fails; the answer is the rate just before it. If a rate fails and a higher one passes again, the higher one doesn't count. That's why vLLM's seed 3 in the main sweep has 40 as its last passing rate, even though it passed at 48: one request errored at 44.
- **`chart()`** draws one figure per metric for the batch-128 sweep (`CHARTED`), with both engines on it:
  - vLLM in blue, with round markers;
  - SGLang in orange, with square markers.

  The marker shapes mean the lines can be told apart without relying on colour. The target or the pass rule is drawn as a dashed grey line.
- **`summary()`** writes `results/summary.md`. For each CUDA graph setting it has:
  - the last passing rate for each engine and each seed;
  - a table of means over the seeds;
  - a table with every single run.

The four charts are saved as `results/<metric>.png`:

1. **`ttft_p99`:** p99 TTFT, on a log scale because it grows from tens of milliseconds to many seconds, with the 500 ms target.
2. **`tpot_p99`:** p99 TPOT, with the 50 ms target.
3. **`throughput`:** finished requests per second (solid lines) and goodput (dashed lines), with a dotted line where finished equals sent. The gap between the solid and dashed lines is the requests that finished but missed a target.
4. **`met_targets`:** the share of requests that met both targets, with the 99% line from the pass rule.

## 5. A smoke run, in time order

1. **About 5 to 10 minutes, CPU only, first time only:** Modal builds the two images.
2. **Both containers start on A100s.** From here the GPUs are billed.
3. **About 1 to 3 minutes:** each engine loads the model, sets up FlashInfer and records its CUDA graphs. The terminal shows the startup facts.
4. **About 15 seconds:** the two warm-up runs.
5. **About 10 to 12 seconds:** 10 requests at 1 req/s.
6. **About 10 to 12 seconds:** 40 requests at 4 req/s.
7. **A few seconds:** the results come back, the files are saved in `results/`, and the containers stop.
