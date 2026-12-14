"""Turn the sweep results into the report's charts, tables and last passing arrival rates.

    python analyze.py

Reads results/wide-graph128_<engine>.json (CUDA graphs up to batch 128, the report's result) and
results/full_<engine>.json (up to batch 64, the lab's setting). Saves four charts of the batch-128 sweep
as results/<metric>.png, and the numbers of both sweeps in results/summary.md.
Runs on this machine, no GPU.
"""
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                  # draw to files only, no window
import matplotlib.pyplot as plt        # noqa: E402
import matplotlib.ticker as ticker     # noqa: E402

HERE = Path(__file__).parent
SWEEPS = {"wide-graph128": "CUDA graphs up to batch 128",
          "full": "CUDA graphs up to batch 64 (the lab's setting)"}
CHARTED = "wide-graph128"              # the sweep the charts show
ENGINES = {"vllm": ("vLLM 0.33.0", "#257de0", "o"),        # name, colour, marker
           "sglang": ("SGLang 0.5.23", "#f47230", "s")}
GREY = "#6b6b6b"                       # targets and reference lines


def load(sweep, engine):
    return json.loads((HERE / "results" / f"{sweep}_{engine}.json").read_text())


def by_rate(rows, key, scale=1):
    """For each arrival rate: the mean over the seeds, and the lowest and highest seed."""
    rates = sorted({r["rate"] for r in rows})
    values = [[r[key] * scale for r in rows if r["rate"] == rate] for rate in rates]
    return rates, [statistics.mean(v) for v in values], [min(v) for v in values], [max(v) for v in values]


def last_pass(rows):
    """As in the lab: walk up the arrival rates and stop at the first failure; the answer is the rate before it."""
    best = None
    for r in sorted(rows, key=lambda r: r["rate"]):
        if not r["pass"]:
            break
        best = r["rate"]
    return best


def chart(name, title, ylabel, lines, target=None, target_label=None, log=False, scale=1, diagonal=False):
    """One figure per metric, both engines on it. The line is the mean of the three seeds and the shaded band runs
    from the lowest seed to the highest. `lines` is a list of (row key, line style, label suffix), so one chart can
    show two measures of the same unit (finished req/s and goodput)."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for engine, (label, colour, marker) in ENGINES.items():
        rows = load(CHARTED, engine)["rows"]
        for key, style, suffix in lines:
            rates, mean, low, high = by_rate(rows, key, scale)
            ax.fill_between(rates, low, high, color=colour, alpha=0.15, linewidth=0)
            ax.plot(rates, mean, style, color=colour, marker=marker, markersize=6, linewidth=2, label=label + suffix)
    if diagonal:
        ax.plot(rates, rates, ":", color=GREY, linewidth=1, label="finished = sent")
    if target is not None:
        ax.axhline(target, color=GREY, linestyle="--", linewidth=1, label=target_label)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.set_title(f"{title}\nline: mean of 3 seeds, band: lowest to highest seed", fontsize=11)
    ax.set_xlabel("arrival rate, requests per second")
    ax.set_ylabel(ylabel)
    ax.set_xticks(rates)
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, handlelength=4)   # long samples, so solid and dashed differ
    fig.tight_layout()
    fig.savefig(HERE / "results" / f"{name}.png", dpi=200)
    plt.close(fig)


def summary():
    """The last passing arrival rate per seed, a table of means over the seeds, and every run, as markdown."""
    out = ["# Results", ""]
    for sweep, sweep_title in SWEEPS.items():
        out += [f"## {sweep_title}", "", "Last passing arrival rate (req/s), per seed:", ""]
        for engine, (label, _, _) in ENGINES.items():
            rows = load(sweep, engine)["rows"]
            seeds = sorted({r["seed"] for r in rows})
            out.append(f"- {label}: " + ", ".join(
                f"seed {s}: {last_pass([r for r in rows if r['seed'] == s])}" for s in seeds))
        out += ["", "Means over the 3 seeds:", "",
                "| Engine | Rate | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | Finished req/s "
                "| Out tok/s | Goodput req/s | Met targets | Seeds passing |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for engine, (label, _, _) in ENGINES.items():
            rows = load(sweep, engine)["rows"]
            for rate in sorted({r["rate"] for r in rows}):
                runs = [r for r in rows if r["rate"] == rate]

                def mean(key):
                    return statistics.mean(r[key] for r in runs)
                out.append(f"| {label} | {rate} | {mean('TTFT p50 ms'):,.0f} | {mean('TTFT p99 ms'):,.0f} "
                           f"| {mean('TPOT p50 ms'):.1f} | {mean('TPOT p99 ms'):.1f} | {mean('req/s'):.1f} "
                           f"| {mean('out tok/s'):,.0f} | {mean('goodput req/s'):.1f} "
                           f"| {mean('met targets'):.1%} | {sum(r['pass'] for r in runs)} of {len(runs)} |")
        out += ["", "Every run:", "",
                "| Engine | Seed | Rate | Requests | Errors | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms "
                "| Finished req/s | Goodput req/s | Met targets | Pass |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for engine, (label, _, _) in ENGINES.items():
            for r in load(sweep, engine)["rows"]:
                out.append(f"| {label} | {r['seed']} | {r['rate']} | {r['requests']} | {r['errors']} "
                           f"| {r['TTFT p50 ms']:,} | {r['TTFT p99 ms']:,} | {r['TPOT p50 ms']} | {r['TPOT p99 ms']} "
                           f"| {r['req/s']} | {r['goodput req/s']} | {r['met targets']:.1%} "
                           f"| {'yes' if r['pass'] else 'no'} |")
        out.append("")
    (HERE / "results" / "summary.md").write_text("\n".join(out))


chart("ttft_p99", "p99 time to first token (TTFT)", "TTFT p99 (ms, log scale)", [("TTFT p99 ms", "-", "")],
      target=500, target_label="target: 500 ms", log=True)
chart("tpot_p99", "p99 time per output token (TPOT)", "TPOT p99 (ms)", [("TPOT p99 ms", "-", "")],
      target=50, target_label="target: 50 ms")
chart("throughput", "Throughput and goodput", "throughput and goodput (requests per second)",
      [("req/s", "-", ", throughput"), ("goodput req/s", "--", ", goodput")], diagonal=True)
chart("met_targets", "Share of requests that met both targets", "met both targets (% of requests)", [("met targets", "-", "")],
      target=99, target_label="pass rule: 99%", scale=100)
summary()
print("saved results/{ttft_p99,tpot_p99,throughput,met_targets}.png and results/summary.md")
