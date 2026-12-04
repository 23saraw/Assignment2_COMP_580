"""Tables and plots for the report, from results/*.jsonl plus two offline sweeps.

    python3 analyze.py --results results --figures report/figures

Offline sweeps (no model calls):
  * threshold sweep: the task-reuse policy over each incoming stream at fixed thresholds, with and
    without the identity-field gate. Reused answers are scored by the dataset's verify.py; a task
    the policy declines is assumed solved correctly by the agent (it is indexed with the label),
    which isolates the reuse decision. hidden/ is read here for *scoring only*, never by policy.py.
  * content sweep: every file of every scenario read once, in order, through content.py.
"""

import argparse
import collections
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, os.environ.get("SPARTACUS_HOME", os.path.join(os.path.dirname(ROOT), "Spartacus"))]

import content          # noqa: E402
import policy           # noqa: E402
import run_experiments  # noqa: E402

CONFIGS = ["baseline", "task", "content", "both"]
COLORS = {"baseline": "#6b7280", "task": "#2563eb", "content": "#d97706", "both": "#059669"}
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def load_results(path):
    """Rows per (dataset, config), restricted to tasks that completed in every config, so all four
    configurations are compared on the same tasks. Runs that errored (e.g. API quota) are dropped."""
    by_task = collections.defaultdict(dict)
    for name in sorted(os.listdir(path)):
        if name.endswith(".jsonl"):
            with open(os.path.join(path, name), encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    if not row.get("error"):
                        by_task[(row["dataset"], row["tid"])][row["config"]] = row
    rows = collections.defaultdict(list)
    for (dataset, _), configs in sorted(by_task.items(), key=lambda kv: (kv[0][0], min(r["seq"] for r in kv[1].values()))):
        if all(c in configs for c in CONFIGS):
            for c in CONFIGS:
                rows[(dataset, c)].append(configs[c])
    return rows


def summarise(rows):
    n = len(rows)
    total = lambda key: sum(r.get(key) or 0 for r in rows)
    return {"n": n, "accuracy": sum(r["passed"] for r in rows) / n, "reused": sum(r["reused"] for r in rows),
            "wrong_reuse": sum(r["reused"] and not r["passed"] for r in rows),
            "tool_calls": total("tool_calls"), "requests": total("requests"),
            "input_tokens": total("input_tokens"), "seconds": total("seconds"),
            "overhead": total("lookup_seconds") + total("content_seconds"),
            "folds": sum((r.get("content") or {}).get("folded", 0) for r in rows),
            "chars_saved": sum((r.get("content") or {}).get("chars_in", 0) - (r.get("content") or {}).get("chars_out", 0)
                               for r in rows)}


def results_tables(rows, out):
    datasets = sorted({d for d, _ in rows})
    lines = ["| dataset | config | n | accuracy | reused (wrong) | tool calls | model requests | input tokens | time (s) | MinHash overhead (s) | folds |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    stats = {}
    for d in datasets:
        for c in CONFIGS:
            if (d, c) not in rows:
                continue
            s = stats[(d, c)] = summarise(rows[(d, c)])
            lines.append("| %s | %s | %d | %.1f%% | %d (%d) | %d | %d | %d | %.0f | %.2f | %d |" % (
                d, c, s["n"], 100 * s["accuracy"], s["reused"], s["wrong_reuse"], s["tool_calls"],
                s["requests"], s["input_tokens"], s["seconds"], s["overhead"], s["folds"]))
    lines += ["", "| config | accuracy | tool calls | model requests | input tokens | time (s) | tokens vs baseline |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    base = None
    for c in CONFIGS:
        part = [r for (d, cc), rs in rows.items() if cc == c for r in rs]
        if not part:
            continue
        s = summarise(part)
        base = base or (s["input_tokens"] if c == "baseline" else None)
        lines.append("| %s | %.1f%% | %d | %d | %d | %.0f | %s |" % (
            c, 100 * s["accuracy"], s["tool_calls"], s["requests"], s["input_tokens"], s["seconds"],
            "%.1f%%" % (100 * s["input_tokens"] / base) if base else "-"))
    with open(os.path.join(out, "results.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return stats


def plot_results(stats, out):
    datasets = sorted({d for d, _ in stats})
    # efficiency vs correctness
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for c in CONFIGS:
        pts = [(stats[(d, c)]["input_tokens"] / stats[(d, "baseline")]["input_tokens"], stats[(d, c)]["accuracy"])
               for d in datasets if (d, c) in stats and (d, "baseline") in stats and stats[(d, "baseline")]["input_tokens"]]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], label=c, color=COLORS[c], s=45)
    ax.set_xlabel("input tokens relative to baseline (per dataset)")
    ax.set_ylabel("verified accuracy")
    ax.set_title("Efficiency vs correctness")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "efficiency_vs_correctness.png"), dpi=150)
    # per-dataset metric bars
    for metric, label in [("input_tokens", "input tokens"), ("tool_calls", "tool calls"),
                          ("requests", "model requests"), ("seconds", "completion time (s)"), ("accuracy", "accuracy")]:
        fig, ax = plt.subplots(figsize=(9, 4))
        width = 0.2
        for i, c in enumerate(CONFIGS):
            xs = [k + (i - 1.5) * width for k in range(len(datasets))]
            ax.bar(xs, [stats.get((d, c), {}).get(metric, 0) for d in datasets], width, label=c, color=COLORS[c])
        ax.set_xticks(range(len(datasets)))
        ax.set_xticklabels(datasets)
        ax.set_ylabel(label)
        ax.set_title("%s per dataset" % label.capitalize())
        ax.legend(ncol=4, fontsize=8)
        ax.grid(axis="y", alpha=.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "per_dataset_%s.png" % metric), dpi=150)
    # overhead vs savings
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in ("task", "content", "both"):
        xs, ys = [], []
        for d in datasets:
            if (d, c) in stats and (d, "baseline") in stats:
                xs.append(stats[(d, c)]["overhead"])
                ys.append(stats[(d, "baseline")]["seconds"] - stats[(d, c)]["seconds"])
        ax.scatter(xs, ys, label=c, color=COLORS[c], s=45)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlabel("MinHash lookup + content processing (s, per dataset)")
    ax.set_ylabel("completion time saved vs baseline (s)")
    ax.set_title("Computational overhead vs savings")
    ax.axhline(0, color="k", lw=.5)
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "overhead_vs_savings.png"), dpi=150)
    plt.close("all")


def threshold_sweep(datasets, out):
    """Offline: reuses and wrong reuses per threshold, with and without identity validation."""
    sweep = {}
    for d in datasets:
        env = os.path.join(run_experiments.DATASETS, d, "env")
        with open(os.path.join(run_experiments.DATASETS, d, "hidden", "labels.json")) as handle:
            labels = json.load(handle)                        # scoring only
        grade, tasks = run_experiments.load_grader(d), run_experiments.load_tasks(d)
        calibrated = policy.TaskReuse(d, env)
        for validate in (True, False):
            for thr in THRESHOLDS + [None]:
                p = policy.TaskReuse(d, env, threshold=thr, validate=validate)
                reused = wrong = 0
                for t in tasks:
                    decision = p.lookup(t)
                    if decision.answer is None:
                        p.add_verified(t, labels[t["tid"]]["answer"])
                        continue
                    reused += 1
                    wrong += not all(ok for ok, _ in grade(t["tid"], decision.answer).values())
                key = "calibrated" if thr is None else thr
                sweep[(d, validate, key)] = {"reused": reused, "wrong": wrong, "n": len(tasks),
                                             "dups": sum(labels[t["tid"]]["dup_of"] is not None for t in tasks),
                                             "threshold": p.threshold, "conflict": calibrated.conflict}
    lines = ["| dataset | calibrated threshold | history conflict ceiling | duplicates | reused (wrong), calibrated | reused (wrong), no validation |",
             "|---|---:|---:|---:|---:|---:|"]
    for d in datasets:
        a, b = sweep[(d, True, "calibrated")], sweep[(d, False, "calibrated")]
        lines.append("| %s | %.2f | %.2f | %d | %d (%d) | %d (%d) |" % (
            d, a["threshold"], a["conflict"], a["dups"], a["reused"], a["wrong"], b["reused"], b["wrong"]))
    lines += ["", "Reused (wrong) by fixed threshold, with identity validation:", "",
              "| dataset | " + " | ".join("%.1f" % t for t in THRESHOLDS) + " |", "|---|" + "---:|" * len(THRESHOLDS)]
    for d in datasets:
        lines.append("| %s | " % d + " | ".join("%d (%d)" % (sweep[(d, True, t)]["reused"], sweep[(d, True, t)]["wrong"])
                                               for t in THRESHOLDS) + " |")
    with open(os.path.join(out, "threshold_sweep.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, validate in zip(axes, (True, False)):
        for d in datasets:
            line, = ax.plot(THRESHOLDS, [sweep[(d, validate, t)]["reused"] / sweep[(d, validate, t)]["n"] for t in THRESHOLDS],
                            marker="o", ms=3, label=d)
            ax.plot(THRESHOLDS, [sweep[(d, validate, t)]["wrong"] / sweep[(d, validate, t)]["n"] for t in THRESHOLDS],
                    ls="--", color=line.get_color())
        ax.set_title("identity validation %s" % ("ON" if validate else "OFF"))
        ax.set_xlabel("similarity threshold")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("share of tasks: reused (solid), wrongly reused (dashed)")
    axes[1].legend(fontsize=7)
    fig.suptitle("Impact of the similarity threshold on task-level reuse")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "threshold_sweep.png"), dpi=150)
    plt.close("all")


def content_sweep(datasets, out):
    """Offline: read every scenario file once through content.py; character savings and overhead."""
    from spartacus.tools import core_tools
    lines = ["| dataset | files | folded | chars in | chars out | saved | overhead (s) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for d in datasets:
        base = os.path.join(run_experiments.DATASETS, d, "env", "scenarios")
        if not os.path.isdir(base):
            continue
        agg = collections.Counter()
        for scenario in sorted(os.listdir(base)):
            root = os.path.join(base, scenario)
            read = next(t for t in core_tools(root) if t.name == "read_file")
            reuse = content.ContentReuse()
            for b, _, names in sorted(os.walk(root)):
                for name in sorted(names):
                    rel = os.path.relpath(os.path.join(b, name), root)
                    reuse.process(rel, read.run(path=rel))
            agg.update(reuse.stats)
        lines.append("| %s | %d | %d | %d | %d | %.1f%% | %.2f |" % (
            d, agg["outputs"], agg["folded"], agg["chars_in"], agg["chars_out"],
            100 * (1 - agg["chars_out"] / agg["chars_in"]), agg["seconds"]))
    with open(os.path.join(out, "content_sweep.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=os.path.join(ROOT, "results"))
    parser.add_argument("--figures", default=os.path.join(ROOT, "report", "figures"))
    parser.add_argument("--datasets", nargs="+", default=["tickets", "bugs", "docs", "citations",
                                                          "hosts", "configs", "logs", "revisions"])
    args = parser.parse_args()
    os.makedirs(args.figures, exist_ok=True)
    threshold_sweep(args.datasets, args.figures)
    content_sweep(args.datasets, args.figures)
    if os.path.isdir(args.results):
        rows = load_results(args.results)
        if rows:
            plot_results(results_tables(rows, args.figures), args.figures)


if __name__ == "__main__":
    main()
