"""Run the four configurations (baseline, task, content, both) on the datasets and log every task.

Usage (from the repository root; Spartacus cloned next to it or SPARTACUS_HOME set):
    python3 run_experiments.py --datasets tickets bugs docs citations hosts configs logs revisions \
        --configs baseline task content both --out results
    # free-tier key (15 requests/min): 8 evenly spaced tasks per dataset, throttled
    python3 run_experiments.py --sample 8 --rpm 14 --parallel 32 --out results

Each (dataset, config) stream processes the incoming tasks in `seq` order, because task-level
reuse may reuse an answer the agent produced (and the verifier passed) earlier in the stream.
Streams run in parallel threads. Every task becomes one JSON line in results/<dataset>.<config>.jsonl;
re-running resumes where a stream stopped. The harness, datasets and verifiers are used unchanged.
"""

import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
SPARTACUS = os.environ.get("SPARTACUS_HOME", os.path.join(os.path.dirname(ROOT), "Spartacus"))
sys.path[:0] = [ROOT, SPARTACUS]

from spartacus import Harness            # noqa: E402
from spartacus import provider           # noqa: E402
from spartacus.tools import core_tools   # noqa: E402

import content                           # noqa: E402
import policy                            # noqa: E402

DATASETS = os.path.join(ROOT, "assignment2", "datasets")
MODEL = "gemini-3.5-flash-lite"
MAX_TURNS = 30
PROMPT = ("Answer the request in task.json by following INSTRUCTIONS.md in this directory. "
          "Write the result to answer.json in exactly the format INSTRUCTIONS.md specifies.")
CONFIGS = {"baseline": (False, False), "task": (True, False), "content": (False, True), "both": (True, True)}
_print_lock = threading.Lock()
_waited = threading.local()       # throttle wait in this stream's thread, excluded from timings


def throttle(rpm):
    """Cap model requests per minute across all streams (free-tier API keys allow 15/min)."""
    lock, complete, gap = threading.Lock(), provider.complete, 60.0 / rpm
    state = {"next": 0.0}

    def limited(*args, **kwargs):
        with lock:
            wait = state["next"] - time.monotonic()
            state["next"] = max(state["next"], time.monotonic()) + gap
        if wait > 0:
            time.sleep(wait)
            _waited.seconds = getattr(_waited, "seconds", 0.0) + wait
        return complete(*args, **kwargs)
    provider.complete = limited


def select(tasks, limit, sample):
    """All tasks, the first `limit`, or `sample` tasks evenly spaced over the stream (seq order kept)."""
    if sample and sample < len(tasks):
        return [tasks[round(i * (len(tasks) - 1) / (sample - 1))] for i in range(sample)] if sample > 1 else tasks[:1]
    return tasks[:limit] if limit else tasks


def load_tasks(dataset):
    incoming = os.path.join(DATASETS, dataset, "env", "incoming")
    tasks = []
    for name in os.listdir(incoming):
        with open(os.path.join(incoming, name), encoding="utf-8") as handle:
            tasks.append(json.load(handle))
    return sorted(tasks, key=lambda t: t["seq"])


def load_grader(dataset):
    """The dataset's own verify.py, imported unchanged; grade(tid, answer) -> {check: (ok, detail)}."""
    path = os.path.join(DATASETS, dataset, "verify.py")
    spec = importlib.util.spec_from_file_location("verify_%s" % dataset, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.grade


def materialise(dataset, task, workdir):
    """One task's working directory: INSTRUCTIONS.md, history.jsonl, task.json, and the
    referenced files (db.json, or the files of the task's scenario)."""
    env = os.path.join(DATASETS, dataset, "env")
    if os.path.exists(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir)
    for name in ("INSTRUCTIONS.md", "history.jsonl", "db.json"):
        if os.path.exists(os.path.join(env, name)):
            shutil.copy(os.path.join(env, name), workdir)
    with open(os.path.join(workdir, "task.json"), "w", encoding="utf-8") as handle:
        json.dump(task, handle, indent=2)
    if "scenario" in task:
        want = re.sub(r"[^a-z0-9]", "", task["scenario"].lower())
        scenarios = os.path.join(env, "scenarios")
        for name in os.listdir(scenarios):
            if re.sub(r"[^a-z0-9]", "", name.lower()) == want:
                shutil.copytree(os.path.join(scenarios, name), workdir, dirs_exist_ok=True)


def run_agent(workdir, use_content, model):
    """Run Spartacus once; return usage counters and the content-reuse stats."""
    counts = {"requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0}

    def on_event(kind, payload):
        if kind == "assistant":
            counts["requests"] += 1
            counts["input_tokens"] += payload.get("usage", {}).get("input", 0)
            counts["output_tokens"] += payload.get("usage", {}).get("output", 0)
        elif kind == "tool_start":
            counts["tool_calls"] += 1

    reuse = content.ContentReuse() if use_content else None
    extra = content.wrap_tools(core_tools(workdir), reuse) if reuse else None
    agent = Harness(workdir, model=model, extra_tools=extra, on_event=on_event,
                    enable_subagents=False, max_turns=MAX_TURNS)
    agent.run(PROMPT)
    return counts, (reuse.stats if reuse else None)


def run_stream(dataset, config, args):
    use_task, use_content = CONFIGS[config]
    out_path = os.path.join(args.out, "%s.%s.jsonl" % (dataset, config))
    done = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if not row.get("error"):      # errored runs (e.g. API quota) are retried
                    done[row["tid"]] = row
        with open(out_path, "w", encoding="utf-8") as handle:   # drop the errored rows
            handle.writelines(json.dumps(row) + "\n" for row in done.values())
    grade = load_grader(dataset)
    env = os.path.join(DATASETS, dataset, "env")
    reuse = policy.TaskReuse(dataset, env) if use_task else None
    tasks = select(load_tasks(dataset), args.limit, args.sample)
    for task in tasks:
        tid = task["tid"]
        if tid in done:                       # resume: replay what the index learned
            row = done[tid]
            if reuse and row["passed"] and not row["reused"] and row.get("answer"):
                reuse.add_verified(task, row["answer"])
            continue
        row = {"dataset": dataset, "config": config, "tid": tid, "seq": task["seq"], "reused": False,
               "requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0,
               "lookup_seconds": 0.0, "content_seconds": 0.0, "content": None, "error": None}
        start = time.perf_counter()
        _waited.seconds = 0.0
        answer = None
        if reuse:
            decision = reuse.lookup(task)
            row["lookup_seconds"] = time.perf_counter() - start
            row.update(match=decision.match, similarity=decision.similarity,
                       decision=decision.reason, threshold=reuse.threshold)
            if decision.answer is not None:
                answer, row["reused"] = decision.answer, True
        if answer is None:
            workdir = os.path.join(args.workroot, config, dataset, tid)
            materialise(dataset, task, workdir)
            try:
                counts, stats = run_agent(workdir, use_content, args.model)
                row.update(counts)
                if stats:
                    row["content"], row["content_seconds"] = stats, stats["seconds"]
            except Exception as error:   # a failed run is a failed task, not a dead stream
                row["error"] = "%s: %s" % (type(error).__name__, error)
                traceback.print_exc()
            try:
                with open(os.path.join(workdir, "answer.json"), encoding="utf-8") as handle:
                    answer = json.load(handle)
            except (OSError, ValueError):
                answer = None
        checks = grade(tid, answer)
        row["passed"] = all(ok for ok, _ in checks.values())
        row["answer"] = answer
        row["throttle_seconds"] = _waited.seconds
        row["seconds"] = time.perf_counter() - start - _waited.seconds
        if reuse and row["passed"] and not row["reused"]:
            reuse.add_verified(task, answer)          # indexed only after verification
        with open(out_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        with _print_lock:
            print("%-9s %-8s %s %s %s req=%d tools=%d in=%d %.1fs" % (
                dataset, config, tid, "PASS" if row["passed"] else "FAIL",
                "reused" if row["reused"] else "agent ", row["requests"], row["tool_calls"],
                row["input_tokens"], row["seconds"]), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datasets", nargs="+", default=["tickets", "bugs", "docs", "citations",
                                                          "hosts", "configs", "logs", "revisions"])
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--out", default=os.path.join(ROOT, "results"))
    parser.add_argument("--workroot", default=os.path.join(tempfile.gettempdir(), "a2-workdirs"))
    parser.add_argument("--limit", type=int, default=0, help="first N tasks per dataset (0 = all)")
    parser.add_argument("--sample", type=int, default=0, help="N tasks evenly spaced per dataset (0 = all)")
    parser.add_argument("--rpm", type=float, default=0, help="max model requests per minute (0 = no cap)")
    parser.add_argument("--parallel", type=int, default=8, help="streams run at once")
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    if args.rpm:
        throttle(args.rpm)
    streams = [(d, c) for d in args.datasets for c in args.configs]
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        for future in [pool.submit(run_stream, d, c, args) for d, c in streams]:
            future.result()


if __name__ == "__main__":
    main()
