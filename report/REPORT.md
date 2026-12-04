# Assignment 2 — MinHash for Efficient Agent Trajectories

**Code repository:** <https://github.com/23saraw/Assignment2_COMP_580>

**Datasets evaluated (8):** `tickets`, `bugs`, `docs`, `citations` (record-based) and `hosts`, `configs`, `logs`, `revisions` (corpus-based).
**Model:** `gemini-3.5-flash-lite` for every run, with the same prompt, `max_turns=30`, and sub-agents off. The Spartacus harness, datasets and verifiers are used unchanged.

## 1. Implementation

The implementation is three files, plus a runner and an analysis script.

### 1.1 `minhash.py`: MinHash and LSH (standard library only)
- **Shingles:** lower-cased alphanumeric tokens and **word 3-shingles**. A text shorter than 3 words becomes a single shingle. With an optional `mask_numbers` mode, every number or hex id becomes `0`; only content reuse uses this mode.
- **Signature:** each shingle gets a deterministic 61-bit base hash from `blake2b`. Python's `hash()` is salted per process, so I don't use it. **128 universal hash functions** `h_i(x) = (a_i·x + b_i) mod (2^61−1)` are drawn once from `random.Random(480)`, a fixed seed. Component *i* of the signature is the minimum of `h_i` over the set. The estimated Jaccard similarity is the fraction of equal components.
- **LSH:** the 128 components are split into *b* bands of *r* rows each. Items that agree on any whole band become candidates, which are then re-ranked by estimated Jaccard. Task reuse uses 64×2 bands (S-curve midpoint ≈ 0.125, high recall). Content reuse uses 32×4 (midpoint ≈ 0.42).

### 1.2 `policy.py`: task-level reuse (methodology)
An answer is reused **only if all three gates pass**. Otherwise the agent runs normally.

1. **Retrieval (MinHash + LSH).** The task's free text (ticket subject and body; bug title, body and stack trace; doc title and body; raw citation string; scenario subject and body) is signed and checked against an LSH index of verified records.
2. **Validation (exact identity fields).** The candidate must agree with the incoming task on the fields each dataset's `INSTRUCTIONS.md` says decide the answer, after normalising case, punctuation, DOI prefixes, author-name order, venue abbreviations, version series and stack-frame spelling:
    - tickets: (product, error_code, platform)
    - bugs: (exception class, top frame, version series)
    - docs: (document id, status)
    - citations: (DOI, title, authors, venue, year)
    - corpus datasets: (scenario, kind, target)

    Most hard negatives change exactly one of these fields while keeping almost the same text, so this gate rejects them whatever their similarity.
3. **Similarity threshold, calibrated from history only.** Some hard negatives keep every identity field and differ only in the prose (the "story" of a ticket). For each dataset I find the **highest MinHash similarity between two history records that have the same identity key but different verified answers** (the "conflict ceiling"). The threshold is set to `max(0.30, ceiling + 0.10)`. Nothing under `hidden/` is read.

**Indexing:** the index starts from `history.jsonl`. An agent-produced answer is added (`add_verified`) **only after `verify.py` passes it**. Reused answers are never re-added.

### 1.3 `content.py`: content-level reuse
`read_file` and `bash` are wrapped through the harness's public `extra_tools` hook, which lets a caller's tool override a core tool of the same name. One `ContentReuse` instance covers one trajectory, i.e. one task.

1. Each full tool output of at least 600 characters is signed with *number-masked* 3-shingles and added to an LSH index. Masking means two snapshots that differ only in their figures still match as candidates.
2. For a new output, the top 3 candidates with estimated Jaccard ≥ 0.70 are diffed **exactly, line by line, without masking** (`difflib`). Every changed line is shown verbatim in both old and new form, with its line number. Masking only chooses *what to diff against*; it never hides a value.
3. **Safety check:** the folded text is replayed against the reference and must rebuild the new output exactly. The fold is used only if that succeeds and it removes at least 30% of the characters. Otherwise the original output is returned unchanged. A folded output is never used as a reference, so every fold points to text the model saw in full.

Example from `configs` (CFG-1000): `config/dr.yaml`, 2,252 characters, becomes 1,075:
```
[reuse] config/dr.yaml: 50 lines, identical to config/dev.yaml shown earlier (est. similarity 0.91) except the lines below. ...
- 1	# notify-worker -- dev environment. ...
+ 1	# notify-worker -- dr environment. ...
- 6	  replicas: 1   # may vary per environment
+ 6	  replicas: 2   # may vary per environment
- 12	  host: db-dev-05.internal   # per environment
+ 12	  host: db-dr-05.internal   # per environment
```

### 1.4 Runner and metrics
`run_experiments.py` processes each (dataset, config) stream in `seq` order, because task reuse can reuse an answer verified earlier in the same stream. For each task it logs:
- verified pass or fail (from the dataset's own `verify.py`)
- model requests, tool calls and input/output tokens (from the harness `on_event` hook)
- MinHash lookup time and content-processing time
- end-to-end time, **including that overhead**

A reused task is graded by the verifier like any other task.

## 2. Experimental setup

| setting | value |
|---|---|
| model | gemini-3.5-flash-lite |
| configs | baseline, task-only, content-only, both |
| tasks | **8 evenly spaced tasks per dataset** (`--sample 8`, 64 tasks per config, 256 runs) |
| seeds | MinHash seed 480; same tasks in every config |
| execution | 32 streams in parallel; runs that hit API rate limits were re-run (`--rpm 120`); throttle wait is excluded from the timings |

**Why a sample:** the full 8-dataset × 4-config experiment is about 1,800 agent runs and roughly 16,000 model requests. With the API budget and time available before the deadline, live runs use an evenly spaced sample that keeps each stream's order, so duplicates later in a stream are still represented. To cover everything, the **task-reuse decision and the content compression were also measured offline on every incoming task and every scenario file** of the 8 datasets (Sections 3.2 and 3.3). The offline runs need no model calls and use the real verifiers.

## 3. Results

### 3.1 Live agent runs (4 configurations)

All four configurations ran on the **same 64 tasks** (8 evenly spaced per dataset). Every reused answer and every agent answer was graded by the dataset's `verify.py`. Time is end-to-end per task and **includes the MinHash lookup and content processing**.

**Overall (64 tasks per configuration):**

| config | accuracy | tool calls | model requests | input tokens | time (s) | tokens vs baseline |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 92.2% | 680 | 744 | 5,782,462 | 1034 | 100.0% |
| task | 96.9% | 437 (−36%) | 480 (−35%) | 3,573,447 | 723 (−30%) | 61.8% |
| content | 93.8% | 698 | 762 | 5,933,355 | 1040 | 102.6% |
| both | **100.0%** | 475 (−30%) | 518 (−30%) | **3,136,476** | **661 (−36%)** | **54.2%** |

Main observations:
- **Task reuse answered 42 of the 128 task-config runs (21 per configuration) with no model call, and none of the 42 reused answers was wrong.** A reused task took about 2 ms (mean lookup 2.1 ms) instead of the baseline mean of 16.1 s, 11.6 model requests and 90k input tokens. Total MinHash lookup time over all 128 task-reuse runs was 0.25 s.
- The accuracy differences between configurations (92–100%) **come from agent runs, not reuse**. The 11 failures are spread across configurations and are all agent mistakes (e.g. `revisions` baseline fails 2 tasks that `task` and `both` pass by reuse or by a correct run). The 0 wrong reuses means reuse never cost accuracy. Removing tasks from the agent removes chances for the agent to fail.
- **Content reuse alone gave no measurable live saving** (tokens 102.6% of baseline, within run-to-run noise). Over the content-only runs, 369 tool outputs went through `content.py` and 19 were folded, saving 1.0% of tool-output characters (3.3% in `both`). The exception is `revisions`, where 43 folds removed 13.9% of tool-output characters. The agent seldom reads two large near-duplicate files whole in one trajectory: it mostly greps and reads targeted files, so the offline potential (27–41%, Section 3.3) is not realised. Model variance is large at this sample size: the same `bugs` tasks used 1.0M tokens in baseline but 2.0M in content-only with **zero** folds.

Per dataset (MinHash overhead = lookup + content processing; folds = tool outputs replaced by a diff):

| dataset | config | n | accuracy | reused (wrong) | tool calls | model requests | input tokens | time (s) | MinHash overhead (s) | folds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bugs | baseline | 8 | 87.5% | 0 (0) | 78 | 86 | 1033685 | 124 | 0.00 | 0 |
| bugs | task | 8 | 75.0% | 2 (0) | 64 | 70 | 990318 | 104 | 0.03 | 0 |
| bugs | content | 8 | 87.5% | 0 (0) | 88 | 96 | 2022639 | 134 | 0.92 | 0 |
| bugs | both | 8 | 100.0% | 2 (0) | 60 | 66 | 692465 | 69 | 0.55 | 0 |
| citations | baseline | 8 | 75.0% | 0 (0) | 109 | 117 | 1078228 | 177 | 0.00 | 0 |
| citations | task | 8 | 100.0% | 5 (0) | 34 | 37 | 333593 | 69 | 0.01 | 0 |
| citations | content | 8 | 100.0% | 0 (0) | 112 | 120 | 467024 | 145 | 0.21 | 0 |
| citations | both | 8 | 100.0% | 5 (0) | 51 | 54 | 291971 | 73 | 0.11 | 0 |
| configs | baseline | 8 | 100.0% | 0 (0) | 87 | 95 | 479454 | 135 | 0.00 | 0 |
| configs | task | 8 | 100.0% | 1 (0) | 64 | 71 | 452294 | 108 | 0.01 | 0 |
| configs | content | 8 | 100.0% | 0 (0) | 70 | 78 | 284250 | 107 | 0.25 | 0 |
| configs | both | 8 | 100.0% | 1 (0) | 65 | 72 | 330777 | 106 | 0.32 | 3 |
| docs | baseline | 8 | 100.0% | 0 (0) | 77 | 85 | 1055578 | 82 | 0.00 | 0 |
| docs | task | 8 | 100.0% | 4 (0) | 34 | 38 | 326532 | 64 | 0.02 | 0 |
| docs | content | 8 | 87.5% | 0 (0) | 97 | 105 | 881238 | 147 | 0.66 | 0 |
| docs | both | 8 | 100.0% | 4 (0) | 53 | 57 | 401306 | 47 | 0.23 | 0 |
| hosts | baseline | 8 | 100.0% | 0 (0) | 68 | 76 | 290708 | 110 | 0.00 | 0 |
| hosts | task | 8 | 100.0% | 1 (0) | 61 | 68 | 254756 | 96 | 0.01 | 0 |
| hosts | content | 8 | 100.0% | 0 (0) | 69 | 77 | 273390 | 105 | 0.29 | 0 |
| hosts | both | 8 | 100.0% | 1 (0) | 59 | 66 | 243262 | 96 | 0.21 | 0 |
| logs | baseline | 8 | 100.0% | 0 (0) | 71 | 79 | 307715 | 125 | 0.00 | 0 |
| logs | task | 8 | 100.0% | 4 (0) | 39 | 43 | 157348 | 66 | 0.01 | 0 |
| logs | content | 8 | 100.0% | 0 (0) | 73 | 81 | 464406 | 117 | 0.32 | 0 |
| logs | both | 8 | 100.0% | 4 (0) | 43 | 47 | 264968 | 72 | 0.16 | 1 |
| revisions | baseline | 8 | 75.0% | 0 (0) | 103 | 111 | 784841 | 138 | 0.00 | 0 |
| revisions | task | 8 | 100.0% | 2 (0) | 83 | 89 | 622091 | 118 | 0.01 | 0 |
| revisions | content | 8 | 75.0% | 0 (0) | 108 | 116 | 931124 | 149 | 0.78 | 18 |
| revisions | both | 8 | 100.0% | 2 (0) | 86 | 92 | 483806 | 101 | 0.64 | 25 |
| tickets | baseline | 8 | 100.0% | 0 (0) | 87 | 95 | 752253 | 143 | 0.00 | 0 |
| tickets | task | 8 | 100.0% | 2 (0) | 58 | 64 | 436515 | 98 | 0.01 | 0 |
| tickets | content | 8 | 100.0% | 0 (0) | 81 | 89 | 609284 | 135 | 0.42 | 1 |
| tickets | both | 8 | 100.0% | 2 (0) | 58 | 64 | 427921 | 97 | 0.32 | 0 |


![efficiency vs correctness](figures/efficiency_vs_correctness.png)
![input tokens per dataset](figures/per_dataset_input_tokens.png)
![tool calls per dataset](figures/per_dataset_tool_calls.png)
![overhead vs savings](figures/overhead_vs_savings.png)

### 3.2 Task reuse on all incoming tasks (offline, scored with `verify.py`)
Each dataset's full incoming stream goes through the policy. A task the policy declines is assumed to be solved by the agent, which isolates the reuse decision. "Duplicates" are the true duplicates according to the labels; the labels are used **only for scoring here** and are never read by `policy.py`.

| dataset | calibrated threshold | history conflict ceiling | duplicates | reused (wrong), calibrated | reused (wrong), no validation |
|---|---:|---:|---:|---:|---:|
| tickets | 0.72 | 0.62 | 28 | 18 (0) | 22 (5) |
| bugs | 0.35 | 0.25 | 24 | 18 (0) | 31 (12) |
| docs | 0.30 | 0.00 | 24 | 24 (0) | 40 (18) |
| citations | 0.30 | 0.00 | 28 | 25 (0) | 42 (18) |
| hosts | 0.30 | 0.00 | 16 | 13 (0) | 33 (21) |
| configs | 0.30 | 0.00 | 16 | 13 (0) | 34 (21) |
| logs | 0.30 | 0.00 | 16 | 12 (0) | 33 (23) |
| revisions | 0.30 | 0.00 | 16 | 13 (0) | 34 (18) |
| **total** | | | **168** | **136 (0)** | **269 (136)** |

With all three gates, **136 of 168 duplicates (81%) are reused and none is wrong**. Without the identity gate, the same thresholds reuse 269 answers, and **136 of them are wrong**.

**Impact of the similarity threshold** (identity gate on; reused (wrong) at a fixed threshold):

| dataset | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tickets | 48 (20) | 38 (12) | 31 (9) | 29 (9) | 27 (7) | 22 (1) | 19 (0) | 13 (0) | 11 (0) | 11 (0) |
| bugs | 31 (6) | 29 (5) | 21 (0) | 18 (0) | 18 (0) | 18 (0) | 14 (0) | 13 (0) | 10 (0) | 10 (0) |
| docs | 24 (0) | 24 (0) | 24 (0) | 19 (0) | 18 (0) | 18 (0) | 16 (0) | 14 (0) | 13 (0) | 10 (0) |
| citations | 28 (0) | 28 (0) | 25 (0) | 21 (0) | 21 (0) | 19 (0) | 19 (0) | 18 (0) | 16 (0) | 16 (0) |
| hosts | 16 (0) | 14 (0) | 13 (0) | 12 (0) | 12 (0) | 12 (0) | 12 (0) | 9 (0) | 7 (0) | 7 (0) |
| configs | 16 (0) | 15 (0) | 13 (0) | 12 (0) | 11 (0) | 10 (0) | 9 (0) | 8 (0) | 8 (0) | 7 (0) |
| logs | 15 (0) | 15 (0) | 12 (0) | 12 (0) | 11 (0) | 11 (0) | 10 (0) | 9 (0) | 7 (0) | 7 (0) |
| revisions | 13 (0) | 13 (0) | 13 (0) | 13 (0) | 13 (0) | 13 (0) | 12 (0) | 9 (0) | 7 (0) | 7 (0) |

![threshold sweep](figures/threshold_sweep.png)

### 3.3 Content reuse on every scenario file (offline)
Every file in every scenario is read once, in order, through `content.py`:

| dataset | files | folded | chars in | chars out | saved | overhead (s) |
|---|---:|---:|---:|---:|---:|---:|
| hosts | 175 | 140 | 439,877 | 320,871 | 27.1% | 2.66 |
| configs | 212 | 164 | 459,692 | 270,722 | 41.1% | 1.61 |
| logs | 181 | 0 | 1,375,218 | 1,375,218 | 0.0% | 0.82 |
| revisions | 198 | 145 | 434,247 | 257,317 | 40.7% | 2.04 |

Content reuse has almost nothing to fold on the record-based datasets: their tool outputs are small (the 600-character floor skips them) and rarely repeat. Live, it folded 1 output in `tickets` and none in `bugs`, `docs` or `citations`.

## 4. Discussion

**Q1. When is task reuse beneficial?**
It helps when tasks recur and the answer depends only on fields visible in the task: the same ticket filed again, the same bug reported with a new stack-trace line number, a citation pasted with different formatting, or the same question asked again about the same scenario. When an incoming task has a verified match, the *entire* agent run is skipped: 0 model requests, 0 tool calls, 0 input tokens, and about 2 ms of lookup instead of a baseline mean of 16 s (3.1: 42 reused tasks, 0 wrong). Record-based datasets with many near-verbatim resubmissions (`citations`, `docs`) benefit most. In the corpus datasets a duplicate is only safe when *scenario, kind and target* all match, because the answer lives in the scenario's files rather than in the question text.

**Q2. Is high similarity sufficient for safe reuse?**
No. In `tickets`, incoming `T-bcf21d` (*SyncVault, E-1359, **macOS***) has an estimated Jaccard of **0.73** with history `H-f5ea55` (*SyncVault, E-1359, **Android***). The text is the same template with a different platform, and the correct resolution differs. With validation off, that answer is reused and fails `verify.py`. My policy rejects it at gate 2 because `platform` differs. A harder case: `H-449df6` and `H-e5df1e` in history share product, code, platform and subject (similarity 0.62) but have different resolutions (R-20 vs R-13). One is a "network share reconnects late" story and the other a "permission prompt dismissed after OS upgrade" story. No identity field separates them, so gate 3's threshold is calibrated above exactly this kind of pair: 0.62 + 0.10 → **0.72** for `tickets`. Across the 8 datasets, the identity gate turns 136 wrong reuses into 0.

**Q3. How does the threshold affect performance?**
Lowering it finds more duplicates but lets in hard negatives. In `tickets`, wrong reuses climb from 0 at 0.7 to 1 at 0.6, 9 at 0.3 and 20 at 0.1. Raising it too far throws away safe reuse: `docs` drops from 24 safe reuses at 0.3 to 10 at 1.0. **One threshold does not fit every dataset.** `tickets` needs about 0.7 because its hard negatives share every identity field. `bugs` needs about 0.3 (0.2 gives 5 wrong). Everywhere else the identity gate already does the separating, so 0.3 is safe and recovers the most duplicates. That's why the threshold is calibrated per dataset from that dataset's own history.

**Q4. When is content-level reuse effective?**
When a trajectory reads several large files generated from one template, such as environment configs (`configs`, 41% of characters removed), document revisions (`revisions`, 41%) or host inventory snapshots (`hosts`, 27%). After the first file, each later one becomes a short exact diff. It gives **no benefit on `logs`**: every log line carries its own timestamp and hostname, so two logs from the same service share almost no identical *lines* even when their number-masked shingles are similar. The line diff would be as long as the file, and the 30% minimum-saving rule correctly returns the original. It also cannot help record-based datasets, whose tool outputs are small and rarely repeat within one trajectory. And it saves only what the agent actually reads: live, the agent mostly grepped and read targeted files, so only 48 of 618 tool outputs were folded, and the realised saving was concentrated in `revisions` (13.9% of tool-output characters).

**Q5. Which optimization is more valuable?**
In this experiment **task-level reuse is clearly more valuable**. Alone, it cut tool calls by 36%, model requests by 35%, input tokens by 38% and completion time by 30%, with no wrong reuse. Content-level reuse alone saved essentially nothing live (+2.6% tokens, which is noise), although offline it removes 27–41% of characters when a trajectory does read sibling files whole. Combining both was the best configuration (54% of baseline tokens, −36% time, 100% accuracy), mainly through task reuse. Content folding added a small extra saving on `revisions`.

On *correctness*, both are designed to be safe: task reuse through the identity gate and calibrated threshold, content reuse through the exact, replay-checked diff. They differ in *what* they save. Task reuse saves an entire trajectory (all its requests, tool calls and time), but only for duplicates. Content reuse saves tokens *inside* a trajectory, never tool calls or requests, and only when large near-duplicate outputs appear. **I would prefer task reuse** for request streams with many resubmissions and answers fixed by visible fields (support tickets, citations, document triage). **I would prefer content reuse** when tasks are mostly new but each one has to scan many template-generated files (config drift, document revisions, inventory snapshots), especially with agents that read whole files. Its overhead (0.2–0.9 s per dataset here) is small, but it only pays off in that setting.

**Q6. What are the limitations of MinHash for agents?**
*Lexical similarity is not task equivalence.* A one-token change (platform, version, DOI digit) can flip the answer while Jaccard stays above 0.7. Conversely, a paraphrased or translated duplicate shares few 3-shingles and is missed: 32 of the 168 duplicates were not reused. *Overhead:* building the index and calibrating the threshold is O(history) per stream (0.05–0.3 s). Each content fold costs a signature and a diff (0.8–2.7 s in total over all scenario files), and on `logs` that time buys nothing. For short tasks, or datasets with no duplicates, the lookup is pure cost, although small next to one model request (about 1–3 s). *Improvement:* replace the fixed identity-field rules with a learned verifier, e.g. a small embedding or cross-encoder trained on history pairs labelled "same answer / different answer". Use MinHash only for cheap candidate retrieval, and let the verifier make the reuse decision. For content, diff on structured keys (YAML paths, log message templates with timestamps stripped) instead of raw lines, so `logs` can also be compressed.

## 5. Reproducing

```bash
# Spartacus cloned next to this repository (or set SPARTACUS_HOME)
git clone https://github.com/sahiljoshi515/Spartacus ../Spartacus
git -C ../Spartacus checkout 711db62   # harness version used for these results
export GEMINI_API_KEY=...

# live runs: 4 configs x 8 datasets, 8 evenly spaced tasks each. Resumable: rows that errored
# (e.g. HTTP 429) are re-run on the next invocation, so repeat the command until none remain.
python3 run_experiments.py --datasets tickets bugs docs citations hosts configs logs revisions \
    --configs baseline task content both --sample 8 --parallel 32 --out results
python3 run_experiments.py --datasets tickets bugs docs citations hosts configs logs revisions \
    --configs baseline task content both --sample 8 --parallel 16 --rpm 120 --out results

# free-tier key (15 requests/min): add --rpm 14.  All incoming tasks: drop --sample.

# tables + plots (offline sweeps need no API key)
python3 analyze.py --results results --figures report/figures
```
All randomness is fixed: MinHash hash functions come from seed 480 and base hashes from `blake2b`. Task order follows `seq`. The model's own sampling is the only source of run-to-run variation.
