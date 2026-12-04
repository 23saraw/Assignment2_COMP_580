"""Task-level reuse: answer an incoming task from a verified one, or decline and run the agent.

The decision has three gates, and an answer is reused only when all three pass:

  1. Retrieval (MinHash + LSH). The task text (subject/body, title/body, raw citation...)
     is shingled into word 3-shingles and signed with 128 hash functions; LSH returns the
     verified records whose signatures collide in at least one band.
  2. Validation (exact). A candidate must agree with the task on the dataset's *identity
     fields* after normalisation -- the visible rule each dataset's INSTRUCTIONS.md
     publishes (product/error code/platform, scenario/kind/target, ...). Most hard
     negatives flip one of these fields while keeping the text almost identical, so text
     similarity alone would merge them; this gate rejects them regardless of similarity.
  3. Similarity (threshold). The estimated Jaccard must reach the dataset's threshold.
     Some hard negatives keep every identity field and differ only in the prose (a ticket
     with the same code and platform but a different story/cue). The threshold is
     calibrated from history alone: the highest similarity between two *history* records
     that pass gate 2 but carry different verified answers, plus a margin, never below
     a floor. Nothing under hidden/ is read.

Only verified answers enter the index: history.jsonl at start-up, and an agent's answer
only after the runner reports that the verifier passed it (`add_verified`).
"""

import json
import os
import re
from collections import namedtuple

import minhash

FLOOR = 0.30         # minimum similarity for any reuse
MARGIN = 0.10        # distance kept above the most similar conflicting history pair
LSH_BANDS = 64       # 64 bands x 2 rows: candidate curve midpoint ~0.125, high recall

Decision = namedtuple("Decision", "answer match similarity reason")


# ---------------------------------------------------------------------------
# normalisation, as published in each dataset's "Validation" section
# ---------------------------------------------------------------------------
def _text(value):
    return " ".join(re.findall(r"[a-z0-9]+", str(value or "").lower()))


def _code(value):
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def _frame(value):
    frame = re.sub(r"\.py::", ".", str(value).strip().lower())
    return re.sub(r":\d+$", "", frame.replace("/", ".").replace("::", "."))


def _series(value):
    match = re.search(r"(\d+)\.(\d+)", str(value))
    return "%s.%s" % match.groups() if match else _text(value)


def _doi(value):
    doi = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", str(value or "").strip().lower())
    return re.sub(r"^doi:\s*", "", doi).rstrip(". ")


def _author(name):
    name = str(name).strip()
    if "," in name:
        surname, given = [part.strip() for part in name.split(",", 1)]
    else:
        parts = name.split()
        surname, given = (parts[-1], " ".join(parts[:-1])) if len(parts) > 1 else (name, "")
    return _text(surname), _text(given)[:1]


DOC_ID = re.compile(r"\b(CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", re.IGNORECASE)
DOC_STATUS = [("approved", ("approv", "authoris")), ("rejected", ("reject", "declin")),
              ("request", ("request", "pending")), ("resolved", ("resolv", "closed")),
              ("open", ("ongoing", "under investigation")), ("final", ("effective", "in force")),
              ("draft", ("draft", "for comment"))]


def _doc_status(text):
    text = _text(text)
    return next((name for name, stems in DOC_STATUS if any(s in text for s in stems)), "none")


# ---------------------------------------------------------------------------
# per-dataset: identity key, text to shingle, and how a history record carries its answer
# ---------------------------------------------------------------------------
class Dataset:
    def __init__(self, env_dir):
        self.env_dir = env_dir

    def key(self, r):          # scenario datasets: hosts, configs, code, threads, revisions, logs
        return _code(r["scenario"]), _text(r["kind"]), _code(r.get("target") or "")

    def text(self, r):
        return r["subject"] + "\n" + r["body"]

    def answer(self, r):
        return r["answer"]

    def record_id(self, r):
        return r.get("hid") or r.get("tid")


class Tickets(Dataset):
    def key(self, r):
        return _text(r["product"]), _code(r["error_code"]), _text(r["platform"])

    def answer(self, r):
        return {"resolution_id": r["resolution_id"]}


class Bugs(Dataset):
    def key(self, r):
        return str(r["exception"]).split(".")[-1].lower(), _frame(r["top_frame"]), _series(r["version"])

    def text(self, r):
        return r["title"] + "\n" + r["body"] + "\n" + r["stacktrace"]

    def answer(self, r):
        return {"component": r["component"], "root_cause": r["root_cause"]}


class Docs(Dataset):
    def key(self, r):
        ident = DOC_ID.search(r.get("title", ""))
        return (ident.group(0).upper() if ident else None,
                _doc_status(r.get("title", "") + " " + r.get("body", "")))

    def text(self, r):
        return r["title"] + "\n" + r["body"]

    def answer(self, r):   # the duplicate is the matched history record itself
        return {"category": r["category"], "duplicate_of": r["hid"]}


class Citations(Dataset):
    def __init__(self, env_dir):
        super().__init__(env_dir)
        with open(os.path.join(env_dir, "db.json"), encoding="utf-8") as handle:
            venues = json.load(handle)["venues"]
        self.venues = {}
        for venue in venues:
            for name in [venue["name"]] + venue["abbrev"]:
                self.venues[_text(name)] = venue["abbrev"][0]

    def key(self, r):
        c = r["citation"]
        venue = self.venues.get(_text(c["venue"]), _text(c["venue"]))
        return (_doi(c.get("doi", "")), _text(c["title"]),
                tuple(_author(a) for a in c["authors"]), venue, str(c["year"]))

    def text(self, r):
        return r["raw"]

    def answer(self, r):
        return r["verdict"]


DATASETS = {"tickets": Tickets, "bugs": Bugs, "docs": Docs, "citations": Citations}


# ---------------------------------------------------------------------------
# the policy
# ---------------------------------------------------------------------------
class TaskReuse:
    """MinHash/LSH index of verified tasks with a validated, calibrated reuse decision."""

    def __init__(self, dataset, env_dir, threshold=None, validate=True):
        self.spec = DATASETS.get(dataset, Dataset)(env_dir)
        self.hasher = minhash.MinHash()
        self.index = minhash.LSHIndex(bands=LSH_BANDS)
        self.entries = {}            # id -> (key, answer)
        self.validate = validate
        history = self._history(env_dir)
        for record in history:
            self._add(self.spec.record_id(record), record, self.spec.answer(record))
        self.conflict = self._conflict_ceiling()
        self.threshold = threshold if threshold is not None else max(FLOOR, self.conflict + MARGIN)

    @staticmethod
    def _history(env_dir):
        with open(os.path.join(env_dir, "history.jsonl"), encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def _add(self, rid, record, answer):
        self.entries[rid] = (self.spec.key(record), answer)
        self.index.add(rid, self.hasher.signature_of(self.spec.text(record)))

    def _conflict_ceiling(self):
        """Highest similarity between two history records with equal keys but different answers."""
        ceiling = 0.0
        for rid, (key, answer) in self.entries.items():
            sig = self.index.signatures[rid]
            for other, sim in self.index.query(sig):
                other_key, other_answer = self.entries[other]
                if other != rid and other_key == key and _canon(other_answer) != _canon(answer):
                    ceiling = max(ceiling, sim)
        return ceiling

    def lookup(self, task):
        """Return a Decision; `answer` is None when the agent must run."""
        key = self.spec.key(task)
        candidates = self.index.query(self.hasher.signature_of(self.spec.text(task)))
        if not candidates:
            return Decision(None, None, 0.0, "no candidate")
        for rid, sim in candidates:                       # best similarity first
            if self.validate and self.entries[rid][0] != key:
                continue                                  # gate 2: identity fields differ
            if sim < self.threshold:                      # gate 3: sorted, so none further pass
                return Decision(None, rid, sim, "below threshold")
            return Decision(dict(self.entries[rid][1]), rid, sim, "reuse")
        return Decision(None, candidates[0][0], candidates[0][1], "identity fields differ")

    def add_verified(self, task, answer):
        """Index an agent's answer -- call only after the verifier has passed it."""
        self._add(task["tid"], task, dict(answer))


def _canon(answer):
    """Answer equality up to the spelling the verifiers ignore (case, lists as sets)."""
    def norm(value):
        if isinstance(value, list):
            return tuple(sorted(norm(v) for v in value))
        return _text(value) if isinstance(value, str) else value
    return tuple(sorted((k, norm(v)) for k, v in answer.items() if k != "duplicate_of"))
