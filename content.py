"""Content-level reuse: fold a tool output that nearly repeats an earlier one into an exact diff.

Within one agent trajectory every tool output that was shown to the model in full is
indexed (MinHash over word 3-shingles with numbers masked, so two host snapshots that
differ only in their figures still look alike, plus LSH). When a new output arrives:

  1. LSH retrieves earlier full outputs; the best estimated Jaccard must reach THRESHOLD.
  2. An exact line diff against each candidate reference is computed (difflib, no
     masking): every line that differs is shown verbatim, old and new, so no number,
     identifier or setting is ever hidden -- masking only decides *whom* to diff against.
  3. The folded text is replayed against the reference and must reproduce the new
     output byte for byte; otherwise, or when it saves less than MIN_SAVING of the
     characters, the original output is returned unchanged.

Folded outputs are never used as references, so a fold always points at text the
model saw in full. One ContentReuse instance belongs to one task (one trajectory).
"""

import difflib
import re
import time

import minhash

THRESHOLD = 0.70     # estimated (number-masked) Jaccard needed to consider a reference
MIN_SAVING = 0.30    # a fold must remove at least 30 % of the characters
MIN_CHARS = 600      # small outputs are cheap already; never fold them
LSH_BANDS = 32       # 32 bands x 4 rows: candidate curve midpoint ~0.42

_NUMBERED = re.compile(r"^(\d+)\t(.*)$")   # read_file prefixes each line with "N<TAB>"


class ContentReuse:
    def __init__(self, threshold=THRESHOLD, min_saving=MIN_SAVING):
        self.threshold, self.min_saving = threshold, min_saving
        self.hasher = minhash.MinHash()
        self.index = minhash.LSHIndex(bands=LSH_BANDS)
        self.outputs = {}    # ref id -> (label, list of body lines)
        self.stats = {"outputs": 0, "folded": 0, "chars_in": 0, "chars_out": 0, "seconds": 0.0}

    def process(self, label, text):
        """Return `text`, or an exact `[reuse]` diff against an earlier full output."""
        start = time.perf_counter()
        result = self._process(label, text)
        self.stats["seconds"] += time.perf_counter() - start
        self.stats["outputs"] += 1
        self.stats["chars_in"] += len(text)
        self.stats["chars_out"] += len(result)
        self.stats["folded"] += result is not text
        return result

    def _process(self, label, text):
        if len(text) < MIN_CHARS or text.startswith("ERROR"):
            return text
        sig = self.hasher.signature_of(text, mask_numbers=True)
        best = None
        for ref, sim in self.index.query(sig, self.threshold)[:3]:
            folded = self._fold(label, text, ref, sim)
            if folded is not None and (best is None or len(folded) < len(best)):
                best = folded
        if best is not None and len(best) <= (1 - self.min_saving) * len(text):
            return best
        ref = "#%d" % (len(self.outputs) + 1)       # shown in full: it may serve as a reference
        self.outputs[ref] = (label, _body(text))
        self.index.add(ref, sig)
        return text

    def _fold(self, label, text, ref, sim):
        ref_label, old = self.outputs[ref]
        new = _body(text)
        if old == new:
            return "[reuse] %s: identical to %s shown earlier (%d lines)." % (label, ref_label, len(new))
        out = ["[reuse] %s: %d lines, identical to %s shown earlier (est. similarity %.2f) "
               "except the lines below. '-' is the earlier line (its line number in %s), "
               "'+' is this output's line; every line not listed is unchanged."
               % (label, len(new), ref_label, sim, ref_label)]
        matcher = difflib.SequenceMatcher(None, [l for _, l in old], [l for _, l in new], autojunk=False)
        for op, i1, i2, j1, j2 in matcher.get_opcodes():
            if op == "equal":
                continue
            out += ["- %s\t%s" % old[i] for i in range(i1, i2)]
            out += ["+ %s\t%s" % new[j] for j in range(j1, j2)]
        if _replay(old, matcher.get_opcodes(), new) != [line for _, line in new]:
            return None                                   # never lossy
        return "\n".join(out)


def _body(text):
    """[(line number, line)] -- read_file's own numbers when present, else 1..n."""
    rows = []
    for n, line in enumerate(text.split("\n"), 1):
        match = _NUMBERED.match(line)
        rows.append((match.group(1), match.group(2)) if match else (str(n), line))
    return rows


def _replay(old, opcodes, new):
    """Rebuild the new output's lines from the reference plus the shown lines (the self-check)."""
    rebuilt = []
    for op, i1, i2, j1, j2 in opcodes:
        rebuilt += old[i1:i2] if op == "equal" else new[j1:j2]
    return [line for _, line in rebuilt]


def wrap_tools(tool_list, reuse):
    """Wrap read_file and bash so their outputs pass through `reuse`; other tools unchanged.

    Returns Tool objects with the same names and schemas, suitable for Harness(extra_tools=...),
    which lets them replace the core tools without modifying the harness.
    """
    from spartacus.tools import Tool
    wrapped = []
    for tool in tool_list:
        if tool.name not in ("read_file", "bash"):
            continue
        def run(_tool=tool, **args):
            output = _tool.run(**args)
            label = args.get("path") or "bash `%s`" % str(args.get("command", ""))[:80]
            return reuse.process(label, output) if isinstance(output, str) else output
        wrapped.append(Tool(tool.name, tool.spec, run))
    return wrapped
