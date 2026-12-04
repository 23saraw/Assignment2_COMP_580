"""MinHash signatures and an LSH index over word 3-shingles (standard library only).

A document becomes a set of word 3-shingles. Each of NUM_PERM hash functions
h_i(x) = (a_i * x + b_i) mod P, applied to a 64-bit base hash of the shingle, maps
the set to its minimum; the 128 minima are the signature. For two sets,
Pr[min h_i(A) = min h_i(B)] = J(A, B), so the fraction of equal components is an
unbiased estimate of the Jaccard similarity.

LSH splits the signature into `bands` bands of `rows` rows. Two items become
candidates when any band is identical, which happens with probability
1 - (1 - J^rows)^bands: an S-curve whose midpoint is about (1/bands)^(1/rows).
"""

import hashlib
import random
import re

NUM_PERM = 128
SHINGLE_K = 3
PRIME = (1 << 61) - 1          # Mersenne prime, larger than any 61-bit base hash
MAX_HASH = (1 << 61) - 1
SEED = 480                     # fixed: signatures are reproducible across runs and processes

_TOKEN = re.compile(r"[a-z0-9]+")
_HEXISH = re.compile(r"^[0-9a-f]+$")
_DIGITS = re.compile(r"\d+")


def tokens(text, mask_numbers=False):
    """Lower-case alphanumeric tokens. With mask_numbers, every number (and hex id) becomes '0'."""
    toks = _TOKEN.findall(str(text).lower())
    if mask_numbers:
        toks = ["0" if _HEXISH.match(t) and any(c.isdigit() for c in t) else _DIGITS.sub("0", t)
                for t in toks]
    return toks


def shingles(text, k=SHINGLE_K, mask_numbers=False):
    """The set of word k-shingles; a text shorter than k words is one shingle."""
    toks = tokens(text, mask_numbers)
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def _base_hash(shingle):
    """A deterministic 61-bit hash (Python's hash() is salted per process, so it is not used)."""
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") & MAX_HASH


class MinHash:
    """NUM_PERM universal hash functions, drawn once from a seeded RNG."""

    def __init__(self, num_perm=NUM_PERM, seed=SEED):
        rng = random.Random(seed)
        self.num_perm = num_perm
        self.params = [(rng.randrange(1, PRIME), rng.randrange(0, PRIME)) for _ in range(num_perm)]

    def signature(self, shingle_set):
        """Tuple of NUM_PERM minima; the empty set gets all-MAX (similar only to itself)."""
        if not shingle_set:
            return (MAX_HASH,) * self.num_perm
        xs = [_base_hash(s) for s in shingle_set]
        return tuple(min((a * x + b) % PRIME for x in xs) for a, b in self.params)

    def signature_of(self, text, mask_numbers=False):
        return self.signature(shingles(text, mask_numbers=mask_numbers))


def similarity(sig_a, sig_b):
    """Estimated Jaccard similarity: the fraction of equal signature components."""
    return sum(x == y for x, y in zip(sig_a, sig_b)) / float(len(sig_a))


def jaccard(set_a, set_b):
    """Exact Jaccard, used only to measure the estimator in the report."""
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / float(len(set_a | set_b))


class LSHIndex:
    """Banded LSH over MinHash signatures: add(key, sig), then query(sig) -> [(key, est_jaccard)]."""

    def __init__(self, num_perm=NUM_PERM, bands=32):
        if num_perm % bands:
            raise ValueError("num_perm must be divisible by bands")
        self.bands, self.rows = bands, num_perm // bands
        self.buckets = [dict() for _ in range(bands)]
        self.signatures = {}

    def _band_keys(self, sig):
        r = self.rows
        return [tuple(sig[i * r:(i + 1) * r]) for i in range(self.bands)]

    def add(self, key, sig):
        self.signatures[key] = sig
        for band, band_key in zip(self.buckets, self._band_keys(sig)):
            band.setdefault(band_key, []).append(key)

    def candidates(self, sig):
        """Keys sharing at least one identical band with sig, in insertion order."""
        found = {}
        for band, band_key in zip(self.buckets, self._band_keys(sig)):
            for key in band.get(band_key, ()):
                found[key] = True
        return list(found)

    def query(self, sig, min_similarity=0.0):
        """Candidates re-ranked by estimated Jaccard, best first, at or above min_similarity."""
        scored = [(key, similarity(sig, self.signatures[key])) for key in self.candidates(sig)]
        return sorted((s for s in scored if s[1] >= min_similarity), key=lambda s: -s[1])

    def __len__(self):
        return len(self.signatures)
