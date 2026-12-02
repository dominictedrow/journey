"""The SVM's closed n-gram vocab (component doc 08 §4.1).

Word 1-3-grams, the chi² top ``top_k`` against the label, picked on the training fold only. A full
1-3-gram dictionary of the 8-K corpus doesn't fit in RAM, so chi² runs on ``2**hash_bits`` hashed
columns. Each chosen column is then named by its most frequent n-gram in the fit texts (a hash
collision keeps only that one). Text outside the vocab never becomes a feature. TF-IDF weights
(idf from the fit texts) are stored with the vocab as a model artifact.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.feature_selection import chi2

from qt.common.config import NgramCfg

FILE = "vocab.json"


@dataclass(frozen=True)
class Vocab:
    terms: list[str]
    idf: np.ndarray
    ngram: tuple[int, int]

    def transform(self, texts):
        """Sparse (n, len(terms)) float32 TF-IDF over the closed vocab."""
        v = TfidfVectorizer(ngram_range=self.ngram, vocabulary=self.terms, dtype=np.float32)
        v.idf_ = self.idf
        return v.transform(texts)

    def save(self, d: Path) -> None:
        j = {"terms": self.terms, "idf": self.idf.tolist(), "ngram": list(self.ngram)}
        (d / FILE).write_text(json.dumps(j), encoding="utf-8")

    @classmethod
    def load(cls, d: Path) -> Vocab:
        j = json.loads((d / FILE).read_text(encoding="utf-8"))
        return cls(j["terms"], np.asarray(j["idf"]), tuple(j["ngram"]))


def build(texts: list[str], y: np.ndarray, cfg: NgramCfg) -> Vocab:
    """Pick the vocab from the fit rows (``texts``, 0/1 ``y``) only."""
    rng = (cfg.n[0], cfg.n[1])
    n = 2**cfg.hash_bits
    hv = HashingVectorizer(ngram_range=rng, n_features=n, alternate_sign=False, norm=None)
    score = np.nan_to_num(chi2(hv.transform(texts), np.asarray(y))[0])
    top = np.argsort(-score, kind="stable")[: cfg.top_k]
    chosen = set(top[score[top] > 0].tolist())
    # name each chosen column: hash every n-gram on its own, same function as hv
    one = HashingVectorizer(analyzer=lambda g: [g], n_features=n, alternate_sign=False, norm=None)
    grams_of = hv.build_analyzer()
    seen: dict[int, Counter] = defaultdict(Counter)
    for t in texts:
        grams = grams_of(t)
        if grams:
            for g, c in zip(grams, one.transform(grams).indices, strict=True):
                if c in chosen:
                    seen[c][g] += 1
    terms = sorted({min(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0] for cnt in seen.values()})
    if not terms:
        raise ValueError("no n-gram separates the labels: the vocab would be empty")
    idf = TfidfVectorizer(ngram_range=rng, vocabulary=terms).fit(texts).idf_
    return Vocab(terms, idf, rng)
