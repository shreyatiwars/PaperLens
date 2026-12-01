"""Okapi BM25 keyword search, in plain Python (inverted index, no dependencies).

score(q, d) = sum over query terms t of
    idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))

- idf rewards rare terms ("MARG-S", "3.7") over common ones ("model").
- k1 saturates term frequency: the 10th occurrence adds far less than the 2nd.
- b normalizes for document length so long chunks don't win by size alone.

Why have it next to embeddings: dense vectors capture meaning but blur exact tokens
(numbers, acronyms, model names), which is exactly where keyword matching is strong.
"""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence

# Keeps "gpt-4", "3.7", "marg-s" together; compounds also emit their parts below.
_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "we",
        "our",
        "you",
        "your",
        "can",
    ]
)


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for token in _TOKEN.findall(text.lower()):
        if token in STOPWORDS:
            continue
        tokens.append(token)
        if "-" in token:  # "marg-s" also matches a query for "marg"
            tokens.extend(p for p in token.split("-") if len(p) > 1 and p not in STOPWORDS)
    return tokens


class BM25Index:
    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.n_docs = len(documents)
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)  # term -> [(doc, tf)]
        for doc_id, text in enumerate(documents):
            counts = Counter(tokenize(text))
            self.doc_len.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term].append((doc_id, tf))
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0

    def idf(self, term: str) -> float:
        df = len(self.postings.get(term, ()))
        # The "+1" variant (as in Lucene) keeps idf positive even for very common terms.
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> dict[int, float]:
        """Score only documents containing at least one query term (sparse)."""
        out: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf(term)
            for doc_id, tf in self.postings.get(term, ()):
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / self.avgdl)
                out[doc_id] += idf * tf * (self.k1 + 1) / (tf + norm)
        return out

    def top_k(
        self, query: str, k: int, allowed: Iterable[int] | None = None
    ) -> list[tuple[int, float]]:
        scores = self.scores(query)
        if allowed is not None:
            allowed = set(allowed)
            scores = {d: s for d, s in scores.items() if d in allowed}
        return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:k]
