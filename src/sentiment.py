"""VADER sentiment scoring, serial or across worker processes."""
from __future__ import annotations

from multiprocessing import Pool
from typing import Sequence

import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer: SentimentIntensityAnalyzer | None = None


def _get_analyzer() -> SentimentIntensityAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = SentimentIntensityAnalyzer()
    return _analyzer


def score_chunk(texts: Sequence[str]) -> list[float]:
    """Return the VADER compound score (-1..1) for each text."""
    a = _get_analyzer()
    return [a.polarity_scores(t)["compound"] for t in texts]


def chunked(items: Sequence[str], n_chunks: int) -> list[Sequence[str]]:
    """Split items into n_chunks contiguous, near-equal chunks (order kept)."""
    bounds = np.linspace(0, len(items), n_chunks + 1, dtype=int)
    return [items[bounds[i]:bounds[i + 1]] for i in range(n_chunks)]


def score_texts(texts: Sequence[str], workers: int = 1, chunks_per_worker: int = 4) -> np.ndarray:
    """Score texts with `workers` processes. Output order matches input order."""
    texts = list(texts)
    if workers <= 1:
        return np.asarray(score_chunk(texts), dtype=float)
    parts = chunked(texts, workers * chunks_per_worker)
    with Pool(processes=workers, initializer=_get_analyzer) as pool:
        results = pool.map(score_chunk, parts)
    return np.asarray([s for part in results for s in part], dtype=float)
