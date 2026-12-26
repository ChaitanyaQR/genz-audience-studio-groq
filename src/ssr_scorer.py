"""Semantic Similarity Rating (SSR) scorer — ZERO OpenAI API required!

Supports:
- `SSR_BACKEND=local`: Local `sentence-transformers` (`all-MiniLM-L6-v2`, free CPU/GPU embeddings).
- `SSR_BACKEND=lexical`: Zero-dependency deterministic keyword/anchor scorer.
- `SSR_BACKEND=auto` (default): Uses `all-MiniLM-L6-v2` if `sentence-transformers` is installed,
  otherwise falls back gracefully to `lexical` so the app runs immediately with Groq alone.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Literal

import numpy as np

RATING_ANCHORS_5 = [
    "Strongly dislike it and would definitely not buy, click, or consider this concept.",
    "Somewhat negative; skeptical of value or relevance and unlikely to try it.",
    "Neutral and indifferent; mildly interesting but I probably would not act either way.",
    "Somewhat positive; appeals to my preferences and I would likely consider trying it.",
    "Strongly love it; very appealing, fits my lifestyle well, and I would definitely buy it.",
]

SENTIMENT_ANCHORS: dict[str, str] = {
    "negative": "Negative reaction: disappointed, overpriced, irrelevant, skeptical, would avoid or ignore.",
    "neutral": "Neutral reaction: mixed feelings, indifferent, unsure, depends on details, neither good nor bad.",
    "positive": "Positive reaction: excited, appealing, useful, good value, authentic, definitely interested.",
}

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "would", "from", "have", "about",
    "like", "just", "very", "really", "more", "some", "into", "could", "also", "been",
    "your", "they", "them", "their", "what", "when", "where", "which", "will", "not",
    "but", "are", "was", "were", "its", "it's", "i'm", "don't", "feel", "feels", "think",
    "concept", "product", "looks", "look", "maybe", "good", "okay", "nice", "make",
    "being", "over", "than", "much", "even", "here", "there", "only", "still", "because",
    "persona", "gen", "something", "actually", "probably", "definitely", "household",
    "profile", "segment", "shopping", "year",
}

_POS_WORDS = {
    "love", "like", "great", "awesome", "appealing", "cool", "fresh", "authentic", "worth",
    "affordable", "clean", "sleek", "buy", "try", "excited", "practical", "smart", "quality",
    "sustainable", "stylish", "useful", "convenient", "value", "standout", "favorite", "definitely",
    "yes", "interested", "solid", "impressed", "obsessed", "minimalist", "eco", "fair",
}
_NEG_WORDS = {
    "hate", "dislike", "expensive", "overpriced", "gimmicky", "generic", "boring", "fake",
    "skeptical", "pass", "skip", "unlikely", "never", "cheap", "cluttered", "confusing",
    "irrelevant", "gimmick", "avoid", "meh", "weak", "bad", "risky", "hesitant", "pushy",
    "crowded", "dated", "weird", "annoying", "unnecessary", "hard",
}


def cosine_similarities(vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64)
    m = np.asarray(matrix, dtype=np.float64)
    v_norm = np.linalg.norm(v)
    m_norms = np.linalg.norm(m, axis=1)
    denom = np.where((v_norm * m_norms) == 0.0, 1e-12, v_norm * m_norms)
    return (m @ v) / denom


def similarity_to_pmf(sims: np.ndarray, temperature: float = 0.08) -> list[float]:
    arr = np.asarray(sims, dtype=np.float64)
    shifted = (arr - np.max(arr)) / max(temperature, 1e-4)
    exp_vals = np.exp(shifted)
    pmf = exp_vals / np.sum(exp_vals)
    rounded = [round(float(x), 4) for x in pmf]
    diff = round(1.0 - sum(rounded), 4)
    max_idx = int(np.argmax(rounded))
    rounded[max_idx] = round(rounded[max_idx] + diff, 4)
    return rounded


def expected_score_from_pmf(pmf: list[float], scale_min: int = 1, scale_max: int = 5) -> float:
    bins = np.linspace(scale_min, scale_max, num=len(pmf))
    return round(float(np.dot(bins, np.asarray(pmf, dtype=np.float64))), 2)


def offline_lexical_rating(text: str, scale_min: int = 1, scale_max: int = 5) -> tuple[float, list[float]]:
    """Deterministic lexical scorer ($0 cost, zero downloads)."""
    tokens = re.findall(r"[a-z']+", text.lower())
    pos = sum(1 for t in tokens if t in _POS_WORDS)
    neg = sum(1 for t in tokens if t in _NEG_WORDS)
    raw = pos - neg
    center = float(np.clip(3.0 + raw * 0.55, scale_min, scale_max))
    bins = np.linspace(scale_min, scale_max, num=5)
    weights = np.exp(-0.5 * ((bins - center) / 0.85) ** 2)
    pmf = (weights / np.sum(weights)).tolist()
    rounded = [round(x, 4) for x in pmf]
    rounded[int(np.argmax(rounded))] = round(rounded[int(np.argmax(rounded))] + (1.0 - sum(rounded)), 4)
    return expected_score_from_pmf(rounded, scale_min, scale_max), rounded


def offline_lexical_sentiment(text: str) -> tuple[Literal["positive", "neutral", "negative"], dict[str, float]]:
    """Deterministic sentiment classifier ($0 cost, zero downloads)."""
    tokens = re.findall(r"[a-z']+", text.lower())
    pos = sum(1 for t in tokens if t in _POS_WORDS)
    neg = sum(1 for t in tokens if t in _NEG_WORDS)
    logits = np.array([neg * 0.9 + 0.3, 0.9, pos * 0.9 + 0.3], dtype=np.float64)
    pmf = np.exp(logits - np.max(logits))
    pmf = pmf / np.sum(pmf)
    scores = {
        "negative": round(float(pmf[0]), 4),
        "neutral": round(float(pmf[1]), 4),
        "positive": round(float(pmf[2]), 4),
    }
    label = max(scores.items(), key=lambda kv: kv[1])[0]
    return label, scores  # type: ignore[return-value]


def detect_ssr_backend(requested: str = "auto") -> str:
    req = requested.strip().lower()
    if req == "lexical":
        return "lexical"
    try:
        import sentence_transformers  # noqa: F401
        return "local-minilm"
    except Exception:
        if req == "local":
            raise RuntimeError(
                "SSR_BACKEND=local requires sentence-transformers. "
                "Install it with: pip install sentence-transformers==6.3.0"
            )
        return "lexical"


class SSRScorer:
    """Zero-API local SSR scorer using all-MiniLM-L6-v2 (or lexical fallback)."""

    def __init__(self, backend: str = "auto", model_name: str = "all-MiniLM-L6-v2"):
        self.backend = detect_ssr_backend(backend)
        self.model_name = model_name
        self._model = None
        self._rating_anchor_vecs: np.ndarray | None = None
        self._sentiment_anchor_vecs: np.ndarray | None = None
        self._sentiment_keys = ["negative", "neutral", "positive"]

    def _ensure_local_model(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_name)
        self._rating_anchor_vecs = np.asarray(
            self._model.encode(RATING_ANCHORS_5, normalize_embeddings=True),
            dtype=np.float64,
        )
        s_texts = [SENTIMENT_ANCHORS[k] for k in self._sentiment_keys]
        self._sentiment_anchor_vecs = np.asarray(
            self._model.encode(s_texts, normalize_embeddings=True),
            dtype=np.float64,
        )

    def score_rating_batch(
        self,
        texts: list[str],
        scale_min: int = 1,
        scale_max: int = 5,
        temperature: float = 0.08,
    ) -> tuple[list[tuple[float, list[float]]], float]:
        if not texts:
            return [], 0.0
        if self.backend == "lexical":
            return [offline_lexical_rating(t, scale_min, scale_max) for t in texts], 0.0

        self._ensure_local_model()
        assert self._model is not None and self._rating_anchor_vecs is not None
        resp_vecs = np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float64)
        out: list[tuple[float, list[float]]] = []
        for vec in resp_vecs:
            sims = cosine_similarities(vec, self._rating_anchor_vecs)
            pmf = similarity_to_pmf(sims, temperature=temperature)
            out.append((expected_score_from_pmf(pmf, scale_min, scale_max), pmf))
        return out, 0.0  # Local embeddings = $0 API cost

    def score_sentiment_batch(
        self,
        texts: list[str],
        temperature: float = 0.08,
    ) -> tuple[list[tuple[Literal["positive", "neutral", "negative"], dict[str, float]]], float]:
        if not texts:
            return [], 0.0
        if self.backend == "lexical":
            return [offline_lexical_sentiment(t) for t in texts], 0.0

        self._ensure_local_model()
        assert self._model is not None and self._sentiment_anchor_vecs is not None
        resp_vecs = np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float64)
        out: list[tuple[Literal["positive", "neutral", "negative"], dict[str, float]]] = []
        for vec in resp_vecs:
            sims = cosine_similarities(vec, self._sentiment_anchor_vecs)
            pmf = similarity_to_pmf(sims, temperature=temperature)
            scores = {k: pmf[i] for i, k in enumerate(self._sentiment_keys)}
            label = self._sentiment_keys[int(np.argmax(pmf))]
            out.append((label, scores))  # type: ignore[arg-type]
        return out, 0.0


def extract_top_themes(texts: list[str], top_k: int = 6) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    for t in texts:
        words = set(re.findall(r"[a-z]{4,}", t.lower()))
        for w in words:
            if w not in _STOPWORDS:
                counts[w] += 1
    return [{"theme": word, "count": cnt} for word, cnt in counts.most_common(top_k)]
