"""Extractive summarisation: TF-IDF + TextRank + position prior, plus keyword extraction."""
import os
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .nlp_utils import content_words, split_sentences


def _minmax(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    rng = v.max() - v.min()
    return (v - v.min()) / rng if rng > 0 else np.full_like(v, 0.5)


def textrank(sim: np.ndarray, d: float = 0.85, iters: int = 100, tol: float = 1e-6) -> np.ndarray:
    n = len(sim)
    row = sim.sum(axis=1)
    trans = np.divide(sim, row[:, None], out=np.zeros_like(sim), where=row[:, None] > 0)
    rank = np.full(n, 1.0 / n)
    for _ in range(iters):
        new = (1 - d) / n + d * trans.T @ rank
        done = np.abs(new - rank).sum() < tol
        rank = new
        if done:
            break
    return rank


FEATURE_NAMES = ["textrank", "tfidf", "position", "length"]
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "ranker.joblib"
_learned = {"model": None, "tried": False}


def sentence_features(sentences: list[str]) -> np.ndarray:
    """n x 4 matrix: TextRank centrality, TF-IDF weight, position prior, length (all in 0..1)."""
    n = len(sentences)
    if n == 0:
        return np.zeros((0, len(FEATURE_NAMES)))
    length = np.array([min(len(s.split()), 40) / 40 for s in sentences])
    pos = np.array([1.0 / (1.0 + 0.15 * i) for i in range(n)])
    try:
        vec = TfidfVectorizer(tokenizer=content_words, token_pattern=None, lowercase=False)
        X = vec.fit_transform(sentences)
    except ValueError:  # empty vocabulary
        return np.column_stack([np.zeros(n), np.zeros(n), pos, length])
    sim = (X @ X.T).toarray()  # rows are L2-normalised -> cosine similarity
    np.fill_diagonal(sim, 0.0)
    tr = _minmax(textrank(sim))
    kw = _minmax(np.asarray(X.sum(axis=1)).ravel())
    return np.column_stack([tr, kw, pos, length])


def _learned_model():
    """Trained sentence-importance model (python -m benchmark.train_ranker), used if SUMMARIZER=learned."""
    if os.getenv("SUMMARIZER", "heuristic").lower() != "learned":
        return None
    if not _learned["tried"]:
        _learned["tried"] = True
        if MODEL_PATH.exists():
            import joblib

            _learned["model"] = joblib.load(MODEL_PATH)
    return _learned["model"]


def score_sentences(sentences: list[str]) -> np.ndarray:
    n = len(sentences)
    if n == 0:
        return np.array([])
    feats = sentence_features(sentences)
    model = _learned_model()
    if model is not None:
        return model.predict_proba(feats)[:, 1]
    tr, kw, pos = feats[:, 0], feats[:, 1], feats[:, 2]
    score = 0.6 * tr + 0.25 * kw + 0.15 * pos  # hand-tuned weights (the "heuristic" baseline)
    lengths = np.array([len(s.split()) for s in sentences])
    score[lengths < 5] *= 0.4  # very short fragments make poor summary sentences
    return score


def summarize(text: str, ratio: float = 0.3, min_sentences: int = 2, max_sentences: int = 10) -> str:
    sentences = split_sentences(text)
    n = len(sentences)
    if n <= min_sentences:
        return " ".join(sentences)
    k = max(min_sentences, min(max_sentences, round(n * ratio)))
    k = min(k, n)
    scores = score_sentences(sentences)
    top = sorted(np.argsort(scores)[::-1][:k])  # keep original lecture order
    return " ".join(sentences[i] for i in top)


def extract_keywords(sentences: list[str], top_n: int = 10) -> list[str]:
    """Top unigram/bigram key terms ranked by summed TF-IDF weight (no overlapping terms)."""
    try:
        vec = TfidfVectorizer(
            tokenizer=content_words, token_pattern=None, lowercase=False, ngram_range=(1, 2)
        )
        X = vec.fit_transform(sentences)
    except ValueError:
        return []
    terms = vec.get_feature_names_out()
    weight = np.asarray(X.sum(axis=0)).ravel()
    df = np.asarray((X > 0).sum(axis=0)).ravel()
    haystack = " ".join(" ".join(re.findall(r"[a-z0-9\-']+", s.lower())) for s in sentences)
    scored = []
    for t, w, d in zip(terms, weight, df):
        if " " in t:
            # real phrases only: must occur literally in the text and in 2+ sentences
            if d < 2 or f" {t} " not in f" {haystack} ":
                continue
            w *= 2.2
        elif len(t) < 5:  # drop very short / generic single words ("key", "data")
            continue
        scored.append((w, t))
    scored.sort(reverse=True)
    chosen, used = [], set()
    for _, term in scored:
        toks = set(term.split())
        if toks & used:
            continue
        chosen.append(term)
        used |= toks
        if len(chosen) >= top_n:
            break
    return chosen
