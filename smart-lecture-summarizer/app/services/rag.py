"""RAG: answer questions about a lecture using only retrieved transcript chunks.

retrieve  -> chunk the transcript, embed (MiniLM if installed, else TF-IDF), cosine-similarity top-k
generate  -> LLM answers ONLY from those chunks and cites them as [1], [2] (extractive fallback offline)
verify    -> faithfulness score: how much of the answer is supported by the retrieved text
"""
import logging
import os
import re
import threading

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import llm
from .nlp_utils import content_words, split_sentences

log = logging.getLogger(__name__)
NOT_FOUND = "I couldn't find this in the lecture."
RAG_SYSTEM = (
    "You answer questions about a lecture using ONLY the numbered excerpts provided. "
    "If the excerpts do not contain the answer, reply exactly: I couldn't find this in the lecture. "
    "Be concise (1-4 sentences) and cite the excerpts you used like [1] or [2]."
)

_lock = threading.Lock()
_model = None
_model_failed = False
_cache: dict[int, np.ndarray] = {}


def chunk_transcript(transcript: str, max_words: int = 110, overlap_sentences: int = 1) -> list[str]:
    chunks, cur, count = [], [], 0
    for s in split_sentences(transcript):
        w = len(s.split())
        if cur and count + w > max_words:
            chunks.append(" ".join(cur))
            cur = cur[-overlap_sentences:] if overlap_sentences else []
            count = sum(len(x.split()) for x in cur)
        cur.append(s)
        count += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def _load_minilm():
    global _model, _model_failed
    with _lock:
        if _model is None and not _model_failed:
            try:
                from sentence_transformers import SentenceTransformer

                _model = SentenceTransformer(
                    os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
                )
            except Exception as exc:  # not installed / model not downloadable
                log.warning("MiniLM embeddings unavailable (%s); using TF-IDF retrieval.", exc)
                _model_failed = True
        return _model


def retrieve(question: str, chunks: list[str], top_k: int = 4):
    """Return ([(chunk_index, score), ...] best first, backend_name)."""
    model = None if os.getenv("EMBEDDINGS", "auto").lower() == "tfidf" else _load_minilm()
    if model is not None:
        key = hash("\n".join(chunks))
        if key not in _cache:
            if len(_cache) > 50:
                _cache.clear()
            _cache[key] = model.encode(chunks, normalize_embeddings=True)
        q = model.encode([question], normalize_embeddings=True)[0]
        scores, backend = _cache[key] @ q, "minilm"
    else:
        backend = "tfidf"
        try:
            vec = TfidfVectorizer(tokenizer=content_words, token_pattern=None, lowercase=False)
            X = vec.fit_transform(chunks)
            scores = (X @ vec.transform([question]).T).toarray().ravel()
        except ValueError:
            scores = np.zeros(len(chunks))
    order = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in order], backend


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def support_score(answer: str, context: str) -> float:
    """Share of answer sentences whose content words (>=70%) appear in the context. 1.0 = fully grounded."""
    ctx = {_stem(w) for w in content_words(context)}
    clean = re.sub(r"\[\d+\]", " ", answer)
    sentences = [s for s in split_sentences(clean) if content_words(s)]
    if not sentences:
        return 0.0
    ok = 0
    for s in sentences:
        words = [_stem(w) for w in content_words(s)]
        if sum(w in ctx for w in words) / len(words) >= 0.7:
            ok += 1
    return ok / len(sentences)


def _extractive_answer(question: str, sources: list[dict]) -> str:
    q_words = {_stem(w) for w in content_words(question)}
    sentences = [s for src in sources[:2] for s in split_sentences(src["text"])]
    scored = []
    for i, s in enumerate(sentences):
        words = {_stem(w) for w in content_words(s)}
        scored.append((len(words & q_words) / (len(words) ** 0.5 or 1), i))
    best = sorted(sorted(scored, reverse=True)[:2], key=lambda x: x[1])
    picked = [sentences[i] for sc, i in best if sc > 0] or sentences[:1]
    return " ".join(dict.fromkeys(picked))


def answer_question(transcript: str, question: str, top_k: int = 4) -> dict:
    chunks = chunk_transcript(transcript)
    if not chunks:
        raise ValueError("This lecture has no text to search.")
    hits, backend = retrieve(question, chunks, top_k)
    sources = [
        {"n": i + 1, "chunk": idx, "text": chunks[idx], "score": round(score, 4)}
        for i, (idx, score) in enumerate(hits)
    ]
    result = {"retrieval": backend, "sources": sources, "warning": None}
    min_score = float(os.getenv("RAG_MIN_SCORE", 0.25 if backend == "minilm" else 0.05))
    if not hits or hits[0][1] < min_score:
        return {**result, "answer": NOT_FOUND, "method": "none", "faithfulness": None, "grounded": None}

    context = "\n\n".join(f"[{s['n']}] {s['text']}" for s in sources)
    answer, method = None, "extractive"
    if llm.is_enabled():
        try:
            answer = llm.generate(
                RAG_SYSTEM,
                f"Lecture excerpts:\n{context}\n\nQuestion: {question}",
                max_tokens=500,
                temperature=0.1,
            )
            method = "llm"
        except llm.LLMError as exc:
            result["warning"] = f"LLM failed, showing extractive answer instead: {exc}"
    if answer is None:
        answer = _extractive_answer(question, sources)
    if answer.strip().startswith("I couldn't find this"):
        return {**result, "answer": NOT_FOUND, "method": method, "faithfulness": None, "grounded": None}

    faith = round(support_score(answer, context), 3)
    return {**result, "answer": answer, "method": method, "faithfulness": faith, "grounded": faith >= 0.6}
