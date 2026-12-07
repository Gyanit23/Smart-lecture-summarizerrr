"""Evaluation metrics implemented from scratch: WER, ROUGE-1/2/L, keyword recall, question quality."""
import re
from collections import Counter


def tokens(text: str) -> list[str]:
    text = (text or "").lower().replace("\u2019", "'")
    return re.sub(r"[^a-z0-9'\s]", " ", text).split()


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate = (substitutions + deletions + insertions) / reference words."""
    ref, hyp = tokens(reference), tokens(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, hw in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = cur
    return prev[-1] / len(ref)


def _f1(overlap: int, ref_total: int, hyp_total: int) -> float:
    if not overlap or not ref_total or not hyp_total:
        return 0.0
    p, r = overlap / hyp_total, overlap / ref_total
    return 2 * p * r / (p + r)


def rouge_n(reference: str, hypothesis: str, n: int = 1) -> float:
    ref, hyp = tokens(reference), tokens(hypothesis)
    rg = Counter(zip(*[ref[i:] for i in range(n)]))
    hg = Counter(zip(*[hyp[i:] for i in range(n)]))
    return _f1(sum((rg & hg).values()), sum(rg.values()), sum(hg.values()))


def _lcs(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(reference: str, hypothesis: str) -> float:
    ref, hyp = tokens(reference), tokens(hypothesis)
    return _f1(_lcs(ref, hyp), len(ref), len(hyp))


def keyword_recall(keywords: list[str], text: str) -> float:
    """Share of expected key terms that appear (as whole words/phrases) in the text."""
    if not keywords:
        return 0.0
    haystack = f" {' '.join(tokens(text))} "
    hits = sum(1 for k in keywords if f" {' '.join(tokens(k))} " in haystack)
    return hits / len(keywords)


def question_validity(questions: list[dict]) -> float:
    """Share of questions that are well formed (non-empty question and answer, >= 4 words)."""
    if not questions:
        return 0.0
    ok = sum(
        1
        for q in questions
        if q.get("question", "").strip()
        and q.get("answer", "").strip()
        and len(q["question"].split()) >= 4
    )
    return ok / len(questions)
