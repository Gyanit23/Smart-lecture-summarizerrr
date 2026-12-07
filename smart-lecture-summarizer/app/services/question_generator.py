"""Rule-based question generation from the most important sentences of a lecture."""
import re

from .nlp_utils import lcfirst, split_sentences
from .summarizer import extract_keywords, score_sentences

_DEF_RE = re.compile(
    r"^(?P<subj>[A-Za-z][A-Za-z0-9\- ]{1,50}?)\s+"
    r"(?P<verb>is defined as|is known as|can be defined as|refers to|is|are|means)\s+"
    r"(?P<rest>.{10,})$",
    re.IGNORECASE,
)
_BAD_SUBJECT_START = {
    "it", "this", "that", "there", "he", "she", "they", "which", "these", "those", "such",
    "here", "we", "you", "i", "what", "who", "its", "their", "one", "another", "each",
    "if", "when", "while", "since", "because", "although", "however", "but", "and", "so", "as",
    "after", "before", "unless", "once", "during", "in", "on", "at", "for", "with", "then",
    "therefore", "thus", "also", "for", "while", "whenever", "where", "how", "why",
}
_BAD_REST_START = {
    "in", "on", "at", "when", "if", "to", "for", "by", "with", "from", "not", "also", "called",
    "only", "very", "more", "less", "often", "usually", "then", "because", "important",
}
_REASON_RE = re.compile(r"^(?P<a>.{15,}?),?\s+because\s+(?P<b>.{10,}?)[.!?]?$", re.IGNORECASE)


def _definition(sentence: str):
    m = _DEF_RE.match(sentence.strip())
    if not m:
        return None
    subj, verb, rest = m.group("subj").strip(), m.group("verb").lower(), m.group("rest")
    words = subj.split()
    if not 1 <= len(words) <= 5 or words[0].lower() in _BAD_SUBJECT_START:
        return None
    first_rest = rest.split()[0].lower().strip(",")
    if first_rest in _BAD_REST_START or first_rest.endswith("ly"):
        return None
    if words[0].lower() in {"the", "a", "an"}:
        subj = lcfirst(subj)
    aux = "are" if verb == "are" else "is"
    return {"question": f"What {aux} {subj}?", "answer": sentence, "qtype": "definition"}


def _reason(sentence: str):
    m = _REASON_RE.match(sentence.strip())
    if not m:
        return None
    clause = lcfirst(m.group("a").strip().rstrip(","))
    return {
        "question": f"According to the lecture, what is the reason that {clause}?",
        "answer": sentence,
        "qtype": "reason",
    }


def _fill_blank(sentence: str, keywords: list[str]):
    n_words = len(sentence.split())
    if not 8 <= n_words <= 35:
        return None
    for kw in keywords:
        pattern = re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
        m = pattern.search(sentence)
        if m:
            blanked = sentence[: m.start()] + "_______" + sentence[m.end():]
            return {
                "question": f"Fill in the blank: {blanked}",
                "answer": m.group(0),
                "qtype": "fill_blank",
            }
    return None


def generate_questions(text: str, n: int = 5) -> list[dict]:
    sentences = split_sentences(text)
    if not sentences:
        return []
    keywords = extract_keywords(sentences, top_n=15)
    scores = score_sentences(sentences)
    ranked = sorted(range(len(sentences)), key=lambda i: -scores[i])

    pools: dict[str, list[tuple[object, dict]]] = {
        "definition": [], "fill_blank": [], "reason": [], "explain": []
    }
    for i in ranked:
        s = sentences[i]
        for kind, fn in (("definition", _definition), ("reason", _reason)):
            q = fn(s)
            if q:
                pools[kind].append((i, q))
        q = _fill_blank(s, keywords)
        if q:
            pools["fill_blank"].append((i, q))
    for kw in keywords:
        pat = re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
        hits = [i for i in ranked if pat.search(sentences[i])]
        if hits:
            pools["explain"].append(
                (
                    f"kw:{kw}",
                    {
                        "question": f"Explain the significance of '{kw}' as discussed in the lecture.",
                        "answer": sentences[hits[0]],
                        "qtype": "explain",
                    },
                )
            )

    order = ["definition", "fill_blank", "reason", "explain"]
    result: list[dict] = []
    seen_text: set[str] = set()
    used_keys: set[object] = set()

    for strict in (True, False):  # pass 1: never reuse a source sentence; pass 2: allow reuse
        progress = True
        while len(result) < n and progress:
            progress = False
            for kind in order:
                pool = pools[kind]
                while pool:
                    key, q = pool.pop(0)
                    if q["question"] in seen_text or (strict and key in used_keys):
                        continue
                    result.append(q)
                    seen_text.add(q["question"])
                    used_keys.add(key)
                    progress = True
                    break
                if len(result) >= n:
                    break
        if len(result) >= n:
            break

    if not result and sentences:
        result.append(
            {
                "question": "Summarize the main idea of this lecture.",
                "answer": sentences[0],
                "qtype": "explain",
            }
        )
    return result[:n]
