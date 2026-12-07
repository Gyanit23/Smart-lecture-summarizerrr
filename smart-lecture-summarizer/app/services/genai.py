"""GenAI features: abstractive summary and exam-style question generation (MCQ + short answer)."""
import json
import re

from . import llm
from .llm import LLMError

SUMMARY_SYSTEM = (
    "You are a precise teaching assistant. You summarise lecture transcripts faithfully. "
    "Use only information that is in the transcript and never invent facts."
)
QUESTION_SYSTEM = (
    "You write exam questions from lecture transcripts. You use only facts stated in the lecture. "
    "You respond with valid JSON and nothing else."
)


def _word_chunks(text: str, size: int = 2500) -> list[str]:
    words = text.split()
    return [" ".join(words[i : i + size]) for i in range(0, len(words), size)]


def abstractive_summary(transcript: str, ratio: float = 0.3) -> str:
    n_words = len(transcript.split())
    target = max(60, min(400, int(n_words * ratio)))
    source = transcript
    if n_words > 4000:  # long lecture: summarise parts first (map-reduce), then combine
        parts = [
            llm.generate(
                SUMMARY_SYSTEM,
                f"Summarise this part of a lecture in about 150 words:\n\n{chunk}",
                max_tokens=500,
            )
            for chunk in _word_chunks(transcript)
        ]
        source = "\n\n".join(parts)
    return llm.generate(
        SUMMARY_SYSTEM,
        f"Summarise the following lecture in about {target} words as a short, coherent paragraph "
        f"(no bullet points, no introduction like 'This lecture').\n\nLecture:\n{source}",
        max_tokens=min(1200, target * 3),
    )


def _parse_json_array(raw: str) -> list:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end <= start:
        raise LLMError("The model did not return a JSON list of questions.")
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError("The model returned malformed JSON for the questions.") from exc
    return data if isinstance(data, list) else []


def llm_questions(transcript: str, n: int = 5) -> list[dict]:
    lecture = " ".join(transcript.split()[:6000])
    prompt = (
        f"Create exactly {n} questions from the lecture below: about half multiple-choice "
        "(4 options, exactly one correct) and the rest short-answer.\n"
        'Return ONLY a JSON array. Each item: {"type": "mcq" or "short", "question": "...", '
        '"options": ["...", "...", "...", "..."] (mcq only), "answer": "..."}.\n'
        'For mcq, "answer" is the correct option letter and text, e.g. "B) Round robin".\n\n'
        f"Lecture:\n{lecture}"
    )
    items = _parse_json_array(llm.generate(QUESTION_SYSTEM, prompt, max_tokens=1500, temperature=0.3))
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        question, answer = str(it.get("question", "")).strip(), str(it.get("answer", "")).strip()
        if not question or not answer:
            continue
        options = it.get("options")
        if str(it.get("type", "")).lower() == "mcq" and isinstance(options, list) and len(options) >= 2:
            opts = [re.sub(r"^[A-Da-d][).:]\s*", "", str(o).strip()) for o in options[:4]]
            lines = [f"{'ABCD'[i]}) {o}" for i, o in enumerate(opts)]
            if len(answer) <= 2 and answer[:1].upper() in "ABCD"[: len(opts)]:
                letter = answer[:1].upper()
                answer = f"{letter}) {opts['ABCD'.index(letter)]}"
            question, qtype = question + "\n" + "\n".join(lines), "mcq"
        else:
            qtype = "short"
        out.append({"question": question, "answer": answer, "qtype": qtype})
    if not out:
        raise LLMError("The model did not return any usable questions.")
    return out[:n]
