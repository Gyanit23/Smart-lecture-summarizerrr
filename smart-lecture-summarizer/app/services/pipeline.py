from .question_generator import generate_questions
from .summarizer import summarize


def analyse(transcript: str, ratio: float = 0.3, n_questions: int = 5):
    """Run the NLP stage: returns (summary, list_of_question_dicts)."""
    return summarize(transcript, ratio=ratio), generate_questions(transcript, n=n_questions)


def analyse_mode(transcript: str, ratio: float = 0.3, n_questions: int = 5, mode: str = "extractive"):
    """mode='extractive' (offline) or 'llm' (GenAI, falls back per-part if the LLM fails).

    Returns (summary, questions, info) where info = {'method': ..., 'warnings': [...]}.
    """
    if mode != "llm":
        summary, questions = analyse(transcript, ratio, n_questions)
        return summary, questions, {"method": "extractive", "warnings": []}

    from . import genai
    from .llm import LLMError

    warnings, summary, questions = [], None, None
    try:
        summary = genai.abstractive_summary(transcript, ratio)
    except LLMError as exc:
        warnings.append(f"LLM summary failed, used extractive summary instead: {exc}")
    try:
        questions = genai.llm_questions(transcript, n_questions)
    except LLMError as exc:
        warnings.append(f"LLM questions failed, used rule-based questions instead: {exc}")
    fallback_summary, fallback_questions = (None, None)
    if summary is None or questions is None:
        fallback_summary, fallback_questions = analyse(transcript, ratio, n_questions)
    summary = summary or fallback_summary
    questions = questions or fallback_questions
    method = "llm" if not warnings else ("extractive" if len(warnings) == 2 else "mixed")
    return summary, questions, {"method": method, "warnings": warnings}
