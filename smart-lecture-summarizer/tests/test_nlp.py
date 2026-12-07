from app.services.nlp_utils import split_sentences
from app.services.question_generator import generate_questions
from app.services.summarizer import extract_keywords, summarize

TEXT = (
    "Photosynthesis is the process by which plants convert light energy into chemical energy. "
    "It takes place in the chloroplasts of green leaves. "
    "Chlorophyll is the green pigment that absorbs sunlight. "
    "The Calvin cycle uses ATP to turn carbon dioxide into glucose. "
    "Plants grow slowly in dim light because the light reactions slow down. "
    "Glucose is used as food and as a building material for growth. "
    "Oxygen is released into the atmosphere as a by product. "
    "This is why plants are important for life on Earth."
)


def test_sentence_split_handles_abbreviations():
    s = split_sentences("Use tools, e.g. a hammer. Then rest. Dr. Smith agrees!")
    assert s == ["Use tools, e.g. a hammer.", "Then rest.", "Dr. Smith agrees!"]


def test_sentence_split_unpunctuated_fallback():
    s = split_sentences(" ".join(["word"] * 100))
    assert len(s) > 1


def test_summary_is_shorter_and_ordered():
    summary = summarize(TEXT, ratio=0.4)
    sents = split_sentences(summary)
    assert 2 <= len(sents) < len(split_sentences(TEXT))
    positions = [TEXT.index(x) for x in sents]
    assert positions == sorted(positions)


def test_short_text_returned_whole():
    assert summarize("One sentence only.") == "One sentence only."


def test_keywords():
    assert extract_keywords(split_sentences(TEXT), 5)


def test_questions_are_well_formed():
    qs = generate_questions(TEXT, n=5)
    assert 1 <= len(qs) <= 5
    for q in qs:
        assert q["question"].strip() and q["answer"].strip()
        assert q["qtype"] in {"definition", "fill_blank", "reason", "explain"}
    assert len({q["question"] for q in qs}) == len(qs)
