import pytest

from benchmark.metrics import keyword_recall, question_validity, rouge_l, rouge_n, wer


def test_wer():
    assert wer("the cat sat", "the cat sat") == 0
    assert wer("the cat sat", "the dog sat") == pytest.approx(1 / 3)
    assert wer("a b c d", "a b") == 0.5
    assert wer("", "") == 0


def test_rouge():
    assert rouge_n("a b c d", "a b c d", 1) == 1
    assert rouge_n("a b c d", "x y z", 1) == 0
    assert rouge_n("the cat sat", "the cat ran", 2) == pytest.approx(0.5)
    assert rouge_l("a b c d", "a c d") == pytest.approx(2 * 1 * 0.75 / 1.75)


def test_keyword_recall_and_validity():
    assert keyword_recall(["round robin", "quantum"], "Round robin uses a time slice") == 0.5
    assert question_validity([{"question": "What is a process here?", "answer": "x"}, {"question": "", "answer": ""}]) == 0.5
