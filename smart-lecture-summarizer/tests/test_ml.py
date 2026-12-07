import numpy as np

from app.services import summarizer
from app.services.summarizer import FEATURE_NAMES, sentence_features, summarize
from benchmark import train_ranker

TEXT = (
    "Round robin gives each process a fixed time slice called a quantum. "
    "Round robin is fair because every process gets the processor regularly. "
    "Priority scheduling runs the process with the highest priority first. "
    "Aging increases the priority of waiting processes to prevent starvation. "
    "A context switch happens whenever the processor moves from one process to another."
)


def test_features_shape_and_range():
    from app.services.nlp_utils import split_sentences

    f = sentence_features(split_sentences(TEXT))
    assert f.shape == (5, len(FEATURE_NAMES)) and f.min() >= 0 and f.max() <= 1


def test_train_ranker_experiment(tmp_path):
    out = train_ranker.run(save_path=tmp_path / "ranker.joblib")
    assert (tmp_path / "ranker.joblib").exists()
    assert set(out["average"]) == {"learned", "heuristic", "lead-k"}
    assert all(0 <= a["rouge1"] <= 1 for a in out["average"].values())
    assert set(out["coefficients"]) == set(FEATURE_NAMES)


def test_summarizer_can_use_learned_model(tmp_path, monkeypatch):
    path = tmp_path / "ranker.joblib"
    train_ranker.run(save_path=path)
    monkeypatch.setattr(summarizer, "MODEL_PATH", path)
    monkeypatch.setattr(summarizer, "_learned", {"model": None, "tried": False})
    monkeypatch.setenv("SUMMARIZER", "learned")
    assert summarize(TEXT, ratio=0.4)
    assert summarizer._learned["model"] is not None
