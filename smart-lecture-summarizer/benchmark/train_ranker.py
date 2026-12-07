"""Train and evaluate a supervised sentence-importance model (real ML, scikit-learn).

    python -m benchmark.train_ranker

Idea: every sentence of a lecture gets 4 features (TextRank, TF-IDF weight, position, length). A sentence is
labelled "important" if it overlaps most with the human reference summary in benchmark/samples.json.
A LogisticRegression learns to predict that label. Evaluation is leave-one-lecture-out cross-validation
(train on 3 lectures, test on the 4th), compared with two baselines: the hand-tuned heuristic and "lead-k"
(first k sentences). To use the model in the app: set SUMMARIZER=learned in .env.

NOTE: the bundled dataset has only 4 lectures, so treat the numbers as a demo of the method. Add more lectures
(text + reference_summary + keywords) to samples.json and re-run for a meaningful experiment.
"""
import json
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from app.services.nlp_utils import content_words, split_sentences
from app.services.summarizer import FEATURE_NAMES, MODEL_PATH, score_sentences, sentence_features
from benchmark.metrics import rouge_l, rouge_n

SAMPLES = Path(__file__).resolve().parent / "samples.json"
RATIO = 0.3


def build(sample: dict):
    sents = split_sentences(sample["text"])
    feats = sentence_features(sents)
    ref = set(content_words(sample["reference_summary"]))
    overlap = np.array(
        [len(set(content_words(s)) & ref) / max(1, len(set(content_words(s)))) for s in sents]
    )
    k = max(2, round(len(sents) * RATIO))
    labels = np.zeros(len(sents), dtype=int)
    labels[np.argsort(overlap)[::-1][:k]] = 1
    return sents, feats, labels


def _summary(sents: list[str], scores: np.ndarray) -> str:
    k = max(2, min(10, round(len(sents) * RATIO)))
    return " ".join(sents[i] for i in sorted(np.argsort(scores)[::-1][:k]))


def _fit(feats: np.ndarray, labels: np.ndarray) -> LogisticRegression:
    return LogisticRegression(class_weight="balanced", max_iter=1000).fit(feats, labels)


def run(save_path: Path | None = MODEL_PATH) -> dict:
    os.environ["SUMMARIZER"] = "heuristic"  # baselines must not use a previously saved model
    samples = json.loads(SAMPLES.read_text(encoding="utf-8"))
    data = {s["id"]: build(s) for s in samples}
    rows = []
    for held in samples:
        train = [data[s["id"]] for s in samples if s["id"] != held["id"]]
        model = _fit(np.vstack([d[1] for d in train]), np.concatenate([d[2] for d in train]))
        sents, feats, _ = data[held["id"]]
        candidates = {
            "learned": _summary(sents, model.predict_proba(feats)[:, 1]),
            "heuristic": _summary(sents, score_sentences(sents)),
            "lead-k": _summary(sents, -np.arange(len(sents), dtype=float)),
        }
        for name, summary in candidates.items():
            rows.append(
                {
                    "held_out": held["id"],
                    "method": name,
                    "rouge1": round(rouge_n(held["reference_summary"], summary, 1), 4),
                    "rouge_l": round(rouge_l(held["reference_summary"], summary), 4),
                }
            )
    average = {}
    for name in ("learned", "heuristic", "lead-k"):
        sel = [r for r in rows if r["method"] == name]
        average[name] = {
            "rouge1": round(sum(r["rouge1"] for r in sel) / len(sel), 4),
            "rouge_l": round(sum(r["rouge_l"] for r in sel) / len(sel), 4),
        }
    final = _fit(np.vstack([d[1] for d in data.values()]), np.concatenate([d[2] for d in data.values()]))
    coefs = dict(zip(FEATURE_NAMES, (round(float(c), 3) for c in final.coef_[0])))
    if save_path:
        import joblib

        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(final, save_path)
    return {"rows": rows, "average": average, "coefficients": coefs, "saved_to": str(save_path) if save_path else None}


def main() -> None:
    out = run()
    print(f"{'held-out lecture':<20}{'method':<11}{'ROUGE-1':>9}{'ROUGE-L':>9}")
    print("-" * 49)
    for r in out["rows"]:
        print(f"{r['held_out']:<20}{r['method']:<11}{r['rouge1']:>9.3f}{r['rouge_l']:>9.3f}")
    print("-" * 49)
    for name, a in out["average"].items():
        print(f"{'AVERAGE':<20}{name:<11}{a['rouge1']:>9.3f}{a['rouge_l']:>9.3f}")
    print(f"\nLearned feature weights: {out['coefficients']}")
    print(f"Model saved to: {out['saved_to']}\nUse it in the app with SUMMARIZER=learned in .env")


if __name__ == "__main__":
    main()
