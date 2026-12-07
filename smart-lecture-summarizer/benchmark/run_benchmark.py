"""Benchmark the pipeline against expected (reference) results.

    python -m benchmark.run_benchmark --mode text    # no audio needed (fast, works offline)
    python -m benchmark.run_benchmark --mode audio   # needs: python -m benchmark.generate_samples

GenAI: when LLM_PROVIDER is set in .env, every sample is also summarised/questioned by the LLM
(variant "llm") so extractive vs GenAI can be compared. RAG question answering is always evaluated
(retrieval hit rate, answer keyword recall, faithfulness = answer grounded in the retrieved text).

Metrics: WER (speech-to-text), ROUGE-1/2/L (summary vs reference summary), keyword recall
(summary), question coverage (expected key terms found in questions/answers), question validity.
Results are printed, saved to a CSV in benchmark/results/ and stored in the MySQL `benchmarks` table.
"""
import argparse
import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path

import sys

from app.services import llm, rag
from app.services.genai import abstractive_summary, llm_questions
from app.services.pipeline import analyse
from benchmark.metrics import keyword_recall, question_validity, rouge_l, rouge_n, wer

HERE = Path(__file__).resolve().parent
SAMPLES_JSON = HERE / "samples.json"
AUDIO_DIR = HERE / "samples" / "audio"
RESULTS_DIR = HERE / "results"
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
FIELDS = [
    "sample_id", "variant", "wer", "rouge1", "rouge2", "rouge_l", "keyword_recall",
    "question_coverage", "question_validity", "num_questions", "stt_time", "nlp_time",
]
METRICS = ["wer", "rouge1", "rouge2", "rouge_l", "keyword_recall", "question_coverage", "question_validity"]


def load_samples() -> dict:
    return {s["id"]: s for s in json.loads(SAMPLES_JSON.read_text(encoding="utf-8"))}


def asr_like(text: str) -> str:
    """Simulate raw ASR output: lower-case, no punctuation, every 25th word dropped."""
    words = re.sub(r"[^a-z0-9'\s]", " ", text.lower()).split()
    return " ".join(w for i, w in enumerate(words, 1) if i % 25 != 0)


def evaluate(sample: dict, variant: str, transcript: str, stt_time: float = 0.0,
             check_wer: bool = True, ratio: float = 0.3, n_questions: int = 8,
             use_llm: bool = False) -> dict:
    t0 = time.perf_counter()
    if use_llm:
        summary = abstractive_summary(transcript, ratio)
        questions = llm_questions(transcript, n_questions)
    else:
        summary, questions = analyse(transcript, ratio, n_questions)
    nlp_time = time.perf_counter() - t0
    q_text = " ".join(q["question"] + " " + q["answer"] for q in questions)
    ref = sample["reference_summary"]
    return {
        "sample_id": sample["id"],
        "variant": variant,
        "wer": round(wer(sample["text"], transcript), 4) if check_wer else None,
        "rouge1": round(rouge_n(ref, summary, 1), 4),
        "rouge2": round(rouge_n(ref, summary, 2), 4),
        "rouge_l": round(rouge_l(ref, summary), 4),
        "keyword_recall": round(keyword_recall(sample["keywords"], summary), 4),
        "question_coverage": round(keyword_recall(sample["keywords"], q_text), 4),
        "question_validity": round(question_validity(questions), 4),
        "num_questions": len(questions),
        "stt_time": round(stt_time, 3),
        "nlp_time": round(nlp_time, 4),
    }


def evaluate_rag(sample: dict) -> dict | None:
    """Ask the sample's reference questions through the RAG pipeline and score the answers."""
    qa = sample.get("qa") or []
    if not qa:
        return None
    hits, recalls, faiths, methods, backend = [], [], [], [], ""
    for item in qa:
        res = rag.answer_question(sample["text"], item["question"], top_k=3)
        backend = res["retrieval"]
        methods.append(res["method"])
        evidence = " ".join(src["text"] for src in res["sources"])
        hits.append(keyword_recall(item["keywords"], evidence))
        recalls.append(keyword_recall(item["keywords"], res["answer"]))
        if res["faithfulness"] is not None:
            faiths.append(res["faithfulness"])
    mean = lambda v: round(sum(v) / len(v), 4) if v else None
    return {
        "sample_id": sample["id"], "retrieval": backend,
        "method": max(set(methods), key=methods.count), "num_questions": len(qa),
        "retrieval_hit": mean(hits), "answer_recall": mean(recalls), "faithfulness": mean(faiths),
    }


def _average(rows: list[dict]) -> dict:
    out = {}
    for k in METRICS:
        vals = [r[k] for r in rows if r[k] is not None]
        out[k] = round(sum(vals) / len(vals), 4) if vals else None
    return out


def run(mode: str = "text", save: bool = True) -> dict:
    samples = load_samples()
    results = []
    if mode == "text":
        for s in samples.values():
            results.append(evaluate(s, "clean", s["text"], check_wer=False))
            results.append(evaluate(s, "asr_like", asr_like(s["text"])))
            if llm.is_enabled():
                try:
                    results.append(evaluate(s, "llm", s["text"], check_wer=False, use_llm=True))
                except llm.LLMError as exc:
                    print(f"[warn] LLM variant skipped for {s['id']}: {exc}", file=sys.stderr)
    elif mode == "audio":
        from app.services.stt import transcribe

        files = sorted(p for p in AUDIO_DIR.glob("*") if p.suffix.lower() in AUDIO_EXT)
        if not files:
            raise FileNotFoundError(
                "No audio files in benchmark/samples/audio. Run: python -m benchmark.generate_samples"
            )
        for p in files:
            sid, _, variant = p.stem.partition("__")
            if sid not in samples:
                continue
            t0 = time.perf_counter()
            stt = transcribe(str(p))
            results.append(evaluate(samples[sid], variant or "audio", stt["text"],
                                    stt_time=time.perf_counter() - t0))
    else:
        raise ValueError("mode must be 'text' or 'audio'")

    average = _average(results)
    by_variant = {v: _average([r for r in results if r["variant"] == v])
                  for v in dict.fromkeys(r["variant"] for r in results)}
    rag_results = [r for r in (evaluate_rag(s) for s in samples.values()) if r] if mode == "text" else []
    rag_average = {}
    for k in ["retrieval_hit", "answer_recall", "faithfulness"]:
        vals = [r[k] for r in rag_results if r[k] is not None]
        rag_average[k] = round(sum(vals) / len(vals), 4) if vals else None

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / f"benchmark_{mode}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(results)

    if save:
        from app.extensions import db
        from app.models import Benchmark, RagBenchmark

        for r in results:
            db.session.add(Benchmark(mode=mode, **{k: r[k] for k in FIELDS}))
        for r in rag_results:
            db.session.add(RagBenchmark(**r))
        db.session.commit()
    return {"mode": mode, "results": results, "average": average, "by_variant": by_variant,
            "rag": rag_results, "rag_average": rag_average, "csv": str(csv_path)}


def print_table(out: dict) -> None:
    head = f"{'sample':<19}{'variant':<10}{'WER':>7}{'R-1':>7}{'R-2':>7}{'R-L':>7}{'KwRec':>7}{'QCov':>7}{'QVal':>7}{'#Q':>4}"
    print(head)
    print("-" * len(head))
    fmt = lambda v: f"{v:7.3f}" if v is not None else f"{'n/a':>7}"
    for r in out["results"]:
        print(f"{r['sample_id']:<19}{r['variant']:<10}{fmt(r['wer'])}{fmt(r['rouge1'])}{fmt(r['rouge2'])}"
              f"{fmt(r['rouge_l'])}{fmt(r['keyword_recall'])}{fmt(r['question_coverage'])}"
              f"{fmt(r['question_validity'])}{r['num_questions']:>4}")
    a = out["average"]
    print("-" * len(head))
    print(f"{'AVERAGE':<29}{fmt(a['wer'])}{fmt(a['rouge1'])}{fmt(a['rouge2'])}{fmt(a['rouge_l'])}"
          f"{fmt(a['keyword_recall'])}{fmt(a['question_coverage'])}{fmt(a['question_validity'])}")
    print("\nAverage per variant (compare extractive 'clean' vs GenAI 'llm'):")
    for v, a in out["by_variant"].items():
        print(f"  {v:<10} R-1 {fmt(a['rouge1'])} R-L {fmt(a['rouge_l'])} KwRec {fmt(a['keyword_recall'])} "
              f"QCov {fmt(a['question_coverage'])} QVal {fmt(a['question_validity'])}")
    if out["rag"]:
        print("\nRAG question answering (retrieval hit / answer recall / faithfulness):")
        for r in out["rag"]:
            print(f"  {r['sample_id']:<19}{r['retrieval']:<8}{r['method']:<11}{fmt(r['retrieval_hit'])}"
                  f"{fmt(r['answer_recall'])}{fmt(r['faithfulness'])}")
        a = out["rag_average"]
        print(f"  {'AVERAGE':<38}{fmt(a['retrieval_hit'])}{fmt(a['answer_recall'])}{fmt(a['faithfulness'])}")
    print(f"\nCSV saved to: {out['csv']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["text", "audio"], default="text")
    parser.add_argument("--no-save", action="store_true", help="do not store results in MySQL")
    args = parser.parse_args()
    if args.no_save:
        print_table(run(args.mode, save=False))
    else:
        from app import create_app

        with create_app().app_context():
            print_table(run(args.mode, save=True))
            print("Results also stored in the MySQL table `benchmarks`.")


if __name__ == "__main__":
    main()
