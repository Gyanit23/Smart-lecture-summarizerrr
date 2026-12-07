import json
import os
import time
import uuid
from pathlib import Path

from flask import Blueprint, Response, current_app, jsonify, request
from werkzeug.exceptions import HTTPException

from .extensions import db
from .models import Benchmark, ChatMessage, Lecture, Question, RagBenchmark
from .services import llm, pipeline, rag
from .services.nlp_utils import clean_text

api = Blueprint("api", __name__, url_prefix="/api")


def _err(message: str, code: int = 400):
    return jsonify({"error": message}), code


def _payload() -> dict:
    if request.is_json:
        return request.get_json(silent=True) or {}
    return request.form.to_dict()


def _num(value, default, lo, hi, cast):
    try:
        x = cast(value)
    except (TypeError, ValueError):
        x = default
    return max(lo, min(hi, x))


@api.errorhandler(HTTPException)
def _http_error(e: HTTPException):
    return jsonify({"error": e.description, "code": e.code}), e.code


# ------------------------------------------------------------------ health
@api.get("/health")
def health():
    try:
        db.session.execute(db.text("SELECT 1"))
        db_ok = True
    except Exception:  # pragma: no cover
        db_ok = False
    return jsonify({"status": "ok" if db_ok else "degraded", "database": db_ok})


# ----------------------------------------------------------------- lectures
@api.post("/lectures")
def create_lecture():
    """Upload audio (multipart field 'audio') or send text (JSON/form field 'text')."""
    data = _payload()
    ratio = _num(data.get("summary_ratio"), 0.3, 0.1, 0.7, float)
    n_questions = _num(data.get("num_questions"), 5, 1, 20, int)
    mode = (data.get("mode") or "extractive").strip().lower()
    if mode not in {"extractive", "llm"}:
        return _err("mode must be 'extractive' or 'llm'.")
    if mode == "llm" and not llm.is_enabled():
        return _err("GenAI mode needs LLM_PROVIDER (ollama / gemini / claude) in .env - see README.")
    title = (data.get("title") or "").strip()[:255]
    audio = request.files.get("audio")
    text = (data.get("text") or "").strip()

    if audio and audio.filename:
        ext = Path(audio.filename).suffix.lower().lstrip(".")
        if ext not in current_app.config["ALLOWED_EXTENSIONS"]:
            allowed = ", ".join(sorted(current_app.config["ALLOWED_EXTENSIONS"]))
            return _err(f"Unsupported audio type '.{ext}'. Allowed: {allowed}")
        source = "audio"
        title = title or Path(audio.filename).stem[:255]
    elif text:
        if len(text.split()) < 20:
            return _err("Text is too short: provide at least 20 words.")
        source = "text"
        title = title or "Untitled lecture"
    else:
        return _err("Provide an 'audio' file or a 'text' field.")

    lecture = Lecture(title=title, source_type=source, status="processing")
    db.session.add(lecture)
    db.session.commit()
    lecture_id = lecture.id
    started = time.perf_counter()

    try:
        if source == "audio":
            from .services.stt import transcribe

            saved = f"{uuid.uuid4().hex}.{ext}"
            path = Path(current_app.config["UPLOAD_FOLDER"]) / saved
            audio.save(path)
            lecture.filename = saved
            stt = transcribe(str(path))
            transcript = stt["text"]
            lecture.language = stt["language"]
            lecture.duration_sec = round(stt["duration"], 2)
        else:
            transcript = clean_text(text)

        if not transcript.strip():
            raise ValueError("No speech could be detected in the audio file.")

        summary, questions, info = pipeline.analyse_mode(transcript, ratio, n_questions, mode)
        lecture.transcript = transcript
        lecture.summary = summary
        lecture.word_count = len(transcript.split())
        lecture.processing_time = round(time.perf_counter() - started, 3)
        lecture.status = "completed"
        for q in questions:
            lecture.questions.append(Question(**q))
        db.session.commit()
        return jsonify({**lecture.to_dict(), **info}), 201
    except Exception as exc:
        db.session.rollback()
        current_app.logger.exception("Lecture processing failed")
        failed = db.session.get(Lecture, lecture_id)
        failed.status = "failed"
        failed.error_message = str(exc)[:500]
        db.session.commit()
        code = 422 if isinstance(exc, ValueError) else 500
        return jsonify({"error": str(exc), "lecture": failed.to_dict(full=False)}), code


@api.get("/lectures")
def list_lectures():
    page = _num(request.args.get("page"), 1, 1, 10**6, int)
    per_page = _num(request.args.get("per_page"), 10, 1, 50, int)
    term = request.args.get("q", "").strip()
    query = Lecture.query.order_by(Lecture.created_at.desc(), Lecture.id.desc())
    if term:
        like = f"%{term}%"
        query = query.filter(db.or_(Lecture.title.ilike(like), Lecture.summary.ilike(like)))
    pg = query.paginate(page=page, per_page=per_page, error_out=False)
    return jsonify(
        {
            "items": [l.to_dict(full=False) for l in pg.items],
            "page": pg.page,
            "per_page": pg.per_page,
            "total": pg.total,
            "pages": pg.pages,
        }
    )


@api.get("/lectures/<int:lecture_id>")
def get_lecture(lecture_id: int):
    return jsonify(db.get_or_404(Lecture, lecture_id).to_dict())


@api.route("/lectures/<int:lecture_id>", methods=["PUT", "PATCH"])
def update_lecture(lecture_id: int):
    lecture = db.get_or_404(Lecture, lecture_id)
    title = (_payload().get("title") or "").strip()
    if not title:
        return _err("'title' is required.")
    lecture.title = title[:255]
    db.session.commit()
    return jsonify(lecture.to_dict())


@api.delete("/lectures/<int:lecture_id>")
def delete_lecture(lecture_id: int):
    lecture = db.get_or_404(Lecture, lecture_id)
    if lecture.filename:
        (Path(current_app.config["UPLOAD_FOLDER"]) / lecture.filename).unlink(missing_ok=True)
    db.session.delete(lecture)
    db.session.commit()
    return jsonify({"deleted": lecture_id})


@api.post("/lectures/<int:lecture_id>/regenerate")
def regenerate(lecture_id: int):
    lecture = db.get_or_404(Lecture, lecture_id)
    if not lecture.transcript:
        return _err("This lecture has no transcript to analyse.", 422)
    data = _payload()
    ratio = _num(data.get("summary_ratio"), 0.3, 0.1, 0.7, float)
    n_questions = _num(data.get("num_questions"), 5, 1, 20, int)
    mode = (data.get("mode") or "extractive").strip().lower()
    if mode not in {"extractive", "llm"}:
        return _err("mode must be 'extractive' or 'llm'.")
    if mode == "llm" and not llm.is_enabled():
        return _err("GenAI mode needs LLM_PROVIDER (ollama / gemini / claude) in .env - see README.")
    summary, questions, info = pipeline.analyse_mode(lecture.transcript, ratio, n_questions, mode)
    lecture.summary = summary
    lecture.questions.clear()
    for q in questions:
        lecture.questions.append(Question(**q))
    db.session.commit()
    return jsonify({**lecture.to_dict(), **info})


@api.get("/lectures/<int:lecture_id>/questions")
def lecture_questions(lecture_id: int):
    lecture = db.get_or_404(Lecture, lecture_id)
    return jsonify([q.to_dict() for q in lecture.questions])


@api.get("/lectures/<int:lecture_id>/export")
def export_lecture(lecture_id: int):
    l = db.get_or_404(Lecture, lecture_id)
    lines = [l.title, "=" * len(l.title), "", "SUMMARY", "-------", l.summary or "", "", "QUESTIONS", "---------"]
    for i, q in enumerate(l.questions, 1):
        lines += [f"Q{i}. {q.question}", f"    Answer: {q.answer}", ""]
    lines += ["TRANSCRIPT", "----------", l.transcript or ""]
    return Response(
        "\n".join(lines),
        mimetype="text/plain",
        headers={"Content-Disposition": f'attachment; filename="lecture_{l.id}.txt"'},
    )


# ------------------------------------------------------------- GenAI / RAG
@api.get("/llm/status")
def llm_status():
    return jsonify(
        {
            "provider": llm.provider(),
            "enabled": llm.is_enabled(),
            "model": llm.model_name(),
            "embeddings": os.getenv("EMBEDDINGS", "auto"),
        }
    )


@api.post("/lectures/<int:lecture_id>/chat")
def chat(lecture_id: int):
    """Ask a question about one lecture (RAG: retrieve chunks, answer only from them)."""
    lecture = db.get_or_404(Lecture, lecture_id)
    if not lecture.transcript:
        return _err("This lecture has no transcript to search.", 422)
    data = _payload()
    question = (data.get("question") or "").strip()
    if len(question) < 3 or len(question) > 1000:
        return _err("'question' must be between 3 and 1000 characters.")
    result = rag.answer_question(lecture.transcript, question, _num(data.get("top_k"), 4, 1, 8, int))
    msg = ChatMessage(
        lecture_id=lecture.id,
        question=question,
        answer=result["answer"],
        sources=json.dumps(result["sources"]),
        method=result["method"],
        retrieval=result["retrieval"],
        faithfulness=result["faithfulness"],
    )
    db.session.add(msg)
    db.session.commit()
    return jsonify({**msg.to_dict(), "warning": result.get("warning")}), 201


@api.get("/lectures/<int:lecture_id>/chat")
def chat_history(lecture_id: int):
    lecture = db.get_or_404(Lecture, lecture_id)
    return jsonify([m.to_dict() for m in lecture.chat])


@api.delete("/lectures/<int:lecture_id>/chat")
def clear_chat(lecture_id: int):
    lecture = db.get_or_404(Lecture, lecture_id)
    lecture.chat.clear()
    db.session.commit()
    return jsonify({"cleared": lecture_id})


# --------------------------------------------------------------- benchmarks
@api.post("/benchmarks/run")
def run_benchmarks():
    from benchmark.run_benchmark import AUDIO_DIR, run

    mode = (_payload().get("mode") or "text").lower()
    if mode not in {"text", "audio"}:
        return _err("mode must be 'text' or 'audio'.")
    if mode == "audio" and not any(p.suffix for p in AUDIO_DIR.glob("*.*") if p.name != ".gitkeep"):
        return _err("No audio samples found. Run: python -m benchmark.generate_samples", 400)
    out = run(mode=mode, save=True)
    return jsonify(out), 201


@api.get("/benchmarks")
def list_benchmarks():
    rows = Benchmark.query.order_by(Benchmark.created_at.desc(), Benchmark.id.desc()).limit(100).all()
    items = [r.to_dict() for r in rows]
    keys = ["wer", "rouge1", "rouge2", "rouge_l", "keyword_recall", "question_coverage", "question_validity"]
    average = {}
    for k in keys:
        vals = [r[k] for r in items if r[k] is not None]
        average[k] = round(sum(vals) / len(vals), 4) if vals else None
    rag_rows = RagBenchmark.query.order_by(RagBenchmark.created_at.desc(), RagBenchmark.id.desc()).limit(50).all()
    rag_items = [r.to_dict() for r in rag_rows]
    rag_average = {}
    for k in ["retrieval_hit", "answer_recall", "faithfulness"]:
        vals = [r[k] for r in rag_items if r[k] is not None]
        rag_average[k] = round(sum(vals) / len(vals), 4) if vals else None
    return jsonify({"items": items, "average": average, "rag": rag_items, "rag_average": rag_average})
