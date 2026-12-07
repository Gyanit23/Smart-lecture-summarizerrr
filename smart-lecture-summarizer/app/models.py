import json
from datetime import datetime, timezone

from sqlalchemy.dialects.mysql import LONGTEXT

from .extensions import db

# TEXT is only 64 KB on MySQL, so use LONGTEXT there for long lecture transcripts.
LongText = db.Text().with_variant(LONGTEXT(), "mysql")


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Lecture(db.Model):
    __tablename__ = "lectures"

    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(255), nullable=False)
    source_type = db.Column(db.String(10), nullable=False, default="audio")  # audio | text
    filename = db.Column(db.String(255))
    language = db.Column(db.String(20))
    duration_sec = db.Column(db.Float)
    word_count = db.Column(db.Integer, default=0)
    transcript = db.Column(LongText)
    summary = db.Column(LongText)
    status = db.Column(db.String(20), nullable=False, default="processing")  # processing|completed|failed
    error_message = db.Column(db.String(500))
    processing_time = db.Column(db.Float)
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow)
    updated_at = db.Column(db.DateTime, nullable=False, default=utcnow, onupdate=utcnow)

    questions = db.relationship(
        "Question",
        backref="lecture",
        cascade="all, delete-orphan",
        order_by="Question.id",
    )

    chat = db.relationship(
        "ChatMessage",
        backref="lecture",
        cascade="all, delete-orphan",
        order_by="ChatMessage.id",
    )

    def to_dict(self, full: bool = True) -> dict:
        data = {
            "id": self.id,
            "title": self.title,
            "source_type": self.source_type,
            "filename": self.filename,
            "language": self.language,
            "duration_sec": self.duration_sec,
            "word_count": self.word_count,
            "summary": self.summary,
            "status": self.status,
            "error_message": self.error_message,
            "processing_time": self.processing_time,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
        if full:
            data["transcript"] = self.transcript
            data["questions"] = [q.to_dict() for q in self.questions]
        else:
            data["question_count"] = len(self.questions)
        return data


class Question(db.Model):
    __tablename__ = "questions"

    id = db.Column(db.Integer, primary_key=True)
    lecture_id = db.Column(
        db.Integer, db.ForeignKey("lectures.id", ondelete="CASCADE"), nullable=False, index=True
    )
    question = db.Column(db.Text, nullable=False)
    answer = db.Column(db.Text, nullable=False)
    qtype = db.Column(db.String(30), nullable=False, default="explain")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "lecture_id": self.lecture_id,
            "question": self.question,
            "answer": self.answer,
            "qtype": self.qtype,
        }


class Benchmark(db.Model):
    __tablename__ = "benchmarks"

    id = db.Column(db.Integer, primary_key=True)
    sample_id = db.Column(db.String(80), nullable=False)
    variant = db.Column(db.String(40), nullable=False)
    mode = db.Column(db.String(10), nullable=False)  # text | audio
    wer = db.Column(db.Float)
    rouge1 = db.Column(db.Float)
    rouge2 = db.Column(db.Float)
    rouge_l = db.Column(db.Float)
    keyword_recall = db.Column(db.Float)
    question_coverage = db.Column(db.Float)
    question_validity = db.Column(db.Float)
    num_questions = db.Column(db.Integer)
    stt_time = db.Column(db.Float)
    nlp_time = db.Column(db.Float)
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "sample_id": self.sample_id,
            "variant": self.variant,
            "mode": self.mode,
            "wer": self.wer,
            "rouge1": self.rouge1,
            "rouge2": self.rouge2,
            "rouge_l": self.rouge_l,
            "keyword_recall": self.keyword_recall,
            "question_coverage": self.question_coverage,
            "question_validity": self.question_validity,
            "num_questions": self.num_questions,
            "stt_time": self.stt_time,
            "nlp_time": self.nlp_time,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ChatMessage(db.Model):
    """One RAG question/answer exchange about a lecture."""

    __tablename__ = "chat_messages"

    id = db.Column(db.Integer, primary_key=True)
    lecture_id = db.Column(
        db.Integer, db.ForeignKey("lectures.id", ondelete="CASCADE"), nullable=False, index=True
    )
    question = db.Column(db.Text, nullable=False)
    answer = db.Column(LongText, nullable=False)
    sources = db.Column(LongText)  # JSON list of retrieved chunks
    method = db.Column(db.String(20))  # llm | extractive | none
    retrieval = db.Column(db.String(20))  # minilm | tfidf
    faithfulness = db.Column(db.Float)
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "lecture_id": self.lecture_id,
            "question": self.question,
            "answer": self.answer,
            "sources": json.loads(self.sources) if self.sources else [],
            "method": self.method,
            "retrieval": self.retrieval,
            "faithfulness": self.faithfulness,
            "grounded": None if self.faithfulness is None else self.faithfulness >= 0.6,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class RagBenchmark(db.Model):
    __tablename__ = "rag_benchmarks"

    id = db.Column(db.Integer, primary_key=True)
    sample_id = db.Column(db.String(80), nullable=False)
    retrieval = db.Column(db.String(20))
    method = db.Column(db.String(20))
    num_questions = db.Column(db.Integer)
    retrieval_hit = db.Column(db.Float)
    answer_recall = db.Column(db.Float)
    faithfulness = db.Column(db.Float)
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "sample_id": self.sample_id,
            "retrieval": self.retrieval,
            "method": self.method,
            "num_questions": self.num_questions,
            "retrieval_hit": self.retrieval_hit,
            "answer_recall": self.answer_recall,
            "faithfulness": self.faithfulness,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
