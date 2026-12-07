"""Speech-to-text using faster-whisper (runs fully offline on CPU after the first model download)."""
import os
import threading

from dotenv import load_dotenv

load_dotenv()

_model = None
_lock = threading.Lock()


def get_model(size: str | None = None):
    global _model
    with _lock:
        if _model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "faster-whisper is not installed. Run: pip install -r requirements.txt"
                ) from exc
            size = size or os.getenv("WHISPER_MODEL", "base")
            _model = WhisperModel(size, device="cpu", compute_type="int8")
        return _model


def transcribe(path: str, language: str | None = None) -> dict:
    """Return {'text', 'language', 'duration'} for an audio/video file."""
    model = get_model()
    segments, info = model.transcribe(path, beam_size=5, vad_filter=True, language=language)
    text = " ".join(seg.text.strip() for seg in segments).strip()  # generator: consume it here
    return {"text": text, "language": info.language, "duration": info.duration}
