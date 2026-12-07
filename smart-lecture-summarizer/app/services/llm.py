"""One tiny provider-agnostic LLM client (plain HTTPS, no SDKs).

Choose the provider in .env:  LLM_PROVIDER = none | ollama | gemini | claude
  ollama : free, runs on your laptop      (OLLAMA_URL, OLLAMA_MODEL)
  gemini : Google AI Studio free tier     (GEMINI_API_KEY, GEMINI_MODEL)
  claude : Anthropic API (paid)           (ANTHROPIC_API_KEY, CLAUDE_MODEL)
"""
import json
import os
import urllib.error
import urllib.request

from dotenv import load_dotenv

load_dotenv()


class LLMError(RuntimeError):
    """Any problem talking to the LLM (not configured, network, bad key, bad response)."""


def provider() -> str:
    return os.getenv("LLM_PROVIDER", "none").strip().lower()


def is_enabled() -> bool:
    return provider() in {"ollama", "gemini", "claude"}


def model_name() -> str | None:
    return {
        "ollama": os.getenv("OLLAMA_MODEL", "llama3.2"),
        "gemini": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        "claude": os.getenv("CLAUDE_MODEL", "claude-haiku-5-5"),
    }.get(provider())


def _post_json(url: str, payload: dict, headers: dict | None = None) -> dict:
    timeout = float(os.getenv("LLM_TIMEOUT", "180"))
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")[:300]
        raise LLMError(f"LLM returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMError(
            f"Could not reach the LLM provider '{provider()}' ({exc}). "
            "Check LLM_PROVIDER / keys in .env (and that Ollama is running, if used)."
        ) from exc
    except json.JSONDecodeError as exc:
        raise LLMError("The LLM returned a response that is not valid JSON.") from exc


def generate(system: str, user: str, max_tokens: int = 900, temperature: float = 0.2) -> str:
    p = provider()
    if p == "ollama":
        base = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        data = _post_json(
            f"{base}/api/chat",
            {
                "model": model_name(),
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        text = (data.get("message") or {}).get("content", "")
    elif p == "gemini":
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise LLMError("GEMINI_API_KEY is missing in .env")
        data = _post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model_name()}:generateContent",
            {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                # Gemini 2.5 models spend part of this budget on internal "thinking", so leave headroom.
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens * 3},
            },
            {"x-goog-api-key": key},
        )
        try:
            text = "".join(part.get("text", "") for part in data["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected Gemini response: {str(data)[:200]}") from exc
    elif p == "claude":
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise LLMError("ANTHROPIC_API_KEY is missing in .env")
        data = _post_json(
            "https://api.anthropic.com/v1/messages",
            {
                "model": model_name(),
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
            {"x-api-key": key, "anthropic-version": "2023-06-01"},
        )
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    else:
        raise LLMError("No LLM configured. Set LLM_PROVIDER to ollama, gemini or claude in .env")

    text = (text or "").strip()
    if not text:
        raise LLMError("The LLM returned an empty answer.")
    return text
