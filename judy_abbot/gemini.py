"""Minimal Google Gemini API client (free tier), standard library only.

Docs: https://ai.google.dev/api/generate-content
The API key is sent in the x-goog-api-key header (never in the URL), and is
removed from any error message.
"""

import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Callable

logger = logging.getLogger(__name__)

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
TIMEOUT_SECONDS = 60
RETRYABLE_STATUS = {500, 502, 503, 504}  # "model busy" style errors on the free tier
RETRY_DELAYS_SECONDS = (10, 30)          # two retries, then give up (caller falls back)


class GeminiError(Exception):
    """Raised when a Gemini call fails. Messages never contain the API key."""


class GeminiClient:
    def __init__(self, api_key: str, model: str,
                 opener: Callable = urllib.request.urlopen,
                 sleep: Callable[[float], None] = time.sleep,
                 retry_delays: tuple[float, ...] = RETRY_DELAYS_SECONDS,
                 timeout: float = TIMEOUT_SECONDS) -> None:
        self._api_key = api_key
        self.model = model
        self._opener = opener
        self._sleep = sleep
        self._retry_delays = retry_delays
        self._timeout = timeout

    def __repr__(self) -> str:
        return f"GeminiClient(model={self.model!r}, api_key='***')"

    def _redact(self, text: str) -> str:
        return text.replace(self._api_key, "***")

    def generate_json(self, system: str, user_text: str, schema: dict,
                      max_output_tokens: int = 4096, temperature: float = 0.2) -> object:
        """Ask for a JSON response matching `schema` and return it parsed."""
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
                "responseMimeType": "application/json",
                "responseSchema": schema,
            },
        }
        data = json.dumps(body).encode("utf-8")
        for delay in (*self._retry_delays, None):
            try:
                raw = self._post(data)
                break
            except _Retryable as exc:
                if delay is None:
                    raise GeminiError(str(exc)) from None
                logger.warning("Gemini busy (%s); retrying in %ss", exc, delay)
                self._sleep(delay)

        try:
            data = json.loads(raw)
        except ValueError:
            raise GeminiError("response was not JSON") from None
        text = _extract_text(data)
        try:
            return json.loads(text)
        except ValueError:
            raise GeminiError("model answer was not valid JSON") from None

    def _post(self, data: bytes) -> bytes:
        request = urllib.request.Request(
            f"{API_BASE}/models/{self.model}:generateContent",
            data=data,
            headers={"Content-Type": "application/json", "x-goog-api-key": self._api_key},
            method="POST",
        )
        try:
            with self._opener(request, timeout=self._timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            try:
                message = json.loads(exc.read()).get("error", {}).get("message", exc.reason)
            except Exception:
                message = exc.reason
            if exc.code == 429:
                message = f"rate limit / free-tier quota reached ({message})"
            text = self._redact(f"HTTP {exc.code}: {message}")
            if exc.code in RETRYABLE_STATUS:
                raise _Retryable(text) from None
            raise GeminiError(text) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            reason = getattr(exc, "reason", exc)
            raise _Retryable(self._redact(f"network error: {reason}")) from None


class _Retryable(Exception):
    """Internal: a temporary failure worth retrying."""


def _extract_text(data: dict) -> str:
    """Pull the answer text out of a generateContent response, or raise GeminiError."""
    candidates = data.get("candidates") or []
    if not candidates:
        reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates returned")
        raise GeminiError(f"request blocked: {reason}")

    candidate = candidates[0]
    finish = candidate.get("finishReason")
    if finish == "MAX_TOKENS":
        raise GeminiError("answer was cut off (MAX_TOKENS)")
    if finish not in (None, "STOP"):
        raise GeminiError(f"generation stopped: {finish}")

    parts = (candidate.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text.strip():
        raise GeminiError("empty answer")
    return text
