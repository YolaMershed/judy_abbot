"""Download feeds over HTTP with timeouts, size limits, and retries."""

import http.client
import logging
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable

from . import __version__

logger = logging.getLogger(__name__)

USER_AGENT = f"Judy_Abbot/{__version__} (personal AI research assistant; Python urllib)"
DEFAULT_TIMEOUT_SECONDS = 15
MAX_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MB is far more than any normal feed.
RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}


class FetchError(Exception):
    """Raised when a feed cannot be downloaded."""


GZIP_MAGIC = b"\x1f\x8b"


def maybe_gunzip(body: bytes) -> bytes:
    """Some servers gzip the body even when we did not ask. Decompress, with a size cap."""
    if not body.startswith(GZIP_MAGIC):
        return body
    try:
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)  # 16+ = expect a gzip header
        data = decompressor.decompress(body, MAX_RESPONSE_BYTES + 1)
    except zlib.error as exc:
        raise FetchError(f"Invalid gzip response: {exc}") from exc
    if len(data) > MAX_RESPONSE_BYTES or decompressor.unconsumed_tail:
        raise FetchError(f"Decompressed response exceeds {MAX_RESPONSE_BYTES} bytes")
    return data


def fetch_url(
    url: str,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    retries: int = 2,
    backoff_seconds: float = 2.0,
    opener: Callable = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """Return the response body for url.

    Transient failures (timeouts, connection errors, HTTP 429/5xx) are retried
    with exponential backoff. Permanent failures (e.g. HTTP 404) fail immediately.
    `opener` and `sleep` are parameters so tests can replace them.
    """
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/rss+xml, application/atom+xml, "
            "application/xml;q=0.9, text/xml;q=0.9, */*;q=0.5",
        },
    )

    last_error = "unknown error"
    attempts = retries + 1
    for attempt in range(1, attempts + 1):
        try:
            with opener(request, timeout=timeout) as response:
                body = response.read(MAX_RESPONSE_BYTES + 1)
            if len(body) > MAX_RESPONSE_BYTES:
                raise FetchError(f"Response exceeds {MAX_RESPONSE_BYTES} bytes")
            return maybe_gunzip(body)
        except urllib.error.HTTPError as exc:
            # HTTPError must be caught before URLError (it is a subclass).
            if exc.code not in RETRYABLE_HTTP_STATUS:
                raise FetchError(f"HTTP {exc.code} {exc.reason}") from exc
            last_error = f"HTTP {exc.code} {exc.reason}"
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            http.client.HTTPException,
        ) as exc:
            last_error = f"{type(exc).__name__}: {getattr(exc, 'reason', exc)}"

        if attempt < attempts:
            delay = backoff_seconds * (2 ** (attempt - 1))
            logger.warning(
                "Attempt %d/%d failed for %s (%s); retrying in %.0fs",
                attempt, attempts, url, last_error, delay,
            )
            sleep(delay)

    raise FetchError(f"Failed after {attempts} attempts: {last_error}")
