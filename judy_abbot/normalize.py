"""Turn RawEntry objects into clean, consistent NewsItem objects."""

import hashlib
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

from .models import NewsItem, RawEntry, Source

MAX_SUMMARY_CHARS = 2500  # a full paper abstract: results and caveats come last
UNTITLED = "(untitled)"

TRACKING_PARAM_PREFIXES = ("utm_",)
TRACKING_PARAMS = {"fbclid", "gclid", "mc_cid", "mc_eid", "igshid", "ref_src"}
DEFAULT_PORTS = {"http": 80, "https": 443}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------- Text ----------

class _TextExtractor(HTMLParser):
    """Collect visible text from an HTML fragment, ignoring script/style."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth:
            self.parts.append(data)


def collapse_whitespace(value: str | None) -> str:
    """For plain-text fields (titles, authors): keep the text, tidy the spacing.

    Titles are not HTML-stripped, so a title like "Using <think> tokens" survives.
    """
    return re.sub(r"\s+", " ", value or "").strip()


def clean_text(value: str | None, max_chars: int | None = None) -> str:
    """Strip HTML tags, decode entities, collapse whitespace, optionally truncate."""
    if not value:
        return ""
    extractor = _TextExtractor()
    extractor.feed(value)
    extractor.close()
    text = re.sub(r"\s+", " ", " ".join(extractor.parts)).strip()
    if max_chars is not None and len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text


# ---------- URLs ----------

def canonicalize_url(url: str | None) -> str | None:
    """Return a normalized URL used for deduplication, or None if unusable.

    Lowercases scheme/host, drops default ports, fragments, tracking parameters
    (utm_*, fbclid, ...) and trailing slashes, and sorts the query string.
    """
    if not url:
        return None
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        return None

    scheme = parts.scheme.lower()
    if scheme not in DEFAULT_PORTS or not parts.hostname:
        return None

    host = parts.hostname.lower()
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    netloc = host if port in (None, DEFAULT_PORTS[scheme]) else f"{host}:{port}"

    path = parts.path or "/"
    if len(path) > 1:
        path = path.rstrip("/") or "/"

    query_pairs = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if key.lower() not in TRACKING_PARAMS
        and not key.lower().startswith(TRACKING_PARAM_PREFIXES)
    ]
    query = urlencode(sorted(query_pairs))

    return urlunsplit((scheme, netloc, path, query, ""))


# ---------- Dates ----------

def parse_feed_date(value: str | None) -> str | None:
    """Parse an RSS (RFC 822) or Atom (ISO 8601) date into ISO 8601 UTC.

    Returns None when the value is missing or unparseable - we never guess.
    Dates without a timezone are treated as UTC (RFC 822 defines "-0000" as UTC).
    """
    if not value:
        return None
    value = value.strip()

    parsed: datetime | None = None
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        parsed = None

    if parsed is None:
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat(timespec="seconds")


# ---------- Hashing ----------

def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_item_key(source_id: str, external_id: str | None, canonical_url: str | None) -> str | None:
    """Stable identity for an item: feed-provided ID if present, else its URL."""
    if external_id:
        return _sha256(f"id|{source_id}|{external_id}")
    if canonical_url:
        return _sha256(f"url|{canonical_url}")
    return None


def make_content_hash(title: str, summary: str) -> str:
    """Hash of the visible content; useful later for spotting edits and near-duplicates."""
    return _sha256(f"{title.lower()}\n{summary.lower()}")


# ---------- Entry -> NewsItem ----------

def normalize_entry(entry: RawEntry, source: Source, collected_at: str) -> NewsItem | None:
    """Build a NewsItem, or return None if the entry is unusable (no title and no link)."""
    title = collapse_whitespace(entry.title)
    url = urljoin(source.url, entry.link.strip()) if entry.link else None
    canonical_url = canonicalize_url(url)
    external_id = entry.external_id.strip() if entry.external_id else None

    if not title and not canonical_url:
        return None

    item_key = make_item_key(source.id, external_id, canonical_url)
    if item_key is None:
        return None

    title = title or UNTITLED
    summary = clean_text(entry.summary, MAX_SUMMARY_CHARS)
    author = collapse_whitespace(entry.author) or None

    return NewsItem(
        item_key=item_key,
        source_id=source.id,
        source_name=source.name,
        category=source.category,
        title=title,
        url=url,
        canonical_url=canonical_url,
        external_id=external_id,
        summary=summary,
        author=author,
        published_at=parse_feed_date(entry.published),
        published_raw=entry.published,
        updated_at=parse_feed_date(entry.updated),
        collected_at=collected_at,
        content_hash=make_content_hash(title, summary),
    )
