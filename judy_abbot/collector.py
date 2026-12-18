"""Orchestrate fetch -> parse -> normalize -> store for each source."""

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from .fetcher import FetchError, fetch_url
from .models import NewsItem, Source
from .normalize import normalize_entry, utc_now_iso
from .parser import FeedParseError, parse_source
from .storage import Storage

logger = logging.getLogger(__name__)


@dataclass
class SourceResult:
    source_id: str
    status: str  # "ok" or "error"
    entries_found: int = 0
    entries_skipped: int = 0
    items_new: int = 0
    error: str | None = None
    items: list[NewsItem] = field(default_factory=list)


def collect_source(
    source: Source,
    storage: Storage | None,
    fetch: Callable[[str], bytes] = fetch_url,
    now: Callable[[], str] = utc_now_iso,
) -> SourceResult:
    """Collect one source. Never raises: failures are returned in the result.

    If storage is None (dry run), items are parsed but not saved.
    """
    started_at = now()
    result = SourceResult(source_id=source.id, status="ok")

    try:
        entries = parse_source(source, fetch(source.url))
        result.entries_found = len(entries)
        for entry in entries:
            item = normalize_entry(entry, source, collected_at=started_at)
            if item is None:
                result.entries_skipped += 1
            else:
                result.items.append(item)
        if storage is not None:
            result.items_new = storage.save_items(result.items)
    except (FetchError, FeedParseError) as exc:
        result.status = "error"
        result.error = str(exc)
    except Exception as exc:  # one broken source must not stop the others
        logger.exception("Unexpected error while collecting %s", source.id)
        result.status = "error"
        result.error = f"Unexpected {type(exc).__name__}: {exc}"

    if result.status == "error":
        logger.error("Source %s failed: %s", source.id, result.error)

    if storage is not None:
        storage.record_run(
            source_id=source.id,
            started_at=started_at,
            finished_at=now(),
            status=result.status,
            entries_found=result.entries_found,
            items_new=result.items_new,
            entries_skipped=result.entries_skipped,
            error=result.error,
        )
    return result


def collect_all(
    sources: Iterable[Source],
    storage: Storage | None,
    fetch: Callable[[str], bytes] = fetch_url,
) -> list[SourceResult]:
    return [collect_source(source, storage, fetch=fetch) for source in sources]
