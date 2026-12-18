"""Core data structures shared by all Judy_Abbot modules."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    """A feed that Judy_Abbot monitors (loaded from sources.toml)."""

    id: str
    name: str
    url: str
    category: str
    enabled: bool = True
    short_name: str = ""  # e.g. "vLLM" - shown before release titles like "v0.32.0"
    about: str = ""       # one-line Arabic description shown with each item
    type: str = "feed"    # "feed" (RSS/Atom), "hf_trending_models", "hf_daily_papers"


@dataclass(frozen=True)
class RawEntry:
    """One feed entry exactly as found in the feed, before normalization.

    Every field is optional because real-world feeds are often incomplete.
    """

    title: str | None = None
    link: str | None = None
    external_id: str | None = None
    summary: str | None = None
    author: str | None = None
    published: str | None = None
    updated: str | None = None


@dataclass(frozen=True)
class NewsItem:
    """A normalized item, ready to be stored.

    Date fields:
    - published_at: publication time reported by the feed (ISO 8601, UTC),
      or None when the feed gives no usable date. Never filled with collection time.
    - published_raw: the original date string from the feed, kept for auditing.
    - updated_at: last-updated time reported by the feed, if any.
    - collected_at: when Judy_Abbot fetched the item (ISO 8601, UTC).
    """

    item_key: str
    source_id: str
    source_name: str
    category: str
    title: str
    url: str | None
    canonical_url: str | None
    external_id: str | None
    summary: str
    author: str | None
    published_at: str | None
    published_raw: str | None
    updated_at: str | None
    collected_at: str
    content_hash: str
