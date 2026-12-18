"""Parse RSS 2.0, RSS 1.0 (RDF), and Atom feeds into RawEntry objects.

Uses only the standard library (xml.etree.ElementTree). Feed content is
untrusted: we only extract text from it, never execute or follow it.
"""

import json
import xml.etree.ElementTree as ET

from .models import RawEntry, Source

UTF8_BOM = b"\xef\xbb\xbf"


class FeedParseError(Exception):
    """Raised when a document is not a feed we can read."""


def _local(tag: str) -> str:
    """'{http://www.w3.org/2005/Atom}title' -> 'title'."""
    return tag.rsplit("}", 1)[-1]


def _children(element: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in element if _local(child.tag) == name]


def _text(element: ET.Element | None) -> str | None:
    if element is None:
        return None
    text = "".join(element.itertext()).strip()
    return text or None


def _first_text(element: ET.Element, *names: str) -> str | None:
    """Return the first non-empty text among child elements with these names."""
    for name in names:
        for child in _children(element, name):
            text = _text(child)
            if text:
                return text
    return None


def parse_source(source: Source, data: bytes) -> list[RawEntry]:
    """Parse a downloaded document according to the source's type."""
    if source.type == "hf_trending_models":
        return parse_hf_trending_models(_load_json_list(data))
    if source.type == "hf_daily_papers":
        return parse_hf_daily_papers(_load_json_list(data))
    return parse_feed(data)


def _load_json_list(data: bytes) -> list:
    try:
        value = json.loads(data)
    except ValueError as exc:
        raise FeedParseError(f"Malformed JSON: {exc}") from exc
    if not isinstance(value, list):
        raise FeedParseError("Expected a JSON list")
    return value


def _is_language_tag(tag: str) -> bool:
    return len(tag) == 2 and tag.isalpha()  # "en", "ar", "jw" (but keep "moe", "rag", "sft")


def parse_hf_trending_models(models: list) -> list[RawEntry]:
    """Hugging Face /api/models?sort=trendingScore -> one entry per model."""
    entries = []
    for model in models:
        if not isinstance(model, dict) or not isinstance(model.get("id"), str):
            continue
        model_id = model["id"]
        task = model.get("pipeline_tag")
        tags = [t for t in model.get("tags", []) if isinstance(t, str)
                and not _is_language_tag(t) and not t.startswith("region:")]
        summary = (
            f"Model trending on Hugging Face. Task: {task or 'unknown'}. "
            f"Library: {model.get('library_name') or 'unknown'}. "
            f"Likes: {model.get('likes', '?')}, downloads: {model.get('downloads', '?')}. "
            f"Tags: {', '.join(tags[:12])}."
        )
        entries.append(RawEntry(
            title=f"{model_id} ({task})" if task else model_id,
            link=f"https://huggingface.co/{model_id}",
            external_id=f"hf-model:{model_id}",
            summary=summary,
            author=model_id.split("/")[0] if "/" in model_id else None,
            published=model.get("createdAt"),  # when the model repo was created
        ))
    return entries


def parse_hf_daily_papers(papers: list) -> list[RawEntry]:
    """Hugging Face /api/daily_papers -> community-curated popular papers."""
    entries = []
    for wrapper in papers:
        paper = wrapper.get("paper") if isinstance(wrapper, dict) else None
        if not isinstance(paper, dict) or not paper.get("id"):
            continue
        upvotes = paper.get("upvotes")
        summary = paper.get("summary") or ""
        if upvotes is not None:
            summary = f"Upvotes on Hugging Face Papers: {upvotes}. {summary}"
        entries.append(RawEntry(
            title=paper.get("title"),
            link=f"https://huggingface.co/papers/{paper['id']}",
            external_id=f"hf-paper:{paper['id']}",
            summary=summary,
            published=paper.get("publishedAt"),
        ))
    return entries


def parse_feed(data: bytes) -> list[RawEntry]:
    """Parse feed bytes. Raises FeedParseError for malformed or unknown documents."""
    if data.startswith(UTF8_BOM):
        data = data[len(UTF8_BOM):]
    data = data.lstrip()
    if not data:
        raise FeedParseError("Empty document")

    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise FeedParseError(f"Malformed XML: {exc}") from exc

    root_name = _local(root.tag)
    if root_name == "feed":
        return [_parse_atom_entry(entry) for entry in _children(root, "entry")]
    if root_name == "rss":
        channels = _children(root, "channel")
        if not channels:
            raise FeedParseError("RSS document has no <channel>")
        return [_parse_rss_item(item) for item in _children(channels[0], "item")]
    if root_name == "RDF":
        return [_parse_rss_item(item) for item in _children(root, "item")]
    raise FeedParseError(f"Unsupported feed format: root element <{root_name}>")


def _parse_rss_item(item: ET.Element) -> RawEntry:
    # <link> usually holds text; some feeds put the URL in an href attribute.
    link = _first_text(item, "link")
    if not link:
        for child in _children(item, "link"):
            if child.get("href"):
                link = child.get("href")
                break

    return RawEntry(
        title=_first_text(item, "title"),
        link=link,
        external_id=_first_text(item, "guid"),
        summary=_first_text(item, "description", "encoded", "summary"),
        author=_first_text(item, "creator", "author"),
        published=_first_text(item, "pubDate", "date"),
        updated=None,
    )


def _parse_atom_entry(entry: ET.Element) -> RawEntry:
    link = None
    for child in _children(entry, "link"):
        if child.get("rel", "alternate") == "alternate" and child.get("href"):
            link = child.get("href")
            break

    author = None
    for author_el in _children(entry, "author"):
        author = _first_text(author_el, "name")
        if author:
            break

    return RawEntry(
        title=_first_text(entry, "title"),
        link=link,
        external_id=_first_text(entry, "id"),
        summary=_first_text(entry, "summary", "content"),
        author=author,
        published=_first_text(entry, "published"),
        updated=_first_text(entry, "updated"),
    )
