"""Daily briefings and important-item alerts sent through Telegram.

Rules:
- An item is sent at most once (alert OR briefing), tracked in the notifications table.
- Items are marked as sent only after Telegram confirms delivery.
- All feed text and all AI text is HTML-escaped: both are untrusted input.

Layout: Arabic-first, so every line starts with an Arabic word or a symbol followed
by Arabic - Telegram then aligns the whole message right-to-left consistently.
"""

import re
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from html import escape as _html_escape
from pathlib import Path

from .config import ConfigError
from .explainer import Explainer, Explanation, Overview, Term, explain_and_store
from .models import Source
from .storage import Storage
from .telegram import MAX_MESSAGE_CHARS, send_to_all
from .trends import Trend, find_trends

MAX_TITLE_CHARS = 200
TOP_ITEMS = 3
MAX_TERMS_SHOWN = 5
MAX_TRENDS_SHOWN = 3
TREND_REPEAT_DAYS = 7  # show the same trending name at most once a week
SEPARATOR = "━━━━━━━━━━━━"

ARABIC_MONTHS = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس",
                 "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]
ARABIC_WEEKDAYS = ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]

# Short tag shown next to the source: what kind of item this is.
CATEGORY_TAGS = {
    "lab_blog": "مدونة رسمية",
    "engineering_blog": "مدونة تقنية",
    "research": "ورقة أولية",
    "release": "إصدار مكتبة",
    "model_hub": "نموذج رائج",
    "newsletter": "نشرة",
    "news": "مصدر إعلامي",
    "community": "نقاش",
}

AI_NOTE = "صاغ النصوص Gemini آلياً من المصادر نفسها؛ التفاصيل والأرقام الدقيقة في الروابط."


def escape(text: str, quote: bool = False) -> str:
    """HTML-escape untrusted text. Quotes only need escaping inside attributes (links)."""
    return _html_escape(text, quote=quote)


@dataclass(frozen=True)
class NotifySettings:
    briefing_hours: float = 24
    briefing_max_items: int = 10
    briefing_max_per_source: int = 3
    briefing_min_score: float = 12
    briefing_send_after_hour: float = 8  # local time; used by the scheduled `run`
    briefing_max_releases: int = 25      # "new models & releases" section (no score filter)
    alert_hours: float = 24
    alert_min_score: float = 25
    alert_max_per_run: int = 3


@dataclass
class NotifyResult:
    kind: str
    items_selected: int = 0
    messages_sent: int = 0
    item_keys_sent: list[str] = field(default_factory=list)
    preview: list[str] = field(default_factory=list)  # message texts (dry run or sent)
    items_covered: int = 0          # qualified but not shown (briefing only)
    items_explained: int = 0        # items that got an AI explanation
    terms_shown: list[str] = field(default_factory=list)  # terms explained at the end
    trends: list[str] = field(default_factory=list)     # trending names shown
    skipped_reason: str | None = None


def load_notify_settings(path: Path | str) -> NotifySettings:
    """Read the [briefing] and [alerts] sections of interests.toml."""
    try:
        with Path(path).open("rb") as f:
            data = tomllib.load(f)
    except (FileNotFoundError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Cannot read notification settings from {path}: {exc}") from exc

    briefing = data.get("briefing", {})
    alerts = data.get("alerts", {})
    defaults = NotifySettings()
    values = {
        "briefing_hours": briefing.get("hours", defaults.briefing_hours),
        "briefing_max_items": briefing.get("max_items", defaults.briefing_max_items),
        "briefing_max_per_source": briefing.get("max_per_source", defaults.briefing_max_per_source),
        "briefing_min_score": briefing.get("min_score", defaults.briefing_min_score),
        "briefing_send_after_hour": briefing.get("send_after_hour",
                                                 defaults.briefing_send_after_hour),
        "briefing_max_releases": briefing.get("max_releases", defaults.briefing_max_releases),
        "alert_hours": alerts.get("hours", defaults.alert_hours),
        "alert_min_score": alerts.get("min_score", defaults.alert_min_score),
        "alert_max_per_run": alerts.get("max_per_run", defaults.alert_max_per_run),
    }
    for name, value in values.items():
        if not isinstance(value, (int, float)) or value < 0:
            raise ConfigError(f"Notification setting '{name}' must be a non-negative number.")
    return NotifySettings(**values)


# ---------- Selection ----------

def cutoff_iso(hours: float, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return (now - timedelta(hours=hours)).isoformat(timespec="seconds")


def pick_diverse(rows: list, max_items: int, max_per_source: int) -> list:
    """Take the best rows (already sorted by score) with at most N per source.

    Without this, a high-volume feed like arXiv would fill every briefing.
    """
    picked, per_source, titles = [], {}, set()
    for row in rows:
        count = per_source.get(row["source_id"], 0)
        if count >= max_per_source:
            continue
        title_key = " ".join(row["title"].lower().split())
        if title_key in titles:  # same paper/story from two sources (e.g. arXiv + HF Papers)
            continue
        picked.append(row)
        titles.add(title_key)
        per_source[row["source_id"]] = count + 1
        if len(picked) >= max_items:
            break
    return picked


# Pre-releases are previews, not something to use yet: "v1.2rc1", "3.16.0 alpha 2", "2.0.0-beta".
PRE_RELEASE_RE = re.compile(r"(?i)(?<![a-z])(rc|alpha|beta|dev|preview|nightly)\.?\d*(?![a-z])")
VERSION_RE = re.compile(r"\d+\.\d+")
# A model name alone is not a release ("Gemini is down"); an announcement word is.
RELEASE_TOPICS = ("release_announcement(title)", "python_ecosystem(title)")


def is_new_release(row) -> bool:
    """A new model, a new library version, or Python-ecosystem news - shown regardless of score.

    Research papers are excluded: they often *use* a model ("fine-tuning Llama ...")
    without releasing anything.
    """
    title = row["title"] or ""
    if PRE_RELEASE_RE.search(title):
        return False
    category = row["category"]
    if category == "release":
        return VERSION_RE.search(title) is not None  # skip tags like "stable"
    if category == "model_hub":
        return True
    if category == "research":
        return False
    reasons = row["score_reasons"] or ""
    return any(topic in reasons for topic in RELEASE_TOPICS)


def pick_releases(candidates: list, exclude: set[str], limit: int) -> list:
    """All new releases not already shown elsewhere: models first, then libraries."""
    seen_titles, picked = set(), []
    for row in candidates:
        if row["item_key"] in exclude or not is_new_release(row):
            continue
        title_key = " ".join(row["title"].lower().split())
        if title_key in seen_titles:
            continue
        seen_titles.add(title_key)
        picked.append(row)
    picked.sort(key=lambda r: 1 if r["category"] == "release" else 0)  # stable: keeps score order
    return picked[:limit]


def merge_same_stories(overview: Overview | None) -> tuple[set[str], dict[str, int]]:
    """From the editor's same-story groups: (keys to drop, {kept key: number of extra sources}).

    The kept item is the first of each group, unless another member is a top pick.
    """
    duplicates, extra = set(), {}
    if not overview:
        return duplicates, extra
    for group in overview.same_story_groups:
        keep = next((k for k in group if k in overview.top_keys), group[0])
        extra[keep] = len(group) - 1
        duplicates.update(k for k in group if k != keep)
    return duplicates, extra


def split_top(rows: list, overview: Overview | None, top_n: int = TOP_ITEMS,
              fill_from: list | None = None) -> tuple[list, list]:
    """Top stories (the editor's pick if available, else best scores) and the rest.

    `fill_from` limits which rows may fill empty top slots (default: all rows).
    """
    by_key = {row["item_key"]: row for row in rows}
    top_keys = [k for k in (overview.top_keys if overview else []) if k in by_key][:top_n]
    for row in rows if fill_from is None else fill_from:  # fill up from the score order
        if len(top_keys) >= top_n:
            break
        if row["item_key"] not in top_keys:
            top_keys.append(row["item_key"])
    top = [by_key[k] for k in top_keys]
    rest = [row for row in rows if row["item_key"] not in top_keys]
    return top, rest


# ---------- Formatting (Telegram HTML) ----------

def _safe_link(url: str | None) -> str | None:
    if url and url.lower().startswith(("http://", "https://")):
        return escape(url, quote=True)
    return None


def arabic_date(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        moment = datetime.fromisoformat(iso).astimezone()
    except ValueError:
        return ""
    return f"{moment.day} {ARABIC_MONTHS[moment.month - 1]}"


def item_date(row) -> str:
    if row["published_at"]:
        return arabic_date(row["published_at"])
    if row["updated_at"]:
        return f"حُدّث {arabic_date(row['updated_at'])}"
    return ""


def display_title(row, source: Source | None) -> str:
    """Release titles are often just "v0.32.0"; prefix the library name."""
    title = row["title"]
    if source and source.short_name and row["category"] == "release" \
            and source.short_name.lower() not in title.lower():
        title = f"{source.short_name} {title}"
    return title if len(title) <= MAX_TITLE_CHARS else title[:MAX_TITLE_CHARS] + "…"


def source_label(row, source: Source | None) -> str:
    return (source.short_name if source and source.short_name else row["source_name"])


def format_source_line(row, source: Source | None) -> str:
    """'🔗 المصدر: NVIDIA · مدونة تقنية · 10 نوفمبر' (starts in Arabic -> right-to-left)."""
    parts = [escape(source_label(row, source))]
    tag = CATEGORY_TAGS.get(row["category"])
    if tag:
        parts.append(tag)
    date = item_date(row)
    if date:
        parts.append(date)
    link = _safe_link(row["url"])
    label = f'<a href="{link}">المصدر</a>' if link else "المصدر"
    return f"🔗 {label}: " + " · ".join(parts)


def _extra_note(extra_sources: int) -> str:
    return f" <i>(+{extra_sources} مصادر)</i>" if extra_sources > 1 else (
        " <i>(+مصدر آخر)</i>" if extra_sources == 1 else "")


def format_top_item(row, index: int, explanation: Explanation | None,
                    source: Source | None = None, extra_sources: int = 0) -> str:
    if explanation:
        lines = [f"<b>{index}. {escape(explanation.headline)}</b>",
                 escape(explanation.explanation)]
    else:  # no AI text available: original title only
        lines = [f"<b>{index}. {escape(display_title(row, source))}</b>"]
    lines.append(format_source_line(row, source) + _extra_note(extra_sources))
    return "\n".join(lines)


def format_brief_item(row, explanation: Explanation | None, source: Source | None = None,
                      extra_sources: int = 0) -> str:
    link = _safe_link(row["url"])
    more = f' <a href="{link}">← المصدر</a>' if link else ""
    more += _extra_note(extra_sources)
    if explanation:
        return f"• <b>{escape(explanation.headline)}:</b> {escape(explanation.brief)}{more}"
    tag = CATEGORY_TAGS.get(row["category"], "")
    return f"• <b>{escape(display_title(row, source))}</b> ({tag}){more}"


def format_trends(trends: list[Trend]) -> str:
    parts = []
    for trend in trends[:MAX_TRENDS_SHOWN]:
        link = _safe_link(trend.example["url"]) if trend.example else None
        name = escape(trend.name)
        name = f'<a href="{link}">{name}</a>' if link else name
        parts.append(f"{name} ({trend.items} عناصر)")
    return "🔥 <b>رائج الآن:</b> " + "، ".join(parts)


def format_glossary(terms: list[tuple[str, Term]]) -> str:
    lines = ["📚 <b>مصطلحات:</b>"]
    lines += [f"• <b>{escape(t.term)}</b>: {escape(t.meaning)}" for _, t in terms]
    return "\n".join(lines)


def build_messages(header: str, blocks: list[tuple[list[str], str]],
                   limit: int = MAX_MESSAGE_CHARS) -> list[tuple[str, list[str]]]:
    """Pack (item_keys, text) blocks into messages under Telegram's size limit.

    Returns [(message_text, [item_keys in that message]), ...].
    """
    messages: list[tuple[str, list[str]]] = []
    current, keys = header, []
    for block_keys, block in blocks:
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) > limit and current:
            messages.append((current, keys))  # message full: start a new one
            current, keys = block, list(block_keys)
        else:
            current = candidate
            keys.extend(block_keys)
    messages.append((current, keys))
    return messages


# ---------- Sending ----------

def message_terms(rows: list, explanations: dict[str, Explanation]) -> list[tuple[str, Term]]:
    """Terms used in this message, in item order, deduplicated: [(item_key, Term)].

    Terms explained in earlier messages are repeated on purpose: the reader is not
    expected to remember them.
    """
    seen, result = set(), []
    for row in rows:
        exp = explanations.get(row["item_key"])
        for term in exp.terms if exp else []:
            key = term.term.lower()
            if key not in seen:
                seen.add(key)
                result.append((row["item_key"], term))
    return result[:MAX_TERMS_SHOWN]


def _send_and_record(kind: str, header: str, blocks: list, storage: Storage, client,
                     chat_id: str, dry_run: bool, now_iso: str, result: NotifyResult) -> None:
    for text, keys in build_messages(header, blocks):
        result.preview.append(text)
        if dry_run:
            continue
        send_to_all(client, chat_id, text, parse_mode="HTML")  # raises if nobody got it
        storage.mark_notified(keys, kind, now_iso)
        result.messages_sent += 1
        result.item_keys_sent.extend(keys)


def _footer_blocks(rows, explanations, trends) -> tuple[list, list]:
    blocks = []
    if trends:
        blocks.append(([], format_trends(trends)))
    terms = message_terms(rows, explanations)
    if terms:
        blocks.append(([], format_glossary(terms)))
    if explanations:
        blocks.append(([], f"<i>{AI_NOTE}</i>"))
    return blocks, terms


def briefing_sent_today(storage: Storage, now: datetime) -> bool:
    """True if a briefing was already sent on the current *local* calendar day."""
    last = storage.last_briefing_at()
    if not last:
        return False
    return datetime.fromisoformat(last).astimezone().date() == now.astimezone().date()


def briefing_due(storage: Storage, settings: NotifySettings, now: datetime | None = None) -> bool:
    """For the hourly schedule: past the send hour (local time) and not yet sent today."""
    now = now or datetime.now(timezone.utc)
    local = now.astimezone()
    past_send_hour = local.hour + local.minute / 60 >= settings.briefing_send_after_hour
    return past_send_hour and not briefing_sent_today(storage, now)


def _about(sources: dict[str, Source]) -> dict[str, str]:
    return {sid: s.about for sid, s in sources.items() if s.about}


def send_briefing(storage: Storage, client, chat_id: str, settings: NotifySettings,
                  dry_run: bool = False, now: datetime | None = None,
                  force: bool = False, resend: bool = False,
                  explainer: Explainer | None = None,
                  sources: dict[str, Source] | None = None) -> NotifyResult:
    """Send one briefing that covers every qualifying item in the window.

    Items that qualify but don't make the cut (per-source cap / max_items) are
    marked 'briefing_covered', so they don't drip into later briefings. They
    remain in the database and visible with `python main.py top`.

    `resend` sends the items of the last briefing again (e.g. after the texts were improved)
    and leaves the daily schedule as it is.
    """
    now = now or datetime.now(timezone.utc)
    sources = sources or {}
    now_iso = now.isoformat(timespec="seconds")

    if not dry_run and not force and not resend and briefing_sent_today(storage, now):
        return NotifyResult(kind="briefing", skipped_reason="today's briefing was already sent")

    candidates = storage.unnotified_items(
        since=cutoff_iso(settings.briefing_hours, now), min_score=settings.briefing_min_score
    )
    rows = pick_diverse(candidates, settings.briefing_max_items, settings.briefing_max_per_source)
    selected = {row["item_key"] for row in rows}

    # Every new model / library version / Python news item, whatever its score.
    all_recent = storage.unnotified_items(since=cutoff_iso(settings.briefing_hours, now),
                                          min_score=0)
    releases = pick_releases(all_recent, exclude=selected, limit=settings.briefing_max_releases)
    selected |= {row["item_key"] for row in releases}
    covered = [row["item_key"] for row in candidates if row["item_key"] not in selected]

    if resend:
        again = storage.last_briefing_items()
        if not again:
            return NotifyResult(kind="briefing", skipped_reason="there is no briefing to resend")
        rows = [r for r in again if r["score"] >= settings.briefing_min_score
                ][:settings.briefing_max_items]
        selected = {row["item_key"] for row in rows}
        releases = [r for r in again if r["item_key"] not in selected]
        covered = []

    shown_recently = storage.recently_shown_trends(cutoff_iso(TREND_REPEAT_DAYS * 24, now))
    if resend:
        shown_recently -= storage.last_briefing_trends()
    trends = [t for t in find_trends(storage, now=now) if t.key not in shown_recently]

    result = NotifyResult(kind="briefing", items_selected=len(rows) + len(releases),
                          items_covered=len(covered))
    explanations = explain_and_store(rows + releases, storage, explainer, now_iso,
                                     _about(sources), improve=resend)
    result.items_explained = len(explanations)
    overview = (explainer.overview(rows + releases, explanations)
                if explainer and explanations else None)

    # The same story from several sources (e.g. a model launch on a lab blog, a news site and
    # Hacker News) is shown once, with a "+N sources" note. Duplicates still count as sent.
    duplicates, extra_sources = merge_same_stories(overview)
    rows = [row for row in rows if row["item_key"] not in duplicates]
    releases = [row for row in releases if row["item_key"] not in duplicates]

    local = now.astimezone()
    header = (f"📰 <b>موجز Judy_Abbot</b> · {ARABIC_WEEKDAYS[local.weekday()]} "
              f"{local.day} {ARABIC_MONTHS[local.month - 1]}"
              + (" · نسخة محدّثة" if resend else ""))
    if overview:
        header += f"\n\n<b>خلاصة اليوم:</b> {escape(overview.text)}"
    elif rows or releases:
        header += (f"\n\nأبرز {len(rows) + len(releases)} عناصر جديدة من آخر "
                   f"{settings.briefing_hours:g} ساعة.")
    else:
        header += f"\n\nلا جديد مهماً في آخر {settings.briefing_hours:g} ساعة."

    blocks: list[tuple[list[str], str]] = []
    # The editor may pick a release as a top story (a big model launch is both); empty
    # slots are filled from the ranked news only.
    top, _ = split_top(rows + releases, overview, fill_from=rows)
    top_keys = {row["item_key"] for row in top}
    rest = [row for row in rows if row["item_key"] not in top_keys]
    releases = [row for row in releases if row["item_key"] not in top_keys]

    def extra(row) -> int:
        return extra_sources.get(row["item_key"], 0)

    for i, row in enumerate(top, start=1):
        text = format_top_item(row, i, explanations.get(row["item_key"]),
                               sources.get(row["source_id"]), extra(row))
        if i == 1:
            text = f"{SEPARATOR}\n⭐ <b>الأهم اليوم</b>\n\n{text}"
        blocks.append(([row["item_key"]], text))
    if rest:
        lines = [format_brief_item(row, explanations.get(row["item_key"]),
                                   sources.get(row["source_id"]), extra(row)) for row in rest]
        blocks.append(([row["item_key"] for row in rest],
                       f"{SEPARATOR}\n📌 <b>باختصار</b>\n\n" + "\n\n".join(lines)))
    for i, row in enumerate(releases):  # one block per line, so long lists split cleanly
        text = format_brief_item(row, explanations.get(row["item_key"]),
                                 sources.get(row["source_id"]), extra(row))
        if i == 0:
            text = (f"{SEPARATOR}\n🆕 <b>نماذج وإصدارات جديدة</b> ({len(releases)})\n"
                    f"<i>كل الجديد من نماذج ومكتبات وأدوات Python، مهما كانت أهميته.</i>\n\n{text}")
        blocks.append(([row["item_key"]], text))

    footer, terms = _footer_blocks(top + rest + releases, explanations, trends)
    if footer:
        footer[0] = (footer[0][0], f"{SEPARATOR}\n{footer[0][1]}")
    blocks += footer
    result.trends = [t.name for t in trends[:MAX_TRENDS_SHOWN]]
    result.terms_shown = [t.term for _, t in terms]

    _send_and_record("briefing", header, blocks, storage, client, chat_id, dry_run, now_iso, result)
    if not dry_run:  # reached only if every message was delivered
        storage.mark_notified(covered + sorted(duplicates), "briefing_covered", now_iso)
        if not resend:
            storage.record_briefing(now_iso, len(rows) + len(releases))
        if terms:
            storage.add_terms([(t.term.lower(), t.term, t.meaning, key, now_iso)
                               for key, t in terms])
        if trends and not resend:
            storage.record_trends_shown([t.key for t in trends[:MAX_TRENDS_SHOWN]], now_iso)
    return result


def send_alerts(storage: Storage, client, chat_id: str, settings: NotifySettings,
                dry_run: bool = False, now: datetime | None = None,
                explainer: Explainer | None = None,
                sources: dict[str, Source] | None = None) -> NotifyResult:
    now = now or datetime.now(timezone.utc)
    sources = sources or {}
    now_iso = now.isoformat(timespec="seconds")
    rows = storage.unnotified_items(
        since=cutoff_iso(settings.alert_hours, now),
        min_score=settings.alert_min_score,
        limit=settings.alert_max_per_run,
    )
    result = NotifyResult(kind="alert", items_selected=len(rows))
    if not rows:
        return result  # nothing important: stay silent

    explanations = explain_and_store(rows, storage, explainer, now_iso, _about(sources))
    result.items_explained = len(explanations)
    header = "🚨 <b>تنبيه Judy_Abbot:</b> خبر مهم الآن"
    blocks = [([row["item_key"]], format_top_item(row, i, explanations.get(row["item_key"]),
                                                  sources.get(row["source_id"])))
              for i, row in enumerate(rows, start=1)]
    terms = message_terms(rows, explanations)
    if terms:
        blocks.append(([], format_glossary(terms)))
    result.terms_shown = [t.term for _, t in terms]

    _send_and_record("alert", header, blocks, storage, client, chat_id, dry_run, now_iso, result)
    if not dry_run and terms:
        storage.add_terms([(t.term.lower(), t.term, t.meaning, key, now_iso) for key, t in terms])
    return result
