"""Local, explainable relevance scoring based on interests.toml (no AI, no cost).

Every score comes with "reasons" (which topics/penalties matched and where),
so you can always see why an item ranked high or low.
"""

import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .config import ConfigError
from .normalize import utc_now_iso

SUMMARY_ONLY_FACTOR = 0.5
DEFAULT_MAX_SUMMARY_POINTS = 8.0
MAX_SCORED_SUMMARY_CHARS = 1000  # long summaries must not gain points just by being long
MATCH_IN_CHOICES = ("title", "summary", "both")


@dataclass(frozen=True)
class Rule:
    """A topic (adds points) or a penalty (removes points)."""

    name: str
    weight: float
    regex: re.Pattern
    match_in: str = "title"  # used by penalties only


@dataclass(frozen=True)
class Interests:
    topics: list[Rule]
    penalties: list[Rule]
    category_base: dict[str, float]
    max_summary_points: float = DEFAULT_MAX_SUMMARY_POINTS


@dataclass(frozen=True)
class ScoreResult:
    score: float
    reasons: list[str]


def keyword_to_regex(keyword: str) -> str:
    """Whole-word, plural-tolerant regex for a literal keyword or phrase.

    Word boundaries are only added on sides that end in a letter/digit, so
    keywords like "gpt-" still match "gpt-5".
    """
    keyword = keyword.strip().lower()
    body = re.escape(keyword)
    prefix = r"\b" if keyword[:1].isalnum() else ""
    suffix = r"(?:s|es)?\b" if keyword[-1:].isalnum() else ""
    return prefix + body + suffix


def _build_rule(raw: dict, kind: str, index: int) -> Rule:
    name = raw.get("name")
    weight = raw.get("weight")
    if not isinstance(name, str) or not name.strip():
        raise ConfigError(f"{kind} #{index} is missing 'name'.")
    if not isinstance(weight, (int, float)) or weight < 0:
        raise ConfigError(f"{kind} '{name}' needs a non-negative numeric 'weight'.")

    parts = [keyword_to_regex(k) for k in raw.get("keywords", []) if str(k).strip()]
    for pattern in raw.get("patterns", []):
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ConfigError(f"{kind} '{name}' has an invalid pattern {pattern!r}: {exc}") from exc
        parts.append(f"(?:{pattern})")
    if not parts:
        raise ConfigError(f"{kind} '{name}' needs at least one keyword or pattern.")

    match_in = raw.get("match_in", "title")
    if match_in not in MATCH_IN_CHOICES:
        raise ConfigError(f"{kind} '{name}': match_in must be one of {MATCH_IN_CHOICES}.")

    return Rule(name=name.strip(), weight=float(weight),
                regex=re.compile("|".join(parts), re.IGNORECASE), match_in=match_in)


def load_interests(path: Path | str) -> Interests:
    path = Path(path)
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError as exc:
        raise ConfigError(f"Interests file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {path}: {exc}") from exc

    topics = [_build_rule(raw, "Topic", i) for i, raw in enumerate(data.get("topics", []), 1)]
    penalties = [_build_rule(raw, "Penalty", i)
                 for i, raw in enumerate(data.get("penalties", []), 1)]
    category_base = {str(k): float(v) for k, v in data.get("categories", {}).items()}
    max_summary = data.get("scoring", {}).get("max_summary_points", DEFAULT_MAX_SUMMARY_POINTS)
    if not isinstance(max_summary, (int, float)) or max_summary < 0:
        raise ConfigError("scoring.max_summary_points must be a non-negative number.")
    return Interests(topics=topics, penalties=penalties, category_base=category_base,
                     max_summary_points=float(max_summary))


def score_item(title: str, summary: str, category: str, interests: Interests) -> ScoreResult:
    title = title or ""
    summary = (summary or "")[:MAX_SCORED_SUMMARY_CHARS]
    reasons: list[str] = []

    score = interests.category_base.get(category, 0.0)
    if score:
        reasons.append(f"+{score:g} category:{category}")

    summary_budget = interests.max_summary_points
    for topic in interests.topics:
        if topic.regex.search(title):
            points, where = topic.weight, "title"
        elif summary_budget > 0 and topic.regex.search(summary):
            points = min(topic.weight * SUMMARY_ONLY_FACTOR, summary_budget)
            summary_budget -= points
            where = "summary"
        else:
            continue
        score += points
        reasons.append(f"+{points:g} {topic.name}({where})")

    for penalty in interests.penalties:
        text = {"title": title, "summary": summary, "both": f"{title}\n{summary}"}[penalty.match_in]
        if penalty.regex.search(text):
            score -= penalty.weight
            reasons.append(f"-{penalty.weight:g} {penalty.name}")

    return ScoreResult(score=round(max(score, 0.0), 1), reasons=reasons)


def score_stored_items(storage, interests: Interests, rescore_all: bool = False) -> int:
    """Score items in the database. By default only items never scored before."""
    rows = storage.items_for_scoring(rescore_all=rescore_all)
    scored_at = utc_now_iso()
    updates = []
    for row in rows:
        result = score_item(row["title"], row["summary"], row["category"], interests)
        updates.append((result.score, json.dumps(result.reasons), scored_at, row["item_key"]))
    storage.update_scores(updates)
    return len(updates)
