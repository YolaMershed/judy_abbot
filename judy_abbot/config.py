"""Project paths and source configuration loading."""

import tomllib
from pathlib import Path

from .models import Source

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCES_PATH = PROJECT_ROOT / "sources.toml"
DEFAULT_INTERESTS_PATH = PROJECT_ROOT / "interests.toml"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "judy_abbot.db"

REQUIRED_FIELDS = ("id", "name", "url")
SOURCE_TYPES = ("feed", "hf_trending_models", "hf_daily_papers")


class ConfigError(ValueError):
    """Raised when sources.toml is missing or invalid."""


def load_sources(
    path: Path | str = DEFAULT_SOURCES_PATH,
    include_disabled: bool = False,
) -> list[Source]:
    """Read sources.toml and return the configured sources."""
    path = Path(path)
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError as exc:
        raise ConfigError(f"Sources file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {path}: {exc}") from exc

    raw_sources = data.get("sources", [])
    if not isinstance(raw_sources, list):
        raise ConfigError("'sources' must be a list of [[sources]] tables.")

    sources: list[Source] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_sources, start=1):
        for field in REQUIRED_FIELDS:
            value = raw.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"Source #{index} is missing required field '{field}'.")

        source_id = raw["id"].strip()
        if source_id in seen_ids:
            raise ConfigError(f"Duplicate source id: '{source_id}'.")
        seen_ids.add(source_id)

        url = raw["url"].strip()
        if not url.startswith(("http://", "https://")):
            raise ConfigError(f"Source '{source_id}' has a non-HTTP URL: {url}")

        source = Source(
            id=source_id,
            name=raw["name"].strip(),
            url=url,
            category=str(raw.get("category", "general")).strip() or "general",
            enabled=bool(raw.get("enabled", True)),
            short_name=str(raw.get("short_name", "")).strip(),
            about=str(raw.get("about", "")).strip(),
            type=str(raw.get("type", "feed")).strip(),
        )
        if source.type not in SOURCE_TYPES:
            raise ConfigError(f"Source '{source_id}' has unknown type '{source.type}'. "
                              f"Use one of: {', '.join(SOURCE_TYPES)}.")
        if source.enabled or include_disabled:
            sources.append(source)

    return sources
