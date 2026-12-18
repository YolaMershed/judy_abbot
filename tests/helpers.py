"""Shared helpers for tests. Tests never touch the internet."""

from pathlib import Path

from judy_abbot.models import Source

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def read_fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def make_source(source_id: str = "example", url: str = "https://example.com/feed.xml") -> Source:
    return Source(id=source_id, name="Example Source", url=url, category="test")
