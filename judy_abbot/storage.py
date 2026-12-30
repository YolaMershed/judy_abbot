"""SQLite storage for collected items and collection-run history."""

import sqlite3
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from .models import NewsItem

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    item_key       TEXT NOT NULL UNIQUE,
    source_id      TEXT NOT NULL,
    source_name    TEXT NOT NULL,
    category       TEXT NOT NULL,
    title          TEXT NOT NULL,
    url            TEXT,
    canonical_url  TEXT UNIQUE,
    external_id    TEXT,
    summary        TEXT NOT NULL DEFAULT '',
    author         TEXT,
    published_at   TEXT,
    published_raw  TEXT,
    updated_at     TEXT,
    collected_at   TEXT NOT NULL,
    content_hash   TEXT NOT NULL,
    score          REAL,
    score_reasons  TEXT,
    scored_at      TEXT,
    explanation_ar     TEXT,
    explanation_model  TEXT,
    explained_at       TEXT
);
CREATE INDEX IF NOT EXISTS idx_items_published_at ON items(published_at);
CREATE INDEX IF NOT EXISTS idx_items_source_id ON items(source_id);

CREATE TABLE IF NOT EXISTS collection_runs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id        TEXT NOT NULL,
    started_at       TEXT NOT NULL,
    finished_at      TEXT NOT NULL,
    status           TEXT NOT NULL,
    entries_found    INTEGER NOT NULL DEFAULT 0,
    items_new        INTEGER NOT NULL DEFAULT 0,
    entries_skipped  INTEGER NOT NULL DEFAULT 0,
    error            TEXT
);

-- One row per item sent to Telegram, so nothing is ever sent twice.
CREATE TABLE IF NOT EXISTS notifications (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    item_key  TEXT NOT NULL,
    kind      TEXT NOT NULL,   -- 'briefing' or 'alert'
    sent_at   TEXT NOT NULL,
    UNIQUE (item_key, kind)
);

-- Technical terms already explained to the user, so each is taught only once.
CREATE TABLE IF NOT EXISTS glossary (
    term_key        TEXT PRIMARY KEY,   -- lowercased term
    term            TEXT NOT NULL,
    meaning_ar      TEXT NOT NULL,
    first_item_key  TEXT,
    first_shown_at  TEXT NOT NULL
);

-- Trending names already shown, so the same trend is not repeated every day.
CREATE TABLE IF NOT EXISTS trends_shown (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    trend_key  TEXT NOT NULL,
    shown_at   TEXT NOT NULL
);

-- One row per daily briefing actually sent (used for the once-per-day guard).
CREATE TABLE IF NOT EXISTS briefings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    sent_at     TEXT NOT NULL,
    items_sent  INTEGER NOT NULL
);
"""

ITEM_COLUMNS = list(NewsItem.__dataclass_fields__)

# Columns added after the first release. Older databases get them via ALTER TABLE.
ADDED_ITEM_COLUMNS = {
    "score": "REAL",
    "score_reasons": "TEXT",
    "scored_at": "TEXT",
    "explanation_ar": "TEXT",
    "explanation_model": "TEXT",
    "explained_at": "TEXT",
}

# Date used for "how recent is this item": the feed's dates first, then collection time.
ITEM_DATE_SQL = "COALESCE(published_at, updated_at, collected_at)"


class Storage:
    """Thin wrapper around a SQLite connection. Use ':memory:' in tests."""

    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        try:
            self.conn.executescript(SCHEMA)
            self._migrate()
        except Exception:
            self.conn.close()  # don't leave the database file locked
            raise

    def _migrate(self) -> None:
        """Add columns that older databases are missing (a tiny schema migration)."""
        existing = {row["name"] for row in self.conn.execute("PRAGMA table_info(items)")}
        with self.conn:
            for column, column_type in ADDED_ITEM_COLUMNS.items():
                if column not in existing:
                    self.conn.execute(f"ALTER TABLE items ADD COLUMN {column} {column_type}")
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_items_score ON items(score)")

    def __enter__(self) -> "Storage":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()

    def save_items(self, items: Iterable[NewsItem]) -> int:
        """Insert items, silently skipping duplicates. Returns the number inserted.

        A duplicate is an item whose item_key OR canonical_url already exists. A stored
        summary that was cut off ("…") is completed when the feed now gives more of it.
        """
        placeholders = ", ".join("?" for _ in ITEM_COLUMNS)
        sql = (
            f"INSERT OR IGNORE INTO items ({', '.join(ITEM_COLUMNS)}) "
            f"VALUES ({placeholders})"
        )
        inserted = 0
        with self.conn:  # one transaction: all or nothing
            for item in items:
                values = asdict(item)
                cursor = self.conn.execute(sql, [values[col] for col in ITEM_COLUMNS])
                inserted += cursor.rowcount
                if not cursor.rowcount:
                    self.conn.execute(
                        "UPDATE items SET summary = ?, content_hash = ? WHERE item_key = ? "
                        "AND summary LIKE '%…' AND length(summary) < ?",
                        (item.summary, item.content_hash, item.item_key, len(item.summary)))
        return inserted

    def record_run(
        self,
        source_id: str,
        started_at: str,
        finished_at: str,
        status: str,
        entries_found: int = 0,
        items_new: int = 0,
        entries_skipped: int = 0,
        error: str | None = None,
    ) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO collection_runs (source_id, started_at, finished_at, status, "
                "entries_found, items_new, entries_skipped, error) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (source_id, started_at, finished_at, status,
                 entries_found, items_new, entries_skipped, error),
            )

    def count_items(self, source_id: str | None = None) -> int:
        if source_id:
            row = self.conn.execute(
                "SELECT COUNT(*) FROM items WHERE source_id = ?", (source_id,)
            ).fetchone()
        else:
            row = self.conn.execute("SELECT COUNT(*) FROM items").fetchone()
        return row[0]

    def recent_items(self, limit: int = 20, source_id: str | None = None) -> list[sqlite3.Row]:
        """Newest first, sorted by publication date, else the feed's updated date.

        This only affects ordering; stored dates are never altered. Items with
        neither date come last.
        """
        sql = "SELECT * FROM items"
        params: list = []
        if source_id:
            sql += " WHERE source_id = ?"
            params.append(source_id)
        sql += (
            " ORDER BY COALESCE(published_at, updated_at) IS NULL,"
            " COALESCE(published_at, updated_at) DESC, collected_at DESC LIMIT ?"
        )
        params.append(limit)
        return self.conn.execute(sql, params).fetchall()

    def items_for_scoring(self, rescore_all: bool = False) -> list[sqlite3.Row]:
        sql = "SELECT item_key, title, summary, category FROM items"
        if not rescore_all:
            sql += " WHERE score IS NULL"
        return self.conn.execute(sql).fetchall()

    def update_scores(self, updates: Iterable[tuple[float, str, str, str]]) -> None:
        """updates: (score, reasons_json, scored_at, item_key) tuples."""
        with self.conn:
            self.conn.executemany(
                "UPDATE items SET score = ?, score_reasons = ?, scored_at = ? WHERE item_key = ?",
                updates,
            )

    def top_items(self, since: str, limit: int = 15, min_score: float = 0.0) -> list[sqlite3.Row]:
        """Highest-scoring items dated at or after `since` (ISO 8601 UTC)."""
        return self.conn.execute(
            f"SELECT * FROM items WHERE {ITEM_DATE_SQL} >= ? AND score >= ? "
            f"ORDER BY score DESC, {ITEM_DATE_SQL} DESC LIMIT ?",
            (since, min_score, limit),
        ).fetchall()

    def unnotified_items(self, since: str, min_score: float, limit: int = 500) -> list[sqlite3.Row]:
        """Scored items dated at or after `since` that were never sent, best first."""
        return self.conn.execute(
            f"SELECT * FROM items WHERE {ITEM_DATE_SQL} >= ? AND score >= ? "
            f"AND item_key NOT IN (SELECT item_key FROM notifications) "
            f"ORDER BY score DESC, {ITEM_DATE_SQL} DESC LIMIT ?",
            (since, min_score, limit),
        ).fetchall()

    def last_briefing_items(self) -> list[sqlite3.Row]:
        """The items of the most recent briefing, best first."""
        return self.conn.execute(
            "SELECT i.* FROM items i JOIN notifications n USING (item_key) "
            "WHERE n.kind = 'briefing' AND n.sent_at = (SELECT MAX(sent_at) FROM briefings) "
            f"ORDER BY i.score DESC, {ITEM_DATE_SQL} DESC").fetchall()

    def mark_notified(self, item_keys: Iterable[str], kind: str, sent_at: str) -> None:
        with self.conn:
            self.conn.executemany(
                "INSERT OR IGNORE INTO notifications (item_key, kind, sent_at) VALUES (?, ?, ?)",
                [(key, kind, sent_at) for key in item_keys],
            )

    def save_explanations(self, updates: Iterable[tuple[str, str, str, str]]) -> None:
        """updates: (explanation_ar, model, explained_at, item_key) tuples."""
        with self.conn:
            self.conn.executemany(
                "UPDATE items SET explanation_ar = ?, explanation_model = ?, explained_at = ? "
                "WHERE item_key = ?",
                updates,
            )

    def items_between(self, start: str, end: str) -> list[sqlite3.Row]:
        """Items dated in [start, end) - feed date first, then collection time."""
        return self.conn.execute(
            f"SELECT item_key, source_id, title, summary, url, score FROM items "
            f"WHERE {ITEM_DATE_SQL} >= ? AND {ITEM_DATE_SQL} < ?",
            (start, end),
        ).fetchall()

    def recently_shown_trends(self, since: str) -> set[str]:
        return {row[0] for row in self.conn.execute(
            "SELECT trend_key FROM trends_shown WHERE shown_at >= ?", (since,))}

    def last_briefing_trends(self) -> set[str]:
        return {row[0] for row in self.conn.execute(
            "SELECT trend_key FROM trends_shown WHERE shown_at = (SELECT MAX(sent_at) FROM briefings)")}

    def record_trends_shown(self, keys: Iterable[str], shown_at: str) -> None:
        with self.conn:
            self.conn.executemany("INSERT INTO trends_shown (trend_key, shown_at) VALUES (?, ?)",
                                  [(key, shown_at) for key in keys])

    def known_term_keys(self) -> set[str]:
        return {row[0] for row in self.conn.execute("SELECT term_key FROM glossary")}

    def add_terms(self, terms: Iterable[tuple[str, str, str, str, str]]) -> None:
        """terms: (term_key, term, meaning_ar, first_item_key, first_shown_at) tuples."""
        with self.conn:
            self.conn.executemany(
                "INSERT OR IGNORE INTO glossary "
                "(term_key, term, meaning_ar, first_item_key, first_shown_at) VALUES (?, ?, ?, ?, ?)",
                terms,
            )

    def record_briefing(self, sent_at: str, items_sent: int) -> None:
        with self.conn:
            self.conn.execute("INSERT INTO briefings (sent_at, items_sent) VALUES (?, ?)",
                              (sent_at, items_sent))

    def last_briefing_at(self) -> str | None:
        return self.conn.execute("SELECT MAX(sent_at) FROM briefings").fetchone()[0]

    def recent_runs(self, limit: int = 20) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM collection_runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
