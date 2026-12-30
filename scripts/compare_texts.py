"""Rewrite recently sent items with the current prompt and save a before/after file.

Sends nothing to Telegram and opens the database read-only. Needs GEMINI_API_KEY in .env.

    python scripts/compare_texts.py --limit 6
"""

import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from judy_abbot.config import DEFAULT_INTERESTS_PATH, load_sources  # noqa: E402
from judy_abbot.explainer import ITEMS_PER_CALL, Explanation, build_explainer, load_ai_settings  # noqa: E402
from judy_abbot.gemini import GeminiError  # noqa: E402
from judy_abbot.settings import get_setting, load_env_file  # noqa: E402


def sent_items(db: Path, limit: int, category: str | None = None) -> list:
    conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(
            "SELECT i.* FROM items i JOIN notifications n USING (item_key) "
            "WHERE n.kind != 'briefing_covered' AND i.explanation_ar IS NOT NULL "
            "AND (:category IS NULL OR i.category = :category) "
            "ORDER BY n.sent_at DESC, n.id LIMIT :limit",
            {"category": category, "limit": limit}).fetchall()
    finally:
        conn.close()


def render(rows: list, after: dict, models: dict) -> str:
    lines = ["# مقارنة قبل وبعد", ""]
    for number, row in enumerate(rows, start=1):
        old, new = Explanation.from_json(row["explanation_ar"]), after.get(row["item_key"])
        lines += [f"## {number}. {row['title']}", ""]
        for label, exp in (("قبل", old), ("بعد", new)):
            lines += [f"**{label}:**", ""]
            if exp:
                lines += [f"> **{exp.headline}**", ">", f"> {exp.explanation}", ""]
            else:
                lines += ["> (لا يوجد نص: يُرسل العنوان الأصلي فقط)", ""]
        lines += [f"النموذج: {models.get(row['item_key'], '-')} · [المصدر]({row['url']})", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--category", help="only this category, e.g. research")
    parser.add_argument("--fallback-only", action="store_true",
                        help="skip the primary model (faster when it is busy)")
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "judy_abbot.db")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "before_after.md")
    args = parser.parse_args()

    key = get_setting("GEMINI_API_KEY", load_env_file())
    if not key:
        print("GEMINI_API_KEY is not set in .env (see .env.example).")
        return 2
    ai = load_ai_settings(DEFAULT_INTERESTS_PATH)
    explainer = build_explainer(key, ai, skip_primary=args.fallback_only)
    about = {s.id: s.about for s in load_sources(include_disabled=True) if s.about}
    rows, after, models = sent_items(args.db, args.limit, args.category), {}, {}
    for start in range(0, len(rows), ITEMS_PER_CALL):
        try:
            new = explainer.explain(rows[start:start + ITEMS_PER_CALL], about)
            new = explainer.check_facts(rows[start:start + ITEMS_PER_CALL], new, about)
        except GeminiError as exc:
            print(f"Batch failed: {exc}")
            continue
        after.update(new)
        models.update({k: explainer.last_model for k in new})
    args.out.write_text(render(rows, after, models), encoding="utf-8")
    print(f"Rewrote {len(after)}/{len(rows)} items -> {args.out}")
    return 0 if after else 1


if __name__ == "__main__":
    sys.exit(main())
