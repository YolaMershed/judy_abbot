import json
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path

from helpers import make_source, read_fixture

from judy_abbot.collector import collect_source
from judy_abbot.config import DEFAULT_INTERESTS_PATH, ConfigError
from judy_abbot.scoring import keyword_to_regex, load_interests, score_item, score_stored_items
from judy_abbot.storage import SCHEMA, Storage

TEST_INTERESTS = """
[categories]
release = 6

[[topics]]
name = "rag_retrieval"
weight = 8
keywords = ["rag", "vector search"]

[[topics]]
name = "explainable_ai"
weight = 10
keywords = ["shap", "explainability"]

[[topics]]
name = "model_releases"
weight = 10
keywords = ["gpt-"]

[[penalties]]
name = "pre_release"
weight = 6
patterns = ['(?<![a-z])(rc|alpha|beta|dev)\\d*\\b']
"""


def write_toml(test, text):
    tmp = tempfile.TemporaryDirectory()
    test.addCleanup(tmp.cleanup)
    path = Path(tmp.name) / "interests.toml"
    path.write_text(text, encoding="utf-8")
    return path


class TestKeywordMatching(unittest.TestCase):
    def matches(self, keyword, text):
        return bool(re.search(keyword_to_regex(keyword), text, re.IGNORECASE))

    def test_whole_words_only(self):
        self.assertTrue(self.matches("rag", "A new RAG pipeline"))
        self.assertFalse(self.matches("rag", "drag and drop"))
        self.assertFalse(self.matches("rag", "storage"))

    def test_plurals_and_phrases(self):
        self.assertTrue(self.matches("agent", "Building agents"))
        self.assertTrue(self.matches("vector search", "Fast Vector Search at scale"))

    def test_keyword_ending_with_symbol(self):
        self.assertTrue(self.matches("gpt-", "GPT-5 is here"))


class TestScoreItem(unittest.TestCase):
    def setUp(self):
        self.interests = load_interests(write_toml(self, TEST_INTERESTS))

    def test_title_match_counts_full_summary_half(self):
        result = score_item("Better RAG", "uses SHAP values", "research", self.interests)
        self.assertEqual(result.score, 8 + 5)
        self.assertIn("+8 rag_retrieval(title)", result.reasons)
        self.assertIn("+5 explainable_ai(summary)", result.reasons)

    def test_topic_counted_once(self):
        result = score_item("RAG RAG RAG", "rag everywhere", "research", self.interests)
        self.assertEqual(result.score, 8)

    def test_category_base_and_penalty(self):
        result = score_item("v1.2.0rc1", "explainability fixes", "release", self.interests)
        self.assertEqual(result.score, 6 + 5 - 6)
        self.assertIn("-6 pre_release", result.reasons)

    def test_pre_release_formats(self):
        for title in ("v0.32.1rc0", "v2.0.0-rc.1", "1.0 beta", "v3.0.dev2"):
            with self.subTest(title=title):
                self.assertIn("-6 pre_release", score_item(title, "", "release", self.interests).reasons)
        for title in ("v0.32.1", "Developer tools", "Alphabet news"):
            with self.subTest(title=title):
                self.assertNotIn("-6 pre_release",
                                 score_item(title, "", "release", self.interests).reasons)

    def test_score_never_negative(self):
        self.assertEqual(score_item("v0.1rc2", "", "research", self.interests).score, 0)

    def test_no_match(self):
        result = score_item("Company picnic photos", "", "unknown", self.interests)
        self.assertEqual(result.score, 0)
        self.assertEqual(result.reasons, [])


class TestSummaryCapAndSummaryPenalty(unittest.TestCase):
    def setUp(self):
        self.interests = load_interests(write_toml(self, """
[scoring]
max_summary_points = 6

[[topics]]
name = "a"
weight = 10
keywords = ["alpha"]

[[topics]]
name = "b"
weight = 10
keywords = ["bravo"]

[[penalties]]
name = "arxiv_replacement"
weight = 15
match_in = "summary"
patterns = ['Announce Type:\\s*replace']
"""))

    def test_summary_points_are_capped(self):
        result = score_item("Nothing", "alpha bravo", "x", self.interests)
        self.assertEqual(result.score, 6)  # 5 + 1 (capped), not 10

    def test_title_points_are_not_capped(self):
        self.assertEqual(score_item("alpha bravo", "", "x", self.interests).score, 20)

    def test_penalty_on_summary(self):
        result = score_item("alpha", "arXiv:1 Announce Type: replace Abstract: ...", "x",
                            self.interests)
        self.assertEqual(result.score, 0)
        self.assertIn("-15 arxiv_replacement", result.reasons)
        new = score_item("alpha", "arXiv:2 Announce Type: new Abstract: ...", "x", self.interests)
        self.assertEqual(new.score, 10)

    def test_invalid_match_in(self):
        with self.assertRaises(ConfigError):
            load_interests(write_toml(self, '[[penalties]]\nname="p"\nweight=1\n'
                                            'keywords=["x"]\nmatch_in="body"\n'))


class TestLoadInterests(unittest.TestCase):
    def test_project_interests_file_is_valid(self):
        interests = load_interests(DEFAULT_INTERESTS_PATH)
        self.assertGreater(len(interests.topics), 5)

    def test_invalid_files(self):
        bad = [
            '[[topics]]\nweight = 5\nkeywords = ["x"]\n',               # no name
            '[[topics]]\nname = "a"\nkeywords = ["x"]\n',               # no weight
            '[[topics]]\nname = "a"\nweight = 5\n',                     # nothing to match
            "[[topics]]\nname = 'a'\nweight = 5\npatterns = ['(']\n",   # bad regex
            "not = = toml",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ConfigError):
                load_interests(write_toml(self, text))


class TestScoringWithStorage(unittest.TestCase):
    def setUp(self):
        self.storage = Storage(":memory:")
        self.addCleanup(self.storage.close)
        self.interests = load_interests(write_toml(self, TEST_INTERESTS))
        source = make_source("rss_src", "https://example.com/feed.xml")
        collect_source(source, self.storage, fetch=lambda url: read_fixture("sample_rss.xml"))

    def test_scores_only_unscored_items_by_default(self):
        self.assertEqual(score_stored_items(self.storage, self.interests), 3)
        self.assertEqual(score_stored_items(self.storage, self.interests), 0)
        self.assertEqual(score_stored_items(self.storage, self.interests, rescore_all=True), 3)

    def test_reasons_are_stored_as_json(self):
        score_stored_items(self.storage, self.interests)
        row = self.storage.conn.execute("SELECT score, score_reasons FROM items LIMIT 1").fetchone()
        self.assertIsInstance(json.loads(row["score_reasons"]), list)

    def test_top_items_respects_time_window_and_min_score(self):
        score_stored_items(self.storage, self.interests)
        self.storage.conn.execute("UPDATE items SET score = 20 WHERE title LIKE 'Introducing%'")
        recent = self.storage.top_items(since="2024-10-01T00:00:00+00:00", min_score=10)
        self.assertEqual([r["title"] for r in recent], ["Introducing Model X & Faster Inference"])
        # Undated items fall back to collected_at (now), so a future cutoff excludes everything.
        self.assertEqual(self.storage.top_items(since="2999-01-01T00:00:00+00:00"), [])


class TestMigration(unittest.TestCase):
    def test_old_database_gets_score_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "old.db"
            # Recreate the Phase 2 schema: identical, minus the score columns.
            phase2_schema = re.sub(r",\s*score\s+REAL,\s*score_reasons\s+TEXT,\s*scored_at\s+TEXT",
                                   "", SCHEMA)
            self.assertNotIn("score_reasons", phase2_schema)
            conn = sqlite3.connect(db)
            conn.executescript(phase2_schema)
            conn.close()
            with Storage(db) as storage:
                columns = {r["name"] for r in storage.conn.execute("PRAGMA table_info(items)")}
            self.assertTrue({"score", "score_reasons", "scored_at"} <= columns)


if __name__ == "__main__":
    unittest.main()
