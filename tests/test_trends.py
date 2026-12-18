import unittest
from datetime import timedelta

from test_notify import NOW, FakeClient, SETTINGS, add_item

from judy_abbot.notify import send_briefing
from judy_abbot.storage import Storage
from judy_abbot.trends import extract_names, find_trends, looks_like_name

RECENT = "2026-10-19T08:00:00+00:00"
OLD = (NOW - timedelta(days=8)).isoformat(timespec="seconds")


class TestNameRules(unittest.TestCase):
    def test_extract_skips_stopwords_and_short_tokens(self):
        names = extract_names("The new Jev model from OpenAI beats GPT-6.1 on AI tasks")
        self.assertIn("Jev", names)
        self.assertIn("GPT-6.1", names)
        self.assertNotIn("The", names)
        self.assertNotIn("OpenAI", names)   # always-present organisation
        self.assertNotIn("AI", names)

    def test_looks_like_name(self):
        proper = {"jev"}
        self.assertTrue(looks_like_name("DeepSeek", proper))     # CamelCase
        self.assertTrue(looks_like_name("LFM2.5", proper))       # digits
        self.assertTrue(looks_like_name("Jev", proper))          # seen as a proper name
        self.assertFalse(looks_like_name("Detection", proper))   # Title Case word
        self.assertFalse(looks_like_name("Benchmarking", proper))
        self.assertFalse(looks_like_name("Chain-of-Thought", proper))
        self.assertFalse(looks_like_name("LLM-Generated", proper))
        self.assertTrue(looks_like_name("DeepSeek-V4.1-Flash", proper))


class TestFindTrends(unittest.TestCase):
    def setUp(self):
        self.storage = Storage(":memory:")
        self.addCleanup(self.storage.close)

    def add(self, key, title, summary="", source="arxiv", date=RECENT, score=10):
        add_item(self.storage, key, score, source=source, date=date, title=title)
        self.storage.conn.execute("UPDATE items SET summary = ? WHERE item_key = ?", (summary, key))

    def test_new_name_in_several_items_is_trending(self):
        self.add("p1", "Stress-Testing Jev as a Judge", "We evaluate using Jev as a verifier.")
        self.add("p2", "How Reliable Are Jev Decisions in Medicine?", "Jev has attracted attention.")
        self.add("p3", "Retrieval with BM25 and JEV", "decisions from JEV are used.", score=20)
        self.add("p4", "Improved Detection of Errors", "error detection is hard")
        self.add("p5", "Detection Under Shift", "we study detection")
        self.add("p6", "Better Detection Models", "detection again")
        trends = find_trends(self.storage, now=NOW)
        self.assertEqual([t.name for t in trends], ["Jev"])
        self.assertEqual(trends[0].items, 3)
        self.assertEqual(trends[0].example["item_key"], "p3")   # highest score

    def test_name_that_was_already_common_is_not_trending(self):
        for i in range(3):
            self.add(f"new{i}", f"Zorbo results part {i}", "using Zorbo here", source=f"s{i}")
        for i in range(30):
            self.add(f"old{i}", f"Zorbo older note {i}", "using Zorbo here", date=OLD)
        self.assertEqual(find_trends(self.storage, now=NOW), [])

    def test_needs_enough_items(self):
        self.add("p1", "Jev is here", "using Jev now")
        self.add("p2", "Jev again", "using Jev now", source="other")
        self.assertEqual(find_trends(self.storage, now=NOW), [])


class TestTrendsInBriefing(unittest.TestCase):
    def setUp(self):
        self.storage = Storage(":memory:")
        self.addCleanup(self.storage.close)
        for i, source in enumerate(["a", "b", "c"]):
            add_item(self.storage, f"j{i}", 20, source=source, title=f"Jev update number {i}")
            self.storage.conn.execute("UPDATE items SET summary = 'people use Jev daily' "
                                      "WHERE item_key = ?", (f"j{i}",))

    def test_trend_section_shown_once_per_week(self):
        client = FakeClient()
        first = send_briefing(self.storage, client, "42", SETTINGS, now=NOW)
        self.assertEqual(first.trends, ["Jev"])
        self.assertIn("🔥", client.sent[0][1])
        self.assertIn("🔥 <b>رائج الآن:</b> ", client.sent[0][1])
        self.assertIn(">Jev</a> (3 عناصر)", client.sent[0][1])

        again = send_briefing(self.storage, client, "42", SETTINGS, now=NOW + timedelta(days=1))
        self.assertEqual(again.trends, [])

    def test_dry_run_does_not_record_trends(self):
        send_briefing(self.storage, FakeClient(), "42", SETTINGS, now=NOW, dry_run=True)
        self.assertEqual(self.storage.recently_shown_trends("2000-01-01"), set())


if __name__ == "__main__":
    unittest.main()
