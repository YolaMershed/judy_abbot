import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from judy_abbot.config import DEFAULT_INTERESTS_PATH, ConfigError
from judy_abbot.models import NewsItem, Source
from judy_abbot.explainer import Explanation, Overview
from judy_abbot.notify import (
    NotifySettings,
    arabic_date,
    briefing_due,
    build_messages,
    format_brief_item,
    format_top_item,
    is_new_release,
    load_notify_settings,
    merge_same_stories,
    pick_diverse,
    send_alerts,
    send_briefing,
    split_top,
)
from judy_abbot.storage import Storage
from judy_abbot.telegram import TelegramError

NOW = datetime(2026, 10, 19, 12, 0, tzinfo=timezone.utc)
RECENT = "2026-10-19T08:00:00+00:00"
OLD = "2026-10-10T08:00:00+00:00"


class FakeClient:
    def __init__(self, fail_on_call=None):
        self.sent = []
        self.fail_on_call = fail_on_call

    def send_message(self, chat_id, text, parse_mode=None):
        if self.fail_on_call is not None and len(self.sent) == self.fail_on_call:
            raise TelegramError("sendMessage failed: network error")
        self.sent.append((chat_id, text, parse_mode))
        return {"message_id": len(self.sent)}


def add_item(storage, key, score, source="src_a", date=RECENT, title=None, url=None,
             category="lab_blog", summary=""):
    item = NewsItem(
        item_key=key, source_id=source, source_name=f"Source {source}", category=category,
        title=title or f"Item {key}", url=url or f"https://example.com/{key}",
        canonical_url=f"https://example.com/{key}", external_id=key, summary=summary,
        author=None, published_at=date, published_raw=date, updated_at=None,
        collected_at=RECENT, content_hash=key,
    )
    storage.save_items([item])
    storage.update_scores([(score, "[]", RECENT, key)])


SETTINGS = NotifySettings(briefing_hours=24, briefing_max_items=4, briefing_max_per_source=2,
                          briefing_min_score=10, alert_hours=24, alert_min_score=25,
                          alert_max_per_run=2)


class TestBriefing(unittest.TestCase):
    def setUp(self):
        self.storage = Storage(":memory:")
        self.addCleanup(self.storage.close)
        self.client = FakeClient()

    def briefing(self, **kwargs):
        return send_briefing(self.storage, self.client, "42", SETTINGS, now=NOW, **kwargs)

    def test_selects_best_recent_items_with_per_source_cap(self):
        add_item(self.storage, "a1", 30, "arxiv")
        add_item(self.storage, "a2", 29, "arxiv")
        add_item(self.storage, "a3", 28, "arxiv")       # dropped: per-source cap = 2
        add_item(self.storage, "b1", 15, "lab")
        add_item(self.storage, "c1", 5, "lab")          # dropped: below min score
        add_item(self.storage, "d1", 40, "lab", date=OLD)  # dropped: too old
        result = self.briefing()
        self.assertEqual(result.item_keys_sent, ["a1", "a2", "b1"])
        self.assertEqual(len(self.client.sent), 1)
        self.assertEqual(self.client.sent[0][2], "HTML")

    def test_items_are_never_sent_twice(self):
        add_item(self.storage, "a1", 30)
        self.briefing()
        second = self.briefing(force=True)
        self.assertEqual(second.item_keys_sent, [])
        self.assertIn("لا جديد مهماً", self.client.sent[-1][1])  # empty briefing notice

    def test_only_one_briefing_per_day_unless_forced(self):
        add_item(self.storage, "a1", 30)
        self.briefing()
        add_item(self.storage, "a2", 30)
        blocked = self.briefing()
        self.assertIsNotNone(blocked.skipped_reason)
        self.assertEqual(len(self.client.sent), 1)
        self.assertEqual(self.briefing(force=True).item_keys_sent, ["a2"])

    def test_resend_repeats_only_the_last_briefing(self):
        add_item(self.storage, "a1", 30)
        add_item(self.storage, "lib", 1, source="gh", title="pandas 3.1.1", category="release")
        first = self.briefing()
        add_item(self.storage, "new", 40)
        later = NOW + timedelta(hours=2)
        again = send_briefing(self.storage, self.client, "42", SETTINGS, now=later, resend=True)
        self.assertEqual(sorted(again.item_keys_sent), sorted(first.item_keys_sent))
        self.assertIn("نسخة محدّثة", self.client.sent[-1][1])
        count = self.storage.conn.execute("SELECT COUNT(*) FROM briefings").fetchone()[0]
        self.assertEqual(count, 1)
        self.assertEqual(self.briefing(force=True).item_keys_sent, ["new"])  # still to come

    def test_resend_without_a_briefing_is_skipped(self):
        self.assertIsNotNone(self.briefing(resend=True).skipped_reason)

    def test_cut_off_summary_is_completed(self):
        add_item(self.storage, "a1", 30, summary="Short…")
        add_item(self.storage, "a1", 30, summary="Short but now complete.")
        add_item(self.storage, "a1", 30, summary="Another much longer text that must not replace it.")
        row = self.storage.conn.execute("SELECT summary FROM items").fetchone()
        self.assertEqual(row["summary"], "Short but now complete.")

    def test_leftovers_are_covered_not_dripped_into_next_briefing(self):
        for key, score in [("a1", 30), ("a2", 29), ("a3", 28), ("a4", 27)]:
            add_item(self.storage, key, score, "arxiv")
        first = self.briefing()
        self.assertEqual(first.item_keys_sent, ["a1", "a2"])
        self.assertEqual(first.items_covered, 2)
        self.assertEqual(self.briefing(force=True).item_keys_sent, [])  # a3/a4 not resent
        self.assertEqual(len(self.storage.top_items(since="2026-01-01")), 4)  # still stored

    def test_empty_briefing_still_counts_for_daily_guard(self):
        self.briefing()
        self.assertIsNotNone(self.briefing().skipped_reason)

    def test_next_day_briefing_is_allowed(self):
        self.briefing()
        tomorrow = send_briefing(self.storage, self.client, "42", SETTINGS,
                                 now=NOW + timedelta(days=1))
        self.assertIsNone(tomorrow.skipped_reason)

    def test_dry_run_sends_and_marks_nothing(self):
        add_item(self.storage, "a1", 30)
        result = self.briefing(dry_run=True)
        self.assertEqual(self.client.sent, [])
        self.assertEqual(result.items_selected, 1)
        self.assertIn("Item a1", result.preview[0])
        self.assertEqual(self.briefing().item_keys_sent, ["a1"])  # still sendable later

    def test_failed_send_does_not_mark_items(self):
        add_item(self.storage, "a1", 30)
        with self.assertRaises(TelegramError):
            send_briefing(self.storage, FakeClient(fail_on_call=0), "42", SETTINGS, now=NOW)
        self.assertEqual(self.briefing().item_keys_sent, ["a1"])

    def test_releases_section_shows_every_release_regardless_of_score(self):
        add_item(self.storage, "top", 30)
        add_item(self.storage, "lib1", 2, source="gh_x", title="pandas 3.1.1", category="release")
        add_item(self.storage, "lib2", 0, source="gh_x", title="pandas 3.1.0", category="release")
        add_item(self.storage, "rc", 5, source="gh_x", title="v2.0.0rc1", category="release")
        add_item(self.storage, "model", 1, source="hf", title="acme/Jev-7B (text-generation)",
                 category="model_hub")
        result = self.briefing()
        text = self.client.sent[0][1]
        self.assertIn("🆕 <b>نماذج وإصدارات جديدة</b> (3)", text)
        self.assertEqual(set(result.item_keys_sent), {"top", "lib1", "lib2", "model"})
        self.assertLess(text.index("Jev-7B"), text.index("pandas 3.1.1"))  # models first
        self.assertNotIn("v2.0.0rc1", text)
        # a release that is also a top story is not repeated in the section
        self.assertEqual(text.count("pandas 3.1.1"), 1)

    def test_alerted_items_are_not_repeated_in_briefing(self):
        add_item(self.storage, "hot", 50)
        add_item(self.storage, "warm", 15)
        send_alerts(self.storage, self.client, "42", SETTINGS, now=NOW)
        self.assertEqual(self.briefing().item_keys_sent, ["warm"])


class TestBriefingDue(unittest.TestCase):
    def setUp(self):
        self.storage = Storage(":memory:")
        self.addCleanup(self.storage.close)

    def local_time(self, hour):
        """A moment at `hour` o'clock in this computer's local time zone."""
        return datetime.now().astimezone().replace(hour=hour, minute=0, second=0, microsecond=0)

    def test_not_due_before_send_hour(self):
        settings = NotifySettings(briefing_send_after_hour=8)
        self.assertFalse(briefing_due(self.storage, settings, now=self.local_time(7)))
        self.assertTrue(briefing_due(self.storage, settings, now=self.local_time(9)))

    def test_not_due_after_sent_today(self):
        settings = NotifySettings(briefing_send_after_hour=8)
        nine = self.local_time(9)
        send_briefing(self.storage, FakeClient(), "42", settings, now=nine)
        self.assertFalse(briefing_due(self.storage, settings, now=self.local_time(15)))
        self.assertTrue(briefing_due(self.storage, settings, now=nine + timedelta(days=1)))


class TestAlerts(unittest.TestCase):
    def setUp(self):
        self.storage = Storage(":memory:")
        self.addCleanup(self.storage.close)
        self.client = FakeClient()

    def test_only_high_scores_and_capped_per_run(self):
        for key, score in [("x1", 40), ("x2", 35), ("x3", 30), ("low", 20)]:
            add_item(self.storage, key, score)
        first = send_alerts(self.storage, self.client, "42", SETTINGS, now=NOW)
        self.assertEqual(first.item_keys_sent, ["x1", "x2"])
        second = send_alerts(self.storage, self.client, "42", SETTINGS, now=NOW)
        self.assertEqual(second.item_keys_sent, ["x3"])

    def test_silent_when_nothing_important(self):
        add_item(self.storage, "low", 20)
        result = send_alerts(self.storage, self.client, "42", SETTINGS, now=NOW)
        self.assertEqual(result.items_selected, 0)
        self.assertEqual(self.client.sent, [])


class TestFormatting(unittest.TestCase):
    def setUp(self):
        self.storage = Storage(":memory:")
        self.addCleanup(self.storage.close)

    def row(self, **kwargs):
        add_item(self.storage, "k", 20, **kwargs)
        return self.storage.conn.execute("SELECT * FROM items WHERE item_key='k'").fetchone()

    def test_untrusted_text_is_html_escaped(self):
        text = format_top_item(self.row(title="<script>x</script> & <b>bold</b>"), 1, None)
        self.assertIn("&lt;script&gt;", text)
        self.assertNotIn("<script>", text)

    def test_non_http_links_are_dropped(self):
        self.assertNotIn("href", format_top_item(self.row(url="javascript:alert(1)"), 1, None))

    def test_link_quotes_are_escaped(self):
        text = format_top_item(self.row(url='https://example.com/a"onclick="x'), 1, None)
        self.assertIn("&quot;", text)

    def test_messages_split_under_limit(self):
        blocks = [([f"k{i}"], "x" * 100) for i in range(10)]
        messages = build_messages("HEADER", blocks, limit=350)
        self.assertTrue(all(len(text) <= 350 for text, _ in messages))
        self.assertEqual([k for _, keys in messages for k in keys], [f"k{i}" for i in range(10)])
        self.assertTrue(messages[0][0].startswith("HEADER"))

    def test_top_item_with_explanation_reads_right_to_left(self):
        source = Source(id="src_a", name="NVIDIA Technical Blog", url="https://x",
                        category="engineering_blog", short_name="NVIDIA")
        exp = Explanation("إنفيديا تشرح تشغيل نماذج القيادة", "جملة.", "فقرة مترابطة <هنا>.")
        text = format_top_item(self.row(category="engineering_blog"), 1, exp, source)
        lines = text.split("\n")
        self.assertEqual(lines[0], "<b>1. إنفيديا تشرح تشغيل نماذج القيادة</b>")
        self.assertEqual(lines[1], "فقرة مترابطة &lt;هنا&gt;.")
        self.assertTrue(lines[2].startswith('🔗 <a href="https://example.com/k">المصدر</a>: NVIDIA'))
        self.assertIn("مدونة تقنية", lines[2])
        self.assertNotIn("score", text)

    def test_brief_item(self):
        exp = Explanation("عنوان", "أهم معلومة.", "فقرة.")
        text = format_brief_item(self.row(), exp)
        self.assertTrue(text.startswith("• <b>عنوان:</b> أهم معلومة."))
        self.assertIn("المصدر</a>", text)

    def test_release_without_ai_shows_library_name_and_tag(self):
        source = Source(id="src_a", name="GitHub Releases: x/vllm", url="https://x", category="release",
                        short_name="vLLM")
        text = format_top_item(self.row(title="v0.32.0", category="release"), 1, None, source)
        self.assertIn("<b>1. vLLM v0.32.0</b>", text)
        self.assertIn("إصدار مكتبة", text)

    def test_short_name_not_duplicated(self):
        source = Source(id="src_a", name="n", url="https://x", category="release", short_name="SHAP")
        text = format_top_item(self.row(title="SHAP 0.54.1", category="release"), 1, None, source)
        self.assertIn("<b>1. SHAP 0.54.1</b>", text)

    def test_research_tag(self):
        text = format_top_item(self.row(category="research"), 1, None)
        self.assertIn("ورقة أولية", text)

    def test_is_new_release(self):
        def row(title, category, reasons="[]"):
            return {"title": title, "category": category, "score_reasons": reasons}
        self.assertTrue(is_new_release(row("pandas 3.1.1", "release")))
        self.assertTrue(is_new_release(row("v0.40.17", "release")))
        self.assertFalse(is_new_release(row("v0.40.16-rc0: preview", "release")))   # pre-release
        self.assertFalse(is_new_release(row("Python 3.16.0 alpha 2 is now available", "lab_blog",
                                            '["+6 python_ecosystem(title)"]')))
        self.assertFalse(is_new_release(row("stable", "release")))                 # not a version
        self.assertTrue(is_new_release(row("acme/Jev-7B (text-generation)", "model_hub")))
        self.assertTrue(is_new_release(row("Introducing Mistral Large 4", "lab_blog",
                                           '["+0 release_announcement(title)"]')))
        self.assertFalse(is_new_release(row("Fine-tuning Llama for X", "research",
                                            '["+0 release_announcement(title)"]')))  # a paper
        self.assertFalse(is_new_release(row("Gemini is down", "community",
                                            '["+10 model_releases(title)"]')))     # name, no launch
        self.assertFalse(is_new_release(row("Agents in production", "lab_blog",
                                            '["+8 agents(title)"]')))

    def test_merge_same_stories(self):
        overview = Overview("خلاصة", ["c"], [["a", "b", "c"], ["d", "e"]])
        duplicates, extra = merge_same_stories(overview)
        self.assertEqual(duplicates, {"a", "b", "e"})   # "c" kept: it is a top pick
        self.assertEqual(extra, {"c": 2, "d": 1})
        self.assertEqual(merge_same_stories(None), (set(), {}))

    def test_extra_sources_note(self):
        exp = Explanation("عنوان", "جملة.", "فقرة.")
        self.assertIn("(+2 مصادر)", format_brief_item(self.row(), exp, extra_sources=2))
        self.assertIn("(+مصدر آخر)", format_top_item(self.row(), 1, exp, extra_sources=1))
        self.assertNotIn("مصدر آخر", format_brief_item(self.row(), exp))

    def test_arabic_date(self):
        self.assertEqual(arabic_date("2026-11-13T12:00:00+00:00"), "13 نوفمبر")
        self.assertEqual(arabic_date(None), "")

    def test_split_top_prefers_editor_pick(self):
        rows = [{"item_key": k} for k in ["a", "b", "c", "d", "e"]]
        top, rest = split_top(rows, Overview("خلاصة", ["d", "zzz", "b"]))
        self.assertEqual([r["item_key"] for r in top], ["d", "b", "a"])  # filled from score order
        self.assertEqual([r["item_key"] for r in rest], ["c", "e"])
        top, _ = split_top(rows, None)
        self.assertEqual([r["item_key"] for r in top], ["a", "b", "c"])

    def test_pick_diverse(self):
        rows = [{"source_id": s, "title": f"t{i}"} for i, s in enumerate(["a", "a", "a", "b", "c"])]
        self.assertEqual([r["source_id"] for r in pick_diverse(rows, 4, 2)], ["a", "a", "b", "c"])

    def test_pick_diverse_skips_same_title_from_another_source(self):
        rows = [{"source_id": "arxiv", "title": "A  Great Paper"},
                {"source_id": "hf_papers", "title": "a great paper"},
                {"source_id": "b", "title": "Other"}]
        self.assertEqual([r["source_id"] for r in pick_diverse(rows, 5, 3)], ["arxiv", "b"])


class TestNotifySettings(unittest.TestCase):
    def test_project_file_loads(self):
        settings = load_notify_settings(DEFAULT_INTERESTS_PATH)
        self.assertGreater(settings.alert_min_score, settings.briefing_min_score)

    def test_invalid_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "i.toml"
            path.write_text('[alerts]\nmin_score = "high"\n', encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_notify_settings(path)


if __name__ == "__main__":
    unittest.main()
