import unittest

from helpers import make_source

from judy_abbot.models import RawEntry
from judy_abbot.normalize import (
    UNTITLED,
    canonicalize_url,
    clean_text,
    normalize_entry,
    parse_feed_date,
)

COLLECTED_AT = "2026-10-19T12:00:00+00:00"


class TestCanonicalizeUrl(unittest.TestCase):
    def test_removes_tracking_fragment_and_trailing_slash(self):
        self.assertEqual(
            canonicalize_url("HTTPS://Example.COM:443/news/model-x/?utm_source=rss&b=2&a=1#top"),
            "https://example.com/news/model-x?a=1&b=2",
        )

    def test_keeps_non_default_port(self):
        self.assertEqual(canonicalize_url("http://localhost:8000/x"), "http://localhost:8000/x")

    def test_rejects_unusable_urls(self):
        for bad in (None, "", "mailto:a@b.c", "not a url", "javascript:alert(1)", "http://bad:port/"):
            self.assertIsNone(canonicalize_url(bad), bad)


class TestParseFeedDate(unittest.TestCase):
    def test_rfc822_converted_to_utc(self):
        self.assertEqual(
            parse_feed_date("Tue, 15 Oct 2024 14:30:00 +0200"),
            "2024-10-15T12:30:00+00:00",
        )

    def test_iso8601_with_z(self):
        self.assertEqual(parse_feed_date("2024-10-17T10:00:00Z"), "2024-10-17T10:00:00+00:00")

    def test_iso8601_with_offset(self):
        self.assertEqual(
            parse_feed_date("2024-10-10T08:00:00+05:30"),
            "2024-10-10T02:30:00+00:00",
        )

    def test_missing_or_garbage_returns_none(self):
        for value in (None, "", "sometime last week", "32/13/2024"):
            self.assertIsNone(parse_feed_date(value), value)


class TestCleanText(unittest.TestCase):
    def test_strips_html_scripts_and_entities(self):
        self.assertEqual(
            clean_text("<p>Hello&nbsp;<b>world</b> &amp; co</p><script>evil()</script>"),
            "Hello world & co",
        )

    def test_truncates(self):
        result = clean_text("word " * 100, max_chars=20)
        self.assertLessEqual(len(result), 20)
        self.assertTrue(result.endswith("…"))


class TestNormalizeEntry(unittest.TestCase):
    def setUp(self):
        self.source = make_source(url="https://example.com/feed.xml")

    def test_full_entry(self):
        entry = RawEntry(
            title="Model X",
            link="https://example.com/news/model-x?utm_source=rss",
            external_id="abc-1",
            summary="<p>Fast.</p>",
            published="Tue, 15 Oct 2024 14:30:00 +0200",
        )
        item = normalize_entry(entry, self.source, COLLECTED_AT)
        self.assertEqual(item.title, "Model X")
        self.assertEqual(item.canonical_url, "https://example.com/news/model-x")
        self.assertEqual(item.summary, "Fast.")
        self.assertEqual(item.published_at, "2024-10-15T12:30:00+00:00")
        self.assertEqual(item.published_raw, "Tue, 15 Oct 2024 14:30:00 +0200")
        self.assertEqual(item.collected_at, COLLECTED_AT)

    def test_missing_date_is_not_replaced_by_collection_time(self):
        entry = RawEntry(title="No date", link="https://example.com/a")
        item = normalize_entry(entry, self.source, COLLECTED_AT)
        self.assertIsNone(item.published_at)
        self.assertIsNone(item.published_raw)
        self.assertEqual(item.collected_at, COLLECTED_AT)

    def test_relative_link_resolved_against_feed_url(self):
        entry = RawEntry(title="Rel", link="/news/relative")
        item = normalize_entry(entry, self.source, COLLECTED_AT)
        self.assertEqual(item.url, "https://example.com/news/relative")

    def test_title_text_in_angle_brackets_is_kept(self):
        entry = RawEntry(title="  Using <think>\n tokens ", link="https://example.com/t")
        item = normalize_entry(entry, self.source, COLLECTED_AT)
        self.assertEqual(item.title, "Using <think> tokens")

    def test_link_without_title_gets_placeholder(self):
        item = normalize_entry(RawEntry(link="https://example.com/b"), self.source, COLLECTED_AT)
        self.assertEqual(item.title, UNTITLED)

    def test_entry_without_title_or_link_is_skipped(self):
        self.assertIsNone(normalize_entry(RawEntry(summary="orphan"), self.source, COLLECTED_AT))

    def test_item_key_prefers_external_id(self):
        a = normalize_entry(RawEntry(title="A", link="https://example.com/x", external_id="id-1"),
                            self.source, COLLECTED_AT)
        b = normalize_entry(RawEntry(title="A", link="https://example.com/y", external_id="id-1"),
                            self.source, COLLECTED_AT)
        self.assertEqual(a.item_key, b.item_key)


if __name__ == "__main__":
    unittest.main()
