import json
import unittest

from helpers import read_fixture

from judy_abbot.models import Source
from judy_abbot.parser import FeedParseError, parse_feed, parse_source


class TestRssParsing(unittest.TestCase):
    def setUp(self):
        self.entries = parse_feed(read_fixture("sample_rss.xml"))

    def test_reads_all_items(self):
        self.assertEqual(len(self.entries), 5)

    def test_complete_item_fields(self):
        first = self.entries[0]
        self.assertEqual(first.title, "Introducing Model X & Faster Inference")
        self.assertEqual(first.external_id, "example-1001")
        self.assertEqual(first.author, "Research Team")
        self.assertEqual(first.published, "Tue, 15 Oct 2024 14:30:00 +0200")
        self.assertIn("latency", first.summary)

    def test_missing_fields_are_none(self):
        undated = self.entries[1]
        self.assertIsNone(undated.published)
        orphan = self.entries[3]
        self.assertIsNone(orphan.title)
        self.assertIsNone(orphan.link)


class TestAtomParsing(unittest.TestCase):
    def setUp(self):
        self.entries = parse_feed(read_fixture("sample_atom.xml"))

    def test_github_style_entry_has_only_updated(self):
        release = self.entries[0]
        self.assertEqual(release.title, "v2.0.0")
        self.assertEqual(release.link, "https://github.com/example/repo/releases/tag/v2.0.0")
        self.assertIsNone(release.published)
        self.assertEqual(release.updated, "2024-10-17T10:00:00Z")
        self.assertEqual(release.author, "maintainer")

    def test_picks_alternate_link_not_related(self):
        paper = self.entries[1]
        self.assertEqual(paper.link, "https://example.org/papers/efficient-attention")
        self.assertEqual(paper.summary, "A linear attention variant.")


class TestRdfParsing(unittest.TestCase):
    def test_rss1_rdf_feed(self):
        data = b"""<?xml version="1.0"?>
        <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
                 xmlns="http://purl.org/rss/1.0/"
                 xmlns:dc="http://purl.org/dc/elements/1.1/">
          <channel><title>RDF</title></channel>
          <item><title>RDF item</title><link>https://example.net/a</link>
                <dc:date>2024-10-01T12:00:00Z</dc:date></item>
        </rdf:RDF>"""
        entries = parse_feed(data)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].published, "2024-10-01T12:00:00Z")


class TestHuggingFaceJson(unittest.TestCase):
    def source(self, source_type):
        return Source(id="hf", name="HF", url="https://huggingface.co/api/x", category="model_hub",
                      type=source_type)

    def test_trending_models(self):
        data = json.dumps([
            {"id": "acme/Jev-7B", "pipeline_tag": "text-generation", "likes": 10,
             "downloads": 99, "tags": ["transformers", "en", "ar", "region:us", "moe"],
             "library_name": "transformers", "createdAt": "2026-10-17T02:40:38.000Z"},
            {"no_id": True},
        ]).encode()
        entries = parse_source(self.source("hf_trending_models"), data)
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry.title, "acme/Jev-7B (text-generation)")
        self.assertEqual(entry.link, "https://huggingface.co/acme/Jev-7B")
        self.assertEqual(entry.published, "2026-10-17T02:40:38.000Z")
        self.assertIn("moe", entry.summary)
        self.assertNotIn("region:us", entry.summary)
        self.assertNotIn(" ar,", entry.summary)  # language tags dropped

    def test_daily_papers(self):
        data = json.dumps([{"paper": {"id": "2610.1", "title": "A Paper", "summary": "Text.",
                                      "upvotes": 42, "publishedAt": "2026-10-15T00:00:00.000Z"}},
                           {"bad": 1}]).encode()
        entries = parse_source(self.source("hf_daily_papers"), data)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].link, "https://huggingface.co/papers/2610.1")
        self.assertIn("Upvotes on Hugging Face Papers: 42", entries[0].summary)

    def test_bad_json(self):
        with self.assertRaises(FeedParseError):
            parse_source(self.source("hf_daily_papers"), b"<html>")
        with self.assertRaises(FeedParseError):
            parse_source(self.source("hf_daily_papers"), b'{"not": "a list"}')


class TestBadInput(unittest.TestCase):
    def test_malformed_xml_raises(self):
        with self.assertRaises(FeedParseError):
            parse_feed(read_fixture("malformed.xml"))

    def test_html_page_is_not_a_feed(self):
        with self.assertRaises(FeedParseError):
            parse_feed(b"<html><body>Not a feed</body></html>")

    def test_empty_document_raises(self):
        with self.assertRaises(FeedParseError):
            parse_feed(b"   ")

    def test_bom_and_leading_whitespace_are_tolerated(self):
        data = b"\xef\xbb\xbf\n  " + read_fixture("sample_atom.xml")
        self.assertEqual(len(parse_feed(data)), 2)


if __name__ == "__main__":
    unittest.main()
