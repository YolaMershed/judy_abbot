import unittest

from helpers import make_source, read_fixture

from judy_abbot.collector import collect_all, collect_source
from judy_abbot.fetcher import FetchError
from judy_abbot.storage import Storage


def fake_fetch_from(mapping):
    """Return a fetch function that serves bytes (or raises) per URL."""
    def fetch(url):
        outcome = mapping[url]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    return fetch


class TestCollector(unittest.TestCase):
    def setUp(self):
        self.storage = Storage(":memory:")
        self.rss = make_source("rss_src", "https://example.com/feed.xml")
        self.atom = make_source("atom_src", "https://github.com/example/repo/releases.atom")
        self.broken = make_source("broken_src", "https://broken.example/feed")
        self.down = make_source("down_src", "https://down.example/feed")
        self.fetch = fake_fetch_from({
            self.rss.url: read_fixture("sample_rss.xml"),
            self.atom.url: read_fixture("sample_atom.xml"),
            self.broken.url: read_fixture("malformed.xml"),
            self.down.url: FetchError("Failed after 3 attempts: timed out"),
        })

    def tearDown(self):
        self.storage.close()

    def test_rss_counts_and_dedup_within_feed(self):
        result = collect_source(self.rss, self.storage, fetch=self.fetch)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.entries_found, 5)
        self.assertEqual(result.entries_skipped, 1)   # no title, no link
        self.assertEqual(result.items_new, 3)         # repost shares canonical URL with item 1

    def test_repeated_runs_do_not_create_duplicates(self):
        first = collect_all([self.rss, self.atom], self.storage, fetch=self.fetch)
        second = collect_all([self.rss, self.atom], self.storage, fetch=self.fetch)
        self.assertEqual([r.items_new for r in first], [3, 2])
        self.assertEqual([r.items_new for r in second], [0, 0])
        self.assertEqual(self.storage.count_items(), 5)

    def test_failures_are_isolated_and_recorded(self):
        results = collect_all([self.broken, self.down, self.rss], self.storage, fetch=self.fetch)
        statuses = {r.source_id: r.status for r in results}
        self.assertEqual(statuses, {"broken_src": "error", "down_src": "error", "rss_src": "ok"})
        self.assertIn("Malformed XML", results[0].error)

        runs = {row["source_id"]: row for row in self.storage.recent_runs()}
        self.assertEqual(runs["down_src"]["status"], "error")
        self.assertIn("timed out", runs["down_src"]["error"])
        self.assertEqual(runs["rss_src"]["items_new"], 3)

    def test_publication_date_never_falls_back_to_collection_time(self):
        collect_source(self.atom, self.storage, fetch=self.fetch)
        rows = {row["title"]: row for row in self.storage.recent_items()}
        release = rows["v2.0.0"]
        self.assertIsNone(release["published_at"])               # feed gave no <published>
        self.assertEqual(release["updated_at"], "2024-10-17T10:00:00+00:00")
        self.assertIsNotNone(release["collected_at"])
        paper = rows["Paper: Efficient Attention"]
        self.assertEqual(paper["published_at"], "2024-10-10T02:30:00+00:00")

    def test_dry_run_saves_nothing(self):
        result = collect_source(self.rss, None, fetch=self.fetch)
        self.assertEqual(len(result.items), 4)  # valid items, before DB dedup
        self.assertEqual(self.storage.count_items(), 0)


if __name__ == "__main__":
    unittest.main()
