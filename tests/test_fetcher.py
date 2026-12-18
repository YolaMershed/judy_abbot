import gzip
import io
import unittest
import urllib.error

from judy_abbot.fetcher import MAX_RESPONSE_BYTES, FetchError, fetch_url


class FakeOpener:
    """Replays a list of outcomes: bytes are returned, exceptions are raised."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, request, timeout):
        self.calls.append((request, timeout))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return io.BytesIO(outcome)


def http_error(code):
    return urllib.error.HTTPError("https://x", code, "error", hdrs=None, fp=None)


class TestFetchUrl(unittest.TestCase):
    def setUp(self):
        self.sleeps = []

    def fetch(self, opener, **kwargs):
        return fetch_url("https://x/feed", opener=opener, sleep=self.sleeps.append, **kwargs)

    def test_success_sends_timeout_and_user_agent(self):
        opener = FakeOpener([b"<rss/>"])
        self.assertEqual(self.fetch(opener, timeout=7), b"<rss/>")
        request, timeout = opener.calls[0]
        self.assertEqual(timeout, 7)
        self.assertIn("Judy_Abbot", request.get_header("User-agent"))

    def test_retries_transient_errors_then_succeeds(self):
        opener = FakeOpener([TimeoutError("timed out"), http_error(503), b"ok"])
        self.assertEqual(self.fetch(opener, retries=2, backoff_seconds=1), b"ok")
        self.assertEqual(len(opener.calls), 3)
        self.assertEqual(self.sleeps, [1, 2])  # exponential backoff

    def test_gives_up_after_retries(self):
        opener = FakeOpener([urllib.error.URLError("dns failure")] * 3)
        with self.assertRaises(FetchError):
            self.fetch(opener, retries=2)
        self.assertEqual(len(opener.calls), 3)

    def test_permanent_http_error_is_not_retried(self):
        opener = FakeOpener([http_error(404)])
        with self.assertRaises(FetchError) as ctx:
            self.fetch(opener, retries=2)
        self.assertIn("404", str(ctx.exception))
        self.assertEqual(len(opener.calls), 1)

    def test_gzipped_body_is_decompressed(self):
        opener = FakeOpener([gzip.compress(b"<rss>hello</rss>")])
        self.assertEqual(self.fetch(opener), b"<rss>hello</rss>")

    def test_gzip_bomb_is_rejected(self):
        bomb = gzip.compress(b"\0" * (MAX_RESPONSE_BYTES + 10))
        with self.assertRaises(FetchError):
            self.fetch(FakeOpener([bomb]))

    def test_oversized_response_rejected(self):
        opener = FakeOpener([b"x" * (MAX_RESPONSE_BYTES + 1)])
        with self.assertRaises(FetchError):
            self.fetch(opener)


if __name__ == "__main__":
    unittest.main()
