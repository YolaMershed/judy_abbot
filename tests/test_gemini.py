import io
import json
import unittest
import urllib.error

from test_notify import FakeClient, NOW, SETTINGS, add_item

from judy_abbot.explainer import (
    EXPLANATION_VERSION,
    Explainer,
    Explanation,
    Overview,
    Term,
    explain_and_store,
    parse_explanations,
    parse_overview,
)
from judy_abbot.gemini import GeminiClient, GeminiError
from judy_abbot.notify import send_briefing
from judy_abbot.storage import Storage

FAKE_KEY = "AIzaFAKE-test-key-123"


def gemini_response(text, finish="STOP"):
    return {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": finish}]}


class FakeOpener:
    """Raises `error` for the first `fail_times` calls (all calls if None), then responds."""

    def __init__(self, response=None, error=None, fail_times=None):
        self.response, self.error, self.fail_times, self.requests = response, error, fail_times, []

    def __call__(self, request, timeout):
        self.requests.append(request)
        if self.error and (self.fail_times is None or len(self.requests) <= self.fail_times):
            raise self.error
        return io.BytesIO(json.dumps(self.response).encode("utf-8"))


def client_with(response=None, error=None, fail_times=None):
    opener = FakeOpener(response, error, fail_times)
    return GeminiClient(FAKE_KEY, "test-model", opener=opener, sleep=lambda s: None), opener


def http_error(code):
    return urllib.error.HTTPError("https://x", code, "err", hdrs=None, fp=io.BytesIO(b"{}"))


class TestGeminiClient(unittest.TestCase):
    def test_key_is_sent_in_header_not_url(self):
        client, opener = client_with(gemini_response('{"ok": "yes"}'))
        self.assertEqual(client.generate_json("sys", "hi", {"type": "OBJECT"}), {"ok": "yes"})
        request = opener.requests[0]
        self.assertNotIn(FAKE_KEY, request.full_url)
        self.assertEqual(request.get_header("X-goog-api-key"), FAKE_KEY)
        self.assertTrue(request.full_url.endswith("/models/test-model:generateContent"))
        body = json.loads(request.data)
        self.assertEqual(body["generationConfig"]["responseMimeType"], "application/json")

    def test_http_error_is_redacted(self):
        error = urllib.error.HTTPError(
            "https://x", 400, "Bad Request", hdrs=None,
            fp=io.BytesIO(json.dumps({"error": {"message": f"bad key {FAKE_KEY}"}}).encode()))
        client, _ = client_with(error=error)
        with self.assertRaises(GeminiError) as ctx:
            client.generate_json("s", "u", {})
        self.assertNotIn(FAKE_KEY, str(ctx.exception))
        self.assertIn("400", str(ctx.exception))

    def test_rate_limit_message(self):
        error = urllib.error.HTTPError("https://x", 429, "Too Many", hdrs=None, fp=io.BytesIO(b"{}"))
        with self.assertRaises(GeminiError) as ctx:
            client_with(error=error)[0].generate_json("s", "u", {})
        self.assertIn("quota", str(ctx.exception))

    def test_busy_model_is_retried_then_succeeds(self):
        client, opener = client_with(gemini_response("[]"), error=http_error(503), fail_times=2)
        self.assertEqual(client.generate_json("s", "u", {}), [])
        self.assertEqual(len(opener.requests), 3)

    def test_busy_model_gives_up_after_retries(self):
        client, opener = client_with(error=http_error(503))
        with self.assertRaises(GeminiError) as ctx:
            client.generate_json("s", "u", {})
        self.assertIn("503", str(ctx.exception))
        self.assertEqual(len(opener.requests), 3)

    def test_no_retry_when_configured(self):
        opener = FakeOpener(error=http_error(503))
        client = GeminiClient(FAKE_KEY, "m", opener=opener, sleep=lambda s: None, retry_delays=())
        with self.assertRaises(GeminiError):
            client.generate_json("s", "u", {})
        self.assertEqual(len(opener.requests), 1)

    def test_client_errors_are_not_retried(self):
        client, opener = client_with(error=http_error(400))
        with self.assertRaises(GeminiError):
            client.generate_json("s", "u", {})
        self.assertEqual(len(opener.requests), 1)

    def test_bad_answers_raise(self):
        cases = [
            {"promptFeedback": {"blockReason": "SAFETY"}},   # blocked, no candidates
            gemini_response('[{"id": "1"', finish="MAX_TOKENS"),  # truncated
            gemini_response("not json at all"),
            gemini_response("   "),
        ]
        for response in cases:
            with self.subTest(response=response), self.assertRaises(GeminiError):
                client_with(response)[0].generate_json("s", "u", {})

    def test_thought_parts_are_ignored(self):
        response = {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"text": "thinking...", "thought": True}, {"text": "[]"}]}}]}
        self.assertEqual(client_with(response)[0].generate_json("s", "u", {}), [])

    def test_repr_hides_key(self):
        self.assertNotIn(FAKE_KEY, repr(GeminiClient(FAKE_KEY, "m")))


def entry(item_id, **overrides):
    data = {"id": item_id, "headline": "عنوان", "brief": "جملة.", "explanation": "فقرة.",
            "terms": [{"term": "KV cache", "meaning": "ذاكرة مؤقتة"}]}
    data.update(overrides)
    return data


class TestParseExplanations(unittest.TestCase):
    def test_keeps_only_known_ids_and_complete_entries(self):
        ids = {"1": "key-a", "2": "key-b"}
        answer = [
            entry("1", headline="  عنوان   أول  "),
            entry("2", brief=""),         # missing required part -> dropped
            entry("99"),                  # unknown id -> dropped
            "garbage",
        ]
        result = parse_explanations(answer, ids)
        self.assertEqual(set(result), {"key-a"})
        self.assertEqual(result["key-a"].headline, "عنوان أول")
        self.assertEqual(result["key-a"].terms, [Term("KV cache", "ذاكرة مؤقتة")])

    def test_lengths_and_term_count_are_capped(self):
        many_terms = [{"term": f"t{i}", "meaning": "م"} for i in range(10)]
        result = parse_explanations([entry("1", explanation="x" * 2000, terms=many_terms)],
                                    {"1": "k"})
        self.assertLessEqual(len(result["k"].explanation), 520)
        self.assertEqual(len(result["k"].terms), 3)

    def test_bad_terms_are_ignored(self):
        result = parse_explanations([entry("1", terms=["x", {"term": "A"}, None])], {"1": "k"})
        self.assertEqual(result["k"].terms, [])

    def test_non_list_raises(self):
        with self.assertRaises(GeminiError):
            parse_explanations({"id": "1"}, {"1": "k"})

    def test_json_round_trip(self):
        exp = Explanation("ع", "ج", "ف", [Term("RAG", "استرجاع")])
        self.assertEqual(Explanation.from_json(exp.to_json()), exp)
        self.assertIsNone(Explanation.from_json("old plain text explanation"))
        self.assertIsNone(Explanation.from_json('{"problem": "old v4 format"}'))

    def test_parse_overview(self):
        ids = {"1": "a", "2": "b", "3": "c"}
        answer = {"overview": " خلاصة  اليوم ", "top_ids": ["2", "9", "2", "1"],
                  "same_story_groups": [["1", "3", "99"], ["2"], ["3", "2"], "bad"]}
        overview = parse_overview(answer, ids)
        self.assertEqual(overview.text, "خلاصة اليوم")
        self.assertEqual(overview.top_keys, ["b", "a"])
        # singletons dropped; an item belongs to one group only
        self.assertEqual(overview.same_story_groups, [["a", "c"]])
        self.assertIsNone(parse_overview({"overview": "", "top_ids": []}, ids))
        self.assertIsNone(parse_overview(["not", "a", "dict"], ids))


class FakeExplainer:
    model = "fake-model"
    last_model = "fake-model"

    def __init__(self, fail=False, terms=("KV cache",), top=None, groups=None):
        self.fail, self.calls, self.terms, self.top = fail, [], terms, top
        self.groups = groups or []

    def explain(self, rows, about_by_source=None):
        self.calls.append([row["item_key"] for row in rows])
        if self.fail:
            raise GeminiError("HTTP 429: quota")
        return {row["item_key"]: Explanation(f"عنوان <{row['item_key']}>", "جملة.", "فقرة.",
                                             [Term(t, f"تعريف {t}") for t in self.terms])
                for row in rows}

    def overview(self, rows, explanations):
        if self.fail or not explanations:
            return None
        return Overview("خلاصة اليوم المختصرة.", list(self.top or []), self.groups)


class TestExplainerFallback(unittest.TestCase):
    def test_second_model_used_when_first_fails(self):
        storage = Storage(":memory:")
        self.addCleanup(storage.close)
        add_item(storage, "a1", 30)
        rows = storage.unnotified_items(since="2026-01-01", min_score=0)
        busy, _ = client_with(error=http_error(400))
        good, _ = client_with(gemini_response(json.dumps([entry("1")], ensure_ascii=False)))
        explainer = Explainer(busy, good)
        result = explain_and_store(rows, storage, explainer, "t")
        self.assertEqual(result["a1"].headline, "عنوان")
        row = storage.conn.execute("SELECT explanation_model FROM items").fetchone()
        self.assertEqual(row[0], f"test-model|{EXPLANATION_VERSION}")

    def test_all_models_fail_returns_nothing(self):
        storage = Storage(":memory:")
        self.addCleanup(storage.close)
        add_item(storage, "a1", 30)
        rows = storage.unnotified_items(since="2026-01-01", min_score=0)
        bad1, _ = client_with(error=http_error(400))
        bad2, _ = client_with(error=http_error(400))
        self.assertEqual(explain_and_store(rows, storage, Explainer(bad1, bad2), "t"), {})


class TestExplanationsInNotifications(unittest.TestCase):
    def setUp(self):
        self.storage = Storage(":memory:")
        self.addCleanup(self.storage.close)
        self.client = FakeClient()

    def test_newsletter_layout(self):
        for key, score in [("a1", 30), ("a2", 29), ("b1", 28), ("b2", 27)]:
            add_item(self.storage, key, score, source=key[0])
        result = send_briefing(self.storage, self.client, "42", SETTINGS, now=NOW,
                               explainer=FakeExplainer(top=["b2"]))
        text = self.client.sent[0][1]
        self.assertEqual(len(self.client.sent), 1)          # one message
        self.assertEqual(result.items_explained, 4)
        self.assertIn("<b>خلاصة اليوم:</b> خلاصة اليوم المختصرة.", text)
        self.assertIn("⭐ <b>الأهم اليوم</b>", text)
        self.assertIn("📌 <b>باختصار</b>", text)
        self.assertIn("<b>1. عنوان &lt;b2&gt;</b>", text)   # editor's pick first, escaped
        self.assertLess(text.index("الأهم اليوم"), text.index("باختصار"))
        self.assertIn("• <b>عنوان &lt;b1&gt;:</b> جملة.", text)  # 4th item is brief
        self.assertIn("صاغ النصوص Gemini", text)
        self.assertNotIn("score", text)

    def test_same_story_is_shown_once_and_duplicates_count_as_sent(self):
        add_item(self.storage, "blog", 30, source="lab")
        add_item(self.storage, "news", 29, source="news")
        add_item(self.storage, "hn", 28, source="hn")
        add_item(self.storage, "other", 27, source="x")
        result = send_briefing(self.storage, self.client, "42", SETTINGS, now=NOW,
                               explainer=FakeExplainer(groups=[["blog", "news", "hn"]]))
        text = self.client.sent[0][1]
        self.assertIn("عنوان &lt;blog&gt;", text)
        self.assertNotIn("عنوان &lt;news&gt;", text)
        self.assertNotIn("عنوان &lt;hn&gt;", text)
        self.assertIn("(+2 مصادر)", text)
        self.assertEqual(sorted(result.item_keys_sent), ["blog", "other"])
        again = send_briefing(self.storage, self.client, "42", SETTINGS, now=NOW, force=True,
                              explainer=FakeExplainer())
        self.assertEqual(again.item_keys_sent, [])   # duplicates are not sent later either

    def test_failure_falls_back_to_titles_only(self):
        add_item(self.storage, "a1", 30)
        result = send_briefing(self.storage, self.client, "42", SETTINGS, now=NOW,
                               explainer=FakeExplainer(fail=True))
        self.assertEqual(result.item_keys_sent, ["a1"])   # still delivered
        self.assertEqual(result.items_explained, 0)
        self.assertIn("<b>1. Item a1</b>", self.client.sent[0][1])
        self.assertNotIn("صاغ النصوص", self.client.sent[0][1])

    def test_terms_are_taught_once(self):
        add_item(self.storage, "a1", 30)
        add_item(self.storage, "a2", 29)   # same term again in the same briefing
        first = send_briefing(self.storage, self.client, "42", SETTINGS, now=NOW,
                              explainer=FakeExplainer())
        self.assertEqual(first.new_terms, ["KV cache"])
        self.assertEqual(self.client.sent[0][1].count("تعريف KV cache"), 1)
        self.assertEqual(sorted(first.item_keys_sent), ["a1", "a2"])  # glossary is not an item

        add_item(self.storage, "a3", 28)
        later = send_briefing(self.storage, self.client, "42", SETTINGS, now=NOW, force=True,
                              explainer=FakeExplainer(terms=("kv cache", "RAG")))
        self.assertEqual(later.new_terms, ["RAG"])   # known term (any case) is skipped

    def test_dry_run_does_not_mark_terms_as_taught(self):
        add_item(self.storage, "a1", 30)
        send_briefing(self.storage, self.client, "42", SETTINGS, now=NOW, dry_run=True,
                      explainer=FakeExplainer())
        self.assertEqual(self.storage.known_term_keys(), set())

    def test_old_version_explanations_are_regenerated(self):
        add_item(self.storage, "a1", 30)
        self.storage.save_explanations([('{"problem": "old"}', "m|v4-learner", "t", "a1")])
        explainer = FakeExplainer()
        rows = self.storage.unnotified_items(since="2026-01-01", min_score=0)
        result = explain_and_store(rows, self.storage, explainer, "t2")
        self.assertEqual(explainer.calls, [["a1"]])
        self.assertEqual(result["a1"].brief, "جملة.")

    def test_explanations_are_stored_and_reused(self):
        add_item(self.storage, "a1", 30)
        add_item(self.storage, "a2", 20)
        rows = self.storage.unnotified_items(since="2026-01-01", min_score=0)
        explainer = FakeExplainer()
        explain_and_store(rows, self.storage, explainer, "2026-10-19T12:00:00+00:00")
        rows = self.storage.unnotified_items(since="2026-01-01", min_score=0)
        again = explain_and_store(rows, self.storage, explainer, "2026-10-19T13:00:00+00:00")
        self.assertEqual(len(explainer.calls), 1)       # second time: no API call
        self.assertEqual(set(again), {"a1", "a2"})
        row = self.storage.conn.execute("SELECT * FROM items WHERE item_key='a1'").fetchone()
        self.assertEqual(row["explanation_model"], f"fake-model|{EXPLANATION_VERSION}")

    def test_real_explainer_sends_only_public_fields(self):
        add_item(self.storage, "a1", 30, title="Model X")
        rows = self.storage.unnotified_items(since="2026-01-01", min_score=0)
        client, opener = client_with(gemini_response(json.dumps([entry("1")], ensure_ascii=False)))
        result = Explainer(client).explain(rows, {"src_a": "وصف المصدر"})
        self.assertEqual(result["a1"].explanation, "فقرة.")
        sent = json.loads(opener.requests[0].data)["contents"][0]["parts"][0]["text"]
        payload = json.loads(sent.split("\n", 1)[1])
        self.assertEqual(set(payload[0]), {"id", "title", "source", "source_description",
                                           "category", "summary"})
        self.assertEqual(payload[0]["source_description"], "وصف المصدر")


if __name__ == "__main__":
    unittest.main()
