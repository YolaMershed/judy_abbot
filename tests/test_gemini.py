import io
import json
import unittest
import urllib.error

from test_notify import FakeClient, NOW, SETTINGS, add_item

from judy_abbot.explainer import (
    EXPLANATION_VERSION,
    Explainer,
    MAX_EXPLANATION_CHARS,
    MAX_SECONDS_LOST_PER_MODEL,
    THIN_SOURCE_NOTE,
    Explanation,
    Overview,
    Term,
    explain_and_store,
    dropped_limit,
    foreign_letters,
    is_thin_source,
    merged_range,
    number_contexts,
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
        self.assertLessEqual(len(result["k"].explanation), MAX_EXPLANATION_CHARS)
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

    def check_facts(self, rows, texts, about_by_source=None):
        return texts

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

    def test_improve_rewrites_only_texts_of_weaker_models(self):
        storage = Storage(":memory:")
        self.addCleanup(storage.close)
        old = Explanation("قديم", "قديم.", "قديم.", []).to_json()
        for key, model in (("weak", "lite"), ("best", "fake-model")):
            add_item(storage, key, 30)
            storage.save_explanations([(old, f"{model}|{EXPLANATION_VERSION}", "t", key)])
        rows = storage.unnotified_items(since="2026-01-01", min_score=0)
        kept = explain_and_store(rows, storage, FakeExplainer(fail=True), "t", improve=True)
        self.assertEqual({e.headline for e in kept.values()}, {"قديم"})  # failure: old texts
        explainer = FakeExplainer()
        self.assertEqual(explain_and_store(rows, storage, explainer, "t")["weak"].headline, "قديم")
        self.assertEqual(explainer.calls, [])  # a normal run reuses both
        result = explain_and_store(rows, storage, explainer, "t", improve=True)
        self.assertEqual(explainer.calls, [["weak"]])
        self.assertNotEqual(result["weak"].headline, "قديم")
        self.assertEqual(result["best"].headline, "قديم")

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

    def test_terms_are_deduplicated_but_repeated_in_later_messages(self):
        add_item(self.storage, "a1", 30)
        add_item(self.storage, "a2", 29)   # same term again in the same briefing
        first = send_briefing(self.storage, self.client, "42", SETTINGS, now=NOW,
                              explainer=FakeExplainer())
        self.assertEqual(first.terms_shown, ["KV cache"])
        self.assertEqual(self.client.sent[0][1].count("تعريف KV cache"), 1)
        self.assertEqual(sorted(first.item_keys_sent), ["a1", "a2"])  # glossary is not an item

        add_item(self.storage, "a3", 28)
        later = send_briefing(self.storage, self.client, "42", SETTINGS, now=NOW, force=True,
                              explainer=FakeExplainer(terms=("kv cache", "RAG")))
        self.assertEqual(later.terms_shown, ["kv cache", "RAG"])  # explained again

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
        add_item(self.storage, "a1", 30, title="Model X", summary="A long enough summary. " * 10)
        rows = self.storage.unnotified_items(since="2026-01-01", min_score=0)
        client, opener = client_with(gemini_response(json.dumps([entry("1")], ensure_ascii=False)))
        result = Explainer(client).explain(rows, {"src_a": "وصف المصدر"})
        self.assertEqual(result["a1"].explanation, "فقرة.")
        sent = json.loads(opener.requests[0].data)["contents"][0]["parts"][0]["text"]
        payload = json.loads(sent.split("\n", 1)[1])
        self.assertEqual(set(payload[0]), {"id", "title", "source", "source_description",
                                           "category", "summary", "thin_source"})
        self.assertFalse(payload[0]["thin_source"])
        self.assertEqual(payload[0]["source_description"], "وصف المصدر")


LONG = "A summary with enough real text to write from. " * 5


class SequenceOpener:
    """Returns one prepared model answer per call."""

    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []

    def __call__(self, request, timeout):
        self.requests.append(request)
        text = json.dumps(self.answers.pop(0), ensure_ascii=False)
        return io.BytesIO(json.dumps(gemini_response(text)).encode("utf-8"))


class TestTextChecks(unittest.TestCase):
    def setUp(self):
        self.storage = Storage(":memory:")
        self.addCleanup(self.storage.close)

    def explain(self, *answers):
        opener = SequenceOpener(*answers)
        client = GeminiClient(FAKE_KEY, "m", opener=opener, sleep=lambda s: None)
        rows = self.storage.unnotified_items(since="2026-01-01", min_score=0)
        return Explainer(client).explain(rows), opener

    def test_foreign_letters(self):
        for glitch in ["لل公众", "صותعت", "عיוوب", "привет"]:
            with self.subTest(glitch=glitch):
                self.assertTrue(foreign_letters(glitch))
        self.assertEqual(foreign_letters("أُطلق نموذج GPT-6 «الجديد» بنسبة 73٪، café β µs"), "")

    def test_persian_lookalikes_and_hidden_characters_are_repaired(self):
        result = parse_explanations(
            [entry("1", headline="العم\u06ccق \u06a9بير", brief="الط\u200bور")], {"1": "k"})
        self.assertEqual(result["k"].headline, "العميق كبير")
        self.assertEqual(result["k"].brief, "الطور")

    def test_glitched_text_is_rewritten_only_for_that_item(self):
        add_item(self.storage, "a1", 30, summary=LONG)
        add_item(self.storage, "a2", 20, summary=LONG)
        result, opener = self.explain([entry("1"), entry("2", brief="متاح لل公众.")],
                                      [entry("1", headline="عنوان سليم")])
        self.assertEqual(result["a2"].headline, "عنوان سليم")
        self.assertEqual(result["a1"].headline, "عنوان")
        self.assertEqual(len(opener.requests), 2)

    def test_text_that_fails_twice_is_left_out(self):
        add_item(self.storage, "a1", 30, summary=LONG)
        bad = [entry("1", brief="صותعت")]
        result, _ = self.explain(bad, bad)
        self.assertEqual(result, {})

    def test_thin_source_detection(self):
        hn = ("Article URL: https://example.com/a-very-long-address/that-goes-on-and-on "
              "Comments URL: https://news.ycombinator.com/item?id=1 Points: 158 # Comments: 243")
        for summary, thin in [("", True), ("NumPy 2.6.0 release", True), (hn, True), (LONG, False)]:
            with self.subTest(summary=summary):
                self.assertEqual(is_thin_source({"summary": summary}), thin)

    def test_thin_source_text_is_short_and_says_so(self):
        add_item(self.storage, "a1", 30, title="v2.6.0", summary="NumPy 2.6.0 release")
        result, _ = self.explain([entry("1", brief="صدر الإصدار 2.6.0.",
                                        explanation="تخمين طويل عن السرعة.")])
        self.assertEqual(result["a1"].explanation, f"صدر الإصدار 2.6.0. {THIN_SOURCE_NOTE}")

    def test_invented_number_for_thin_source_is_rejected(self):
        add_item(self.storage, "a1", 30, title="NumPy 2.6.0")
        bad = [entry("1", brief="أسرع بنسبة 40%.")]
        self.assertEqual(self.explain(bad, bad)[0], {})

    def test_dropped_up_to_is_rewritten_with_the_reason(self):
        add_item(self.storage, "a1", 30, summary=LONG + "It is up to 12.7 times faster.")
        result, opener = self.explain([entry("1", brief="أسرع بـ 12.7 مرة.")],
                                      [entry("1", brief="أسرع حتى 12.7 مرة.")])
        self.assertEqual(result["a1"].brief, "أسرع حتى 12.7 مرة.")
        sent = [json.loads(r.data)["contents"][0]["parts"][0]["text"] for r in opener.requests]
        self.assertNotIn('"fix"', sent[0])
        self.assertIn('"fix"', sent[1])

    def test_dropped_limit(self):
        source = "gains of up to 12.7 times and at least 80% less"
        for text, expected in [("أسرع بـ 12.7 مرة", "حتى 12.7"), ("أسرع حتى 12.7 مرة", None),
                               ("يصل التسريع إلى 12.7 مرة", None), ("النسخة 112.7", None),
                               ("أقل بـ 80%", "80 على الأقل"), ("أقل بـ 80% على الأقل", None)]:
            with self.subTest(text=text):
                self.assertEqual(dropped_limit(text, source), expected)

    def paper(self, **changes):
        return {"id": "1", "headline": "عنوان", "brief": "نبذة.", "problem": "مشكلة.",
                "tried": "تجربة.", "result": "نتيجة.", "caveat": "", **changes}

    def test_paper_parts_are_joined_and_empty_caveat_is_skipped(self):
        add_item(self.storage, "p1", 30, summary=LONG, category="research")
        result, opener = self.explain([self.paper()])
        self.assertEqual(result["p1"].explanation, "مشكلة. تجربة. نتيجة.")
        self.assertEqual(len(opener.requests), 1)

    def test_paper_with_many_numbers_is_rewritten_once_then_kept(self):
        add_item(self.storage, "p1", 30, summary=LONG, category="research")
        many = [self.paper(result="النتائج 10 و20 و30 و40 مع GPT-5.")]
        result, opener = self.explain(many, many)
        self.assertIn("40", result["p1"].explanation)
        self.assertEqual(len(opener.requests), 2)

    def test_missing_hamzas_are_rewritten(self):
        add_item(self.storage, "a1", 30, summary=LONG)
        result, opener = self.explain([entry("1", explanation="اداة تفحص الانظمة قبل ان تعمل.")],
                                      [entry("1", explanation="أداة تفحص الأنظمة قبل أن تعمل.")])
        self.assertEqual(result["a1"].explanation, "أداة تفحص الأنظمة قبل أن تعمل.")
        self.assertEqual(len(opener.requests), 2)

    def test_papers_and_news_use_separate_calls(self):
        add_item(self.storage, "a1", 30, summary=LONG)
        add_item(self.storage, "p1", 20, summary=LONG, category="research")
        result, opener = self.explain([entry("1")], [self.paper()])
        self.assertEqual(set(result), {"a1", "p1"})
        self.assertEqual(len(opener.requests), 2)

    def test_merged_range(self):
        source = "An agent costs 1.3 to 2.9 times as much. A group costs 3.5 to 4.5 times. From 52% at start to 79%."
        for text, expected in [("من 1.3 إلى 4.5 أضعاف", "1.3 - 4.5"), ("من 3.5 إلى 4.5", None),
                               ("من 52% إلى 79%", None), ("بين 1.3 و2.9", None)]:
            with self.subTest(text=text):
                self.assertEqual(merged_range(text, source), expected)

    def test_number_contexts(self):
        row = {"title": "T", "summary": "It starts in 2.48 s. Others need 5 s."}
        found = number_contexts(Explanation("عنوان", "أسرع بـ 2.48 ثانية.", "رقم 99."), row)
        self.assertEqual([(n["number"], n["in_source"]) for n in found],
                         [("2.48", "It starts in 2.48 s."), ("99", "(not in the source)")])

    def check(self, *answers, brief="أسرع بثانيتين.", summary=LONG):
        add_item(self.storage, "a1", 30, summary=summary)
        rows = self.storage.unnotified_items(since="2026-01-01", min_score=0)
        opener = SequenceOpener(*answers)
        explainer = Explainer(GeminiClient(FAKE_KEY, "m", opener=opener, sleep=lambda s: None))
        texts = {"a1": Explanation("عنوان", brief, "فقرة.", [Term("RAG", "بحث")])}
        return explainer.check_facts(rows, texts), texts, opener

    @staticmethod
    def verdict(verdict, **texts):
        return [{"id": "1", "claims": [{"claim": "أسرع", "source_quote": "", "meaning": "",
                                        "verdict": verdict}],
                 "headline": "", "brief": "", "explanation": "", **texts}]

    def test_fact_check_keeps_correct_text(self):
        result, texts, _ = self.check(self.verdict("ok"))
        self.assertEqual(result, texts)

    def test_fact_check_replaces_wrong_text_and_keeps_terms(self):
        result, _, _ = self.check(self.verdict("wrong", headline="ع", brief="يبدأ خلال ثانيتين.",
                                               explanation="ف."))
        self.assertEqual(result["a1"].brief, "يبدأ خلال ثانيتين.")
        self.assertEqual(result["a1"].terms, [Term("RAG", "بحث")])

    def test_wrong_text_without_correction_is_left_out(self):
        self.assertEqual(self.check(self.verdict("wrong"))[0], {})

    def test_uncorrected_limit_is_left_out(self):
        self.assertEqual(self.check(self.verdict("ok"), brief="أسرع 12 مرة.",
                                    summary=LONG + "up to 12 times")[0], {})

    def test_thin_source_is_not_fact_checked(self):
        result, texts, opener = self.check(summary="")
        self.assertEqual((result, opener.requests), (texts, []))

    def test_checker_model_is_used_only_for_the_check(self):
        add_item(self.storage, "a1", 30, summary=LONG)
        rows = self.storage.unnotified_items(since="2026-01-01", min_score=0)
        writer, writer_opener = client_with(gemini_response(json.dumps([entry("1")])))
        checker, checker_opener = client_with(gemini_response(json.dumps(self.verdict("ok"))))
        explainer = Explainer(writer, checkers=(checker,))
        texts = explainer.check_facts(rows, explainer.explain(rows))
        self.assertEqual(set(texts), {"a1"})
        self.assertEqual((len(writer_opener.requests), len(checker_opener.requests)), (1, 1))

    def test_text_is_used_when_fact_check_fails(self):
        add_item(self.storage, "a1", 30, summary=LONG)
        rows = self.storage.unnotified_items(since="2026-01-01", min_score=0)
        busy, _ = client_with(error=http_error(400))
        texts = {"a1": Explanation("عنوان", "نبذة.", "فقرة.")}
        self.assertEqual(Explainer(busy).check_facts(rows, texts), texts)

    def test_failing_model_is_skipped_after_time_budget(self):
        add_item(self.storage, "a1", 30, summary=LONG)
        busy, busy_opener = client_with(error=http_error(400))
        good, _ = client_with(gemini_response(json.dumps([entry("1")], ensure_ascii=False)))
        explainer = Explainer(busy, good)
        explainer._seconds_lost[id(busy)] = MAX_SECONDS_LOST_PER_MODEL
        rows = self.storage.unnotified_items(since="2026-01-01", min_score=0)
        self.assertEqual(set(explainer.explain(rows)), {"a1"})
        self.assertEqual(busy_opener.requests, [])


if __name__ == "__main__":
    unittest.main()
