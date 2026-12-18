import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from judy_abbot.config import ConfigError
from judy_abbot.settings import load_env_file, load_telegram_settings
from judy_abbot.telegram import (
    TelegramClient,
    TelegramError,
    find_private_chats,
    parse_chat_ids,
    send_to_all,
)

FAKE_TOKEN = "123456:FAKE-test-token"


class FakeOpener:
    """Records requests and returns a canned JSON response (or raises)."""

    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.requests = []

    def __call__(self, request, timeout):
        self.requests.append(request)
        if self.error:
            raise self.error
        return io.BytesIO(json.dumps(self.response).encode("utf-8"))


class TestTelegramClient(unittest.TestCase):
    def test_send_message_builds_correct_request(self):
        opener = FakeOpener({"ok": True, "result": {"message_id": 1}})
        TelegramClient(FAKE_TOKEN, opener=opener).send_message("42", "hello")
        request = opener.requests[0]
        self.assertTrue(request.full_url.endswith(f"/bot{FAKE_TOKEN}/sendMessage"))
        body = json.loads(request.data)
        self.assertEqual(body["chat_id"], "42")
        self.assertEqual(body["text"], "hello")

    def test_api_error_message_does_not_contain_token(self):
        opener = FakeOpener({"ok": False, "description": f"bad token {FAKE_TOKEN}"})
        with self.assertRaises(TelegramError) as ctx:
            TelegramClient(FAKE_TOKEN, opener=opener).get_me()
        self.assertNotIn(FAKE_TOKEN, str(ctx.exception))

    def test_http_401_is_reported_without_token(self):
        error = urllib.error.HTTPError(
            f"https://api.telegram.org/bot{FAKE_TOKEN}/getMe", 401, "Unauthorized",
            hdrs=None, fp=io.BytesIO(b'{"ok":false,"description":"Unauthorized"}'),
        )
        with self.assertRaises(TelegramError) as ctx:
            TelegramClient(FAKE_TOKEN, opener=FakeOpener(error=error)).get_me()
        self.assertIn("401", str(ctx.exception))
        self.assertNotIn(FAKE_TOKEN, str(ctx.exception))

    def test_network_error(self):
        opener = FakeOpener(error=urllib.error.URLError("no internet"))
        with self.assertRaises(TelegramError):
            TelegramClient(FAKE_TOKEN, opener=opener).get_me()

    def test_rejects_empty_and_too_long_messages(self):
        client = TelegramClient(FAKE_TOKEN, opener=FakeOpener({"ok": True}))
        with self.assertRaises(ValueError):
            client.send_message("42", "   ")
        with self.assertRaises(ValueError):
            client.send_message("42", "x" * 5000)

    def test_repr_hides_token(self):
        self.assertNotIn(FAKE_TOKEN, repr(TelegramClient(FAKE_TOKEN)))

    def test_find_private_chats(self):
        updates = [
            {"message": {"chat": {"id": 42, "type": "private", "first_name": "Sam"}}},
            {"message": {"chat": {"id": -100, "type": "group", "title": "G"}}},
            {"callback_query": {}},
        ]
        self.assertEqual(find_private_chats(updates), {"42": "Sam"})


class FlakyClient:
    """Records deliveries; chats listed in `blocked` raise like a real API error."""

    def __init__(self, blocked=()):
        self.blocked = set(blocked)
        self.delivered = []

    def send_message(self, chat_id, text, parse_mode=None):
        if chat_id in self.blocked:
            raise TelegramError("sendMessage failed: HTTP 403 bot was blocked by the user")
        self.delivered.append(chat_id)


class TestMultipleRecipients(unittest.TestCase):
    def test_parse_chat_ids(self):
        self.assertEqual(parse_chat_ids(" 1, 2 ,,1 "), ["1", "2"])

    def test_sends_to_every_recipient(self):
        client = FlakyClient()
        send_to_all(client, "1,2", "hi")
        self.assertEqual(client.delivered, ["1", "2"])

    def test_one_failure_does_not_stop_the_others(self):
        client = FlakyClient(blocked={"1"})
        with self.assertLogs("judy_abbot.telegram", level="WARNING"):
            send_to_all(client, "1,2", "hi")
        self.assertEqual(client.delivered, ["2"])

    def test_raises_when_nobody_receives(self):
        with self.assertLogs("judy_abbot.telegram", level="WARNING"):
            with self.assertRaises(TelegramError):
                send_to_all(FlakyClient(blocked={"1", "2"}), "1,2", "hi")

    def test_raises_when_list_is_empty(self):
        with self.assertRaises(TelegramError):
            send_to_all(FlakyClient(), " , ", "hi")


class TestSettings(unittest.TestCase):
    def write_env(self, text):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / ".env"
        path.write_text(text, encoding="utf-8")
        return path

    def test_parses_comments_and_quotes(self):
        path = self.write_env('# comment\nA=1\nB="two"\n\nC = three \nbad line\n')
        self.assertEqual(load_env_file(path), {"A": "1", "B": "two", "C": "three"})

    def test_missing_file_is_empty(self):
        self.assertEqual(load_env_file("no-such-file.env"), {})

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_loads_telegram_settings(self):
        path = self.write_env(f"TELEGRAM_BOT_TOKEN={FAKE_TOKEN}\nTELEGRAM_CHAT_ID=42\n")
        settings = load_telegram_settings(path)
        self.assertEqual(settings.bot_token, FAKE_TOKEN)
        self.assertEqual(settings.chat_id, "42")
        self.assertNotIn(FAKE_TOKEN, repr(settings))

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_missing_token_raises_and_empty_chat_id_is_none(self):
        with self.assertRaises(ConfigError):
            load_telegram_settings(self.write_env("TELEGRAM_BOT_TOKEN=\n"))
        settings = load_telegram_settings(self.write_env("TELEGRAM_BOT_TOKEN=x\nTELEGRAM_CHAT_ID=\n"))
        self.assertIsNone(settings.chat_id)


if __name__ == "__main__":
    unittest.main()
