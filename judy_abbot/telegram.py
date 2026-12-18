"""Minimal Telegram Bot API client (free service), standard library only.

Docs: https://core.telegram.org/bots/api
The bot token is part of every request URL, so this module never logs URLs
and removes the token from any error message.
"""

import json
import logging
import urllib.error
import urllib.request
from collections.abc import Callable

logger = logging.getLogger(__name__)

API_BASE = "https://api.telegram.org"
TIMEOUT_SECONDS = 15
MAX_MESSAGE_CHARS = 4096  # Telegram's limit per message


class TelegramError(Exception):
    """Raised when a Telegram API call fails. Messages never contain the token."""


class TelegramClient:
    def __init__(self, token: str, opener: Callable = urllib.request.urlopen) -> None:
        self._token = token
        self._opener = opener

    def __repr__(self) -> str:
        return "TelegramClient(token='***')"

    def _redact(self, text: str) -> str:
        return text.replace(self._token, "***")

    def _call(self, method: str, payload: dict | None = None) -> object:
        url = f"{API_BASE}/bot{self._token}/{method}"
        data = json.dumps(payload or {}).encode("utf-8")
        request = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with self._opener(request, timeout=TIMEOUT_SECONDS) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            # Telegram returns a JSON body with a "description" even on errors.
            try:
                description = json.loads(exc.read()).get("description", exc.reason)
            except Exception:
                description = exc.reason
            raise TelegramError(self._redact(f"{method} failed: HTTP {exc.code} {description}")) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            reason = getattr(exc, "reason", exc)
            raise TelegramError(self._redact(f"{method} failed: network error: {reason}")) from None

        try:
            result = json.loads(body)
        except ValueError:
            raise TelegramError(f"{method} failed: response was not JSON") from None
        if not result.get("ok"):
            raise TelegramError(self._redact(f"{method} failed: {result.get('description')}"))
        return result.get("result")

    def get_me(self) -> dict:
        """Return the bot's own profile; a cheap way to check the token works."""
        return self._call("getMe")

    def get_updates(self) -> list[dict]:
        """Recent messages sent to the bot (used to discover your chat_id)."""
        return self._call("getUpdates")

    def send_message(self, chat_id: str, text: str, parse_mode: str | None = None) -> dict:
        """Send text. parse_mode="HTML" enables <b>, <a href> etc. (escape untrusted text!)."""
        if not text.strip():
            raise ValueError("Message text is empty")
        if len(text) > MAX_MESSAGE_CHARS:
            raise ValueError(f"Message is longer than {MAX_MESSAGE_CHARS} characters")
        payload = {
            "chat_id": chat_id,
            "text": text,
            "link_preview_options": {"is_disabled": True},
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode
        return self._call("sendMessage", payload)


def parse_chat_ids(value: str) -> list[str]:
    """Split "111, 222" into ["111", "222"], dropping blanks and repeats."""
    return list(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))


def send_to_all(client, chat_ids: str, text: str, parse_mode: str | None = None) -> None:
    """Send one message to every chat in a comma-separated list.

    One unreachable recipient (e.g. they blocked the bot) does not stop the others;
    it is logged and misses this message. Raises only if nobody received it.
    """
    recipients = parse_chat_ids(chat_ids)
    if not recipients:
        raise TelegramError("sendMessage failed: no chat id to send to")
    failures = []
    for chat_id in recipients:
        try:
            client.send_message(chat_id, text, parse_mode=parse_mode)
        except TelegramError as exc:
            logger.warning("Delivery to chat %s failed: %s", chat_id, exc)
            failures.append(exc)
    if len(failures) == len(recipients):
        raise failures[0]


def find_private_chats(updates: list[dict]) -> dict[str, str]:
    """Return {chat_id: display name} for private chats found in getUpdates output."""
    chats: dict[str, str] = {}
    for update in updates:
        message = update.get("message") or update.get("edited_message") or {}
        chat = message.get("chat") or {}
        if chat.get("type") == "private" and "id" in chat:
            name = " ".join(filter(None, [chat.get("first_name"), chat.get("last_name")]))
            chats[str(chat["id"])] = name or chat.get("username") or "(no name)"
    return chats
