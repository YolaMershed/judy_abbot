"""Judy_Abbot command-line entry point.

Usage examples (run from the project folder):
    python main.py                      # status check
    python main.py sources              # list configured sources
    python main.py collect --dry-run    # fetch live feeds, do not save
    python main.py collect              # fetch live feeds and save new items
    python main.py list --limit 10      # show newest stored items
    python main.py runs                 # show recent collection runs
    python main.py score --all          # (re)score items after editing interests.toml
    python main.py top --why            # best items of the last 48 hours, with reasons
    python main.py briefing --dry-run   # preview the daily briefing (nothing sent)
    python main.py briefing             # send the daily briefing to Telegram
    python main.py alerts --dry-run     # preview alerts (nothing sent)
    python main.py run                  # collect + score + alerts (hourly schedule)
    python main.py telegram-chat-id     # find your Telegram chat id
    python main.py telegram-test        # send a Telegram test message
"""

import argparse
import functools
import json
import logging
import sys
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TextIO

from judy_abbot.collector import collect_all
from judy_abbot.config import (
    DEFAULT_DB_PATH,
    DEFAULT_INTERESTS_PATH,
    DEFAULT_SOURCES_PATH,
    ConfigError,
    load_sources,
)
from judy_abbot.explainer import Explainer, load_ai_settings
from judy_abbot.gemini import GeminiClient, GeminiError
from judy_abbot.notify import briefing_due, load_notify_settings, send_alerts, send_briefing
from judy_abbot.scoring import load_interests, score_stored_items
from judy_abbot.settings import DEFAULT_ENV_PATH, get_setting, load_env_file, load_telegram_settings
from judy_abbot.storage import Storage
from judy_abbot.telegram import TelegramClient, TelegramError, find_private_chats, send_to_all


def get_status_message() -> str:
    """Return a simple status message for Judy_Abbot."""
    return "Judy_Abbot setup OK!"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="main.py", description="Judy_Abbot AI news collector")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite database path")
    parser.add_argument("--config", default=str(DEFAULT_SOURCES_PATH), help="sources.toml path")
    parser.add_argument("--env", default=str(DEFAULT_ENV_PATH), help=".env path (secrets)")
    parser.add_argument("--interests", default=str(DEFAULT_INTERESTS_PATH),
                        help="interests.toml path")
    parser.add_argument("--log-file", metavar="PATH",
                        help="append all output to this file (used by the scheduled task)")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("status", help="print a status message")
    sub.add_parser("sources", help="list configured sources")

    collect = sub.add_parser("collect", help="fetch live feeds")
    collect.add_argument("--source", action="append", metavar="ID",
                         help="only this source id (repeatable)")
    collect.add_argument("--dry-run", action="store_true",
                         help="fetch and parse, but do not write to the database")

    list_cmd = sub.add_parser("list", help="show newest stored items")
    list_cmd.add_argument("--limit", type=int, default=20)
    list_cmd.add_argument("--source", metavar="ID")

    runs = sub.add_parser("runs", help="show recent collection runs")
    runs.add_argument("--limit", type=int, default=20)

    score = sub.add_parser("score", help="score stored items using interests.toml")
    score.add_argument("--all", action="store_true",
                       help="rescore every item (use after editing interests.toml)")

    top = sub.add_parser("top", help="show the highest-scoring recent items")
    top.add_argument("--hours", type=float, default=48, help="look back this many hours")
    top.add_argument("--limit", type=int, default=15)
    top.add_argument("--min-score", type=float, default=0)
    top.add_argument("--why", action="store_true", help="show why each item scored")

    briefing = sub.add_parser("briefing", help="send the daily briefing to Telegram")
    briefing.add_argument("--dry-run", action="store_true", help="print it, do not send")
    briefing.add_argument("--force", action="store_true",
                          help="send even if a briefing was sent recently")
    briefing.add_argument("--no-ai", action="store_true", help="skip AI explanations")

    alerts = sub.add_parser("alerts", help="send alerts for very relevant new items")
    alerts.add_argument("--dry-run", action="store_true", help="print them, do not send")
    alerts.add_argument("--no-ai", action="store_true", help="skip AI explanations")

    run = sub.add_parser("run", help="collect + score + alerts (for the hourly schedule)")
    run.set_defaults(source=None, dry_run=False, no_ai=False)

    sub.add_parser("gemini-test", help="check that GEMINI_API_KEY works (one tiny free call)")

    sub.add_parser("telegram-chat-id", help="find your chat id (message the bot first)")
    sub.add_parser("telegram-test", help="send a test message to TELEGRAM_CHAT_ID")
    return parser


def describe_date(published_at: str | None, updated_at: str | None) -> str:
    """Label dates honestly: a feed's 'updated' time is not a publication time."""
    if published_at:
        return published_at
    if updated_at:
        return f"updated {updated_at}"
    return "no date in feed"


def cmd_sources(args) -> int:
    for source in load_sources(args.config, include_disabled=True):
        flag = "on " if source.enabled else "off"
        print(f"[{flag}] {source.id:<26} {source.category:<17} {source.url}")
    return 0


def cmd_collect(args) -> int:
    sources = load_sources(args.config, include_disabled=bool(args.source))
    if args.source:
        wanted = set(args.source)
        unknown = wanted - {s.id for s in sources}
        if unknown:
            print(f"Unknown source id(s): {', '.join(sorted(unknown))}")
            return 2
        sources = [s for s in sources if s.id in wanted]

    scored = 0
    if args.dry_run:
        results = collect_all(sources, storage=None)
    else:
        interests = load_interests(args.interests)  # fail early if the file is invalid
        with Storage(args.db) as storage:
            results = collect_all(sources, storage)
            scored = score_stored_items(storage, interests)

    failures = 0
    for r in results:
        if r.status == "ok":
            count = f"{len(r.items)} valid" if args.dry_run else f"{r.items_new} new"
            print(f"OK    {r.source_id:<26} found={r.entries_found:<4} {count:<10} "
                  f"skipped={r.entries_skipped}")
            if args.dry_run:
                for item in r.items[:3]:
                    date = describe_date(item.published_at, item.updated_at)
                    print(f"        - [{date}] {item.title[:90]}")
        else:
            failures += 1
            print(f"ERROR {r.source_id:<26} {r.error}")

    mode = ("Dry run (nothing saved)" if args.dry_run
            else f"Saved to {args.db} (scored {scored} new items)")
    print(f"\n{mode}. Sources: {len(results)}, failed: {failures}.")
    return 1 if failures == len(results) and results else 0


def cmd_list(args) -> int:
    with Storage(args.db) as storage:
        rows = storage.recent_items(limit=args.limit, source_id=args.source)
        total = storage.count_items()
    for row in rows:
        date = describe_date(row["published_at"], row["updated_at"])
        print(f"[{date}] ({row['source_id']}) {row['title']}")
        print(f"    {row['url']}")
    print(f"\nShowing {len(rows)} of {total} stored items.")
    return 0


def cmd_runs(args) -> int:
    with Storage(args.db) as storage:
        rows = storage.recent_runs(limit=args.limit)
    for row in rows:
        line = (f"{row['started_at']}  {row['status']:<5} {row['source_id']:<26} "
                f"found={row['entries_found']} new={row['items_new']} "
                f"skipped={row['entries_skipped']}")
        if row["error"]:
            line += f"  error={row['error']}"
        print(line)
    return 0


def cmd_score(args) -> int:
    interests = load_interests(args.interests)
    with Storage(args.db) as storage:
        count = score_stored_items(storage, interests, rescore_all=args.all)
    print(f"Scored {count} items.")
    return 0


def cmd_top(args) -> int:
    since = (datetime.now(timezone.utc) - timedelta(hours=args.hours)).isoformat(timespec="seconds")
    with Storage(args.db) as storage:
        rows = storage.top_items(since=since, limit=args.limit, min_score=args.min_score)
    for row in rows:
        date = describe_date(row["published_at"], row["updated_at"])
        print(f"{row['score']:>5}  [{date}] ({row['source_id']}) {row['title']}")
        print(f"       {row['url']}")
        if args.why:
            print(f"       why: {', '.join(json.loads(row['score_reasons'] or '[]'))}")
    print(f"\n{len(rows)} items from the last {args.hours:g} hours "
          f"(min score {args.min_score:g}).")
    return 0


def make_explainer(args) -> Explainer | None:
    """The AI explainer, or None (titles only) if disabled or no API key."""
    if getattr(args, "no_ai", False):
        return None
    ai = load_ai_settings(args.interests)
    if not ai.enabled:
        return None
    api_key = get_setting("GEMINI_API_KEY", load_env_file(args.env))
    if not api_key:
        print("Note: GEMINI_API_KEY is not set in .env - sending without AI explanations.")
        return None
    if ai.fallback_model and ai.fallback_model != ai.model:
        # Try the better model once (no waiting); if it is busy, use the fallback at once.
        return Explainer(GeminiClient(api_key, ai.model, retry_delays=(), timeout=45),
                         GeminiClient(api_key, ai.fallback_model))
    return Explainer(GeminiClient(api_key, ai.model))


def _notify(args, sender) -> int:
    settings = load_notify_settings(args.interests)
    explainer = make_explainer(args)
    client, chat_id = None, None
    if not args.dry_run:  # a dry run needs no Telegram settings at all
        telegram = load_telegram_settings(args.env)
        if not telegram.chat_id:
            print("TELEGRAM_CHAT_ID is not set in .env. Run: python main.py telegram-chat-id")
            return 2
        client, chat_id = TelegramClient(telegram.bot_token), telegram.chat_id

    with Storage(args.db) as storage:
        sources = {s.id: s for s in load_sources(args.config, include_disabled=True)}
        result = sender(storage, client, chat_id, settings, dry_run=args.dry_run,
                        explainer=explainer, sources=sources)

    if result.items_selected and explainer:
        print(f"AI explanations: {result.items_explained}/{result.items_selected} items.")
    if result.skipped_reason:
        print(f"Skipped {result.kind}: {result.skipped_reason}. Use --force to send anyway.")
    elif args.dry_run:
        for text in result.preview:
            print(text)
            print("-" * 60)
        print(f"Dry run ({result.kind}): {result.items_selected} items selected, "
              f"{result.items_covered} would be marked as covered, nothing sent.")
    elif result.kind == "alert" and not result.items_selected:
        print("Alerts: no new items above the alert threshold.")
    else:
        print(f"{result.kind}: sent {result.messages_sent} message(s) "
              f"with {len(result.item_keys_sent)} items"
              + (f"; {result.items_covered} lower-ranked items marked as covered."
                 if result.items_covered else "."))
    return 0


def cmd_briefing(args) -> int:
    return _notify(args, functools.partial(send_briefing, force=args.force))


def cmd_alerts(args) -> int:
    return _notify(args, send_alerts)


def cmd_run(args) -> int:
    """One scheduled cycle: collect + score, alerts, and the daily briefing when due."""
    collect_code = cmd_collect(args)
    alert_code = cmd_alerts(args)

    briefing_code = 0
    settings = load_notify_settings(args.interests)
    with Storage(args.db) as storage:
        due = briefing_due(storage, settings)
    if due:
        args.force = False
        briefing_code = cmd_briefing(args)
    else:
        print("Briefing: not due yet (already sent today, or before the send hour).")
    return collect_code or alert_code or briefing_code


def cmd_gemini_test(args) -> int:
    ai = load_ai_settings(args.interests)
    api_key = get_setting("GEMINI_API_KEY", load_env_file(args.env))
    if not api_key:
        print("GEMINI_API_KEY is not set in .env (see .env.example).")
        return 2
    client = GeminiClient(api_key, ai.model)
    answer = client.generate_json(
        system="Answer in Arabic.",
        user_text="Say hello in one short Arabic sentence.",
        schema={"type": "OBJECT", "properties": {"reply": {"type": "STRING"}}, "required": ["reply"]},
        max_output_tokens=1024,
    )
    print(f"Gemini OK (model {ai.model}). Reply: {answer.get('reply') if isinstance(answer, dict) else answer}")
    return 0


def cmd_telegram_chat_id(args) -> int:
    settings = load_telegram_settings(args.env)
    client = TelegramClient(settings.bot_token)
    bot = client.get_me()
    print(f"Token OK. Bot: @{bot.get('username')}")
    chats = find_private_chats(client.get_updates())
    if not chats:
        print("No messages found. Open your bot in Telegram, send it any message "
              "(e.g. 'hi'), then run this command again.")
        return 1
    for chat_id, name in chats.items():
        print(f"chat_id={chat_id}  ({name})")
    print("\nCopy your chat_id into .env as: TELEGRAM_CHAT_ID=<number>"
          "\nSeveral recipients: separate their ids with commas (111,222).")
    return 0


def cmd_telegram_test(args) -> int:
    settings = load_telegram_settings(args.env)
    if not settings.chat_id:
        print("TELEGRAM_CHAT_ID is not set in .env. Run: python main.py telegram-chat-id")
        return 2
    client = TelegramClient(settings.bot_token)
    send_to_all(client, settings.chat_id,
                "✅ Judy_Abbot: test message.\nTelegram connection works!")
    print("Test message sent. Check Telegram.")
    return 0


MAX_LOG_BYTES = 2 * 1024 * 1024  # rotate the log file at ~2 MB


def open_log_file(path: str) -> TextIO:
    """Send all output (prints, warnings, errors) to a log file.

    The scheduled task runs with pythonw.exe (no console window), so without
    this its output would be lost.
    """
    log_path = Path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists() and log_path.stat().st_size > MAX_LOG_BYTES:
        log_path.replace(log_path.with_name(log_path.name + ".old"))  # keep one old file
    log = open(log_path, "a", encoding="utf-8", errors="replace", buffering=1)
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    log.write(f"\n===== {stamp} =====\n")
    return log


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    log = open_log_file(args.log_file) if args.log_file else None
    if log:
        sys.stdout = sys.stderr = log
    elif hasattr(sys.stdout, "reconfigure"):
        # Avoid crashes when a feed title contains characters the console cannot show.
        sys.stdout.reconfigure(errors="replace")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s",
                        stream=sys.stderr, force=True)
    try:
        return run_command(args)
    except Exception:
        if not log:
            raise
        traceback.print_exc()  # goes to the log file
        return 1
    finally:
        if log:
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
            log.close()


def run_command(args) -> int:
    handlers = {
        "sources": cmd_sources,
        "collect": cmd_collect,
        "list": cmd_list,
        "runs": cmd_runs,
        "score": cmd_score,
        "top": cmd_top,
        "briefing": cmd_briefing,
        "alerts": cmd_alerts,
        "run": cmd_run,
        "gemini-test": cmd_gemini_test,
        "telegram-chat-id": cmd_telegram_chat_id,
        "telegram-test": cmd_telegram_test,
    }
    handler = handlers.get(args.command)
    if handler is None:  # no command or "status"
        print(get_status_message())
        return 0
    try:
        return handler(args)
    except ConfigError as exc:
        print(f"Configuration error: {exc}")
        return 2
    except TelegramError as exc:
        print(f"Telegram error: {exc}")
        return 1
    except GeminiError as exc:
        print(f"Gemini error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
