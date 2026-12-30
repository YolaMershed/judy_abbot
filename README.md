# Judy_Abbot

A personal AI research assistant that monitors the AI ecosystem, and will
eventually summarize, rank, and deliver updates through Telegram.

## Current status

- **Phase 1** – Project setup and smoke test. ✅
- **Phase 2** – Local news collector (RSS/Atom → SQLite), no AI. ✅
- **Phase 3a** – Telegram connection test (`telegram-test`). ✅
- **Phase 3b** – Local relevance scoring from `interests.toml` (no AI). ✅
- **Phase 3c** – Daily Telegram briefing + important-item alerts. ✅
- **Phase 4a** – Short Arabic AI explanations (Gemini free tier). ✅
- **Phase 4b** – Wider coverage (24 sources incl. HF trending models, HN, newsletters) +
  local trending-topics detection. ✅

## Requirements

- Windows + PowerShell (other OSes work too)
- Python 3.11 or newer
- No third-party packages (standard library only)

## Setup (once)

```powershell
cd "path\to\judy_abbot"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Usage

| Command | What it does |
|---|---|
| `python main.py` | Status check |
| `python main.py sources` | List all sources in `sources.toml` (on/off) |
| `python main.py collect --dry-run` | Fetch live feeds and print a preview. **Saves nothing.** |
| `python main.py collect --dry-run --source gh_vllm` | Test a single source |
| `python main.py collect` | Fetch live feeds and save new items to `data/judy_abbot.db` |
| `python main.py list --limit 20` | Show the newest stored items |
| `python main.py list --source arxiv_cs_cl` | Show items from one source |
| `python main.py runs` | Show recent collection runs (success/failure per source) |
| `python main.py top --why` | Highest-scoring items of the last 48 hours, with reasons |
| `python main.py top --hours 24 --min-score 15` | Only strong items from the last day |
| `python main.py score --all` | Rescore everything (after editing `interests.toml`) |

Running `collect` again only adds items that were not already stored.
`collect` automatically scores newly added items.

## Relevance scoring

Scores are computed locally from `interests.toml` - no AI, no cost, fully explainable:

```
score = category base (lab_blog 8, release 6, ...)
      + topic weight if a keyword is in the title, or weight/2 if only in the summary
        (summary-only points capped by max_summary_points)
      - penalties (customer stories, pre-releases like v1.0rc1, arXiv "replace" revisions)
```

Use `top --why` to see the reasons, then tune weights/keywords in `interests.toml`
and run `score --all`.

## Sources

`sources.toml` holds 24 free sources (see `python main.py sources`):

| Group | Examples | Why |
|---|---|---|
| Lab & engineering blogs | OpenAI, Google DeepMind/Research, HF, Microsoft, NVIDIA, Mistral, Apple, BAIR, AWS | official announcements |
| New models & community | **Hugging Face trending models** (JSON API), **HF Daily Papers**, **Hacker News 150+** | catches releases from labs we don't follow (e.g. a new startup's model) |
| Newsletters & news | Simon Willison, ThursdAI, Latent Space, Import AI, The Decoder | what practitioners are talking about |
| Papers | arXiv cs.CL | raw research flow |
| Releases | transformers, vLLM, Anthropic/OpenAI SDKs, SHAP | library changes |

Source `type`: `feed` (RSS/Atom, default), `hf_trending_models`, `hf_daily_papers`.
Responses that arrive gzip-compressed are decompressed automatically (with a size cap).

## Trending topics 🔥

`trends.py` finds names that suddenly appear in several recent items (last 72 h) - e.g. a new
model like "Jev" - with no AI: it extracts proper names (CamelCase, version numbers, or words
that are capitalised mid-sentence and never written in lowercase), counts distinct items and
sources, and compares with the previous 14 days. Trends appear at the end of the daily
briefing, each name at most once per week.

## Newsletter layout

One Arabic-first Telegram message (every line starts in Arabic, so it reads right-to-left):
header with weekday/date and an AI-written **خلاصة اليوم** (overview) → **⭐ الأهم اليوم**
(3 stories picked by the AI editor, each: Arabic headline, one connected paragraph, source
line) → **📌 باختصار** (5 one-sentence items) → **🆕 نماذج وإصدارات جديدة** (EVERY new model,
library version and Python news item in the window, regardless of score; pre-releases such as
rc/alpha are skipped; each line says what it is and what it is useful for) → 🔥 trending names
→ 📚 up to 5 terms used in the message (repeated on purpose in later messages). The AI editor also merges the same story reported by several sources
into one line ("+N مصادر").

An item counts as a release if it is a stable library version (`release`), a trending model
(`model_hub`), or a non-research item whose title has an announcement word or a model size
(topic `release_announcement`) or is Python-ecosystem news (topic `python_ecosystem`).
The model writes with a style guide (concrete facts, no filler phrases, names kept in
English). `[ai] model` is tried up to 3 times (it is often busy for a moment); then `fallback_model`
is used. A model that already cost 4 minutes in a run is skipped for the rest of it.

## Briefings and alerts

| Command | What it does |
|---|---|
| `python main.py briefing --dry-run` | Print the daily briefing. Sends nothing, needs no token. |
| `python main.py briefing` | Send it to Telegram |
| `python main.py alerts --dry-run` | Print alerts that would be sent |
| `python main.py run` | One cycle: collect + score + alerts + daily briefing if due |

- **Briefing:** best new items of the last 72 h, score ≥ 12, max 10 items, max 3 per source.
- **Alerts:** score ≥ 25, last 24 h, max 3 per run; silent when nothing qualifies.
- At most **one briefing per calendar day** (`briefing --force` overrides). A briefing covers its
  whole window: qualifying items that don't fit are marked `briefing_covered` (still shown
  by `top`) instead of dripping into later briefings.
- Every item is sent **at most once** (tracked in the `notifications` table), and only marked
  as sent after Telegram confirms delivery - a failed send is retried on the next run.
- All feed text is HTML-escaped before sending (feed content is untrusted).
- Tune everything in the `[briefing]` and `[alerts]` sections of `interests.toml`.

## Telegram setup (free)

1. Create a bot with @BotFather (`/newbot`) and copy the token.
2. Copy `.env.example` to `.env` and set `TELEGRAM_BOT_TOKEN=...`.
   `.env` is git-ignored - never commit or share it.
3. Send any message to your bot from your Telegram account.
4. `python main.py telegram-chat-id` - prints your chat id. Put it in `.env` as `TELEGRAM_CHAT_ID=...`.
5. `python main.py telegram-test` - sends a test message.

**More than one recipient:** each person opens the bot and sends it a message, you run
`telegram-chat-id` (Telegram keeps these messages for about 24 hours), then list all ids:
`TELEGRAM_CHAT_ID=111,222`. Only listed ids receive anything. If one recipient cannot be
reached, the others still get the message; that recipient misses it (a warning is logged).

If the token ever leaks, revoke it in @BotFather (`/revoke`) and update `.env`.

## Arabic AI explanations (Gemini API, free tier)

Texts are written for a smart reader who is **not** an expert: every necessary term is explained
inside the sentence, every time. Each paragraph follows one order: what happened → what it means
in everyday words → the key number with its comparison → why it matters (only if the source says so).

Checks before anything is sent:

- **Fact check:** `[ai] check_model` compares every claim and number with the source and corrects
  what the source does not support (3 texts per request; about 20 free requests a day, then
  `fallback_model`, which misses more). If no model answers, the texts are sent unchecked.
- **Limits on numbers:** if the source says "up to N" or "at least N", the Arabic must say so too.
  Rewritten once, then given to the fact check; if it is still wrong, only the title is sent.
- **Careless text:** missing hamzas, or a paper with more than 3 numbers, is rewritten once.
- **Research papers** have their own prompt (problem, what was tried, result, caveat) and a
  separate API call. Summaries are stored up to 2500 characters so abstracts are not cut off.
- **Foreign letters** (Chinese, Hebrew, ... glitches inside Arabic words): the item is rewritten
  once; if it fails again, only its original title is sent. Persian look-alike letters are repaired.
- **Thin source** (feed gave almost nothing but a title): one sentence plus a note that the
  details are in the link. Numbers that are not in the source are rejected.

`python scripts/compare_texts.py` rewrites recently sent items with the current prompt and saves a
before/after file. It needs `GEMINI_API_KEY`, sends nothing and does not change the database.

Facts about an item come **only from its title and feed summary**; term definitions may use
general background knowledge. Changing the prompt? Bump `EXPLANATION_VERSION` in
`explainer.py` so stored explanations are regenerated.

1. Create a key at https://aistudio.google.com/apikey (free tier - do not enable billing).
2. Add `GEMINI_API_KEY=...` to `.env`.
3. `python main.py gemini-test` - one tiny call to verify the key.
4. `python main.py briefing --dry-run` - preview with explanations.

- Only items being sent are explained (~10-15 per day), in one API call per message batch,
  and each explanation is stored in the database (`explanation_ar`) - never generated twice.
- Only public feed text is sent. On the free tier Google may use this content to improve its
  products, so **never** put personal or project data through this path.
- If Gemini fails or the free quota is reached, items are sent without explanations.
- Model and on/off switch: `[ai]` in `interests.toml`; `--no-ai` skips it for one command.
- The key goes in the `x-goog-api-key` header (never the URL) and is redacted from errors.

## Automatic operation (Windows Task Scheduler, free)

One scheduled task runs `main.py run` every hour, in the background (`pythonw.exe`, no window):
collect + score → alerts → the daily briefing at the first run after `send_after_hour`
(default 08:00 local time, set in `interests.toml`).

```powershell
# Preview (creates nothing)
powershell -ExecutionPolicy Bypass -File scripts\install_schedule.ps1 -DryRun
# Create the task (once)
powershell -ExecutionPolicy Bypass -File scripts\install_schedule.ps1
# Run it right now instead of waiting for the next hour
Start-ScheduledTask -TaskPath '\Judy_Abbot\' -TaskName 'Judy_Abbot hourly run'
# See the log
Get-Content data\logs\judy_abbot.log -Tail 30 -Encoding utf8
# Remove the task
powershell -ExecutionPolicy Bypass -File scripts\uninstall_schedule.ps1
```

- Runs only while you are logged on, with normal (non-admin) rights, no stored password.
- If the computer was asleep/off, the missed run starts when it is available again.
- `-ExecutionPolicy Bypass` applies only to that one command; no system setting changes.
- The log rotates at ~2 MB (one `.old` copy kept).

## Tests

Offline tests (sample feeds, no internet needed):

```powershell
python -m unittest discover -s tests -v
```

The live check is the separate manual command `python main.py collect --dry-run`.

## Project layout

```
main.py                 CLI entry point
sources.toml            Feed list - edit this to add/disable sources
interests.toml          Topics, weights, penalties for relevance scoring
judy_abbot/
  models.py             Source, RawEntry, NewsItem data structures
  config.py             Loads and validates sources.toml
  fetcher.py            HTTP download: timeout, size limit, retries with backoff
  parser.py             RSS 2.0 / RSS 1.0 (RDF) / Atom parsing
  normalize.py          Clean text, canonical URLs, dates, dedup keys
  storage.py            SQLite tables: items, collection_runs
  collector.py          fetch -> parse -> normalize -> store, per source
  settings.py           Reads secrets from .env (no dependency)
  telegram.py           Telegram Bot API client (token never logged)
  scoring.py            Keyword/regex relevance scoring with reasons
  notify.py             Briefing/alert selection, Telegram formatting, sent-tracking
  gemini.py             Gemini API client (key in header, redacted errors)
  explainer.py          Grounded Arabic explanations, stored per item
  trends.py             Local trending-names detection
scripts/                install/uninstall the Windows scheduled task
tests/                  unittest suite + fixtures/ sample feeds
data/                   SQLite database (created on first collect, git-ignored)
```

## Data rules

- `published_at` comes **only** from the feed (`pubDate`, `dc:date`, Atom `published`).
  If the feed gives no usable date it stays empty - it is never replaced by collection time.
- `updated_at` is the feed's "last updated" time (e.g. GitHub releases only provide this).
- `collected_at` is when Judy_Abbot fetched the item.
- `published_raw` keeps the original date string for auditing.
- All dates are stored as ISO 8601 in UTC.

## Deduplication

An item is skipped if either already exists:

1. `item_key` - hash of the feed's own ID (`guid` / Atom `id`), or of the URL if no ID.
2. `canonical_url` - URL normalized by lowercasing the host, removing `utm_*`
   and similar tracking parameters, fragments, and trailing slashes.

`content_hash` (title + summary) is stored for future edit/near-duplicate detection.

## Adding a source

Add a block to `sources.toml`:

```toml
[[sources]]
id = "my_new_source"
name = "My New Source"
url = "https://example.com/feed.xml"
category = "lab_blog"
enabled = true
```

Then test it: `python main.py collect --dry-run --source my_new_source`.

## Planned features

- Relevance scoring and topic classification
- AI summaries in Arabic with source links
- Telegram daily briefings and alerts
- Searchable archive and Q&A

## Running on GitHub (no computer needed)

`.github/workflows/judy.yml` runs `main.py run` about every hour on GitHub's servers.

- GitHub skips many scheduled runs, so each run starts the next one after the wait timer of
  the `hourly-wait` environment (57 minutes; repo Settings → Environments). The hourly cron is
  only a backup. If that environment's timer is removed, runs repeat back to back.
- To stop the bot: Actions tab → "Judy_Abbot hourly" → "..." → Disable workflow.
- Secrets (repo Settings → Secrets and variables → Actions): `TELEGRAM_BOT_TOKEN`,
  `TELEGRAM_CHAT_ID` (comma-separated for several people), `GEMINI_API_KEY`.
- The database is stored on the `data` branch (one commit, rewritten every run, so the
  repository does not grow). Do not delete that branch - it remembers what was already sent.
- `TZ: Asia/Dubai` in the workflow sets "local time" for the briefing hour. Change it there.
- Send the last briefing again with new texts: Run workflow → tick "Send the last briefing again"
  (or `python main.py briefing --resend`). The daily schedule does not change.
- Test now: Actions tab → "Judy_Abbot hourly" → Run workflow. Use only one place at a time
  (GitHub or the Windows scheduled task), otherwise messages are sent twice.
