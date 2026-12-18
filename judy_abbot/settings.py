"""Load secrets (API tokens) from a local .env file.

The .env file is git-ignored and must never be committed or printed.
A tiny parser is used instead of python-dotenv to avoid a dependency.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from .config import PROJECT_ROOT, ConfigError

DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


def load_env_file(path: Path | str = DEFAULT_ENV_PATH) -> dict[str, str]:
    """Parse KEY=VALUE lines. Blank lines and lines starting with # are ignored.

    Returns {} if the file does not exist. Surrounding quotes are removed.
    """
    path = Path(path)
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values[key.strip()] = value
    return values


def get_setting(name: str, env_file_values: dict[str, str]) -> str | None:
    """Real environment variables win over .env values."""
    value = os.environ.get(name) or env_file_values.get(name)
    return value.strip() if value and value.strip() else None


@dataclass(frozen=True)
class TelegramSettings:
    bot_token: str
    chat_id: str | None

    def __repr__(self) -> str:  # never show the token, even in debug output
        return f"TelegramSettings(bot_token='***', chat_id={self.chat_id!r})"


def load_telegram_settings(env_path: Path | str = DEFAULT_ENV_PATH) -> TelegramSettings:
    values = load_env_file(env_path)
    token = get_setting("TELEGRAM_BOT_TOKEN", values)
    if not token:
        raise ConfigError(
            "TELEGRAM_BOT_TOKEN is not set. Create a .env file in the project folder "
            "(see .env.example) and paste your bot token there."
        )
    return TelegramSettings(bot_token=token, chat_id=get_setting("TELEGRAM_CHAT_ID", values))
