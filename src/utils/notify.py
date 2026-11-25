"""Stage H.3 — Operational alerts (job failures, missed runs, stale data).

Every alert is appended to logs/alerts.log and sent to all channels available:
  • macOS notification (when running on a Mac, outside Docker)
  • Telegram / e-mail if configured in .env (same settings as the daily brief)
The same alert is not repeated more than once per `cooldown_hours` (per key), so a
broken job cannot spam you every few minutes.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from datetime import datetime, timedelta

from src.utils.helpers import get_path
from src.utils.logger import get_logger
from src.utils.settings import get_settings

log = get_logger("alerts")


def _state_file():
    return get_path("logs") / "alerts_state.json"


def _recent(key: str, cooldown_hours: float) -> bool:
    try:
        state = json.loads(_state_file().read_text())
    except Exception:
        return False
    last = state.get(key)
    return bool(last) and datetime.fromisoformat(last) > datetime.now() - timedelta(hours=cooldown_hours)


def _remember(key: str) -> None:
    try:
        state = json.loads(_state_file().read_text())
    except Exception:
        state = {}
    state[key] = datetime.now().isoformat(timespec="seconds")
    _state_file().write_text(json.dumps(state, indent=1))


def _macos(title: str, message: str) -> bool:
    if platform.system() != "Darwin" or os.path.exists("/.dockerenv") or not shutil.which("osascript"):
        return False
    esc = lambda s: s.replace("\\", "\\\\").replace('"', '\\"')[:220]
    r = subprocess.run(
        ["osascript", "-e", f'display notification "{esc(message)}" with title "{esc(title)}" sound name "Basso"'],
        capture_output=True,
        timeout=10,
    )
    return r.returncode == 0


def notify(title: str, message: str, key: str | None = None, cooldown_hours: float = 6) -> list[str]:
    """Send an operational alert on every available channel. Returns the channels used."""
    key = key or title
    if _recent(key, cooldown_hours):
        log.info("Alert '%s' suppressed (sent within the last %sh)", key, cooldown_hours)
        return []
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(get_path("logs") / "alerts.log", "a", encoding="utf-8") as f:
        f.write(f"{stamp} | {title} | {message}\n")
    used = ["log"]
    try:
        if _macos(title, message):
            used.append("macos")
    except Exception as exc:
        log.warning("macOS notification failed: %s", exc)
    s = get_settings()
    text = f"⚠️ StockSense: {title}\n{message}"
    if s.telegram_bot_token and s.telegram_chat_id:
        try:
            from src.investor.brief import send_telegram

            send_telegram(text)
            used.append("telegram")
        except Exception as exc:
            log.warning("Telegram alert failed: %s", exc)
    if s.smtp_host and s.smtp_user and s.smtp_password and s.email_to:
        try:
            from src.investor.brief import send_email

            send_email(f"StockSense alert: {title}", text)
            used.append("email")
        except Exception as exc:
            log.warning("E-mail alert failed: %s", exc)
    _remember(key)
    log.warning("ALERT %s — %s (sent via %s)", title, message, ", ".join(used))
    return used
