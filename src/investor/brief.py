"""Stage E.4/E.5 — Daily brief and gated alerts.

The brief (market mood, champion's top picks with evidence, live track record, data
health) is ALWAYS written to reports/briefs/brief_<date>.md. It is also sent to the
channels YOU configure in .env:
    Telegram: TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID (your own bot, your own chat)
    E-mail:   SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, EMAIL_TO
Each channel sends at most one brief per data date (`deliveries` table), so re-runs
never spam.

Alerts (E.5) are separate, short messages for individual stocks. They are produced ONLY
when the champion's strategy is alert-eligible in the Stage D backtest, and are capped
at `alerts.max_per_day` with `alerts.min_p_beat`. Otherwise the brief says why there
are none.
"""

from __future__ import annotations

import smtplib
from email.message import EmailMessage

import httpx
import pandas as pd

from src.utils.db import read_sql, write_df
from src.utils.helpers import get_path, load_config
from src.utils.logger import get_logger
from src.utils.settings import get_settings

log = get_logger(__name__)
DISCLAIMER = "Decision-support tool, not investment advice. Signals are often wrong."


def _pct(x) -> str:
    return "–" if x is None or pd.isna(x) else f"{x:.0%}"


def compose_brief() -> tuple[str, str, list[str]]:
    """Returns (as_of_date, markdown brief, list of alert texts)."""
    from src.investor.journal import journal_stats

    cfg = load_config()["alerts"]
    sig = read_sql("SELECT * FROM signals WHERE as_of_date = (SELECT MAX(as_of_date) FROM signals) ORDER BY rank")
    g = read_sql("SELECT name, date, close FROM global_indicators WHERE name IN ('nifty50', 'india_vix')")
    wide = g.pivot(index="date", columns="name", values="close").sort_index().ffill()
    as_of = sig.as_of_date.iloc[0] if len(sig) else str(wide.index[-1])
    nifty_chg = (wide.nifty50.iloc[-1] / wide.nifty50.iloc[-2] - 1) * 100
    vix, vix_pct = wide.india_vix.iloc[-1], (wide.india_vix < wide.india_vix.iloc[-1]).mean()
    mood = "Fear" if vix_pct > 0.67 else "Calm" if vix_pct < 0.33 else "Normal"
    stats = journal_stats()
    health = read_sql(
        "SELECT job FROM job_runs WHERE status = 'failed' AND id IN (SELECT MAX(id) FROM job_runs GROUP BY job)"
    ).job.tolist()
    eligible = bool(len(sig) and sig.alert_eligible.iloc[0])

    lines = [
        f"*StockSense brief — data as of {as_of}*",
        "",
        f"Market: Nifty 50 {nifty_chg:+.2f}% · India VIX {vix:.1f} ({mood}, higher than {vix_pct:.0%} of past days)",
    ]
    alerts: list[str] = []
    if len(sig):
        r0 = sig.iloc[0]
        lines += [
            "",
            f"Top picks to beat the Nifty over {int(r0.horizon)} day(s) "
            f"({r0.model_name} v{r0.model_version}, calibrated):",
        ]
        for r in sig.head(cfg["top_n_in_brief"]).itertuples():
            lines.append(
                f"  {r.rank}. {r.symbol} — {r.p_beat:.0%} · {r.up_rules} supporting / {r.down_rules} opposing rules"
                f" · similar past days {r.twin_up}↑ {r.twin_down}↓"
            )
        if eligible:
            picks = sig[sig.p_beat >= cfg["min_p_beat"]].head(cfg["max_per_day"])
            alerts = [
                f"StockSense alert ({as_of} → {r.target_date}): {r.symbol} has a {r.p_beat:.0%} calibrated chance "
                f"of beating the Nifty over {int(r.horizon)} day(s). {DISCLAIMER}"
                for r in picks.itertuples()
            ]
            lines += ["", f"Alerts: {len(alerts)} (strategy passed the after-cost backtest gate)."]
        else:
            try:
                bt = read_sql(
                    "SELECT gross_avg_trade_pct e, round_trip_cost_pct c FROM backtest_results "
                    "WHERE kind = 'strategy' AND strategy LIKE :m ORDER BY total_return_pct DESC LIMIT 1",
                    {"m": f"{r0.model_name}%"},
                )
                why = f" (edge ≈ {bt.e[0]:.2f}%/trade vs ≈ {bt.c[0]:.2f}% round-trip cost)" if len(bt) else ""
            except Exception:
                why = ""
            lines += [
                "",
                "Research only — no trade alerts: no strategy beats holding the Nifty after Indian trading "
                f"costs and tax in the backtest{why}.",
            ]
    else:
        lines += ["", "No champion signals today."]
    if stats.get("evaluated"):
        lines += [
            "",
            f"Live track record: {stats['evaluated']} signals over {stats['days']} days — top 20% beat the "
            f"Nifty {_pct(stats['beat_rate_top20'])} of the time (all: {_pct(stats['beat_rate_all'])}).",
        ]
    lines += [
        "",
        "System: all jobs OK." if not health else f"System: FAILED jobs — {', '.join(health)}",
        "",
        DISCLAIMER,
    ]
    return as_of, "\n".join(lines), alerts


def _already_sent(as_of: str, channel: str, kind: str) -> bool:
    r = read_sql(
        "SELECT COUNT(*) n FROM deliveries WHERE as_of_date = :d AND channel = :c AND kind = :k AND status = 'sent'",
        {"d": as_of, "c": channel, "k": kind},
    )
    return bool(r.n[0])


def _record(as_of, channel, kind, status, text, error=None):
    write_df(
        pd.DataFrame(
            [
                {
                    "as_of_date": as_of,
                    "channel": channel,
                    "kind": kind,
                    "status": status,
                    "text": text[:8000],
                    "error": error,
                }
            ]
        ),
        "deliveries",
        if_exists="replace",
    )


def send_telegram(text: str) -> None:
    s = get_settings()
    r = httpx.post(
        f"https://api.telegram.org/bot{s.telegram_bot_token.get_secret_value()}/sendMessage",
        json={"chat_id": s.telegram_chat_id, "text": text},
        timeout=20,
    )
    r.raise_for_status()


def send_email(subject: str, text: str) -> None:
    s = get_settings()
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, s.smtp_user, s.email_to
    msg.set_content(text)
    with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=30) as smtp:
        smtp.starttls()
        smtp.login(s.smtp_user, s.smtp_password.get_secret_value())
        smtp.send_message(msg)


def deliver(dry_run: bool = False) -> dict:
    s, cfg = get_settings(), load_config()["alerts"]
    as_of, brief, alerts = compose_brief()
    out_dir = get_path("tables").parent / "briefs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"brief_{as_of}.md").write_text(brief + ("\n\n" + "\n".join(alerts) if alerts else ""))
    _record(as_of, "file", "brief", "dry_run", brief)
    result = {"as_of": as_of, "file": str(out_dir / f"brief_{as_of}.md"), "alerts": len(alerts), "sent": []}
    if dry_run or cfg["muted"]:
        return result
    channels = []
    if s.telegram_bot_token and s.telegram_chat_id:
        channels.append(("telegram", lambda t, subj: send_telegram(t)))
    if s.smtp_host and s.smtp_user and s.smtp_password and s.email_to:
        channels.append(("email", lambda t, subj: send_email(subj, t)))
    for name, send in channels:
        for kind, text in [("brief", brief)] + ([("alert", "\n\n".join(alerts))] if alerts else []):
            if _already_sent(as_of, name, kind):
                continue
            try:
                send(text, f"StockSense {kind} — {as_of}")
                _record(as_of, name, kind, "sent", text)
                result["sent"].append(f"{name}:{kind}")
            except Exception as exc:
                _record(as_of, name, kind, "failed", text, str(exc)[:500])
                log.error("Delivery %s/%s failed: %s", name, kind, exc)
    if not channels:
        log.info("No Telegram/e-mail configured — brief written to %s only", result["file"])
    return result


if __name__ == "__main__":
    import sys

    print(deliver(dry_run="--dry-run" in sys.argv))
