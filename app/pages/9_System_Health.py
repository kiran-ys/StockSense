import api_client as api
import common as c
import components
import pandas as pd
import streamlit as st

from src.utils.format import date_ist

c.page("System Health", "🩺")
h = api.get("/health")
if not h:
    api.unavailable("The health summary")
    st.stop()
ICON = {"healthy": "✅", "warnings": "⚠️", "stale": "🕒", "degraded": "🟠", "failed": "❌"}
TONE = {"healthy": "good", "warnings": "warn", "stale": "warn", "degraded": "bad", "failed": "bad"}
status = h.get("status", "failed")
components.verdict(f"**{h.get('level', status)}** — {h.get('next_action', '')}", TONE.get(status, "info"))
if h.get("reasons"):
    st.markdown("\n".join(f"- {r}" for r in h["reasons"]))
if h.get("last_good_daily_update"):
    st.caption(f"Last successful daily update: {date_ist(h['last_good_daily_update'], with_time=True)}")
days = h["days_since_latest_price"]
components.kpis(
    [
        ("Status", f"{ICON.get(status, '')} {h.get('level', status)}"),
        ("Latest prices", date_ist(h["latest_price_date"]), f"{days} day(s) old" if days is not None else "none"),
        ("Failed jobs", len(h["failed_jobs"]), ", ".join(h["failed_jobs"]) or "all jobs succeeded"),
    ]
)
if h["failed_jobs"]:
    st.error("Failed: " + ", ".join(h["failed_jobs"]))

st.subheader("Last run of each job")
jobs = pd.DataFrame(h["jobs"])
if len(jobs):
    jobs["ok"] = jobs.status.map({"success": "✅ success", "failed": "❌ failed", "running": "⏳ running"})
    c.show_table(jobs[["job", "ok", "finished_at", "rows"]], hide_index=True)

st.subheader("Latest data-quality checks")
dq = pd.DataFrame(h["data_quality"])
if len(dq):
    dq["result"] = dq.status.map({"pass": "✅ pass", "fail": "⚠️ fail"})
    c.show_table(
        dq[[c for c in ["check_name", "severity", "result", "n_issues", "detail"] if c in dq]],
        hide_index=True,
    )
