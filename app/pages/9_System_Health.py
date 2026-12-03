import api_client as api
import common as c
import pandas as pd
import streamlit as st

c.page("System Health", "🩺")
h = api.get("/health")
if not h:
    api.unavailable("The health summary")
    st.stop()
k = st.columns(3)
k[0].metric("Status", h["status"].upper())
k[1].metric(
    "Latest prices",
    h["latest_price_date"] or "–",
    f"{h['days_since_latest_price']} days old" if h["days_since_latest_price"] is not None else None,
    delta_color="off",
)
k[2].metric("Failed jobs", len(h["failed_jobs"]))
if h["failed_jobs"]:
    st.error("Failed: " + ", ".join(h["failed_jobs"]))

st.subheader("Last run of each job")
jobs = pd.DataFrame(h["jobs"])
if len(jobs):
    jobs["ok"] = jobs.status.map({"success": "✅ success", "failed": "❌ failed", "running": "⏳ running"})
    st.dataframe(jobs[["job", "ok", "finished_at", "rows"]], hide_index=True, use_container_width=True)

st.subheader("Latest data-quality checks")
dq = pd.DataFrame(h["data_quality"])
if len(dq):
    dq["result"] = dq.status.map({"pass": "✅ pass", "fail": "⚠️ fail"})
    st.dataframe(dq[["check_name", "severity", "result", "n_issues"]], hide_index=True, use_container_width=True)
