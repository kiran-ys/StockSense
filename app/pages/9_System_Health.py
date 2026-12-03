import api_client as api
import common as c
import pandas as pd
import streamlit as st

c.page("System Health", "🩺")
h = api.get("/health")
if not h:
    api.unavailable("The health summary")
    st.stop()
ICON = {"healthy": "✅", "warnings": "⚠️", "stale": "🕒", "degraded": "🟠", "failed": "❌"}
BOX = {"healthy": st.success, "warnings": st.warning, "stale": st.warning, "degraded": st.error, "failed": st.error}
status = h.get("status", "failed")
BOX.get(status, st.info)(
    f"{ICON.get(status, '')} **{h.get('level', status)}** — {h.get('next_action', '')}"
    + "".join(f"\n- {r}" for r in h.get("reasons", []))
)
if h.get("last_good_daily_update"):
    st.caption(f"Last successful daily update: {str(h['last_good_daily_update'])[:16]} (UTC)")
k = st.columns(3)
k[0].metric("Status", h.get("level", status))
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
    st.dataframe(
        dq[[c for c in ["check_name", "severity", "result", "n_issues", "detail"] if c in dq]],
        hide_index=True,
        use_container_width=True,
    )
