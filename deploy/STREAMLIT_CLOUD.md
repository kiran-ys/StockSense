# StockSense online — Streamlit Community Cloud + private Hugging Face dataset (free, no card)

**How it works:** the daily update runs on your Mac (18:45 IST) and uploads a snapshot to the **private** Hugging Face
dataset `Kiranys/stocksense-data`. The dashboard runs on **Streamlit Community Cloud** straight from the GitHub repo,
is protected by a password, and loads the newest snapshot (checked every 30 minutes). Cost: ₹0.
Free-tier limits: the app sleeps after a few days without visitors (a visit wakes it in ~1 minute); fresh data needs
your Mac on in the evening. *(Hugging Face Docker Spaces would need a paid PRO plan, so they are not used.)*

## Your part (≈ 10 minutes)

### 1. Read-only token for the dashboard
<https://huggingface.co/settings/tokens> → **Create new token** → **Fine-grained** → name `stocksense-dashboard-read`
→ *Repositories permissions*: search **`Kiranys/stocksense-data`** → tick **Read access to contents of selected repos**
→ **Create** → copy the token (starts with `hf_`).

### 2. Create the app
<https://share.streamlit.io> → **Continue with GitHub** → allow access (including **private repositories**) →
**Create app** → *Deploy a public app from GitHub*:

| Field | Value |
|---|---|
| Repository | `kiran-ys/StockSense` |
| Branch | `main` |
| Main file path | `app/Home.py` |
| App URL | e.g. `stocksense-kiran` |
| Advanced settings → Python version | **3.12** |
| Advanced settings → **Secrets** | paste the block below, with your two values |

```toml
DASHBOARD_PASSWORD = "PASTE-PASSWORD"      # from: cat ~/StockSense/deploy/hf/.dashboard_password
STOCKSENSE_READ_ONLY = "1"
HF_DATASET_ID = "Kiranys/stocksense-data"
HF_DATA_TOKEN = "PASTE-READ-TOKEN"         # the hf_… token from step 1
```

**Deploy.** The first build takes ~5–10 minutes. Then open the link, enter the password, done.

## Using it
- Link: `https://<your-app-url>.streamlit.app` — share it with the password.
- Data refreshes automatically after each evening's update (Mac on). Manual: `.venv/bin/python -m scripts.hf_publish data`.
- Code updates: merge to `main` on GitHub — Streamlit redeploys by itself.
- Change the password: edit the app's **Settings → Secrets**.
