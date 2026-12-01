# StockSense on a Hugging Face Space (needs HF PRO for Docker Spaces — use STREAMLIT_CLOUD.md for the free setup)

**How it works:** the daily update keeps running on your Mac (18:45 IST). When it finishes, the Mac uploads a snapshot
(database, models, results) to a **private** Hugging Face dataset. A **public, password-protected** Hugging Face
Space runs the dashboard and loads the newest snapshot within 30 minutes. Cost: ₹0.

Limits of the free tier: the Space sleeps after ~48 h without visitors (first visit then takes ~1–2 minutes), and
fresh data needs your Mac to be on in the evening.

## Your part (≈ 10 minutes)

1. **Account** — sign up at <https://huggingface.co/join> (email only) and confirm your email.
2. **Write token for this Mac** — <https://huggingface.co/settings/tokens> → *Create new token* → type **Write** →
   name `stocksense-mac` → create → copy it. Then in **your own terminal** (the token is never shown to anyone else):
   ```bash
   cd ~/StockSense && .venv/bin/hf auth login
   ```
   Paste the token when asked; answer **n** to "add as git credential".
3. Tell Claude "logged in". It then runs `python -m scripts.hf_publish setup` and `all`, which create:
   - Space `<you>/stocksense` (public, password-protected)
   - Dataset `<you>/stocksense-data` (**private**)
4. **Read token for the Space** — tokens page → *Create new token* → **Fine-grained** → name `stocksense-space-read`
   → under *Repositories permissions* search `<you>/stocksense-data` → tick **Read access to contents** → create → copy.
   Open the Space → **Settings → Variables and secrets → New secret** → name **`HF_DATA_TOKEN`**, value = that token.
   The Space restarts and loads the data.

## Using it
- Link: `https://huggingface.co/spaces/<you>/stocksense` (or the direct `https://<you>-stocksense.hf.space`)
- Password: `cat ~/StockSense/deploy/hf/.dashboard_password` (stored only on your Mac)
- Share the link + password with your guide/examiners. Change the password: delete that file, run `setup` again.
- Code updates: commit, then `.venv/bin/python -m scripts.hf_publish code`.
- Data updates happen automatically after each daily run; manual: `.venv/bin/python -m scripts.hf_publish data`.
