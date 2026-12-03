"""Shared page building blocks: responsive KPI grid, verdict banner, compact page header.

KPIs are a CSS grid (auto-fit), so they sit 4 across on desktop, 2×2 on a phone,
instead of Streamlit columns that stack one per row. Colour is never the only signal:
every state also has a word and an icon.
"""

from __future__ import annotations

import html

import streamlit as st

_CSS = """
<style>
.ss-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:.6rem;margin:.4rem 0 1rem}
.ss-kpi{border:1px solid rgba(128,128,128,.25);border-radius:.6rem;padding:.6rem .8rem}
.ss-kpi .l{font-size:.78rem;opacity:.75;margin:0}
.ss-kpi .v{font-size:1.45rem;font-weight:600;line-height:1.25;margin:.1rem 0 0}
.ss-kpi .n{font-size:.75rem;opacity:.7;margin:.15rem 0 0}
.ss-verdict{border-left:4px solid var(--ss-c,#3a6ea5);background:rgba(128,128,128,.08);
  border-radius:.4rem;padding:.7rem .9rem;margin:.2rem 0 1rem;font-size:1rem}
@media (max-width:640px){
  h1{font-size:1.7rem !important}
  .ss-kpi .v{font-size:1.2rem}
}
</style>
"""

TONE = {"good": ("#2e9e44", "✅"), "warn": ("#c98a00", "⚠️"), "bad": ("#d9534f", "⛔"), "info": ("#3a6ea5", "ℹ️")}


def css() -> None:
    """Inject the shared styles (once per page run)."""
    st.markdown(_CSS, unsafe_allow_html=True)


def kpis(items: list[tuple[str, str] | tuple[str, str, str]]) -> None:
    """A responsive row of (label, value[, note]) cards."""
    cards = []
    for it in items:
        label, value, note = (*it, "")[:3]
        n = f'<p class="n">{html.escape(str(note))}</p>' if note else ""
        cards.append(
            f'<div class="ss-kpi" role="group" aria-label="{html.escape(label)}">'
            f'<p class="l">{html.escape(label)}</p><p class="v">{html.escape(str(value))}</p>{n}</div>'
        )
    st.markdown(f'<div class="ss-kpis">{"".join(cards)}</div>', unsafe_allow_html=True)


def verdict(text_md: str, tone: str = "info") -> None:
    """One-sentence summary of the page. `text_md` may use **bold**; it is escaped otherwise."""
    colour, icon = TONE.get(tone, TONE["info"])
    body = html.escape(text_md)
    while "**" in body:  # minimal bold support after escaping
        body = body.replace("**", "<strong>", 1).replace("**", "</strong>", 1)
    st.markdown(
        f'<div class="ss-verdict" style="--ss-c:{colour}" role="status">{icon} {body}</div>',
        unsafe_allow_html=True,
    )
