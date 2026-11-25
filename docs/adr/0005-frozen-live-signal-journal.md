# 0005 — Insert-only signal journal; only pre-open signals count

**Status:** accepted (Stages E, G)

**Context.** A track record is only credible if past calls cannot be edited and were really made before the
market could react. Catch-up runs and rebuilt data can create signals after the fact.

**Decision.** Signals are written insert-only (unique per day × stock × model version). Outcomes are filled once,
after the horizon. A signal counts as **live** only if generated before 09:15 IST on its target day. The paper
portfolio is recomputed daily from live signals only, with the Stage D engine.

**Consequences.** Late signals stay visible but out of the record (the rebuilt 20 Nov 2026 batch is excluded).
A go / no-go decision needs 60 live days.
