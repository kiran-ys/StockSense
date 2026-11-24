"""Stage C.3 + C.5 — Model registry, champion selection and probability calibration.

`run_research()` (weekly job):
  1. purged walk-forward of every candidate, per horizon (C.4)
  2. champion per horizon = best non-baseline model that passes ALL gates:
       • overlap-adjusted IC t-stat ≥ research.min_ic_tstat
       • positive IC in ≥ research.min_folds_positive of months
       • higher mean IC than every baseline (momentum, reversal, random)
     A horizon with no passing model has NO champion — the product says "no edge" there.
  3. calibration (C.5): isotonic regression from out-of-sample walk-forward scores to the
     observed hit rate, so "60%" means ~60%. Checked honestly: fit on the first half of
     the OOS months, measured on the second half (ECE before/after).
  4. champion refit on all labelled data, saved to models/<name>_h<h>/<version>/ with
     features, metrics and the calibrator; every candidate is recorded in model_registry.
"""

from __future__ import annotations

import json
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src.research.dataset import build_dataset
from src.research.evaluation import candidates, walk_forward
from src.utils.db import execute, read_sql, write_df
from src.utils.helpers import PROJECT_ROOT, get_path, load_config
from src.utils.logger import get_logger

log = get_logger(__name__)
MODELS_DIR = PROJECT_ROOT / "models"


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: average |predicted − observed| weighted by bin size."""
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(
        sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())
    )


def select_champion(summary: pd.DataFrame) -> tuple[str | None, dict[str, str]]:
    cfg = load_config()["research"]
    base = summary[summary.model.str.startswith("baseline")]
    best_base = base.mean_ic.max() if len(base) else -np.inf
    verdicts, passing = {}, []
    for r in summary[~summary.model.str.startswith("baseline")].itertuples():
        fails = []
        if r.ic_tstat < cfg["min_ic_tstat"]:
            fails.append(f"t-stat {r.ic_tstat:.2f} < {cfg['min_ic_tstat']}")
        if r.pct_months_ic_pos < cfg["min_folds_positive"]:
            fails.append(f"positive in {r.pct_months_ic_pos:.0%} of months < {cfg['min_folds_positive']:.0%}")
        if r.mean_ic <= best_base:
            fails.append(f"mean IC {r.mean_ic:.4f} ≤ best baseline {best_base:.4f}")
        verdicts[r.model] = "passed all gates" if not fails else "; ".join(fails)
        if not fails:
            passing.append((r.ic_tstat, r.model))
    for b in base.model:
        verdicts[b] = "baseline (reference only)"
    return (max(passing)[1] if passing else None), verdicts


def calibrate(oos: pd.DataFrame) -> tuple[IsotonicRegression, dict, pd.DataFrame]:
    o = oos.dropna(subset=["y"]).sort_values("date")
    months = o.date.dt.to_period("M")
    uniq = sorted(months.unique())
    split = uniq[len(uniq) // 2]
    fit_part, check_part = o[months < split], o[months >= split]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(fit_part.score, fit_part.y)
    raw = check_part.score.to_numpy()
    cal = iso.predict(raw)
    y = check_part.y.to_numpy()
    report = {"ece_raw": ece(raw, y), "ece_calibrated": ece(cal, y), "check_rows": len(check_part)}
    q = pd.qcut(pd.Series(cal).rank(method="first"), 10, labels=False)
    rel = pd.DataFrame({"predicted": cal, "observed": y, "bin": q}).groupby("bin").mean().reset_index()
    final = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(o.score, o.y)
    return final, report, rel


def save_champion(name: str, horizon: int, df: pd.DataFrame, feats: list[str], calibrator, metrics: dict) -> str:
    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    data = df.dropna(subset=[f"y_{horizon}"])
    model = candidates()[name]().fit(data[feats], data[f"y_{horizon}"].astype(int))
    path = MODELS_DIR / f"{name}_h{horizon}" / version
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "calibrator": calibrator,
            "features": feats,
            "horizon": horizon,
            "name": name,
            "version": version,
        },
        path / "model.joblib",
    )
    (path / "meta.json").write_text(
        json.dumps(
            {
                **metrics,
                "features": feats,
                "train_start": str(data.date.min().date()),
                "train_end": str(data.date.max().date()),
            },
            indent=1,
            default=str,
        )
    )
    return version, path, data


def run_research() -> dict:
    df, feats = build_dataset()
    tab, fig = get_path("tables"), get_path("figures")
    out = {}
    all_summ = []
    for h in load_config()["research"]["horizons"]:
        folds, summary = walk_forward(df, feats, h)
        oos = walk_forward.oos
        oos.to_csv(get_path("processed") / f"oos_scores_h{h}.csv.gz", index=False)  # for backtests (Stage D)
        all_summ.append(summary)
        folds.to_csv(tab / f"research_folds_h{h}.csv", index=False)
        champ, verdicts = select_champion(summary)
        now = datetime.now().strftime("%Y%m%d_%H%M%S")
        rows = []
        if champ:
            cal, cal_report, rel = calibrate(oos[oos.model == champ])
            m = {**summary[summary.model == champ].iloc[0].to_dict(), **cal_report}
            version, path, data = save_champion(champ, h, df, feats, cal, m)
            execute("UPDATE model_registry SET status = 'retired' WHERE horizon = :h AND status = 'champion'", {"h": h})
            rows.append(
                {
                    "name": champ,
                    "horizon": h,
                    "version": version,
                    "train_start": str(data.date.min().date()),
                    "train_end": str(data.date.max().date()),
                    "n_train": len(data),
                    "features": json.dumps(feats),
                    "metrics": json.dumps(m, default=float),
                    "path": str(path.relative_to(PROJECT_ROOT)),
                    "status": "champion",
                    "reason": verdicts[champ],
                }
            )
            rel.round(4).to_csv(tab / f"calibration_h{h}.csv", index=False)
            plt.figure(figsize=(5.5, 5))
            plt.plot([0, 1], [0, 1], "--", c="grey")
            plt.plot(rel.predicted, rel.observed, marker="o")
            plt.xlabel("calibrated probability")
            plt.ylabel("observed share beating Nifty")
            plt.title(
                f"Calibration, {champ} h={h}d (held-out months)\\nECE {cal_report['ece_raw']:.3f} → "
                f"{cal_report['ece_calibrated']:.3f}"
            )
            plt.tight_layout()
            plt.savefig(fig / f"research_calibration_h{h}.png", dpi=150)
            plt.close()
            log.info(
                "h=%dd champion: %s v%s | calibration ECE %.3f → %.3f",
                h,
                champ,
                version,
                cal_report["ece_raw"],
                cal_report["ece_calibrated"],
            )
        else:
            log.warning("h=%dd: NO model passed the gates — no champion, no live signal for this horizon", h)
        for r in summary.itertuples():
            if r.model != champ:
                rows.append(
                    {
                        "name": r.model,
                        "horizon": h,
                        "version": now,
                        "metrics": json.dumps(r._asdict(), default=float),
                        "status": "challenger" if not r.model.startswith("baseline") else "baseline",
                        "reason": verdicts[r.model],
                    }
                )
        write_df(pd.DataFrame(rows), "model_registry")
        # IC by month plot
        pv = folds.pivot_table(index="month", columns="model", values="ic")
        pv[[c for c in pv.columns if not c.startswith("baseline") or c == "baseline_random"]].plot(
            marker="o", figsize=(10, 4), title=f"Walk-forward IC by month, h={h}d"
        )
        plt.axhline(0, c="grey", lw=0.8)
        plt.tight_layout()
        plt.savefig(fig / f"research_ic_h{h}.png", dpi=150)
        plt.close()
        out[h] = {"champion": champ, "verdicts": verdicts}
    pd.concat(all_summ).round(4).to_csv(tab / "research_walk_forward.csv", index=False)
    return out


def load_champion(horizon: int | None = None) -> dict | None:
    """Current champion (for a horizon, or the strongest across horizons)."""
    q = "SELECT * FROM model_registry WHERE status = 'champion'"
    reg = read_sql(q + (" AND horizon = :h" if horizon else ""), {"h": horizon} if horizon else None)
    if reg.empty:
        return None
    reg["t"] = reg.metrics.map(lambda m: json.loads(m).get("ic_tstat", 0))
    best = reg.sort_values("t", ascending=False).iloc[0]
    bundle = joblib.load(PROJECT_ROOT / best.path / "model.joblib")
    return {**bundle, "metrics": json.loads(best.metrics)}


if __name__ == "__main__":
    for h, r in run_research().items():
        print(f"h={h}d champion: {r['champion']}")
        for m, v in r["verdicts"].items():
            print(f"   {m:24s} {v}")
