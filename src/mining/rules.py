"""Milestones 4.2–4.5 orchestration — rule generation, holdout validation, storage, figures.

Prediction rules have the form  {market conditions} → NEXT=UP|DOWN|FLAT.
  support    = P(conditions ∧ outcome)
  confidence = P(outcome | conditions)
  lift       = confidence / P(outcome)      (>1 ⇒ conditions make the outcome more likely)

Honesty check: rules are mined on the TRAIN period, then their confidence and
lift are re-measured on the unseen TEST period. Only rules that keep lift > 1
on new data are marked 'validated'.
Run: python -m src.mining.rules
"""

from __future__ import annotations

from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules

from src.mining.fpgrowth_miner import compare_algorithms, fpgrowth_mlxtend
from src.mining.itemset_compact import closed_and_maximal, partition_algorithm
from src.mining.transactions import load_transactions
from src.utils.db import get_connection
from src.utils.helpers import get_path, load_config
from src.utils.logger import get_logger

log = get_logger(__name__)
fmt = lambda s: ", ".join(sorted(s))


def target_rules(items: pd.DataFrame, min_support: float, min_lift: float, max_len: int) -> pd.DataFrame:
    freq = fpgrowth_mlxtend(items, min_support, max_len)
    rules = association_rules(freq, metric="lift", min_threshold=min_lift)
    is_target = rules["consequents"].map(lambda c: len(c) == 1 and next(iter(c)).startswith("NEXT="))
    no_leak = rules["antecedents"].map(lambda a: not any(i.startswith("NEXT=") for i in a))
    r = rules[is_target & no_leak].copy()
    r["outcome"] = r["consequents"].map(lambda c: next(iter(c)).split("=")[1])
    r["n_days"] = (r["support"] * len(items)).round().astype(int)
    return r.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)


def prune_redundant(rules: pd.DataFrame) -> pd.DataFrame:
    """Drop a rule if a more general rule (subset antecedent, same outcome) has ≥ its confidence."""
    keep = []
    for i, r in rules.iterrows():
        general = rules[(rules.outcome == r.outcome) & rules.antecedents.map(lambda a: a < r.antecedents)]
        if not (general.confidence >= r.confidence - 1e-9).any():
            keep.append(i)
    return rules.loc[keep].reset_index(drop=True)


def validate_on_test(rules: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    arr = {c: test[c].to_numpy() for c in test.columns}
    base = {o: test.get(f"NEXT={o}", pd.Series(False)).mean() for o in ("UP", "DOWN", "FLAT")}
    t_conf, t_lift, t_n = [], [], []
    for _, r in rules.iterrows():
        if not all(a in arr for a in r.antecedents):
            t_conf.append(np.nan)
            t_lift.append(np.nan)
            t_n.append(0)
            continue
        mask = np.logical_and.reduce([arr[a] for a in r.antecedents])
        n = int(mask.sum())
        t_n.append(n)
        hit = arr[f"NEXT={r.outcome}"][mask].mean() if n else np.nan
        t_conf.append(hit)
        t_lift.append(hit / base[r.outcome] if n and base[r.outcome] else np.nan)
    out = rules.copy()
    out["test_days"], out["test_confidence"], out["test_lift"] = t_n, t_conf, t_lift
    out["status"] = np.where(
        (out.test_days >= 10) & (out.test_lift > 1.0), "validated", np.where(out.test_days < 10, "untested", "failed")
    )
    return out


def save_rules(rules: pd.DataFrame) -> None:
    today = date.today().isoformat()
    table = pd.DataFrame(
        {
            "antecedent": rules.antecedents.map(fmt),
            "consequent": "NEXT=" + rules.outcome,
            "support": rules.support.round(4),
            "confidence": rules.confidence.round(4),
            "lift": rules.lift.round(3),
            "algorithm": "fpgrowth",
            "scope": "market",
            "mined_on": today,
            "status": rules.status,
            "n_days": rules.n_days,
            "test_days": rules.test_days,
            "test_confidence": rules.test_confidence.round(4),
            "test_lift": rules.test_lift.round(3),
        }
    )
    with get_connection() as conn:
        table.to_sql("rules", conn, if_exists="replace", index_label="rule_id")
    table.to_csv(get_path("tables") / "association_rules.csv", index=False)


def plots(rules: pd.DataFrame, comparison: pd.DataFrame) -> None:
    fig_dir = get_path("figures")
    colors = {"UP": "#2e9e44", "DOWN": "#d9534f", "FLAT": "#888888"}
    plt.figure(figsize=(9, 6))
    for o, g in rules.groupby("outcome"):
        plt.scatter(g.support, g.confidence, s=g.lift * 25, alpha=0.55, c=colors[o], label=f"→ {o}")
    plt.xlabel("support")
    plt.ylabel("confidence")
    plt.legend(title="size = lift")
    plt.title("Prediction rules (training period)")
    plt.tight_layout()
    plt.savefig(fig_dir / "rules_support_confidence.png", dpi=150)
    plt.close()

    top = rules[rules.outcome != "FLAT"].head(12).iloc[::-1]
    if len(top):
        plt.figure(figsize=(11, 6))
        lbl = top.antecedents.map(fmt) + "  →  " + top.outcome
        plt.barh(lbl, top.lift, color=top.outcome.map(colors), alpha=0.8, label="train lift")
        plt.scatter(top.test_lift, lbl, c="black", zorder=3, label="test lift")
        plt.axvline(1, ls="--", c="grey")
        plt.xlabel("lift")
        plt.legend()
        plt.title("Top UP/DOWN rules: training lift vs unseen test lift")
        plt.tight_layout()
        plt.savefig(fig_dir / "rules_top_train_vs_test.png", dpi=150)
        plt.close()

    ax = comparison.plot(
        x="min_support",
        y=["apriori_s", "fpgrowth_s"],
        marker="o",
        figsize=(8, 4.5),
        title="Apriori vs FP-Growth runtime",
    )
    ax.set_ylabel("seconds")
    ax.invert_xaxis()
    plt.tight_layout()
    plt.savefig(fig_dir / "rules_apriori_vs_fpgrowth.png", dpi=150)
    plt.close()


def run_mining() -> dict:
    m = load_config()["mining"]
    train, test = load_transactions("train"), load_transactions("test")
    tab = get_path("tables")
    tab.mkdir(parents=True, exist_ok=True)
    log.info("Transactions: train %d, test %d, items %d", len(train), len(test), train.shape[1])

    # 4.2/4.3 general frequent itemsets + algorithm comparison
    comparison = compare_algorithms(train, [0.20, 0.10, 0.05, 0.03, 0.02, 0.01], m["max_len"])
    comparison.to_csv(tab / "apriori_vs_fpgrowth.csv", index=False)

    # 4.4 compact representations
    freq = fpgrowth_mlxtend(train, m["min_support"], m["max_len"])
    closed, maximal = closed_and_maximal(freq)
    compact = pd.DataFrame(
        [{"frequent": len(freq), "closed": len(closed), "maximal": len(maximal), "min_support": m["min_support"]}]
    )
    compact.to_csv(tab / "compact_itemsets.csv", index=False)
    maximal.assign(itemsets=maximal.itemsets.map(fmt)).sort_values("support", ascending=False).head(30).to_csv(
        tab / "maximal_itemsets_top30.csv", index=False
    )
    log.info(
        "Itemsets @%.2f: %d frequent, %d closed, %d maximal", m["min_support"], len(freq), len(closed), len(maximal)
    )

    # 4.5 partition algorithm (must agree with FP-Growth)
    part, stats = partition_algorithm(train, m["min_support"], m["max_len"], m["partitions"])
    assert len(part) == len(freq), "Partition result must equal FP-Growth result"
    pd.DataFrame([stats]).to_csv(tab / "partition_algorithm.csv", index=False)

    # Prediction rules + validation
    rules = target_rules(train, m["target_min_support"], m["target_min_lift"], m["max_len"])
    rules = prune_redundant(rules)
    rules = validate_on_test(rules, test)
    save_rules(rules)
    plots(rules, comparison)
    summary = rules.groupby(["outcome", "status"]).size().unstack(fill_value=0)
    log.info("Prediction rules: %d after pruning\n%s", len(rules), summary)
    return {"rules": rules, "comparison": comparison, "compact": compact, "partition": stats}


if __name__ == "__main__":
    out = run_mining()
    r = out["rules"]
    show = r[r.status == "validated"].head(15)
    print(
        show.assign(rule=show.antecedents.map(fmt) + " → " + show.outcome)[
            ["rule", "n_days", "confidence", "lift", "test_days", "test_confidence", "test_lift"]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(out["comparison"].to_string(index=False))
