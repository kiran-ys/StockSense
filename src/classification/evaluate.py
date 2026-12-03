"""Milestone 5.5 — Train, evaluate and compare classifiers (Module 3).

Metrics: accuracy, macro-F1 (main metric, because classes are imbalanced),
precision/recall for UP and DOWN, confusion matrices.
Baselines every model must beat:
  • Majority class (always FLAT)  • Stratified random guess
Also: walk-forward (month-by-month) stability and "high-confidence" precision —
how often the model is right when it is at least 60% sure (what an investor uses).
Run: python -m src.classification.evaluate
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.tree import plot_tree

from src.classification.decision_tree import make_tree, tune_tree
from src.classification.knn import make_knn, tune_knn
from src.classification.naive_bayes import CategoricalNaiveBayes, gaussian_nb
from src.classification.split import LABELS, holdout_split, load_dataset, selected_features, walk_forward
from src.preprocessing.features import NUMERIC_FEATURES
from src.utils.db import get_connection
from src.utils.helpers import get_path, load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


class _Wrap:
    """Lets numeric-feature sklearn models and the categorical NB share one interface."""

    def __init__(self, model, feats=None):
        self.model, self.feats = model, feats

    def _X(self, df):
        return df if self.feats is None else df[self.feats]

    def fit(self, df):
        self.model.fit(self._X(df), df["label"])
        return self

    def predict(self, df):
        return self.model.predict(self._X(df))

    def proba(self, df):
        p = self.model.predict_proba(self._X(df))
        return pd.DataFrame(p, columns=self.model.classes_, index=df.index).reindex(columns=LABELS, fill_value=0)


def build_models(train: pd.DataFrame, feats: list[str]) -> tuple[dict, dict]:
    tree_grid, best_tree = tune_tree(train, feats)
    knn_grid, best_k = tune_knn(train, feats)
    rs = load_config()["classification"]["random_state"]
    models = {
        "Baseline: majority": _Wrap(DummyClassifier(strategy="most_frequent"), feats),
        "Baseline: random": _Wrap(DummyClassifier(strategy="stratified", random_state=rs), feats),
        "Decision Tree (gini)": _Wrap(make_tree("gini", best_tree["depth"]), feats),
        "Decision Tree (entropy)": _Wrap(make_tree("entropy", best_tree["depth"]), feats),
        "Naive Bayes (Gaussian)": _Wrap(gaussian_nb(), feats),
        "Naive Bayes (Categorical)": _Wrap(CategoricalNaiveBayes(), None),
        f"KNN (k={best_k})": _Wrap(make_knn(best_k), feats),
    }
    return models, {"tree_grid": tree_grid, "best_tree": best_tree, "knn_grid": knn_grid, "best_k": best_k}


def metrics(y, pred, proba: pd.DataFrame | None = None, conf: float = 0.6) -> dict:
    r = {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=LABELS, zero_division=0),
    }
    for c in ("UP", "DOWN"):
        r[f"precision_{c}"] = precision_score(y, pred, labels=[c], average="macro", zero_division=0)
        r[f"recall_{c}"] = recall_score(y, pred, labels=[c], average="macro", zero_division=0)
    if proba is not None:  # high-confidence UP/DOWN calls
        top, p = proba.idxmax(axis=1), proba.max(axis=1)
        sel = (p >= conf) & top.isin(["UP", "DOWN"])
        r["confident_calls"] = int(sel.sum())
        r["confident_precision"] = float((top[sel] == np.asarray(y)[sel.to_numpy()]).mean()) if sel.any() else np.nan
    return r


def flag_selection_overlap(wf: pd.DataFrame, holdout_start) -> pd.DataFrame:
    """Mark walk-forward months that start before the hold-out start (any overlap counts).

    Features were selected and hyper-parameters tuned on everything before the hold-out
    start, so the labels of those months were already seen: their scores are optimistic
    and must not be read as out-of-sample. Only later months are clean.
    """
    month_start = pd.PeriodIndex(wf.month, freq="M").start_time
    return wf.assign(seen_by_feature_selection=month_start < pd.Timestamp(holdout_start))


def run_classification() -> dict:
    fig, tab = get_path("figures"), get_path("tables")
    df = load_dataset()
    feats = selected_features()
    train, test = holdout_split(df)
    log.info(
        "Train %d rows (%s→%s), test %d rows (%s→%s), %d features",
        len(train),
        train.date.min().date(),
        train.date.max().date(),
        len(test),
        test.date.min().date(),
        test.date.max().date(),
        len(feats),
    )

    models, tuning = build_models(train, feats)
    tuning["tree_grid"].to_csv(tab / "tree_tuning.csv", index=False)
    tuning["knn_grid"].to_csv(tab / "knn_tuning.csv", index=False)

    rows, preds, cms = [], [], {}
    for name, m in models.items():
        m.fit(train)
        pred, proba = m.predict(test), m.proba(test)
        rows.append({"model": name, **metrics(test["label"], pred, proba)})
        cms[name] = confusion_matrix(test["label"], pred, labels=LABELS)
        preds.append(
            pd.DataFrame(
                {
                    "symbol": test.symbol,
                    "date": test.date.dt.strftime("%Y-%m-%d"),
                    "model": name,
                    "predicted": pred,
                    "probability": proba.max(axis=1).round(4),
                    "actual": test.label,
                }
            )
        )
    results = pd.DataFrame(rows).round(4)
    results.to_csv(tab / "model_comparison.csv", index=False)
    with get_connection() as conn:
        pd.concat(preds).to_sql("predictions", conn, if_exists="replace", index=False)

    # Walk-forward stability for the best real model
    best_name = results[~results.model.str.startswith("Baseline")].sort_values("macro_f1").iloc[-1]["model"]
    wf = []
    for month, tr, te in walk_forward(df):
        for name in (best_name, "Baseline: random"):
            model = _clone(models[name]).fit(tr)
            wf.append(
                {
                    "month": month,
                    "model": name,
                    "macro_f1": f1_score(te.label, model.predict(te), average="macro", labels=LABELS, zero_division=0),
                }
            )
    wf = flag_selection_overlap(pd.DataFrame(wf), test.date.min())
    wf.to_csv(tab / "walk_forward.csv", index=False)
    clean = wf[~wf.seen_by_feature_selection]
    log.info(
        "Walk-forward: %d of %d months were inside the feature-selection/tuning period (optimistic); "
        "macro-F1 on the %d clean months:\n%s",
        wf[wf.seen_by_feature_selection].month.nunique(),
        wf.month.nunique(),
        clean.month.nunique(),
        clean.groupby("model").macro_f1.mean().round(4).to_string(),
    )

    up = up_signal_evaluation(train, test, tuning["best_k"])
    up.to_csv(tab / "up_signal_evaluation.csv", index=False)
    log.info("UP-signal evaluation (top 20%% confident days):\n%s", up.to_string(index=False))

    _plots(results, cms, models, feats, tuning, wf, best_name, fig)
    log.info(
        "Model comparison (test period):\n%s",
        results[
            [
                "model",
                "accuracy",
                "macro_f1",
                "precision_UP",
                "precision_DOWN",
                "confident_calls",
                "confident_precision",
            ]
        ].to_string(index=False),
    )
    return {"results": results, "walk_forward": wf, "best": best_name, "tuning": tuning, "up_signal": up}


def _clone(w: _Wrap) -> _Wrap:
    from sklearn.base import clone

    if isinstance(w.model, CategoricalNaiveBayes):
        return _Wrap(CategoricalNaiveBayes(), None)
    return _Wrap(clone(w.model), w.feats)


def up_signal_evaluation(train: pd.DataFrame, test: pd.DataFrame, best_k: int, top_share: float = 0.2) -> pd.DataFrame:
    """Binary framing: "will it be an UP day?" — the investor-relevant question.

    Each classifier outputs P(UP). We report ROC-AUC (0.5 = random) and, for the
    top 20% most confident test days, precision, lift over the base rate, and the
    average next-day return compared with an average day.
    """
    feats = NUMERIC_FEATURES
    y_tr, y_te = train.label == "UP", test.label == "UP"
    base = y_te.mean()
    cands = {
        "Decision Tree (gini, d4)": make_tree("gini", 4),
        "Naive Bayes (Gaussian)": gaussian_nb(),
        f"KNN (k={max(best_k, 25)})": make_knn(max(best_k, 25)),
    }
    rows = []
    for name, m in cands.items():
        p = m.fit(train[feats], y_tr).predict_proba(test[feats])[:, 1]
        sel = p >= np.quantile(p, 1 - top_share)
        prec = y_te[sel].mean()
        rows.append(
            {
                "model": name,
                "roc_auc": roc_auc_score(y_te, p),
                "signal_days": int(sel.sum()),
                "precision_UP": prec,
                "base_rate_UP": base,
                "lift": prec / base,
                "avg_next_ret_signal_%": test.next_ret[sel].mean(),
                "avg_next_ret_all_%": test.next_ret.mean(),
            }
        )
    return pd.DataFrame(rows).round(4)


def _plots(results, cms, models, feats, tuning, wf, best_name, fig):
    # Model comparison
    r = results.set_index("model")[["accuracy", "macro_f1", "precision_UP", "precision_DOWN"]]
    r.plot.barh(figsize=(10, 6))
    plt.title("Model comparison on unseen test period")
    plt.axvline(results.loc[results.model == "Baseline: random", "macro_f1"].item(), ls="--", c="grey")
    plt.tight_layout()
    plt.savefig(fig / "cls_model_comparison.png", dpi=150)
    plt.close()

    # Confusion matrices
    names = [n for n in cms if not n.startswith("Baseline")]
    f, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4))
    for ax, n in zip(axes, names):
        sns.heatmap(
            cms[n], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, xticklabels=LABELS, yticklabels=LABELS
        )
        ax.set_title(n, fontsize=9)
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
    plt.tight_layout()
    plt.savefig(fig / "cls_confusion_matrices.png", dpi=150)
    plt.close()

    # Tree tuning + KNN K plot
    f, ax = plt.subplots(1, 2, figsize=(12, 4))
    for crit, g in tuning["tree_grid"].groupby("criterion"):
        ax[0].plot(g.max_depth, g.val_macro_f1, marker="o", label=crit)
    ax[0].set(title="Decision tree: depth vs validation macro-F1", xlabel="max_depth")
    ax[0].legend()
    kg = tuning["knn_grid"]
    ax[1].plot(kg.k, kg.val_macro_f1, marker="o", c="tab:purple")
    ax[1].set(title="KNN: K vs validation macro-F1", xlabel="K")
    plt.tight_layout()
    plt.savefig(fig / "cls_tuning.png", dpi=150)
    plt.close()

    # Tree visual (shallow copy for readability) + importances
    tree = models["Decision Tree (gini)"].model
    plt.figure(figsize=(22, 9))
    plot_tree(
        tree,
        feature_names=feats,
        class_names=list(tree.classes_),
        filled=True,
        max_depth=3,
        fontsize=7,
        proportion=True,
        impurity=False,
    )
    plt.title("Decision tree (top 3 levels)")
    plt.tight_layout()
    plt.savefig(fig / "cls_decision_tree.png", dpi=130)
    plt.close()
    pd.Series(tree.feature_importances_, index=feats).sort_values().plot.barh(
        figsize=(8, 6), title="Decision tree feature importance (gini)"
    )
    plt.tight_layout()
    plt.savefig(fig / "cls_tree_importance.png", dpi=150)
    plt.close()

    # Walk-forward
    if len(wf):
        wf.pivot(index="month", columns="model", values="macro_f1").plot(marker="o", figsize=(11, 4.5))
        plt.title(f"Walk-forward macro-F1 by month: {best_name} vs random")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(fig / "cls_walk_forward.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    out = run_classification()
    print(out["tuning"]["best_tree"], "best k =", out["tuning"]["best_k"])
    w = out["walk_forward"].pivot(index="month", columns="model", values="macro_f1")
    print(w.round(3).to_string())
    print("months best > random:", (w[out["best"]] > w["Baseline: random"]).sum(), "/", len(w))
