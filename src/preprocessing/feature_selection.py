"""Milestone 3.5 — Feature subset selection & dimensionality reduction (Module 1).

  1. Filter method — remove redundant features (|Pearson r| > 0.9 → keep one).
  2. Filter method — rank features by Mutual Information (information gain) with
     the label; computed on the TRAINING period only.
  3. PCA — how many components explain 90% of the variance (dimensionality reduction).
Outputs: reports/figures/*.png and reports/tables/*.csv for the report.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler

from src.preprocessing.features import NUMERIC_FEATURES
from src.utils.helpers import get_path, load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


def train_part(df: pd.DataFrame) -> pd.DataFrame:
    """Oldest (1 - test_size) share of dates — selection must not see the test period."""
    dates = np.sort(df["date"].unique())
    cut = dates[int(len(dates) * (1 - load_config()["classification"]["test_size"]))]
    return df[df["date"] < cut]


def redundant_features(df: pd.DataFrame, threshold: float = 0.9) -> list[str]:
    corr = df[NUMERIC_FEATURES].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    return [c for c in upper.columns if (upper[c] > threshold).any()]


def mutual_info(df: pd.DataFrame, bins: int = 10) -> pd.Series:
    """MI between each feature (quantile-binned) and the label.

    Why binned? Global features repeat the same value for all 10 stocks on a date.
    The default k-NN MI estimator then finds exact neighbours on the same date and
    reports inflated MI (it effectively identifies the date). Discrete MI on
    quantile bins gives an honest information-gain estimate.
    """
    binned = df[NUMERIC_FEATURES].apply(
        lambda s: pd.qcut(s.rank(method="first"), q=min(bins, s.nunique()), labels=False)
    )
    mi = mutual_info_classif(
        binned, df["label"], discrete_features=True, random_state=load_config()["classification"]["random_state"]
    )
    return pd.Series(mi, index=NUMERIC_FEATURES).sort_values(ascending=False)


def run_selection(df: pd.DataFrame, top_k: int = 15) -> dict:
    fig_dir, tab_dir = get_path("figures"), get_path("tables")
    tab_dir.mkdir(parents=True, exist_ok=True)
    train = train_part(df)

    # Class distribution
    ax = (
        df["label"]
        .value_counts()
        .reindex(["DOWN", "FLAT", "UP"])
        .plot.bar(color=["#d9534f", "#999999", "#5cb85c"], title="Next-day label distribution")
    )
    ax.set_ylabel("days")
    plt.tight_layout()
    plt.savefig(fig_dir / "prep_label_distribution.png", dpi=150)
    plt.close()

    # 1. Correlation / redundancy
    plt.figure(figsize=(13, 11))
    sns.heatmap(train[NUMERIC_FEATURES].corr(), cmap="RdBu_r", center=0, square=True, cbar_kws={"shrink": 0.7})
    plt.title("Feature correlation (training period)")
    plt.tight_layout()
    plt.savefig(fig_dir / "prep_feature_correlation.png", dpi=150)
    plt.close()
    redundant = redundant_features(train)

    # 2. Mutual information
    mi = mutual_info(train)
    mi.to_frame("mutual_info").to_csv(tab_dir / "feature_mutual_info.csv")
    mi.sort_values().plot.barh(figsize=(8, 8), title="Mutual information with next-day label")
    plt.tight_layout()
    plt.savefig(fig_dir / "prep_mutual_info.png", dpi=150)
    plt.close()
    selected = [f for f in mi.index if f not in redundant][:top_k]

    # 3. PCA
    X = StandardScaler().fit_transform(train[NUMERIC_FEATURES])
    pca = PCA().fit(X)
    cum = np.cumsum(pca.explained_variance_ratio_)
    n90 = int(np.argmax(cum >= 0.90) + 1)
    plt.figure(figsize=(8, 4.5))
    plt.plot(range(1, len(cum) + 1), cum, marker="o")
    plt.axhline(0.9, ls="--", c="grey")
    plt.axvline(n90, ls=":", c="red")
    plt.xlabel("components")
    plt.ylabel("cumulative variance")
    plt.title(f"PCA: {n90} of {len(NUMERIC_FEATURES)} components explain 90% variance")
    plt.tight_layout()
    plt.savefig(fig_dir / "prep_pca_variance.png", dpi=150)
    plt.close()

    pd.Series(selected, name="feature").to_csv(tab_dir / "selected_features.csv", index=False)
    log.info("Redundant: %s | PCA 90%%: %d comps | Selected top %d: %s", redundant, n90, len(selected), selected)
    return {"redundant": redundant, "mutual_info": mi, "selected": selected, "pca_n90": n90}
