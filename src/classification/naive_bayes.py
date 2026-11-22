"""Milestone 5.3 — Naive Bayes (Module 3).

  • Gaussian NB on numeric features (assumes each feature ~ Normal within a class).
  • Categorical NB on the discretized features from Phase 3 — the textbook form
    P(class | x) ∝ P(class) · Π P(x_i | class), with Laplace smoothing (alpha=1).
"""
from __future__ import annotations

import pandas as pd
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.preprocessing import OrdinalEncoder

from src.preprocessing.discretize import discretize


def gaussian_nb() -> GaussianNB:
    return GaussianNB()


class CategoricalNaiveBayes:
    """Discretize → ordinal-encode → CategoricalNB (handles unseen categories)."""

    def __init__(self, alpha: float = 1.0):
        self.enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.model = CategoricalNB(alpha=alpha)

    def _X(self, df: pd.DataFrame, fit: bool = False):
        if fit:
            self.ref = df          # bin cut-offs learned from training rows only
        cats = discretize(df, ref=self.ref)
        X = self.enc.fit_transform(cats) if fit else self.enc.transform(cats)
        X[X < 0] = 0
        return X

    def fit(self, df: pd.DataFrame, y):
        self.model.fit(self._X(df, fit=True), y)
        self.classes_ = self.model.classes_
        return self

    def predict(self, df):
        return self.model.predict(self._X(df))

    def predict_proba(self, df):
        return self.model.predict_proba(self._X(df))
