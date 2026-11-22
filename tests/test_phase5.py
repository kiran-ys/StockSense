"""Phase 5 checks: no time leakage in splits, models produce valid outputs, results saved."""

import pandas as pd
import pytest

from src.classification.naive_bayes import CategoricalNaiveBayes
from src.classification.split import LABELS, holdout_split, load_dataset, walk_forward
from src.utils.db import read_sql
from src.utils.helpers import get_path

pytestmark = pytest.mark.integration  # needs downloaded data + pipeline outputs


def test_holdout_is_time_ordered():
    tr, te = holdout_split(load_dataset())
    assert tr.date.max() < te.date.min()
    assert abs(len(te) / (len(tr) + len(te)) - 0.2) < 0.03


def test_walk_forward_never_trains_on_future():
    for _, tr, te in walk_forward(load_dataset()):
        assert tr.date.max() < te.date.min()


def test_categorical_nb_probabilities():
    tr, te = holdout_split(load_dataset())
    m = CategoricalNaiveBayes().fit(tr, tr.label)
    p = m.predict_proba(te.head(50))
    assert p.shape == (50, 3) and abs(p.sum(axis=1) - 1).max() < 1e-9
    assert set(m.predict(te.head(50))) <= set(LABELS)


def test_results_and_predictions_saved():
    res = pd.read_csv(get_path("tables") / "model_comparison.csv")
    assert {"Baseline: majority", "Baseline: random"} <= set(res.model)
    assert res.macro_f1.between(0, 1).all()
    preds = read_sql("SELECT COUNT(*) n, COUNT(DISTINCT model) m FROM predictions")
    assert preds.n[0] > 0 and preds.m[0] == len(res)
    up = pd.read_csv(get_path("tables") / "up_signal_evaluation.csv")
    assert up.roc_auc.between(0, 1).all()
