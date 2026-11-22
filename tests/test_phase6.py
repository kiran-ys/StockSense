"""Phase 6 checks: surprise scoring, Déjà Vu look-ahead safety, Mirror Mode outcomes."""

import pandas as pd
import pytest

from src.classification.split import holdout_split, load_dataset
from src.novel.deja_vu import DejaVu
from src.novel.mirror_mode import mine_behaviour, trade_outcomes
from src.novel.news_surprise import jaccard, score_surprise, tokens

pytestmark = pytest.mark.integration  # needs downloaded data + pipeline outputs


def test_repeated_story_has_low_surprise():
    news = pd.DataFrame(
        {
            "symbol": ["TCS"] * 3,
            "headline": [
                "TCS bags mega deal from European bank",
                "TCS bags mega deal from European bank worth billions",  # next day: same story
                "Monsoon forecast lifts FMCG outlook",
            ],  # unrelated
            "published_at": ["2026-11-01T09:00:00+00:00", "2026-11-02T09:00:00+00:00", "2026-11-03T09:00:00+00:00"],
        }
    )
    s = score_surprise(news, window_days=7).set_index("headline").surprise
    assert s.iloc[0] == 1.0  # nothing before it
    assert s.iloc[1] < 0.5 < s.iloc[2]  # echo vs genuinely new


def test_jaccard():
    assert jaccard(tokens("TCS wins deal"), tokens("TCS wins deal")) == 1.0


def test_deja_vu_twins_are_strictly_in_the_past():
    tr, te = holdout_split(load_dataset())
    dv = DejaVu(tr, k=10)
    for _, row in te.head(5).iterrows():
        assert (dv.twins(row).date < row.date).all()
    early = tr.iloc[len(tr) // 2]
    assert (dv.twins(early).date < early.date).all()


def test_mirror_mode_outcomes_and_rules():
    t = trade_outcomes()
    assert set(t.outcome) <= {"Win", "Loss", "Neutral"}
    rules, stats = mine_behaviour()
    assert stats["trades"] > 0
    assert rules.habit.str.contains("Action=").all()
