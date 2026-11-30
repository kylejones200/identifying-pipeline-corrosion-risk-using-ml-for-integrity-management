"""Splits, threshold choice and ranking metrics."""

from __future__ import annotations

import numpy as np
import pytest

from corrosion_risk.config import OPERATOR, TARGET, YEAR, ModelConfig
from corrosion_risk.model import (
    BASE_RATE,
    BOOSTING,
    FEATURES,
    build_models,
    choose_threshold,
    count_hits,
    evaluate,
    split_by_year,
    summarize_threshold,
)
from corrosion_risk.phmsa import build_features, load_incidents, select_pipe_incidents

CONFIG = ModelConfig(budget=10, bootstrap_samples=20, importance_repeats=2, max_iter=20)


@pytest.fixture
def split(export):
    return split_by_year(build_features(select_pipe_incidents(load_incidents(export))), CONFIG)


def test_every_training_year_precedes_every_test_year(split):
    assert split.train[YEAR].max() <= CONFIG.last_train_year < split.test[YEAR].min()
    assert split.test[YEAR].max() <= CONFIG.last_test_year


def test_target_year_and_operator_are_not_features():
    assert not {TARGET, YEAR, OPERATOR, "cause"} & set(FEATURES)


def test_threshold_and_scores_do_not_depend_on_test_labels(split):
    model = build_models(CONFIG)[BOOSTING]
    threshold = choose_threshold(split.train, model, CONFIG)
    before = evaluate(split, CONFIG)
    flipped = type(split)(split.train, split.test.assign(**{TARGET: 1 - split.test[TARGET]}))
    after = evaluate(flipped, CONFIG)
    assert before.threshold == after.threshold == threshold
    np.testing.assert_array_equal(before.scores[BOOSTING], after.scores[BOOSTING])


def test_count_hits_shares_ties_equally():
    labels = np.array([1, 0, 1, 0])
    assert count_hits(labels, np.array([4.0, 3.0, 2.0, 1.0]), 3) == 2
    assert count_hits(labels, np.ones(4), 2) == pytest.approx(1.0)


def test_summarize_threshold_known_values():
    result = summarize_threshold(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.8, 0.1]), 0.5)
    assert result == {"flagged": 2, "precision": 0.5, "recall": 0.5, "f1": 0.5}


def test_base_rate_ranking_has_auc_one_half(split):
    table = evaluate(split, CONFIG).table.set_index("ranking")
    assert table.loc[BASE_RATE, "roc_auc"] == pytest.approx(0.5)
