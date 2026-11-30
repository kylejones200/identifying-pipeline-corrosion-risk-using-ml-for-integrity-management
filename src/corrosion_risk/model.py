"""Train on earlier incidents, score later ones, and compare with simple rankings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from corrosion_risk.config import (
    AGE,
    CATEGORY_FEATURES,
    NUMERIC_FEATURES,
    OPERATOR,
    TARGET,
    YEAR,
    ModelConfig,
)

FEATURES = [*NUMERIC_FEATURES, *CATEGORY_FEATURES]
INTERVAL_QUANTILES = (0.025, 0.975)  # 95% bootstrap interval
BOOSTING, LOGISTIC = "gradient boosting", "logistic regression"
AGE_RULE, OFFSHORE_RULE, THIN_RULE, BASE_RATE = (
    "oldest pipe first",
    "offshore first",
    "thinnest wall first",
    "base rate",
)


@dataclass(frozen=True)
class Split:
    """Earlier incidents for training and later ones for testing."""

    train: pd.DataFrame
    test: pd.DataFrame


def split_by_year(table: pd.DataFrame, config: ModelConfig) -> Split:
    """Split incidents at ``last_train_year``.

    Args:
        table: Output of :func:`corrosion_risk.phmsa.build_features`.
        config: Split years.

    Returns:
        Training and test rows, each in report order.
    """
    test = (table[YEAR] > config.last_train_year) & (table[YEAR] <= config.last_test_year)
    return Split(
        train=table[table[YEAR] <= config.last_train_year].reset_index(drop=True),
        test=table[test].reset_index(drop=True),
    )


def build_models(config: ModelConfig) -> dict[str, Pipeline]:
    """Build the two classifiers.

    Args:
        config: Model settings.

    Returns:
        Unfitted pipelines by name.
    """
    encoder = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=config.min_category_count,
        sparse_output=False,
    )
    boosting = make_pipeline(
        ColumnTransformer(
            [
                ("num", "passthrough", list(NUMERIC_FEATURES)),
                ("cat", encoder, list(CATEGORY_FEATURES)),
            ]
        ),
        HistGradientBoostingClassifier(
            max_depth=config.max_depth,
            learning_rate=config.learning_rate,
            max_iter=config.max_iter,
            random_state=config.seed,
        ),
    )
    logistic = make_pipeline(
        ColumnTransformer(
            [
                (
                    "num",
                    make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                    list(NUMERIC_FEATURES),
                ),
                ("cat", encoder, list(CATEGORY_FEATURES)),
            ]
        ),
        LogisticRegression(max_iter=5000, random_state=config.seed),
    )
    return {BOOSTING: boosting, LOGISTIC: logistic}


def score_rules(split: Split) -> dict[str, np.ndarray]:
    """Score the test rows with one-attribute rules that need no training.

    A missing attribute takes the training median.

    Args:
        split: Training and test rows.

    Returns:
        Scores by rule name (higher = ranked earlier).
    """
    train, test = split.train, split.test
    return {
        AGE_RULE: test[AGE].fillna(train[AGE].median()).to_numpy(),
        THIN_RULE: -test["wall_in"].fillna(train["wall_in"].median()).to_numpy(),
        OFFSHORE_RULE: (test["on_off_shore"] == "OFFSHORE").astype(float).to_numpy(),
        BASE_RATE: np.full(len(test), train[TARGET].mean()),
    }


def count_hits(labels: np.ndarray, scores: np.ndarray, budget: int) -> float:
    """Return the expected number of positives in the top ``budget`` rows.

    Rows tied at the cut-off score share the remaining places equally, so a constant score
    gives the hit count of random picking.

    Args:
        labels: 0/1 labels.
        scores: Ranking scores.
        budget: Number of rows picked.

    Returns:
        Expected hits.
    """
    cutoff = np.sort(scores)[::-1][budget - 1]
    above, tied = scores > cutoff, scores == cutoff
    places = budget - above.sum()
    return float(labels[above].sum() + places * labels[tied].mean())


def bootstrap_auc(labels: np.ndarray, scores: np.ndarray, config: ModelConfig) -> tuple[float, ...]:
    """Return the 95% bootstrap interval of the ROC AUC.

    Args:
        labels: 0/1 labels.
        scores: Ranking scores.
        config: Number of resamples and seed.

    Returns:
        Lower and upper bound.
    """
    rng = np.random.default_rng(config.seed)
    values = []
    while len(values) < config.bootstrap_samples:
        rows = rng.integers(0, len(labels), len(labels))
        if 0 < labels[rows].sum() < len(rows):
            values.append(roc_auc_score(labels[rows], scores[rows]))
    return tuple(float(v) for v in np.quantile(values, INTERVAL_QUANTILES))


def choose_threshold(train: pd.DataFrame, model: Pipeline, config: ModelConfig) -> float:
    """Choose the F1-optimal threshold from out-of-fold training predictions.

    Folds are grouped by operator, and the test set plays no part.

    Args:
        train: Training rows.
        model: Unfitted pipeline.
        config: Number of folds and seed.

    Returns:
        Probability threshold.
    """
    folds = StratifiedGroupKFold(config.folds, shuffle=True, random_state=config.seed)
    out_of_fold = cross_val_predict(
        model,
        train[FEATURES],
        train[TARGET],
        groups=train[OPERATOR],
        cv=folds,
        method="predict_proba",
    )[:, 1]
    precision, recall, thresholds = precision_recall_curve(train[TARGET], out_of_fold)
    total = np.maximum(precision + recall, np.finfo(float).eps)
    f1 = 2 * precision * recall / total
    return float(thresholds[np.argmax(f1[:-1])])


def summarize_threshold(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Return precision, recall and F1 at a fixed threshold.

    Args:
        labels: 0/1 labels.
        scores: Probabilities.
        threshold: Cut-off.

    Returns:
        Keys flagged, precision, recall, f1.
    """
    flagged = scores >= threshold
    hits = float(labels[flagged].sum())
    precision = hits / flagged.sum() if flagged.any() else 0.0
    recall = hits / labels.sum()
    f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
    return {"flagged": int(flagged.sum()), "precision": precision, "recall": recall, "f1": f1}


@dataclass(frozen=True)
class Evaluation:
    """Results on the test years.

    Attributes:
        table: One row per ranking: ROC AUC with interval, average precision, top-N hits.
        scores: Test scores by ranking name.
        threshold: Threshold chosen on the training years.
        at_threshold: Test precision/recall/F1 of the boosted model at that threshold.
        flag_all: The same for "flag every incident".
        importance: Mean drop of test ROC AUC per shuffled feature (boosted model).
    """

    table: pd.DataFrame
    scores: dict[str, np.ndarray]
    threshold: float
    at_threshold: dict
    flag_all: dict
    importance: pd.Series


def evaluate(split: Split, config: ModelConfig) -> Evaluation:
    """Fit both classifiers on the training years and score everything on the test years.

    Args:
        split: Training and test rows.
        config: Settings.

    Returns:
        Evaluation tables.
    """
    train, test = split.train, split.test
    labels = test[TARGET].to_numpy()
    models = build_models(config)
    threshold = choose_threshold(train, models[BOOSTING], config)
    scores = {}
    for name, model in models.items():
        model.fit(train[FEATURES], train[TARGET])
        scores[name] = model.predict_proba(test[FEATURES])[:, 1]
    scores |= score_rules(split)
    rows = []
    for name, score in scores.items():
        low, high = bootstrap_auc(labels, score, config)
        rows.append(
            {
                "ranking": name,
                "roc_auc": roc_auc_score(labels, score),
                "low": low,
                "high": high,
                "average_precision": average_precision_score(labels, score),
                "top_hits": count_hits(labels, score, config.budget),
            }
        )
    shuffled = permutation_importance(
        models[BOOSTING],
        test[FEATURES],
        labels,
        scoring="roc_auc",
        n_repeats=config.importance_repeats,
        random_state=config.seed,
    )
    importance = pd.Series(shuffled.importances_mean, index=FEATURES)
    return Evaluation(
        table=pd.DataFrame(rows),
        scores=scores,
        threshold=threshold,
        at_threshold=summarize_threshold(labels, scores[BOOSTING], threshold),
        flag_all=summarize_threshold(labels, np.ones(len(labels)), 0.0),
        importance=importance.sort_values(ascending=False),
    )
