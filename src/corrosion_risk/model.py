"""Risk classifier, evaluation and feature importance (article sections
"Training the Risk Classifier" and "Feature Importance and Risk Drivers")."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from corrosion_risk.config import (
    AGE_COL,
    COATING_COL,
    CP_COL,
    METAL_LOSS_COL,
    PERCENT_PER_UNIT,
    SOIL_COL,
    ModelConfig,
)

logger = logging.getLogger(__name__)

# Article's "Importance by Category" groups: label -> feature column.
IMPORTANCE_GROUPS = (
    ("ILI Data (metal_loss)", METAL_LOSS_COL),
    ("CP Data (cp_potential)", CP_COL),
    ("Soil (soil_resistivity)", SOIL_COL),
    ("Age", AGE_COL),
    ("Coating Type", COATING_COL),
)
TOP_FEATURES_LOGGED = 10


@dataclass(frozen=True)
class TrainingResult:
    """Fitted model, held-out joints and evaluation metrics.

    Attributes:
        model: Fitted preprocessing + classifier pipeline.
        X_test: Held-out features.
        y_test: Held-out failure labels.
        y_pred_proba: Predicted failure probability per held-out joint.
        metrics: ROC AUC, average precision and the F1-optimal threshold with its
            precision, recall and F1.
    """

    model: Pipeline
    X_test: pd.DataFrame
    y_test: pd.Series
    y_pred_proba: np.ndarray
    metrics: dict[str, float]


def build_risk_pipeline(
    numeric_cols: list[str], categorical_cols: list[str], config: ModelConfig
) -> Pipeline:
    """Build the scaler + one-hot encoder + gradient boosting pipeline.

    Args:
        numeric_cols: Columns to standardize.
        categorical_cols: Columns to one-hot encode (first level dropped).
        config: Classifier settings.

    Returns:
        Unfitted pipeline.
    """
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"),
                categorical_cols,
            ),
        ]
    )
    classifier = HistGradientBoostingClassifier(
        max_depth=config.max_depth,
        learning_rate=config.learning_rate,
        max_iter=config.max_iter,
        random_state=config.model_seed,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def find_f1_optimal_threshold(
    y_true: pd.Series, y_score: np.ndarray, denominator_floor: float
) -> dict[str, float]:
    """Find the probability threshold that maximizes F1 on the precision-recall curve.

    Args:
        y_true: Binary labels.
        y_score: Predicted probabilities.
        denominator_floor: Smallest precision + recall used in the F1 formula.

    Returns:
        ``optimal_threshold``, ``optimal_precision``, ``optimal_recall``, ``optimal_f1``.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_score)
    f1_scores = 2 * (precisions * recalls) / np.maximum(precisions + recalls, denominator_floor)
    best = int(np.argmax(f1_scores[:-1]))  # the last point has no threshold
    return {
        "optimal_threshold": float(thresholds[best]),
        "optimal_precision": float(precisions[best]),
        "optimal_recall": float(recalls[best]),
        "optimal_f1": float(f1_scores[best]),
    }


def train_corrosion_risk_model(
    X: pd.DataFrame,
    y: pd.Series,
    numeric_cols: list[str],
    categorical_cols: list[str],
    config: ModelConfig | None = None,
) -> TrainingResult:
    """Split, fit the classifier and evaluate it on the held-out joints.

    Args:
        X: Features from :func:`corrosion_risk.data.prepare_features`.
        y: Failure labels.
        numeric_cols: Numeric feature columns.
        categorical_cols: Categorical feature columns.
        config: Split and classifier settings.

    Returns:
        Fitted model, test data, probabilities and metrics.
    """
    config = config or ModelConfig()
    model = build_risk_pipeline(numeric_cols, categorical_cols, config)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.split_seed, stratify=y
    )
    logger.info("Training corrosion risk classifier:")
    logger.info("  Training set: %d joints", len(X_train))
    logger.info("  Test set: %d joints", len(X_test))
    logger.info(
        "  Positive class (failures) in test: %d (%.1f%%)",
        y_test.sum(),
        PERCENT_PER_UNIT * y_test.mean(),
    )
    model.fit(X_train, y_train)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, y_pred_proba)),
        "avg_precision": float(average_precision_score(y_test, y_pred_proba)),
        **find_f1_optimal_threshold(y_test, y_pred_proba, config.f1_denominator_floor),
    }
    logger.info("Model Performance:")
    logger.info("  ROC AUC: %.3f", metrics["roc_auc"])
    logger.info("  Average Precision: %.3f", metrics["avg_precision"])
    logger.info("  Optimal Threshold: %.3f", metrics["optimal_threshold"])
    logger.info("  Precision @ Optimal: %.3f", metrics["optimal_precision"])
    logger.info("  Recall @ Optimal: %.3f", metrics["optimal_recall"])
    logger.info("  F1 Score @ Optimal: %.3f", metrics["optimal_f1"])
    return TrainingResult(model, X_test, y_test, y_pred_proba, metrics)


def analyze_feature_importance(
    result: TrainingResult, config: ModelConfig | None = None
) -> pd.DataFrame:
    """Rank input features by permutation importance on the held-out joints.

    ``HistGradientBoostingClassifier`` has no ``feature_importances_`` attribute,
    so importance is the mean drop in the configured score (ROC AUC by default)
    when one input column is shuffled. Coating is one input column here.

    Args:
        result: Output of :func:`train_corrosion_risk_model`.
        config: Permutation settings.

    Returns:
        ``feature`` and ``importance`` columns, most important first.
    """
    config = config or ModelConfig()
    permuted = permutation_importance(
        result.model,
        result.X_test,
        result.y_test,
        scoring=config.importance_scoring,
        n_repeats=config.importance_repeats,
        random_state=config.importance_seed,
    )
    importance_df = pd.DataFrame(
        {"feature": result.X_test.columns, "importance": permuted.importances_mean}
    ).sort_values("importance", ascending=False, kind="stable")
    logger.info(
        "Feature Importance (Top %d, permutation, drop in %s):",
        min(TOP_FEATURES_LOGGED, len(importance_df)),
        config.importance_scoring,
    )
    for row in importance_df.head(TOP_FEATURES_LOGGED).itertuples():
        logger.info("  %-25s %.3f", row.feature, row.importance)
    logger.info("Importance by Category:")
    by_feature = importance_df.set_index("feature")["importance"]
    for label, column in IMPORTANCE_GROUPS:
        logger.info("  %-29s %.3f", f"{label}:", by_feature[column])
    return importance_df.reset_index(drop=True)
