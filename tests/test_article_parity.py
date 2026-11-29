"""Parity: the article's published code fences and the package give the same numbers."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pandas as pd
import pytest

from corrosion_risk.config import DataConfig
from corrosion_risk.data import generate_pipeline_corrosion_data, prepare_features
from corrosion_risk.model import train_corrosion_risk_model
from corrosion_risk.worklist import create_work_list, score_test_joints

ARTICLE = Path(__file__).resolve().parents[1] / "article.md"


@pytest.fixture(scope="module")
def article_namespace() -> dict:
    """Execute every python fence of article.md in one namespace, as a reader would."""
    blocks = re.findall(r"```python\n(.*?)```", ARTICLE.read_text(encoding="utf-8"), re.S)
    namespace: dict = {}
    for block in blocks:
        exec(block, namespace)  # noqa: S102 - trusted, repo-local article code
    return namespace


def test_article_has_six_code_fences():
    assert len(re.findall(r"```python\n", ARTICLE.read_text(encoding="utf-8"))) == 6


def test_generator_parity(article_namespace):
    with contextlib.redirect_stdout(io.StringIO()):
        article_df = article_namespace["generate_pipeline_corrosion_data"]()
    pd.testing.assert_frame_equal(generate_pipeline_corrosion_data(DataConfig()), article_df)


def test_training_and_work_list_parity(article_namespace):
    ns = article_namespace
    with contextlib.redirect_stdout(io.StringIO()):
        article_X, article_y, num, cat = ns["prepare_features"](
            ns["generate_pipeline_corrosion_data"]()
        )
        _, X_test, y_test, proba, metrics = ns["train_corrosion_risk_model"](
            article_X, article_y, num, cat
        )
        article_work = ns["create_work_list"](None, X_test, y_test, proba)

    X, y, numeric_cols, categorical_cols = prepare_features(generate_pipeline_corrosion_data())
    result = train_corrosion_risk_model(X, y, numeric_cols, categorical_cols)
    for key, value in metrics.items():
        assert result.metrics[key] == pytest.approx(value, rel=1e-12)
    work_list = create_work_list(
        score_test_joints(result.X_test, result.y_test, result.y_pred_proba)
    )
    assert work_list.index.tolist() == article_work.index.tolist()
