"""Four-panel risk figure (article section "Visualizations"), in the shared article style."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from corrosion_risk.config import (
    ACTUAL_FAILURE_COL,
    COATING_COL,
    COATINGS,
    CP_COL,
    METAL_LOSS_COL,
    NACE_CP_CRITERION_V,
    RISK_SCORE_COL,
    VALUE_PER_DOLLAR_COL,
)

STYLE_PATH = Path(__file__).with_name("article.mplstyle")
FIGURE_SIZE_INCHES = (12.0, 10.0)  # the article's 2 x 2 layout
HISTOGRAM_BINS = 50
EVERY_NTH_JOINT = 5  # work-list panel shows every 5th joint, as in the article
COATING_FILLS = {"FBE": "white", "PE": "lightgray", "CoalTar": "gray", "Tape": "black"}
REFERENCE_GRAY = "gray"
NO_FAILURE_ALPHA = 0.3
COATING_ALPHA = 0.5
NO_FAILURE_SIZE = 20
FAILURE_SIZE = 40
COATING_SIZE = 15


def plot_score_histogram(ax: plt.Axes, risk_df: pd.DataFrame, threshold: float) -> None:
    """Panel 1: distribution of predicted risk scores with the F1-optimal threshold."""
    ax.hist(risk_df[RISK_SCORE_COL], bins=HISTOGRAM_BINS, color="white", edgecolor="black")
    ax.axvline(
        threshold,
        color=REFERENCE_GRAY,
        linestyle="--",
        label=f"Optimal Threshold ({threshold:.3f})",
    )
    ax.set_title("Corrosion Risk Score Distribution", loc="left")
    ax.set_xlabel("Risk Score")
    ax.set_ylabel("Frequency")
    ax.legend()


def plot_risk_vs_metal_loss(ax: plt.Axes, risk_df: pd.DataFrame) -> None:
    """Panel 2: predicted risk against ILI metal loss, failures marked."""
    failed = risk_df[ACTUAL_FAILURE_COL] == 1
    ax.scatter(
        risk_df.loc[~failed, METAL_LOSS_COL],
        risk_df.loc[~failed, RISK_SCORE_COL],
        c="white",
        s=NO_FAILURE_SIZE,
        edgecolors=REFERENCE_GRAY,
        linewidths=0.5,
        alpha=NO_FAILURE_ALPHA,
        label="No Failure",
    )
    ax.scatter(
        risk_df.loc[failed, METAL_LOSS_COL],
        risk_df.loc[failed, RISK_SCORE_COL],
        c="black",
        s=FAILURE_SIZE,
        marker="X",
        label="Actual Failure",
    )
    ax.set_title("Risk Score vs ILI Metal Loss", loc="left")
    ax.set_xlabel("ILI Metal Loss (%)")
    ax.set_ylabel("Predicted Risk Score")
    ax.legend(loc="lower right")


def plot_cp_vs_risk_by_coating(ax: plt.Axes, risk_df: pd.DataFrame) -> None:
    """Panel 3: predicted risk against CP potential, shaded by coating type."""
    for coating in COATINGS:
        subset = risk_df[risk_df[COATING_COL] == coating]
        ax.scatter(
            subset[CP_COL],
            subset[RISK_SCORE_COL],
            c=COATING_FILLS[coating],
            s=COATING_SIZE,
            edgecolors="black",
            linewidths=0.5,
            alpha=COATING_ALPHA,
            label=coating,
        )
    ax.axvline(NACE_CP_CRITERION_V, color=REFERENCE_GRAY, linestyle="--", label="NACE Criterion")
    ax.set_title("CP Potential vs Risk by Coating", loc="left")
    ax.set_xlabel("CP Potential (V vs Cu/CuSO4)")
    ax.set_ylabel("Predicted Risk Score")
    ax.legend(loc="upper left")


def plot_work_list_value(ax: plt.Axes, work_list: pd.DataFrame) -> None:
    """Panel 4: value per dollar of every 5th joint on the work list."""
    ordered = work_list.sort_values(VALUE_PER_DOLLAR_COL, ascending=True)
    positions = np.arange(len(ordered))
    ax.barh(
        positions[::EVERY_NTH_JOINT],
        ordered[VALUE_PER_DOLLAR_COL].to_numpy()[::EVERY_NTH_JOINT],
        color="white",
        edgecolor="black",
    )
    ax.set_title(f"Work List: Value per Dollar (Every {EVERY_NTH_JOINT}th Joint)", loc="left")
    ax.set_xlabel("Value per Dollar Spent")
    ax.set_ylabel("Joint Rank")
    ax.set_yticks([])


def create_risk_visualizations(
    risk_df: pd.DataFrame, work_list: pd.DataFrame, threshold: float, path: Path | str
) -> Path:
    """Draw the four-panel risk figure and save it.

    Args:
        risk_df: Scored test joints from :func:`corrosion_risk.worklist.score_test_joints`.
        work_list: Output of :func:`corrosion_risk.worklist.create_work_list`.
        threshold: F1-optimal probability threshold to mark on the histogram.
        path: Output image path; parent folders are created.

    Returns:
        The path written.
    """
    plt.style.use(STYLE_PATH)
    fig, axes = plt.subplots(2, 2, figsize=FIGURE_SIZE_INCHES)
    plot_score_histogram(axes[0, 0], risk_df, threshold)
    plot_risk_vs_metal_loss(axes[0, 1], risk_df)
    plot_cp_vs_risk_by_coating(axes[1, 0], risk_df)
    plot_work_list_value(axes[1, 1], work_list)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
