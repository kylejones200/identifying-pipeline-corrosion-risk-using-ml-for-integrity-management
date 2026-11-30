"""Figure: how many corrosion incidents each ranking puts in its first N."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from corrosion_risk.config import PERCENT, STYLE_PATH
from corrosion_risk.model import AGE_RULE, BOOSTING, LOGISTIC, OFFSHORE_RULE, count_hits

RANKINGS = (BOOSTING, LOGISTIC, OFFSHORE_RULE, AGE_RULE)
LINE_STYLES = ("-", "--", ":", "-.")


def plot_capture(labels: np.ndarray, scores: dict[str, np.ndarray], path: Path) -> Path:
    """Draw cumulative corrosion incidents against list length for each ranking.

    Args:
        labels: Test labels.
        scores: Test scores by ranking name.
        path: Output PNG.

    Returns:
        ``path``.
    """
    lengths = np.arange(1, len(labels) + 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.style.context(STYLE_PATH):
        fig, ax = plt.subplots()
        for name, style in zip(RANKINGS, LINE_STYLES, strict=True):
            hits = [count_hits(labels, scores[name], int(n)) for n in lengths]
            share = PERCENT * np.array(hits) / labels.sum()
            ax.plot(lengths, share, color="black", linestyle=style, label=name)
        ax.plot(
            lengths, PERCENT * lengths / len(labels), color="0.6", linestyle="-", label="random"
        )
        ax.set_xlabel("Incidents picked from the top of the list")
        ax.set_ylabel("Corrosion incidents found (%)")
        ax.set_title("Pipe incidents 2020-2025 ranked by each method")
        ax.legend()
        fig.savefig(path, metadata={"Software": None})
        plt.close(fig)
    return path
