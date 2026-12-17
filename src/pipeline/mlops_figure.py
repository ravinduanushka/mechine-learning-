"""Figure f11: the proposed MLOps cycle (future work).

Draws the continuous loop through which new wearable data and confirmatory
blood-test results flow back into the model. The figure is only a diagram and
needs no data. Run with ``python -m src.pipeline.mlops_figure``.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "figures" / "f11_mlops_cycle.png"

# (title, detail). Stages run clockwise from the top.
STAGES = [
    ("1. Ingest", "new week of wrist\naccelerometry + demographics"),
    ("2. Validate", "schema, MIMS range,\n>= 3 valid wear days"),
    ("3. Features", "same pipeline code as\ntraining (no skew)"),
    ("4. Score", "champion model (LR, Set B)\n-> risk % + risk tier"),
    ("5. Act", "high tier -> confirmatory\nblood test"),
    ("6. Feedback", "blood-test results become\nnew MetS labels"),
    ("7. Monitor", "drift (PSI), flag rate,\nrolling AUC, calibration, fairness"),
    ("8. Retrain", "recalibrate / refit;\nchallenger vs champion gate"),
]

COLOURS = {
    "data": "#2a6f97",
    "model": "#468faf",
    "people": "#e07a5f",
    "learn": "#3d8b5a",
}
GROUP = ["data", "data", "data", "model", "people", "people", "learn", "learn"]


def draw(path: Path = OUT) -> Path:
    fig, ax = plt.subplots(figsize=(11, 6.4))
    ax.set_xlim(-1.95, 1.95)
    ax.set_ylim(-1.4, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")

    # Clockwise loop on a 3 x 3 grid: top row 1-3, right 4, bottom row 5-7, left 8.
    pts = [(-1.4, 1.0), (0.0, 1.0), (1.4, 1.0), (1.4, 0.0),
           (1.4, -1.0), (0.0, -1.0), (-1.4, -1.0), (-1.4, 0.0)]
    w, h = 0.96, 0.36

    def edge(p, q, pad=0.05):
        """Point where the line from box centre p towards q leaves the box."""
        dx, dy = q[0] - p[0], q[1] - p[1]
        t = min((w / 2 + pad) / abs(dx) if dx else np.inf,
                (h / 2 + pad) / abs(dy) if dy else np.inf)
        return p[0] + t * dx, p[1] + t * dy

    for p, q in zip(pts, pts[1:] + pts[:1]):
        arrow = FancyArrowPatch(
            edge(p, q), edge(q, p), connectionstyle="arc3,rad=0",
            arrowstyle="-|>", mutation_scale=16, lw=1.6, color="#8a8a8a", zorder=3,
        )
        ax.add_patch(arrow)

    for (x, y), (title, detail), grp in zip(pts, STAGES, GROUP):
        c = COLOURS[grp]
        ax.add_patch(FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
            fc="white", ec=c, lw=2,
        ))
        ax.text(x, y + 0.085, title, ha="center", va="center", fontsize=10.5,
                fontweight="bold", color=c)
        ax.text(x, y - 0.065, detail, ha="center", va="center", fontsize=7.6,
                color="#333333", linespacing=1.15)

    ax.text(0, 0.24, "MLOps cycle", ha="center", fontsize=14, fontweight="bold", color="#222222")
    ax.text(0, 0.0,
            "Model registry (MLflow) + data versioning (DVC)\n"
            "CI quality gate: AUC >= 0.78, Brier <= 0.19,\nno subgroup recall drop",
            ha="center", va="center", fontsize=8.3, color="#444444", linespacing=1.3)
    ax.text(0, -0.3, "shadow -> promote -> rollback if worse",
            ha="center", fontsize=8.3, style="italic", color="#3d8b5a")

    handles = [
        plt.Line2D([], [], marker="s", ls="", mec=COLOURS[k], mfc="white", mew=2, ms=10, label=lbl)
        for k, lbl in [("data", "data pipeline"), ("model", "serving"),
                       ("people", "clinical loop (labels)"), ("learn", "continuous learning")]
    ]
    ax.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5,
              bbox_to_anchor=(0.5, -0.03))

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
