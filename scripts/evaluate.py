"""Recompute the headline results from the saved evaluation. No API needed.

python scripts/evaluate.py
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from greenwashing.scoring import ALPHA, BETA, VERDICT_WEIGHTS  # noqa: E402

REPLICATES = 2000
BLUE, ORANGE, GREY, INK, MUTED = ("#2a78d6", "#eb6834", "#a3a29b",
                                  "#0b0b0b", "#52514e")


def load():
    df = pd.read_csv(ROOT / "data" / "evaluation_results.csv")
    y = (df["label"] == "greenwashing").astype(int).to_numpy()
    p = df.filter(like="prob_model_").to_numpy()        # 109 claims x 5 models
    v = df["verdict"].map(VERDICT_WEIGHTS).to_numpy()
    index = np.round(ALPHA * p + BETA * v[:, None], 3)
    return df, y, p, v, index


def mean_auc(y, scores):
    return np.mean([roc_auc_score(y, s) for s in scores.T])


def bootstrap(y, scores, rng):
    """Resample claims within each class. All scores share each resample."""
    groups = [np.flatnonzero(y == c) for c in (1, 0)]
    out = np.empty((REPLICATES, len(scores)))
    for b in range(REPLICATES):
        i = np.concatenate([rng.choice(g, len(g)) for g in groups])
        out[b] = [mean_auc(y[i], s[i]) for s in scores.values()]
    return pd.DataFrame(out, columns=list(scores))


def plot_verdicts(df):
    table = pd.crosstab(df["verdict"], df["label"])
    fig, ax = plt.subplots(figsize=(8, 2.9))
    left = np.zeros(len(table))
    for col, colour, name in [("greenwashing", ORANGE, "Greenwashing"),
                              ("not_greenwashing", BLUE, "Substantiated")]:
        ax.barh(table.index, table[col], left=left, color=colour, label=name,
                height=0.55, edgecolor="white", linewidth=1.5)
        for i, n in enumerate(table[col]):
            ax.text(left[i] + n / 2, i, n, ha="center", va="center",
                    color=INK, fontsize=11)
        left += table[col].to_numpy()
    ax.invert_yaxis()
    ax.set_xlabel("Number of claims", color=MUTED)
    finish(fig, ax, "The agent's verdict tracks the human label",
           "109 real corporate claims. The agent never saw a label.",
           "figures/verdict_vs_label.png")


def plot_auc(auc, boot):
    names = list(auc)
    fig, ax = plt.subplots(figsize=(8, 2.9))
    for i, n in enumerate(names):
        lo, hi = np.percentile(boot[n], [2.5, 97.5])
        colour = BLUE if n.startswith("Combined") else GREY
        ax.plot([lo, hi], [i, i], color=colour, lw=2.5, solid_capstyle="round")
        ax.plot(auc[n], i, "o", color=colour, ms=10, mec="white", mew=1.5)
        ax.annotate(f"{auc[n]:.3f}", (auc[n], i), xytext=(0, 9),
                    textcoords="offset points", ha="center", color=INK)
    ax.axvline(0.5, color=MUTED, lw=1, ls="--")
    ax.text(0.503, -0.42, "random guess", color=MUTED, fontsize=9, va="center")
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.65)
    ax.set_xlim(0.48, 0.88)
    ax.set_xlabel("ROC-AUC (line = 95% bootstrap interval)", color=MUTED)
    finish(fig, ax, "Combining both signals scores highest",
           "Separating greenwashing from substantiated claims, n = 109",
           "figures/auc_comparison.png")


def finish(fig, ax, title, subtitle, path):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#dcdbd5")
    ax.tick_params(length=0, colors=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#ecebe6")
    handles, _ = ax.get_legend_handles_labels()
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", color=INK,
                 fontsize=13, y=1.10)
    fig.text(0.01, 0.985, subtitle, color=MUTED, fontsize=10)
    if handles:
        ax.legend(frameon=False, ncol=2, loc="lower left",
                  bbox_to_anchor=(0, 0.98), fontsize=10)
    fig.savefig(ROOT / path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    df, y, p, v, index = load()
    scores = {"Classifier alone": p, "Agent verdict alone": v[:, None],
              "Combined (GSI)": index}
    auc = {n: mean_auc(y, s) for n, s in scores.items()}
    spread = {n: (np.std([roc_auc_score(y, c) for c in s.T], ddof=1)
                  if s.shape[1] > 1 else np.nan) for n, s in scores.items()}
    boot = bootstrap(y, scores, np.random.default_rng(42))

    summary = pd.DataFrame({"roc_auc": auc, "sd_across_5_models": spread})
    print("Mean ROC-AUC on 109 claims\n", summary.round(3).to_string(), "\n")

    rows = []
    for a, b in [("Combined (GSI)", "Classifier alone"),
                 ("Combined (GSI)", "Agent verdict alone"),
                 ("Agent verdict alone", "Classifier alone")]:
        diff = boot[a] - boot[b]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append({"comparison": f"{a} vs {b}", "difference": auc[a] - auc[b],
                     "ci_low": lo, "ci_high": hi,
                     "replicates_positive": int((diff > 0).sum())})
    compare = pd.DataFrame(rows)
    print(f"Paired bootstrap, {REPLICATES} replicates\n",
          compare.round(3).to_string(index=False), "\n")

    flagged = df["verdict"].eq("NOT_TESTABLE").to_numpy()
    print(f"NOT_TESTABLE used as a screen: "
          f"sensitivity {flagged[y == 1].mean():.3f}, "
          f"specificity {(~flagged[y == 0]).mean():.3f}")

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    summary.to_csv(ROOT / "results" / "auc_summary.csv",
                   index_label="score")
    compare.to_csv(ROOT / "results" / "bootstrap_comparison.csv", index=False)
    plot_verdicts(df)
    plot_auc(auc, boot)


if __name__ == "__main__":
    main()
