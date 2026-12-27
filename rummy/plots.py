import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

from .agents import NAMES
from .sim import cards


def render(path, matrix, matches, history, study, tree, ablation, bench):
    def save(name):
        plt.tight_layout()
        plt.savefig(path / f"{name}.png", dpi=155, bbox_inches="tight")
        plt.close()

    for name, m in [
        ("win-rate", matrix),
        ("counterstrategies", matrix.sub(matrix.max(axis=0), axis=1)),
    ]:
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.imshow(
            m,
            cmap="RdBu",
            vmin=0 if name == "win-rate" else -1,
            vmax=1 if name == "win-rate" else 0,
        )
        ax.set_xticks(range(len(m)), m.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(m)), m.index)
        ax.set_title(
            "Row match points against column"
            if name == "win-rate"
            else "Row shortfall from best response to column"
        )
        for (i, j), x in np.ndenumerate(m.values):
            ax.text(
                j,
                i,
                f"{x:.0%}",
                ha="center",
                va="center",
                color="white"
                if abs(x - m.values.min()) < 0.15 or abs(x - m.values.max()) < 0.15
                else "black",
            )
        save(name)
    plt.hist(matches.margin, bins=35, color="#21665f")
    plt.xlabel("Match score margin for first listed policy")
    plt.ylabel("Matches")
    save("margins")
    for key in ("fitness", "validation"):
        plt.plot([x[key] for x in history], label=key)
    plt.xlabel("Generation")
    plt.ylabel("Mean match points")
    plt.legend()
    save("learning")
    plt.figure(figsize=(10, 4))
    plt.boxplot(np.vstack([x["candidates"] for x in history]))
    plt.xticks(range(1, len(NAMES) + 1), NAMES, rotation=45, ha="right")
    plt.ylabel("Candidate weight")
    save("weights")
    plt.figure(figsize=(14, 6))
    plot_tree(
        tree,
        feature_names=list(tree.feature_names_in_),
        filled=True,
        rounded=True,
        fontsize=8,
    )
    save("pickup-boundary")
    sub = study[study.state == study.state.value_counts().idxmax()]
    plt.figure(figsize=(9, max(4, len(sub) * 0.3)))
    labels = [
        f"{['stock', 'pickup', 'meld', 'lay', 'discard'][k]} {cards(m)}"
        for k, m in zip(sub.kind, sub["mask"])
    ]
    plt.barh(labels, sub.difference, xerr=1.96 * sub.paired_se)
    plt.xlabel("Round margin change vs first action (±1.96 paired SE)")
    save("action-values")
    plt.barh(ablation.feature, ablation.effect, xerr=1.96 * ablation.se)
    plt.xlabel("Match points lost by removal (±1.96 paired SE)")
    save("ablation")
    plt.plot(bench.threads, bench.matches, "o-")
    plt.xlabel("Worker threads")
    plt.ylabel("Matches / second")
    save("throughput")
