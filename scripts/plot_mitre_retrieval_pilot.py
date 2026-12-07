"""Plot the small, explicitly exploratory ATT&CK retrieval pilot."""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results/mitre_retrieval_alpha_audit_csv/retrieval_summary.csv"
OUTPUT = ROOT / "results/mitre_retrieval_alpha_audit_csv/graphs/05_retrieval_pilot.png"


def main() -> None:
    if not SUMMARY.exists():
        raise FileNotFoundError(f"Run retrieval evaluation first: {SUMMARY}")
    summary = pd.read_csv(SUMMARY)
    if set(summary["split"]) != {"pilot_unpartitioned"}:
        raise ValueError("This plot is only for the unpartitioned pilot; use a final plotting workflow for split data.")

    order = [
        "keyword", "semantic", "rrf", "alpha_weighted_0.00",
        "alpha_weighted_0.25", "alpha_weighted_0.50",
        "alpha_weighted_0.75", "alpha_weighted_1.00",
    ]
    labels = ["Keyword", "Semantic", "RRF", "α=0.00", "α=0.25",
              "α=0.50", "α=0.75", "α=1.00"]
    summary = summary.set_index("method").reindex(order).reset_index()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for _, row in summary.iterrows():
        axes[0].plot(
            [1, 3, 5, 10],
            [row["recall_at_1"], row["recall_at_3"], row["recall_at_5"], row["recall_at_10"]],
            marker="o", label=labels[order.index(row["method"])],
        )
    axes[0].set_xticks([1, 3, 5, 10])
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Recall@K")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8, ncol=2)

    axes[1].bar(labels, summary["MRR"], color="#4979a8")
    axes[1].set_ylabel("Mean reciprocal rank")
    axes[1].set_ylim(0, 1.05)
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("ATT&CK retrieval: 10 unreviewed, unpartitioned pilot queries (exploratory only)")
    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
