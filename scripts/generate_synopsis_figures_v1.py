"""Generate synopsis section 27 Figures 1-5 from stored, real result files (no recomputation).

Figure 6 (grounding/reliability and latency across LLM-only, RAG, RAG+verifier, complete framework)
requires live generation (decision D3) and is NOT drawn; the inventory records it as pending.

Output: results/figures_synopsis_v1/ (PNG + figure_inventory.json with source SHA-256). Refuses to overwrite.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures_synopsis_v1"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
SOURCES = {
    "class_distribution": "results/unsw_nb15_multiclass/class_distribution.csv",
    "per_class": "results/unsw_nb15_multiclass/per_class_metrics.csv",
    "confusion": "results/unsw_nb15_multiclass/random_forest_confusion_matrix_normalized.csv",
    "shap": "results/shap_v5/full_explanations_v1/global_feature_ranking.csv",
    "retrieval": "results/attack_procedure_retrieval_v1/run_003_shared_module_parity/benchmark_summary.json",
}


def style(ax, title, caveat=None):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if caveat:
        ax.figure.text(0.01, 0.01, caveat, fontsize=7, color=MUTED, ha="left", va="bottom", wrap=True)


def save(fig, name):
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def grouped_barh(ax, labels, series, names, colors):
    y = np.arange(len(labels))
    height = 0.8 / len(series)
    for i, (values, name, color) in enumerate(zip(series, names, colors)):
        ax.barh(y + (i - (len(series) - 1) / 2) * height, values, height=height * 0.9, color=color, label=name)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8, loc="lower right")


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)

    dist = pd.read_csv(ROOT / SOURCES["class_distribution"]).sort_values("train_count", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    grouped_barh(ax, dist["class"], [dist["train_count"], dist["test_count"]], ["Training file", "Official test file"], CAT[:2])
    ax.set_xscale("log")
    ax.set_xlabel("Records (log scale)", color=MUTED, fontsize=8)
    style(ax, "Figure 1. UNSW-NB15 records per attack category", "Source: official UNSW-NB15 training and testing CSV files.")
    save(fig, "figure_1_class_distribution.png")

    per = pd.read_csv(ROOT / SOURCES["per_class"])
    rf = per[per["model"] == "random_forest"].sort_values("f1", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    grouped_barh(ax, rf["class"], [rf["precision"], rf["recall"], rf["f1"]], ["Precision", "Recall", "F1"], CAT[:3])
    ax.set_xlim(0, 1)
    style(ax, "Figure 2. Random Forest per-class precision, recall and F1\n(official test)",
          "Balanced RF, seed 42, 42 predictors. Official test shares 10.4% of feature vectors with training (see audit).")
    save(fig, "figure_2_per_class_prf.png")

    cm = pd.read_csv(ROOT / SOURCES["confusion"], index_col=0)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    image = ax.imshow(cm.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f7fbff", "#cce3fd", "#519ced", "#1757ac", "#0e3d7e"]), vmin=0, vmax=1)
    ax.set_xticks(range(len(cm.columns)), cm.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(cm.index)), cm.index)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm.values[i, j]
            if value >= 0.05:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7, color="white" if value > 0.55 else INK)
    ax.set_xlabel("Predicted category", color=MUTED, fontsize=8)
    ax.set_ylabel("True category", color=MUTED, fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)
    style(ax, "Figure 3. Random Forest confusion matrix\nrow-normalised, official test", "Values < 0.05 not printed. Rows sum to 1.")
    ax.grid(False)
    save(fig, "figure_3_confusion_matrix.png")

    shap = pd.read_csv(ROOT / SOURCES["shap"]).head(15)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(shap["original_input_feature"], shap["sum_mean_absolute_encoded_shap"], color=CAT[0], height=0.6)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP| summed over one-hot columns and classes", color=MUTED, fontsize=8)
    style(ax, "Figure 4. Top 15 features by TreeSHAP attribution (Random Forest)",
          "TreeSHAP on 30 explained rows only (shap_v5); additivity residual <= 6e-4. Small sample: indicative, not definitive.")
    save(fig, "figure_4_shap_importance.png")

    summary = json.loads((ROOT / SOURCES["retrieval"]).read_text(encoding="utf-8"))
    metrics = summary["test_metrics"]
    methods = [m for m in ("keyword", "bm25", "semantic", "hybrid", "rrf") if m in metrics]
    keys = ["recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10", "mrr"]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = np.arange(len(keys))
    width = 0.8 / len(methods)
    names = {"keyword": "Token overlap (legacy)", "bm25": "BM25", "semantic": "Sentence-BERT",
             "hybrid": f"Hybrid (alpha={summary['selected_hybrid_alpha']})", "rrf": "RRF"}
    for i, method in enumerate(methods):
        ax.bar(x + (i - (len(methods) - 1) / 2) * width, [metrics[method][k] for k in keys], width * 0.9, color=CAT[i], label=names[method])
    ax.set_xticks(x, ["R@1", "R@3", "R@5", "R@10", "MRR"])
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    style(ax, f"Figure 5. ATT&CK retrieval Recall@K and MRR by method (test, n={summary['split_query_counts']['test']})",
          "Queries: MITRE procedure examples, source-group split; labels corpus-derived, NOT human relevance. Alpha chosen on development MRR.")
    ax.grid(axis="x", visible=False)
    save(fig, "figure_5_retrieval.png")

    inventory = {
        "figures": {
            "figure_1_class_distribution.png": SOURCES["class_distribution"],
            "figure_2_per_class_prf.png": SOURCES["per_class"],
            "figure_3_confusion_matrix.png": SOURCES["confusion"],
            "figure_4_shap_importance.png": SOURCES["shap"],
            "figure_5_retrieval.png": SOURCES["retrieval"],
        },
        "figure_6": "Made separately by scripts/generate_figure_6_v1.py (results/figures_synopsis_v1/figure_6/).",
        "source_sha256": {k: hashlib.sha256((ROOT / v).read_bytes()).hexdigest() for k, v in SOURCES.items()},
    }
    (OUT / "figure_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    print(json.dumps(inventory, indent=2))


if __name__ == "__main__":
    main()
