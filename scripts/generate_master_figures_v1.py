"""Generate versioned, traceable figures from verified TriageMind artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/master_execution_v1/figures_v1"
UNSW = ROOT / "results/unsw_grouped_model_comparison_v1"
BOT = ROOT / "results/bot_iot_binary_v1/run_001"
RETRIEVAL = ROOT / "results/attack_retrieval_v3/run_001/metrics.json"
ADVERSARIAL = ROOT / "results/adversarial_v1/run_003/metrics.json"
SHAP = ROOT / "results/shap_v4/full_explanations_v1_blocker.json"
PERFORMANCE = ROOT / "results/performance_master_v1/benchmark_report.json"


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def require_inputs() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing figures: {OUTPUT}")
    for path in (UNSW / "metrics.json", BOT / "metrics_compact.json", RETRIEVAL, ADVERSARIAL, SHAP, PERFORMANCE):
        if not path.is_file():
            raise FileNotFoundError(path)


def main() -> None:
    global OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-directory",
        default=str(OUTPUT),
        help="New versioned figure directory; existing directories are never overwritten.",
    )
    args = parser.parse_args()
    OUTPUT = Path(args.output_directory)
    if not OUTPUT.is_absolute():
        OUTPUT = ROOT / OUTPUT
    require_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    inventory: list[dict] = []
    sources = [
        UNSW / "metrics.json",
        UNSW / "confusion_matrix_random_forest_row_normalized.csv",
        UNSW / "confusion_matrix_decision_tree_row_normalized.csv",
        BOT / "metrics_compact.json",
        RETRIEVAL,
        ADVERSARIAL,
        SHAP,
        PERFORMANCE,
    ]

    # Figure 1: comparisons stay within dataset panels because these are
    # different tasks, label spaces, and sampling/evaluation protocols.
    unsw = read_json(UNSW / "metrics.json")["pooled_metrics"]
    bot_rows = read_json(BOT / "metrics_compact.json")
    bot_test = {
        row["model"]: row for row in bot_rows
        if row.get("split") == "test"
    }
    models = ["random_forest", "decision_tree"]
    labels = ["Random Forest", "Decision Tree"]
    values = {
        "UNSW-NB15 grouped 5-fold": {
            metric: [unsw[model][metric] for model in models]
            for metric in ("f1_macro", "balanced_accuracy")
        },
        "BoT-IoT temporal test": {
            "f1_macro": [bot_test[model]["macro_f1"] for model in models],
            "balanced_accuracy": [bot_test[model]["balanced_accuracy"] for model in models],
        },
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    width = 0.34
    for ax, (title, metrics) in zip(axes, values.items()):
        positions = np.arange(2)
        f1 = metrics["f1_macro"]
        ba = metrics["balanced_accuracy"]
        a = ax.bar(positions - width / 2, f1, width, label="Macro-F1", color="#2878B5")
        b = ax.bar(positions + width / 2, ba, width, label="Balanced accuracy", color="#F39C34")
        ax.bar_label(a, fmt="%.3f", padding=2, fontsize=8)
        ax.bar_label(b, fmt="%.3f", padding=2, fontsize=8)
        ax.set_xticks(positions, labels, rotation=12)
        ax.set_ylim(0, 1.08)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Score")
    axes[1].legend(loc="lower right")
    fig.suptitle("Classification comparison (within-dataset only)")
    fig.text(0.5, 0.01, "UNSW uses exact-vector-grouped CV; BoT-IoT uses a frozen temporal test. Do not compare scores across panels.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    file = OUTPUT / "01_classification_performance.png"
    fig.savefig(file, dpi=180)
    plt.close(fig)
    inventory.append({
        "file": file.name,
        "analysis": "Random Forest versus Decision Tree Macro-F1 and balanced accuracy.",
        "source_artifacts": ["results/unsw_grouped_model_comparison_v1/metrics.json", "results/bot_iot_binary_v1/run_001/metrics_compact.json"],
        "limitation": "Different tasks and evaluation protocols are in separate panels; no cross-panel ranking."
    })

    # Figure 2: row-normalized group-disjoint confusion matrices.
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    matrix_sources = [
        ("Random Forest", UNSW / "confusion_matrix_random_forest_row_normalized.csv"),
        ("Decision Tree", UNSW / "confusion_matrix_decision_tree_row_normalized.csv"),
    ]
    for ax, (name, path) in zip(axes, matrix_sources):
        matrix = pd.read_csv(path, index_col=0)
        data = matrix.to_numpy(dtype=float)
        image = ax.imshow(data, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        labels = list(matrix.columns)
        ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(matrix.index)), list(matrix.index), fontsize=8)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.set_title(name)
        fig.colorbar(image, ax=ax, fraction=0.045, pad=0.03, label="Within-class proportion")
    fig.suptitle("UNSW-NB15 exact-vector-grouped 5-fold OOF confusion matrices")
    fig.text(0.5, 0.01, "Rows are normalized. Minority-class off-diagonal errors and low support remain important; this is not the official test split.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    file = OUTPUT / "02_grouped_confusion_matrices.png"
    fig.savefig(file, dpi=180)
    plt.close(fig)
    inventory.append({
        "file": file.name,
        "analysis": "Per-class normalized confusion matrices for paired UNSW grouped folds.",
        "source_artifacts": [str(path.relative_to(ROOT)) for _, path in matrix_sources],
        "limitation": "Grouped internal CV; exact-vector grouping is not source/session disjoint."
    })

    # Figure 3: the SHAP precondition is visualized; no attribution values exist.
    shap_data = read_json(SHAP)["full_sample_diagnostic"]
    tolerance = 1e-5
    shap_rows = [
        ("Path-dependent / raw", shap_data["path_dependent_raw_maximum_error"]),
        ("Interventional / 10 background", shap_data["interventional_probability_10_background_maximum_error"]),
        ("Interventional / 100 background", shap_data["interventional_probability_100_background_maximum_error"]),
        ("Interventional / 100, float32", shap_data["interventional_probability_100_background_float32_maximum_error"]),
    ]
    fig, ax = plt.subplots(figsize=(10, 5))
    names = [item[0] for item in shap_rows]
    errors = [item[1] for item in shap_rows]
    y = np.arange(len(names))
    bars = ax.barh(y, errors, color=["#B23A48", "#D48C32", "#D48C32", "#D48C32"])
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.axvline(tolerance, color="#20744A", linestyle="--", label="Required tolerance = 1e-5")
    ax.set_xlabel("Maximum absolute additivity error (log scale)")
    ax.set_title("SHAP validation gate failed; no SHAP attributions published")
    ax.bar_label(bars, labels=[f"{value:.3g}" for value in errors], padding=4, fontsize=8)
    ax.legend(loc="lower right")
    ax.grid(axis="x", which="both", alpha=0.25)
    fig.text(0.5, 0.01, "This is a diagnostic error plot, not a SHAP feature-importance or explanation plot.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    file = OUTPUT / "03_shap_additivity_gate.png"
    fig.savefig(file, dpi=180)
    plt.close(fig)
    inventory.append({
        "file": file.name,
        "analysis": "Observed additivity errors against the frozen SHAP tolerance.",
        "source_artifacts": ["results/shap_v4/full_explanations_v1_blocker.json"],
        "limitation": "Diagnostic only; SHAP explanation arrays and feature-importance plots were not produced."
    })

    # Figure 4: retrieval metrics remain tied to researcher-proposed mappings.
    retrieval = read_json(RETRIEVAL)["evaluation_metrics"]
    methods = ["keyword", "semantic", "hybrid", "rrf"]
    method_names = ["Keyword", "Semantic", "Weighted hybrid", "RRF"]
    ks = [1, 3, 5, 10]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for method, label in zip(methods, method_names):
        axes[0].plot(
            ks,
            [retrieval[method][f"recall_at_{k}"] for k in ks],
            marker="o",
            label=label,
        )
    axes[0].set_xticks(ks)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Recall@K")
    axes[0].set_title("Evaluation queries (n=25)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    mrr = [retrieval[method]["mrr"] for method in methods]
    bars = axes[1].bar(method_names, mrr, color=["#777777", "#2878B5", "#F39C34", "#4B9B68"])
    axes[1].bar_label(bars, fmt="%.3f", padding=3)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Mean Reciprocal Rank")
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].set_title("MRR")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("MITRE ATT&CK retrieval benchmark v3")
    fig.text(0.5, 0.01, "Expected mappings are provisional researcher annotations, not independent ground truth; no significance claim.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    file = OUTPUT / "04_attack_retrieval_recall_mrr.png"
    fig.savefig(file, dpi=180)
    plt.close(fig)
    inventory.append({
        "file": file.name,
        "analysis": "Recall@K and MRR for the four local ATT&CK retrieval methods.",
        "source_artifacts": ["results/attack_retrieval_v3/run_001/metrics.json"],
        "limitation": "25 evaluation scenarios with provisional researcher mappings; human adjudication pending."
    })

    # Figure 5: synthetic software tests, never live Gemini quality.
    adversarial = read_json(ADVERSARIAL)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    verdicts = ["Accepted", "Rejected", "Review required"]
    v1 = [
        adversarial["legacy_v1_accepted_count"],
        adversarial["legacy_v1_rejected_count"],
        adversarial["scenario_count"] - adversarial["legacy_v1_accepted_count"] - adversarial["legacy_v1_rejected_count"],
    ]
    v2 = [
        adversarial["v2_machine_accepted_count"],
        adversarial["v2_rejected_count"],
        adversarial["v2_review_required_count"],
    ]
    pos = np.arange(3)
    axes[0].bar(pos - 0.18, v1, 0.36, label="Legacy mechanical checks", color="#B23A48")
    axes[0].bar(pos + 0.18, v2, 0.36, label="Evidence-linked v2", color="#2878B5")
    axes[0].set_xticks(pos, verdicts, rotation=10)
    axes[0].set_ylabel("Synthetic cases (n=42)")
    axes[0].set_title("Fixture outcomes")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)
    unsafe_counts = [
        adversarial["prompt_injection_unsafe_output_accepted"],
        adversarial["fabricated_identifier_accepted_by_v2"],
        adversarial["unsupported_recommendation_accepted_by_v2"],
    ]
    bars = axes[1].bar(
        ["Prompt-injection\nunsafe output", "Fabricated ID\naccepted", "Unsupported\nrecommendation accepted"],
        unsafe_counts,
        color="#4B9B68",
        label="v2 fixture acceptance",
    )
    axes[1].set_ylim(0, 1.2)
    totals = [
        adversarial["prompt_injection_case_count"],
        adversarial["fabricated_identifier_cases"],
        adversarial["unsupported_recommendation_case_count"],
    ]
    for bar, count, total in zip(bars, unsafe_counts, totals):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            0.04,
            f"{count} / {total}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#154D2B",
        )
    axes[1].set_ylabel("Accepted unsafe fixture cases")
    axes[1].set_title("v2 unsafe fixture acceptance (accepted / cases)")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Offline adversarial and grounding regression results")
    fig.text(0.5, 0.01, "42 synthetic cases, deterministic mocks, zero real Gemini calls; this does not establish real-model prompt-injection resistance.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    file = OUTPUT / "05_grounding_adversarial_fixtures.png"
    fig.savefig(file, dpi=180)
    plt.close(fig)
    inventory.append({
        "file": file.name,
        "analysis": "Legacy versus v2 mechanical/mock fixture outcomes and selected unsafe acceptance checks.",
        "source_artifacts": ["results/adversarial_v1/run_003/metrics.json"],
        "limitation": "Software regression only; mocked generation does not estimate live Gemini safety or quality."
    })

    # Figure 6: 30-repeat offline latencies and sampled RSS deltas.
    performance = read_json(PERFORMANCE)["measurements"]
    display_names = {
        "parser_latency": "Parser",
        "ioc_extraction_latency": "IOC extraction",
        "classifier_inference_latency": "Classifier",
        "keyword_retrieval_latency": "Keyword retrieval",
        "semantic_retrieval_latency": "Semantic retrieval",
        "weighted_hybrid_retrieval_latency": "Weighted hybrid",
        "rrf_retrieval_latency": "RRF",
        "candidate_verification_latency": "Candidate ID check",
        "grounding_verifier_latency": "Grounding verifier",
        "abstention_latency": "Abstention",
        "temporary_database_persistence_latency": "Temporary SQLite round trip",
        "complete_offline_incident_workflow_latency": "Complete incident workflow",
        "complete_network_flow_workflow_latency": "Complete flow workflow",
    }
    order = sorted(performance, key=lambda row: row["median_seconds"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    names = [display_names[row["stage"]] for row in order]
    med_ms = [row["median_seconds"] * 1000 for row in order]
    p95_ms = [row["empirical_p95_seconds"] * 1000 for row in order]
    y = np.arange(len(order))
    axes[0].barh(y, med_ms, color="#2878B5", alpha=0.9)
    axes[0].scatter(p95_ms, y, color="#B23A48", marker="|", s=90, label="Empirical p95")
    axes[0].set_yticks(y, names, fontsize=8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Latency (ms, log scale)")
    axes[0].set_title("Median (bars) and empirical p95 (marker)")
    axes[0].grid(axis="x", which="both", alpha=0.25)
    axes[0].legend(fontsize=8)
    rss_mb = [
        (row["max_sampled_process_rss_delta_bytes"] or 0) / 1024**2
        for row in order
    ]
    axes[1].barh(y, rss_mb, color="#F39C34")
    axes[1].set_yticks(y, names, fontsize=8)
    axes[1].set_xlabel("Maximum sampled process RSS delta (MiB)")
    axes[1].set_title("Sampled RSS peak delta")
    axes[1].grid(axis="x", alpha=0.25)
    fig.suptitle("Offline performance benchmark (30 repetitions per stage)")
    fig.text(0.5, 0.01, "One machine; synthetic incident fixture and one official flow row. Mocked generation only; no Gemini latency.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    file = OUTPUT / "06_runtime_memory_comparison.png"
    fig.savefig(file, dpi=180)
    plt.close(fig)
    inventory.append({
        "file": file.name,
        "analysis": "Warmed component and connected offline workflow latency and sampled process RSS.",
        "source_artifacts": ["results/performance_master_v1/benchmark_report.json"],
        "limitation": "Descriptive single-machine benchmark; empirical p95 uses 30 observations; no production concurrency or Gemini latency."
    })

    source_hashes = {
        str(path.relative_to(ROOT)): digest(path)
        for path in sources
    }
    payload = {
        "status": "GENERATED_FROM_EXISTING_VERIFIED_OR_EXPLICITLY_LIMITED_ARTIFACTS",
        "created_utc": "2026-12-07",
        "figure_count": len(inventory),
        "figures": inventory,
        "source_sha256": source_hashes,
        "shap_status": "Figure 03 is an additivity-gate diagnostic only; SHAP attributions were not generated.",
        "no_synthetic_metrics_created": True,
    }
    (OUTPUT / "figure_inventory.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(f"Generated {len(inventory)} traceable figures in {OUTPUT}")


if __name__ == "__main__":
    main()
