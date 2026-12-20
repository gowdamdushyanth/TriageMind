"""Larger stratified TreeSHAP run for the UNSW-NB15 multiclass Random Forest (v6).

v5 explained 30 rows (3 per class), so its rankings were exploratory. v6 keeps the
same model, explainer settings and training-only background, and:
  * explains up to 50 train-disjoint exact-vector groups per true class (seeded random choice),
  * reports a class-balanced and a prevalence-weighted global ranking,
  * gives 1000-replicate bootstrap intervals and top-10 membership frequencies,
  * repeats 20 rows per class with a different background (sensitivity),
  * compares the ranking with v5 and with the model's impurity importance.

Configuration: configs/shap_v6.json (frozen before the run). Refuses to overwrite outputs.
No retraining, no tuning, no use of explanations for model or threshold selection.
"""

from __future__ import annotations

import inspect
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/shap_v6.json"
for extra in (ROOT, ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
from evaluate_unsw_group_disjoint import make_exact_groups  # noqa: E402
from explain_unsw_shap_v2 import map_encoded_feature, normalize_multiclass_values  # noqa: E402
from explain_unsw_shap_v5 import available_ram_bytes, sha256  # noqa: E402

V5_RANKING = ROOT / "results/shap_v5/full_explanations_v1/global_feature_ranking.csv"
IMPURITY = ROOT / "results/unsw_nb15_multiclass/random_forest_impurity_importance.csv"
MIN_RAM_GIB = 2.0


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def select_rows(train: pd.DataFrame, test: pd.DataFrame, features: list[str], per_class: int, seed: int):
    train_groups, _ = make_exact_groups(train[features])
    test_groups, _ = make_exact_groups(test[features])
    train_vectors = {}
    for group, row in zip(train_groups.tolist(), train[features].itertuples(index=False, name=None)):
        train_vectors.setdefault(int(group), row)
    unseen = np.ones(len(test), dtype=bool)
    for index, (group, row) in enumerate(zip(test_groups.tolist(), test[features].itertuples(index=False, name=None))):
        match = train_vectors.get(int(group))
        if match is not None:
            if match != row:
                raise RuntimeError("Exact-vector fingerprint collision across datasets")
            unseen[index] = False

    labels = test["attack_cat"].astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    available_groups: dict[str, int] = {}
    for label in sorted(set(labels)):
        first_row_by_group: dict[int, int] = {}
        for index in np.flatnonzero(unseen & (labels == label)):
            first_row_by_group.setdefault(int(test_groups[index]), int(index))
        groups = sorted(first_row_by_group)
        available_groups[label] = len(groups)
        order = rng.permutation(len(groups))[: min(per_class, len(groups))]
        selected.extend(first_row_by_group[groups[i]] for i in sorted(order))
    support = pd.Series(labels[unseen]).value_counts().to_dict()
    evidence = {
        "official_test_rows": int(len(test)),
        "exact_vector_overlap_rows_excluded": int((~unseen).sum()),
        "unseen_exact_vector_rows": int(unseen.sum()),
        "unseen_class_support": {str(k): int(v) for k, v in support.items()},
        "distinct_unseen_groups_by_class": available_groups,
        "maximum_per_class": per_class,
        "selected_rows": len(selected),
        "selected_source_row_indices_zero_based": [int(i) for i in selected],
    }
    return test.iloc[selected].copy(), evidence


def explain(classifier, background, transformed, encoded_features, config):
    explainer = shap.TreeExplainer(
        classifier,
        data=background,
        feature_names=encoded_features,
        feature_perturbation=config["explainer"]["feature_perturbation"],
        model_output=config["explainer"]["model_output"],
    )
    started = time.perf_counter()
    raw = explainer.shap_values(transformed, check_additivity=False)
    seconds = time.perf_counter() - started
    classes = classifier.classes_
    values = normalize_multiclass_values(raw, transformed.shape[0], transformed.shape[1], len(classes))
    expected = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)
    return explainer, values, expected, seconds


def row_feature_scores(values: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    """Per-row raw-feature score: |SHAP| averaged over output classes, summed over encoded columns."""
    return np.abs(values).mean(axis=2) @ mapping


def aggregates(scores: np.ndarray, labels: np.ndarray, class_names: list[str], weights: dict[str, float]):
    per_class = np.vstack([scores[labels == name].mean(axis=0) for name in class_names])
    balanced = per_class.mean(axis=0)
    w = np.array([weights[name] for name in class_names])
    prevalence = (per_class * (w / w.sum())[:, None]).sum(axis=0)
    return balanced, prevalence


def ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-values, kind="stable")
    out = np.empty(len(values), dtype=int)
    out[order] = np.arange(1, len(values) + 1)
    return out


def top_overlap(a: pd.Series, b: pd.Series, k: int = 10) -> int:
    return len(set(a.sort_values(ascending=False).index[:k]) & set(b.sort_values(ascending=False).index[:k]))


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    output_dir = ROOT / config["output_directory"]
    report_path = ROOT / config["report"]
    if output_dir.exists() or report_path.exists():
        raise FileExistsError("Refusing to overwrite a SHAP v6 output or report")
    ram_before = available_ram_bytes()
    if ram_before is not None and ram_before < MIN_RAM_GIB * 1024**3:
        raise MemoryError(f"Needs {MIN_RAM_GIB} GiB free RAM; {ram_before / 1024**3:.2f} GiB available. Nothing written.")
    started = time.perf_counter()
    train_path, test_path, model_path = (ROOT / config[k] for k in ("training_data", "official_test_data", "model"))

    log("Loading data and model")
    train = pd.read_csv(train_path, low_memory=False)
    test = pd.read_csv(test_path, low_memory=False)
    features = [c for c in train.columns if c not in {"id", "label", "attack_cat"}]
    if len(features) != 42:
        raise ValueError("Expected the approved 42-predictor UNSW schema")
    sample, evidence = select_rows(train, test, features, int(config["sample"]["maximum_per_true_class"]), int(config["sample"]["seed"]))
    log(f"Selected {len(sample)} train-disjoint rows: {sample['attack_cat'].value_counts().to_dict()}")

    model = joblib.load(model_path)
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    classes = [str(c) for c in classifier.classes_]

    def transform(frame: pd.DataFrame) -> np.ndarray:
        out = preprocessor.transform(frame[features])
        return out.toarray() if hasattr(out, "toarray") else np.asarray(out)

    transformed = transform(sample)
    encoded = [str(n) for n in preprocessor.get_feature_names_out()]
    mapping = np.zeros((len(encoded), len(features)))
    for i, name in enumerate(encoded):
        mapping[i, features.index(map_encoded_feature(name, features))] = 1.0

    def background_for(seed: int, size: int) -> tuple[np.ndarray, list[int]]:
        idx = np.random.default_rng(seed).choice(len(train), size=size, replace=False)
        return transform(train.iloc[idx]), [int(i) for i in idx]

    background, background_idx = background_for(int(config["background"]["seed"]), int(config["background"]["size"]))
    probabilities = classifier.predict_proba(transformed)
    parity = float(np.max(np.abs(probabilities - model.predict_proba(sample[features]))))
    if parity > 1e-12:
        raise ValueError(f"Pipeline and component probabilities differ: {parity}")

    log(f"Explaining {len(sample)} rows (main background, seed {config['background']['seed']}); v5 took 53 s for 30 rows")
    explainer, values, expected, shap_seconds = explain(classifier, background, transformed, encoded, config)
    log(f"Main SHAP finished in {shap_seconds:.0f} s")
    source = inspect.getsource(explainer.assert_additivity)
    if "atol=1e-2, rtol=1e-2" not in source:
        raise RuntimeError("Installed SHAP assert_additivity differs from the frozen tolerance contract")
    explainer.assert_additivity(np.moveaxis(values, 1, 2), probabilities)
    residual = np.abs(values.sum(axis=1) + expected[None, :] - probabilities)

    labels = sample["attack_cat"].astype(str).to_numpy()
    support = evidence["unseen_class_support"]
    scores = row_feature_scores(values, mapping)
    balanced, prevalence = aggregates(scores, labels, classes, support)

    log("Bootstrap rank stability (1000 replicates)")
    boot_rng = np.random.default_rng(int(config["bootstrap"]["seed"]))
    replicates = int(config["bootstrap"]["replicates"])
    class_rows = {name: np.flatnonzero(labels == name) for name in classes}
    boot_scores = np.empty((replicates, len(features)))
    boot_ranks = np.empty((replicates, len(features)), dtype=int)
    for b in range(replicates):
        pick = np.concatenate([boot_rng.choice(rows, size=len(rows), replace=True) for rows in class_rows.values()])
        bal, _ = aggregates(scores[pick], labels[pick], classes, support)
        boot_scores[b], boot_ranks[b] = bal, ranks(bal)

    sens_cfg = config["background_sensitivity"]
    sens_rows = np.concatenate([rows[: int(sens_cfg["rows_per_class"])] for rows in class_rows.values()])
    log(f"Background sensitivity: {len(sens_rows)} rows with background seed {sens_cfg['seed']}")
    background2, background2_idx = background_for(int(sens_cfg["seed"]), int(sens_cfg["size"]))
    _, values2, _, sens_seconds = explain(classifier, background2, transformed[sens_rows], encoded, config)
    bal_main_subset, _ = aggregates(scores[sens_rows], labels[sens_rows], classes, support)
    bal_alt_subset, _ = aggregates(row_feature_scores(values2, mapping), labels[sens_rows], classes, support)
    log(f"Sensitivity SHAP finished in {sens_seconds:.0f} s")

    output_dir.mkdir(parents=True, exist_ok=False)
    np.save(output_dir / "shap_values.npy", values.astype(np.float32))
    np.save(output_dir / "expected_values.npy", expected)

    ranking = pd.DataFrame({
        "original_input_feature": features,
        "class_balanced_mean_abs_shap": balanced,
        "class_balanced_ci95_low": np.percentile(boot_scores, 2.5, axis=0),
        "class_balanced_ci95_high": np.percentile(boot_scores, 97.5, axis=0),
        "class_balanced_rank": ranks(balanced),
        "bootstrap_median_rank": np.median(boot_ranks, axis=0),
        "bootstrap_rank_ci95_low": np.percentile(boot_ranks, 2.5, axis=0),
        "bootstrap_rank_ci95_high": np.percentile(boot_ranks, 97.5, axis=0),
        "bootstrap_top10_frequency": (boot_ranks <= 10).mean(axis=0),
        "prevalence_weighted_mean_abs_shap": prevalence,
        "prevalence_weighted_rank": ranks(prevalence),
    }).sort_values("class_balanced_rank")
    ranking.to_csv(output_dir / "global_feature_ranking.csv", index=False)

    class_rows_out = []
    for k, label in enumerate(classes):
        per_output = np.abs(values[:, :, k]).mean(axis=0) @ mapping
        for feature, score, rank in zip(features, per_output, ranks(per_output)):
            class_rows_out.append({"output_class": label, "original_input_feature": feature, "mean_abs_shap": float(score), "rank": int(rank)})
    pd.DataFrame(class_rows_out).sort_values(["output_class", "rank"]).to_csv(output_dir / "classwise_feature_ranking.csv", index=False)

    predictions = np.asarray(classes, dtype=object)[np.argmax(probabilities, axis=1)]
    sample_out = pd.DataFrame({
        "source_test_row_index_zero_based": evidence["selected_source_row_indices_zero_based"],
        "true_attack_cat": labels,
        "predicted_attack_cat": predictions,
        "max_probability_uncalibrated": probabilities.max(axis=1),
    })
    sample_out.to_csv(output_dir / "explained_sample_predictions.csv", index=False)

    s_main = pd.Series(balanced, index=features)
    comparisons = {}
    v5 = pd.read_csv(V5_RANKING).set_index("original_input_feature")["sum_mean_absolute_encoded_shap"].reindex(features)
    comparisons["v5_30_rows"] = {"spearman": float(spearmanr(s_main, v5).statistic), "top10_overlap": top_overlap(s_main, v5)}
    impurity_raw = pd.read_csv(IMPURITY)
    impurity = pd.Series(0.0, index=features)
    for name, value in zip(impurity_raw["transformed_feature"], impurity_raw["importance"]):
        impurity[map_encoded_feature(str(name), features)] += float(value)
    comparisons["impurity_importance_same_model"] = {"spearman": float(spearmanr(s_main, impurity).statistic), "top10_overlap": top_overlap(s_main, impurity)}
    s_prev = pd.Series(prevalence, index=features)
    comparisons["prevalence_weighted_vs_class_balanced"] = {"spearman": float(spearmanr(s_main, s_prev).statistic), "top10_overlap": top_overlap(s_main, s_prev)}
    a, b = pd.Series(bal_main_subset, index=features), pd.Series(bal_alt_subset, index=features)
    comparisons["background_seed_42_vs_7_same_rows"] = {"rows": int(len(sens_rows)), "spearman": float(spearmanr(a, b).statistic), "top10_overlap": top_overlap(a, b), "max_abs_score_difference": float(np.max(np.abs(a - b)))}

    # Figure 4 (v2): class-balanced importance with bootstrap intervals, prevalence-weighted marker.
    top = ranking.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    y = np.arange(len(top))
    ax.barh(y, top["class_balanced_mean_abs_shap"], height=0.6, color="#3b6fb6", label="Class-balanced mean (95% bootstrap interval)")
    ax.errorbar(top["class_balanced_mean_abs_shap"], y,
                xerr=[top["class_balanced_mean_abs_shap"] - top["class_balanced_ci95_low"], top["class_balanced_ci95_high"] - top["class_balanced_mean_abs_shap"]],
                fmt="none", ecolor="#1f2a37", elinewidth=1.2, capsize=2.5)
    ax.scatter(top["prevalence_weighted_mean_abs_shap"], y, marker="D", s=26, facecolor="white", edgecolor="#b5462f", linewidth=1.4, zorder=3, label="Prevalence-weighted mean")
    ax.set_yticks(y, top["original_input_feature"])
    ax.set_xlabel("Mean |SHAP| on class probability (averaged over 10 output classes)")
    ax.set_title(f"Figure 4. Top 15 features by mean |SHAP|, UNSW-NB15 Random Forest\n{len(sample)} train-disjoint official-test rows, up to 50 per class", fontsize=10.5, loc="left")
    ax.grid(axis="x", color="#e3e6ea", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    fig.text(0.01, 0.01, "Interventional TreeSHAP, 100-row training background. Shows model reliance, not causes or severity.", fontsize=7.5, color="#4b5563")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output_dir / "figure_4_shap_importance_v2.png", dpi=200)
    plt.close(fig)

    for k, label in enumerate(classes):
        plt.figure(figsize=(9, 6.5))
        shap.summary_plot(values[:, :, k], transformed, feature_names=encoded, max_display=15, show=False)
        plt.title(f"TreeSHAP summary: probability of {label} ({len(sample)} rows)")
        plt.tight_layout()
        plt.savefig(output_dir / f"shap_summary_{label.replace('/', '_')}.png", dpi=150, bbox_inches="tight")
        plt.close()

    metadata = {
        "experiment_id": config["experiment_id"],
        "status": "COMPLETE_VERIFIED_WITH_LIMITS",
        "configuration": config,
        "model_sha256": sha256(model_path),
        "training_data_sha256": sha256(train_path),
        "official_test_data_sha256": sha256(test_path),
        "script_sha256": sha256(Path(__file__)),
        "shap_version": shap.__version__,
        "sklearn_version": __import__("sklearn").__version__,
        "available_ram_before_gib": None if ram_before is None else ram_before / 1024**3,
        "free_disk_before_bytes": int(shutil.disk_usage(ROOT).free),
        "class_order": classes,
        "encoded_feature_count": len(encoded),
        "sample_selection": evidence,
        "sample_accuracy_uncalibrated": float((predictions == labels).mean()),
        "background_training_row_indices": background_idx,
        "sensitivity_background_training_row_indices": background2_idx,
        "pipeline_probability_parity_max_error": parity,
        "additivity": {
            "native_assert_additivity_passed": True,
            "max_abs_probability_residual": float(residual.max()),
            "max_abs_probability_residual_by_class": {c: float(residual[:, k].max()) for k, c in enumerate(classes)},
        },
        "runtime_seconds": {"main_shap": shap_seconds, "sensitivity_shap": sens_seconds, "total": time.perf_counter() - started},
        "comparisons": comparisons,
        "limitations": [
            "Rows are class-stratified (up to 50 per class), not drawn in proportion to the test distribution; the prevalence-weighted aggregate re-weights class means by train-disjoint test support.",
            "Worms and other rare classes have few distinct train-disjoint vectors, so their class means remain less stable.",
            "Interventional SHAP with a 100-row training background; only one alternative background was checked, on a 200-row subset.",
            "SHAP describes the fitted model's probability outputs. It does not establish causality, label correctness, incident severity or analyst usefulness.",
            "Explanations were not used for any tuning or threshold decision. No human review of explanations was performed.",
        ],
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    top10 = ranking.head(10)
    lines = [
        "# UNSW-NB15 Random Forest SHAP Explainability V6 (stratified, larger sample)", "",
        "**Status:** COMPLETE_VERIFIED_WITH_LIMITS. Generated by `scripts/explain_unsw_shap_v6.py` from `configs/shap_v6.json` (frozen before the run). V5 (30 rows) is kept unchanged.", "",
        "## Method", "",
        f"- Model `models/unsw_nb15_multiclass/random_forest.joblib` (SHA-256 `{metadata['model_sha256']}`), SHAP {shap.__version__}, scikit-learn {metadata['sklearn_version']}.",
        f"- Explained rows: {len(sample)} official-test rows whose exact 42-feature vector never occurs in training, one per exact-vector group, up to 50 per true class (seed {config['sample']['seed']}). Per class: {pd.Series(labels).value_counts().to_dict()}.",
        "- Interventional, probability-output TreeSHAP; 100-row uniform training background (seed 42, as in v5). SHAP's own additivity assertion was called and passed.",
        f"- Maximum absolute probability residual: {residual.max():.3g}. Runtime: {shap_seconds:.0f} s (main) + {sens_seconds:.0f} s (sensitivity).",
        "- Class-balanced score: mean over true classes of the per-class mean |SHAP|. Prevalence-weighted score: the same class means weighted by train-disjoint test support.",
        "- Stability: 1000 bootstrap replicates, resampling rows within each class.", "",
        "## Top 10 features (class-balanced)", "",
        "| Rank | Feature | Mean abs SHAP | 95% bootstrap interval | Rank interval | In top 10 (bootstrap) | Prevalence-weighted rank |",
        "|---:|---|---:|---|---|---:|---:|",
    ]
    for _, row in top10.iterrows():
        lines.append(
            f"| {int(row.class_balanced_rank)} | {row.original_input_feature} | {row.class_balanced_mean_abs_shap:.4f} | "
            f"{row.class_balanced_ci95_low:.4f}–{row.class_balanced_ci95_high:.4f} | {int(row.bootstrap_rank_ci95_low)}–{int(row.bootstrap_rank_ci95_high)} | "
            f"{row.bootstrap_top10_frequency:.0%} | {int(row.prevalence_weighted_rank)} |"
        )
    lines += ["", "## Agreement checks", "", "| Comparison | Spearman (42 features) | Top-10 overlap |", "|---|---:|---:|"]
    names = {
        "v5_30_rows": "v6 vs v5 (30 rows)",
        "impurity_importance_same_model": "v6 vs impurity importance (same model)",
        "prevalence_weighted_vs_class_balanced": "Prevalence-weighted vs class-balanced",
        "background_seed_42_vs_7_same_rows": f"Background seed 42 vs 7 ({comparisons['background_seed_42_vs_7_same_rows']['rows']} rows)",
    }
    for key, label in names.items():
        lines.append(f"| {label} | {comparisons[key]['spearman']:.3f} | {comparisons[key]['top10_overlap']}/10 |")
    lines += ["", "## Interpretation limits", ""] + [f"- {item}" for item in metadata["limitations"]]
    lines += ["", "## Artifacts", "", f"All in `{config['output_directory']}/`: `global_feature_ranking.csv`, `classwise_feature_ranking.csv`, `explained_sample_predictions.csv`, `shap_values.npy` (float32), `expected_values.npy`, `figure_4_shap_importance_v2.png`, `shap_summary_*.png`, `run_metadata.json`, `checksums.json`.", ""]
    report_path.write_text("\n".join(lines), encoding="utf-8")

    checksums = {}
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            checksums[path.relative_to(output_dir).as_posix()] = sha256(path)
    checksums[report_path.relative_to(ROOT).as_posix()] = sha256(report_path)
    (output_dir / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    log("Done")
    print(json.dumps({"rows": len(sample), "top10": top10["original_input_feature"].tolist(), "comparisons": comparisons}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
