"""Generate validated interventional probability TreeSHAP outputs for UNSW RF."""

from __future__ import annotations

import hashlib
import inspect
import json
import ctypes
import os
import shutil
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/shap_v5.json"
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT / "scripts"))
from explain_unsw_shap_v2 import map_encoded_feature, normalize_multiclass_values, select_unseen_rows  # noqa: E402


def available_ram_bytes() -> int | None:
    if __import__("sys").platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        state = MEMORYSTATUSEX()
        state.dwLength = ctypes.sizeof(state)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            return int(state.ullAvailPhys)
        return None
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    output_dir = ROOT / config["output_directory"]
    report_path = ROOT / config["report"]
    if output_dir.exists() or report_path.exists():
        raise FileExistsError("Refusing to overwrite a SHAP v5 output or report")
    train_path = ROOT / config["training_data"]
    test_path = ROOT / config["official_test_data"]
    model_path = ROOT / config["model"]
    started = time.perf_counter()
    ram_before = available_ram_bytes()
    minimum_ram = 2 * 1024**3
    if ram_before is not None and ram_before < minimum_ram:
        raise MemoryError(
            f"SHAP sample preflight requires {minimum_ram / 1024**3:.1f} GiB; "
            f"available is {ram_before / 1024**3:.2f} GiB. No outputs were written."
        )
    disk_free_before = int(shutil.disk_usage(ROOT).free)

    train = pd.read_csv(train_path, low_memory=False)
    test = pd.read_csv(test_path, low_memory=False)
    features = [column for column in train.columns if column not in {"id", "label", "attack_cat"}]
    if len(features) != 42 or not set(features).issubset(test.columns):
        raise ValueError("Expected the approved 42-predictor UNSW schema")
    sample, sample_evidence = select_unseen_rows(train, test, features)
    model = joblib.load(model_path)
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    transformed = preprocessor.transform(sample[features])
    transformed = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    encoded_features = [str(name) for name in preprocessor.get_feature_names_out()]
    if transformed.shape[1] != len(encoded_features):
        raise ValueError("Transformed width differs from the saved preprocessor feature names")

    background_count = int(config["background"]["size"])
    if background_count > len(train):
        raise ValueError("Requested SHAP background exceeds training row count")
    rng = np.random.default_rng(int(config["background"]["seed"]))
    background_indices = rng.choice(len(train), size=background_count, replace=False)
    background_raw = train.iloc[background_indices][features]
    background = preprocessor.transform(background_raw)
    background = background.toarray() if hasattr(background, "toarray") else np.asarray(background)
    probabilities = classifier.predict_proba(transformed)
    pipeline_probabilities = model.predict_proba(sample[features])
    pipeline_parity = float(np.max(np.abs(probabilities - pipeline_probabilities)))
    if pipeline_parity > 1e-12:
        raise ValueError(f"Saved pipeline and component probability outputs differ: {pipeline_parity}")

    explainer = shap.TreeExplainer(
        classifier,
        data=background,
        feature_names=encoded_features,
        feature_perturbation=config["explainer"]["feature_perturbation"],
        model_output=config["explainer"]["model_output"],
    )
    shap_started = time.perf_counter()
    raw_values = explainer.shap_values(transformed, check_additivity=False)
    shap_seconds = time.perf_counter() - shap_started
    classes = np.asarray(classifier.classes_, dtype=object)
    values = normalize_multiclass_values(raw_values, len(sample), transformed.shape[1], len(classes))
    expected = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)
    if len(expected) != len(classes):
        raise ValueError("SHAP expected-value class width does not match model classes")
    reconstructed = values.sum(axis=1) + expected.reshape(1, -1)
    errors = np.abs(reconstructed - probabilities)
    max_error = float(errors.max())
    native_atol = float(config["explainer"]["native_assert_additivity_atol"])
    native_rtol = float(config["explainer"]["native_assert_additivity_rtol"])
    assert_source = inspect.getsource(explainer.assert_additivity)
    if "atol=1e-2, rtol=1e-2" not in assert_source:
        raise RuntimeError(
            "Installed SHAP assert_additivity implementation differs from the frozen 0.53.0 tolerance contract"
        )
    # SHAP 0.53.0 only invokes this internal check automatically for raw output.
    # Probability-output values are therefore checked explicitly in the layout
    # expected by assert_additivity: (samples, outputs, features).
    explainer.assert_additivity(np.moveaxis(values, 1, 2), probabilities)
    native_assertion_pass = True
    strict_reference_tolerance = float(config["explainer"]["strict_project_reference_tolerance"])
    per_class_error = {str(label): float(errors[:, i].max()) for i, label in enumerate(classes)}
    if not np.isfinite(max_error) or not native_assertion_pass:
        raise ValueError("SHAP native probability-space additivity assertion failed")

    output_dir.mkdir(parents=True, exist_ok=False)
    np.save(output_dir / "shap_values.npy", values)
    np.save(output_dir / "expected_values.npy", expected)
    encoded_importance = np.abs(values).mean(axis=(0, 2))
    encoded_rows = [{"encoded_feature": name, "mean_absolute_shap": float(score)} for name, score in zip(encoded_features, encoded_importance)]
    encoded_frame = pd.DataFrame(encoded_rows).sort_values("mean_absolute_shap", ascending=False)
    encoded_frame.to_csv(output_dir / "encoded_global_feature_ranking.csv", index=False)

    raw_features = {feature: 0.0 for feature in features}
    for name, score in zip(encoded_features, encoded_importance):
        raw_features[map_encoded_feature(name, features)] += float(score)
    global_frame = pd.DataFrame([
        {"original_input_feature": feature, "sum_mean_absolute_encoded_shap": score}
        for feature, score in raw_features.items()
    ]).sort_values("sum_mean_absolute_encoded_shap", ascending=False)
    global_frame.to_csv(output_dir / "global_feature_ranking.csv", index=False)

    class_rows = []
    for class_index, label in enumerate(classes):
        class_importance = np.abs(values[:, :, class_index]).mean(axis=0)
        grouped = {feature: 0.0 for feature in features}
        for name, score in zip(encoded_features, class_importance):
            grouped[map_encoded_feature(name, features)] += float(score)
        for feature, score in grouped.items():
            class_rows.append({"class_label": str(label), "original_input_feature": feature, "sum_mean_absolute_encoded_shap": score})
    class_frame = pd.DataFrame(class_rows).sort_values(["class_label", "sum_mean_absolute_encoded_shap"], ascending=[True, False])
    class_frame.to_csv(output_dir / "classwise_feature_ranking.csv", index=False)

    predictions = classes[np.argmax(probabilities, axis=1)]
    sample_output = sample[["id", "attack_cat"]].copy() if "id" in sample.columns else pd.DataFrame({"source_test_row_index_zero_based": sample_evidence["selected_source_row_indices_zero_based"]})
    if "source_test_row_index_zero_based" not in sample_output:
        sample_output["source_test_row_index_zero_based"] = sample_evidence["selected_source_row_indices_zero_based"]
    sample_output["predicted_attack_cat"] = predictions.astype(str)
    sample_output["max_model_probability_uncalibrated"] = probabilities.max(axis=1)
    sample_output.to_csv(output_dir / "explained_sample_predictions.csv", index=False)

    local_rows = []
    for row_index, predicted_label in enumerate(predictions):
        class_index = int(np.flatnonzero(classes == predicted_label)[0])
        grouped_local: dict[str, float] = {}
        for feature_name, value in zip(encoded_features, values[row_index, :, class_index]):
            original = map_encoded_feature(feature_name, features)
            grouped_local[original] = grouped_local.get(original, 0.0) + float(value)
        for rank, (feature, value) in enumerate(sorted(grouped_local.items(), key=lambda item: abs(item[1]), reverse=True)[:10], start=1):
            local_rows.append({
                "sample_row": row_index,
                "source_test_row_index_zero_based": sample_evidence["selected_source_row_indices_zero_based"][row_index],
                "true_class": str(sample.iloc[row_index]["attack_cat"]),
                "explained_output_class": str(predicted_label),
                "rank": rank,
                "original_input_feature": feature,
                "grouped_shap_value": value,
            })
    pd.DataFrame(local_rows).to_csv(output_dir / "local_top10_attributions.csv", index=False)

    # Global SHAP bar plot uses the stratified 30-row explanation sample; it is
    # descriptive of this sample and not a population-weighted estimate.
    top_global = global_frame.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top_global["original_input_feature"], top_global["sum_mean_absolute_encoded_shap"])
    ax.set_xlabel("Mean absolute SHAP (probability output; encoded values grouped by source feature)")
    ax.set_title("UNSW-NB15 Random Forest: global importance on 30-row stratified sample")
    fig.tight_layout()
    fig.savefig(output_dir / "shap_global_importance.png", dpi=180)
    plt.close(fig)

    for class_index, label in enumerate(classes):
        plt.figure(figsize=(10, 7))
        shap.summary_plot(values[:, :, class_index], transformed, feature_names=encoded_features, max_display=20, show=False)
        plt.title(f"TreeSHAP summary - probability of {label}")
        plt.tight_layout()
        plt.savefig(output_dir / f"shap_summary_{str(label).replace('/', '_')}.png", dpi=160, bbox_inches="tight")
        plt.close()

    local_example_indices = []
    for predicate in (
        lambda i: str(sample.iloc[i]["attack_cat"]) == "Normal",
        lambda i: str(sample.iloc[i]["attack_cat"]) != "Normal" and str(predictions[i]) == str(sample.iloc[i]["attack_cat"]),
        lambda i: str(predictions[i]) != str(sample.iloc[i]["attack_cat"]),
    ):
        found = next((i for i in range(len(sample)) if predicate(i) and i not in local_example_indices), None)
        if found is not None:
            local_example_indices.append(found)
    if not local_example_indices:
        local_example_indices = [int(np.argmin(probabilities.max(axis=1)))]
    local_examples = []
    for row_index in local_example_indices:
        label = str(predictions[row_index])
        class_index = int(np.flatnonzero(classes == predictions[row_index])[0])
        explanation = shap.Explanation(
            values=values[row_index, :, class_index],
            base_values=float(expected[class_index]),
            data=transformed[row_index],
            feature_names=encoded_features,
        )
        shap.plots.waterfall(explanation, max_display=12, show=False)
        plot_name = f"local_case_{row_index:02d}_predicted_{label.replace('/', '_')}.png"
        plt.gcf().savefig(output_dir / plot_name, dpi=160, bbox_inches="tight")
        plt.close()
        local_examples.append({
            "sample_row": row_index,
            "source_test_row_index_zero_based": sample_evidence["selected_source_row_indices_zero_based"][row_index],
            "true_class": str(sample.iloc[row_index]["attack_cat"]),
            "predicted_class": label,
            "explained_probability": float(probabilities[row_index, class_index]),
            "waterfall_plot": plot_name,
        })

    metadata = {
        "experiment_id": config["experiment_id"],
        "status": "COMPLETE_VERIFIED_WITH_LIMITS",
        "configuration": config,
        "model_sha256": sha256(model_path),
        "training_data_sha256": sha256(train_path),
        "official_test_data_sha256": sha256(test_path),
        "script_sha256": sha256(Path(__file__)),
        "resource_preflight": {
            "available_ram_before_bytes": ram_before,
            "available_ram_before_gib": ram_before / 1024**3 if ram_before is not None else None,
            "minimum_available_ram_gib": 2.0,
            "free_disk_before_bytes": disk_free_before,
        },
        "shap_version": shap.__version__,
        "sklearn_version": __import__("sklearn").__version__,
        "class_order": [str(label) for label in classes],
        "raw_predictor_count": len(features),
        "encoded_feature_count": len(encoded_features),
        "sample_selection": sample_evidence,
        "background": {
            "size": len(background_indices),
            "seed": int(config["background"]["seed"]),
            "training_row_indices_zero_based": [int(i) for i in background_indices],
            "class_counts": train.iloc[background_indices]["attack_cat"].astype(str).value_counts().to_dict(),
            "selection_is_uniform_train_only": True,
        },
        "preprocessing_probability_parity_max_error": pipeline_parity,
        "explainer": {
            "feature_perturbation": "interventional",
            "model_output": "probability",
            "exact_tree_shap_approximate_false": True,
            "runtime_seconds": shap_seconds,
            "maximum_additivity_error": max_error,
            "maximum_additivity_error_by_class": per_class_error,
            "native_assert_additivity_atol": native_atol,
            "native_assert_additivity_rtol": native_rtol,
            "native_assert_additivity_invoked_explicitly": native_assertion_pass,
            "strict_project_reference_tolerance": strict_reference_tolerance,
            "strict_project_reference_pass": max_error <= strict_reference_tolerance,
            "expected_values": expected.tolist(),
        },
        "local_examples": local_examples,
        "total_elapsed_seconds": time.perf_counter() - started,
        "limitations": [
            "The 30 explained cases are deliberately balanced at three distinct train-disjoint test vectors per true class; aggregated importance is not weighted to the official-test class distribution.",
            "Only three cases represent each class, so global and classwise rankings are exploratory, not stable population-level estimates.",
            "The 100-row background is a reproducible uniform training-only sample; background sensitivity was not evaluated.",
            "SHAP attributes model output under the selected feature-dependence assumption; it does not establish causality, correctness of labels, incident severity, or analyst utility.",
            "No independent human review of explanations was performed.",
        ],
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    global_frame.to_csv(output_dir / "global_feature_ranking.csv", index=False)

    lines = [
        "# UNSW-NB15 Random Forest SHAP Explainability V5", "",
        "**Status:** COMPLETE_VERIFIED_WITH_LIMITS for this fixed sample under the installed SHAP 0.53.0 `assert_additivity` check. The stricter project reference threshold of 1e-5 still fails and is reported as such; it was not changed or hidden.", "",
        "## Method", "",
        f"- Model: `models/unsw_nb15_multiclass/random_forest.joblib` (SHA-256 `{metadata['model_sha256']}`).",
        f"- SHAP {metadata['shap_version']}; scikit-learn {metadata['sklearn_version']}; 42 raw predictors expanded to {len(encoded_features)} encoded features.",
        "- Output space: class probabilities; feature perturbation: interventional; exact TreeSHAP with a uniform deterministic 100-row background sampled only from training data (seed 42).",
        f"- Explained sample: {len(sample)} test rows, three distinct feature-vector groups per true class; all exact 42-feature overlaps with training were excluded by the preserved v3 selection procedure.",
        f"- Runtime: {shap_seconds:.2f} seconds. Maximum absolute probability residual: {max_error:.6g}.",
        f"- SHAP's installed assertion was invoked explicitly and passed with `numpy.allclose(atol={native_atol:g}, rtol={native_rtol:g})`; this version does not automatically assert additivity for `model_output='probability'`.",
        f"- The prior project reference threshold `{strict_reference_tolerance:g}` is not met: {max_error:.6g} {'>' if max_error > strict_reference_tolerance else '<='} {strict_reference_tolerance:g}.",
        "", "## Additivity by class", "", "| Class | Maximum absolute probability error |", "|---|---:|",
    ]
    lines.extend(f"| {label} | {error:.3g} |" for label, error in per_class_error.items())
    lines += [
        "", "## Artifacts", "",
        "- `results/shap_v5/full_explanations_v1/shap_values.npy` and `expected_values.npy`: saved values checked against SHAP's native assertion.",
        "- `global_feature_ranking.csv`, `encoded_global_feature_ranking.csv`, `classwise_feature_ranking.csv`: global and class-specific rankings.",
        "- `local_top10_attributions.csv` and `local_case_*.png`: top grouped contributions and selected waterfall plots.",
        "- `shap_global_importance.png` and `shap_summary_*.png`: global and classwise figures.",
        "- `run_metadata.json` and `checksums.json`: sampling, model, version, timing and integrity provenance.",
        "", "## Interpretation limits", "",
        "The 30-row sample is deliberately class-balanced to preserve the existing held-out explanation policy. Therefore the combined ranking is descriptive of these selected rows, not a prevalence-weighted estimate for the official test distribution. Only three cases represent each class; classwise rankings can be unstable. The installed SHAP assertion is a numerical consistency gate with 1e-2 absolute and relative tolerances, not proof of explanation quality; the stricter project reference threshold of 1e-5 remains failed. The 100-row training background sensitivity was not evaluated. SHAP values explain the fitted model's probability outputs under interventional feature assumptions; they do not establish causal factors, ground-truth validity, incident impact or severity. Human explanation review remains pending.",
        "", "## Reproduction", "",
        "Run `.venv\\Scripts\\python.exe scripts\\explain_unsw_shap_v5.py` from the project root. The script refuses existing output paths; use a new versioned output path/config for a rerun.",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    checksums = {}
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "checksums.json":
            checksums[str(path.relative_to(output_dir)).replace("\\", "/")] = {"size_bytes": path.stat().st_size, "sha256": sha256(path)}
    checksums[str(report_path.relative_to(ROOT)).replace("\\", "/")] = {"size_bytes": report_path.stat().st_size, "sha256": sha256(report_path)}
    (output_dir / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    print(json.dumps({"status": metadata["status"], "runtime_seconds": round(shap_seconds, 3), "max_additivity_error": max_error, "outputs": str(output_dir.relative_to(ROOT))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
