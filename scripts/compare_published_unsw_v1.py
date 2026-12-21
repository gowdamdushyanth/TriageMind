"""TriageMind's UNSW-NB15 results next to published ones (20 Dec 2026).

Only ten-class results on the official files (175,341 training and 82,332 test flows) are put in the table, because other
splits are easier: the classes and repeated flows are then spread over training and test. The published numbers were read
from the papers' own tables, named in each entry. Macro-F1 is worked out from the per-class F1 scores or the confusion
matrix when the paper does not give it.

Usage: python scripts/compare_published_unsw_v1.py    -> results/published_comparison_v1/summary.json and table.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/published_comparison_v1"
CLASSES = ["Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Normal", "Reconnaissance", "Shellcode", "Worms"]
SUPPORT = np.array([677, 583, 4089, 11132, 6062, 18871, 37000, 3496, 378, 44])

PAPERS = {
    "divekar2018": {"cite": "Divekar et al. (2018)", "title": "Benchmarking datasets for anomaly-based network intrusion detection: KDD CUP 99 alternatives",
                    "url": "https://arxiv.org/abs/1811.05372"},
    "kasongo2020": {"cite": "Kasongo and Sun (2020)", "title": "Performance analysis of intrusion detection systems using a feature selection method on the UNSW-NB15 dataset",
                    "url": "https://doi.org/10.1186/s40537-020-00379-6"},
    "zoghi2022": {"cite": "Zoghi and Serpen (2022)", "title": "Ensemble classifier design tuned to dataset characteristics for network intrusion detection",
                  "url": "https://arxiv.org/abs/2205.06177"},
}
# Per-class F1 in percent, in the order of CLASSES, with the weighted F1 the paper prints (its tables V and VI).
DIVEKAR = {
    "Decision tree": ([5, 5, 19, 64, 35, 98, 82, 85, 46, 56], 76, "Table V"),
    "Random Forest": ([0, 7, 14, 70, 38, 98, 84, 86, 45, 25], 77, "Table V"),
    "Random Forest + SMOTE": ([13, 7, 21, 71, 39, 98, 84, 87, 41, 65], 78, "Table VI"),
}
# Test accuracy and F1 in percent (its tables 6 and 7). Its F1 is not called weighted, but its recall equals its accuracy,
# which is how a weighted average behaves. It trained on 75% of the official training file.
KASONGO = {"Decision tree, 42 fields": (66.03, 51.12, "Table 6"), "Neural network, 42 fields": (75.62, 76.58, "Table 6"),
           "Neural network, 19 fields (its best)": (77.51, 77.28, "Table 7")}
# Confusion matrix, true classes in rows, both in the order of CLASSES.
ZOGHI = {
    "Balanced bagging + XGBoost + Hellinger forest": ("Table 11", [
        [327, 193, 4, 1, 18, 0, 130, 0, 4, 0], [298, 154, 8, 8, 23, 0, 76, 1, 15, 0], [1477, 737, 775, 435, 221, 0, 228, 45, 164, 7],
        [1322, 1583, 51, 6197, 257, 0, 667, 490, 420, 145], [651, 386, 8, 14, 1837, 0, 2604, 7, 540, 15],
        [15, 30, 37, 390, 99, 18145, 63, 7, 72, 13], [842, 1, 3, 28, 1427, 0, 34545, 0, 154, 0],
        [97, 210, 0, 35, 14, 0, 31, 2967, 128, 14], [11, 0, 0, 0, 7, 0, 9, 3, 347, 1], [0, 0, 0, 1, 0, 0, 1, 0, 3, 39]]),
    "The same with its two overlap rules (its best)": ("Table 12", [
        [327, 193, 4, 1, 18, 0, 130, 0, 4, 0], [126, 405, 0, 0, 13, 0, 39, 0, 0, 0], [1604, 625, 1110, 228, 92, 0, 178, 59, 164, 29],
        [779, 830, 39, 8511, 57, 0, 338, 221, 213, 144], [482, 491, 4, 34, 4380, 0, 0, 10, 646, 15],
        [15, 30, 37, 390, 99, 18145, 63, 7, 72, 13], [200, 0, 0, 0, 668, 0, 35978, 0, 154, 0],
        [103, 207, 0, 35, 14, 0, 31, 2967, 126, 13], [0, 0, 0, 0, 7, 0, 9, 3, 358, 1], [0, 0, 0, 1, 0, 0, 2, 0, 5, 36]]),
}
NOT_COMPARED = [
    {"paper": "Mezher et al. (2026), doi.org/10.18280/ijsse.160714", "result": "XGBoost, accuracy 0.834, macro-F1 0.592",
     "why": "both official files were pooled and split again at random (80/20); the paper itself says it should not be compared with the official split"},
    {"paper": "Yin et al. (2023), IGRF-RFE, arXiv:2203.16365", "result": "neural network, accuracy 0.842, weighted F1 0.829",
     "why": "the four smallest classes were removed"},
]


def scores(matrix: np.ndarray) -> dict[str, float]:
    matrix = np.asarray(matrix, float)
    true, predicted, right = matrix.sum(1), matrix.sum(0), matrix.diagonal()
    f1 = 2 * right / (true + predicted)
    return {"accuracy": right.sum() / matrix.sum(), "macro_f1": f1.mean(), "weighted_f1": (f1 * true).sum() / true.sum(),
            "balanced_accuracy": (right / true).mean()}


def published() -> list[dict]:
    rows = []
    for model, (f1, weighted, where) in DIVEKAR.items():
        worked_out = float(np.dot(f1, SUPPORT) / SUPPORT.sum())
        if abs(worked_out - weighted) > 1.5:  # both are rounded; a larger gap would mean a misread table
            raise ValueError(f"{model}: per-class scores give weighted F1 {worked_out:.1f}, the paper prints {weighted}")
        rows.append({"source": "divekar2018", "model": model, "macro_f1": float(np.mean(f1)) / 100, "weighted_f1": weighted / 100,
                     "read_from": f"{where}; macro-F1 worked out from its rounded per-class scores"})
    for model, (accuracy, f1, where) in KASONGO.items():
        rows.append({"source": "kasongo2020", "model": model, "accuracy": accuracy / 100, "weighted_f1": f1 / 100, "read_from": where})
    for model, (where, matrix) in ZOGHI.items():
        if np.abs(np.sum(matrix, axis=1) - SUPPORT).max() > 10:
            raise ValueError(f"{model}: row totals do not match the official test file")
        rows.append({"source": "zoghi2022", "model": model, **scores(np.array(matrix)), "read_from": f"{where}; scores worked out from its confusion matrix"})
    return rows


def ours() -> list[dict]:
    load = lambda path: json.loads((ROOT / path).read_text(encoding="utf-8"))  # noqa: E731
    app = load("results/app_classifier_official_test_v1/run_20261213_171839/summary.json")["all_rows"]
    baselines = {r["model"]: r for r in load("results/unsw_nb15_multiclass/multiclass_metrics.json")["final_results_official_test_split"]}
    boosting = pd.read_csv(ROOT / "results/unsw_model_comparison_v1/test_metrics.csv").set_index("model").loc["hist_gradient_boosting"]
    pick = lambda m: {k: float(m[k]) for k in ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy")}  # noqa: E731
    tree = baselines["decision_tree"]
    xgboost = load("results/unsw_xgboost_v1/summary.json")["official_test"]
    now = load("results/app_classifier_v5/summary.json")["models"]["app"]["all_flows"]
    return [
        {"source": "ours", "model": "Two Random Forests + XGBoost, averaged (the app)", **pick(now), "read_from": "results/app_classifier_v5"},
        {"source": "ours", "model": "Random Forest, calibrated (the app before)", **pick(app["app_calibrated_rf"]), "read_from": "results/app_classifier_official_test_v1"},
        {"source": "ours", "model": "Random Forest, tuned for macro-F1", **pick(app["v2_selected"]), "read_from": "results/unsw_classifier_selection_v2"},
        {"source": "ours", "model": "Histogram gradient boosting", **pick(boosting.rename({"f1_macro": "macro_f1", "f1_weighted": "weighted_f1"})), "read_from": "results/unsw_model_comparison_v1"},
        {"source": "ours", "model": "XGBoost", **pick(xgboost), "read_from": "results/unsw_xgboost_v1"},
        {"source": "ours", "model": "Decision tree", **pick({**tree, "macro_f1": tree["f1_macro"], "weighted_f1": tree["f1_weighted"]}), "read_from": "results/unsw_nb15_multiclass"},
    ]


def main() -> None:
    rows = ours() + published()
    pooled = json.loads((ROOT / "results/unsw_pooled_split_v1/summary.json").read_text(encoding="utf-8"))["mean"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({
        "experiment": "published_comparison_v1", "design": __doc__, "test_flows": int(SUPPORT.sum()), "papers": PAPERS, "rows": rows,
        "published_but_not_comparable": NOT_COMPARED,
        "our_model_on_the_random_split": {"paper_with_that_split": NOT_COMPARED[0]["paper"], "its_result": NOT_COMPARED[0]["result"],
                                          **{k: pooled["all"][k]["mean"] for k in ("accuracy", "macro_f1")},
                                          "without_flows_that_have_a_copy_in_training": {k: pooled["without_copies"][k]["mean"] for k in ("accuracy", "macro_f1")},
                                          "read_from": "results/unsw_pooled_split_v1"}}, indent=2), encoding="utf-8")
    frame = pd.DataFrame(rows)
    frame.insert(0, "study", frame["source"].map(lambda s: "TriageMind" if s == "ours" else PAPERS[s]["cite"]))
    frame.drop(columns="source").to_csv(OUT / "table.csv", index=False)
    print(frame.drop(columns=["source", "read_from"]).round(3).to_string())


if __name__ == "__main__":
    main()
