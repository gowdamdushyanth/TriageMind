"""Analysis logic for the flow severity and ATT&CK relevance human studies.

All functions refuse incomplete annotation files instead of scoring partial or
blank data. Weight/threshold fitting uses a seeded development half of the
adjudicated cases and evaluates the held-out half exactly once.
"""

from __future__ import annotations

import csv
import io
import itertools
import random
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from src.evaluation.agreement import SEVERITY_ORDER, bootstrap_kappa_ci, cohen_kappa, percent_agreement, severity_metrics
from src.retrieval.ranking import multi_relevant_metrics
from src.risk.risk_model import severity_band

SUFFICIENCY = {"SUFFICIENT", "INSUFFICIENT"}
SEVERITY_CANON = {label.upper(): label for label in SEVERITY_ORDER}


class IncompleteAnnotationError(ValueError):
    pass


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV form; accepts UTF-8 with or without a byte-order mark, and falls back to Windows-1252
    (the encoding Excel may use when a reviewer saves the file)."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    return list(csv.DictReader(io.StringIO(text, newline="")))


SEVERITY_FACTORS = {"attack_confidence", "exploitation", "impact", "persistence", "abnormality", "service"}
CONFIDENCE_LEVELS = {"LOW", "MODERATE", "HIGH"}


def check_severity_form(rows: list[dict[str, str]], expected_cases: Sequence[str]) -> dict[str, list[str]]:
    """List problems in a returned severity form without changing it.

    errors: anything that stops scoring (wrong or missing cases, blank reviewer ID, invalid
    sufficiency, missing or invalid severity). warnings: answers the v2 form asks for but scoring
    does not use (confidence, main factor, rationale) and contradictory entries.
    """
    errors, warnings = [], []
    if not rows:
        return {"errors": ["the file has no rows"], "warnings": []}
    for column in ("case_id", "reviewer_id", "evidence_sufficiency", "severity"):
        if column not in rows[0]:
            errors.append(f"missing column '{column}'")
    if errors:
        return {"errors": errors, "warnings": warnings}
    seen, reviewers = [], set()
    for line, row in enumerate(rows, start=2):
        case = (row.get("case_id") or "").strip()
        seen.append(case)
        where = f"line {line} ({case or 'no case_id'})"
        reviewer = (row.get("reviewer_id") or "").strip()
        sufficiency = (row.get("evidence_sufficiency") or "").strip().upper()
        severity_text = (row.get("severity") or "").strip()
        if reviewer:
            reviewers.add(reviewer)
        else:
            errors.append(f"{where}: reviewer_id is blank")
        if sufficiency not in SUFFICIENCY:
            errors.append(f"{where}: evidence_sufficiency must be SUFFICIENT or INSUFFICIENT, found '{sufficiency}'")
        if sufficiency == "SUFFICIENT" and SEVERITY_CANON.get(severity_text.upper()) is None:
            errors.append(f"{where}: severity must be one of {', '.join(SEVERITY_ORDER)}, found '{severity_text}'")
        if sufficiency == "INSUFFICIENT" and severity_text:
            warnings.append(f"{where}: severity '{severity_text}' given although the evidence was marked INSUFFICIENT (it will be ignored)")
        if "rater_confidence" in row and (row.get("rater_confidence") or "").strip().upper() not in CONFIDENCE_LEVELS:
            warnings.append(f"{where}: rater_confidence is blank or not LOW/MODERATE/HIGH")
        if "main_factor" in row and sufficiency == "SUFFICIENT" and (row.get("main_factor") or "").strip() not in SEVERITY_FACTORS:
            warnings.append(f"{where}: main_factor is blank or not one of the six rubric questions")
        if "rationale" in row and not (row.get("rationale") or "").strip():
            warnings.append(f"{where}: rationale is blank")
    duplicates = sorted({c for c in seen if seen.count(c) > 1})
    if duplicates:
        errors.append(f"duplicate case_id: {duplicates[:5]}")
    expected = set(expected_cases)
    missing, unknown = sorted(expected - set(seen)), sorted(set(seen) - expected)
    if missing:
        errors.append(f"{len(missing)} expected case(s) missing, e.g. {missing[:3]}")
    if unknown:
        errors.append(f"{len(unknown)} case_id(s) not in this phase, e.g. {unknown[:3]}")
    if len(reviewers) > 1:
        errors.append(f"more than one reviewer_id in one file: {sorted(reviewers)}")
    return {"errors": errors, "warnings": warnings}


def parse_severity_form(rows: list[dict[str, str]], name: str) -> dict[str, dict[str, str]]:
    parsed, missing = {}, []
    for row in rows:
        case = row["case_id"].strip()
        sufficiency = row.get("evidence_sufficiency", "").strip().upper()
        severity = SEVERITY_CANON.get(row.get("severity", "").strip().upper())
        reviewer = row.get("reviewer_id", "").strip()
        if not reviewer or sufficiency not in SUFFICIENCY or (sufficiency == "SUFFICIENT" and severity is None):
            missing.append(case)
            continue
        parsed[case] = {"sufficiency": sufficiency, "severity": severity, "reviewer_id": reviewer}
    if missing:
        raise IncompleteAnnotationError(f"{name}: {len(missing)} of {len(rows)} cases incomplete (e.g. {missing[:3]})")
    return parsed


def severity_agreement(r1: dict, r2: dict) -> tuple[dict, list[dict]]:
    if set(r1) != set(r2):
        raise ValueError("Reviewer forms cover different cases.")
    if {v["reviewer_id"] for v in r1.values()} & {v["reviewer_id"] for v in r2.values()}:
        raise ValueError("The same reviewer ID appears in both forms; raters must be independent.")
    cases = sorted(r1)
    suff1, suff2 = [r1[c]["sufficiency"] for c in cases], [r2[c]["sufficiency"] for c in cases]
    both = [c for c in cases if r1[c]["sufficiency"] == r2[c]["sufficiency"] == "SUFFICIENT"]
    a, b = [r1[c]["severity"] for c in both], [r2[c]["severity"] for c in both]
    summary = {
        "cases": len(cases),
        "sufficiency_agreement": percent_agreement(suff1, suff2),
        "sufficiency_kappa": cohen_kappa(suff1, suff2, ("SUFFICIENT", "INSUFFICIENT")),
        "both_sufficient": len(both),
    }
    if both:
        summary.update({
            "severity_percent_agreement": percent_agreement(a, b),
            "severity_kappa": cohen_kappa(a, b),
            "severity_kappa_ci95": bootstrap_kappa_ci(a, b),
            "severity_quadratic_weighted_kappa": cohen_kappa(a, b, weights="quadratic"),
            "severity_quadratic_weighted_kappa_ci95": bootstrap_kappa_ci(a, b, weights="quadratic"),
        })
    queue = [{"case_id": c, "reviewer_1": f"{r1[c]['sufficiency']}/{r1[c]['severity']}",
              "reviewer_2": f"{r2[c]['sufficiency']}/{r2[c]['severity']}"}
             for c in cases if (r1[c]["sufficiency"], r1[c]["severity"]) != (r2[c]["sufficiency"], r2[c]["severity"])]
    return summary, queue


def final_labels(r1: dict, r2: dict, adjudication_rows: list[dict[str, str]]) -> dict[str, str | None]:
    """Agreed label, else adjudicated label. INSUFFICIENT -> None (excluded from severity metrics)."""
    adjudicated = {row["case_id"].strip(): row for row in adjudication_rows}
    labels, missing = {}, []
    for case in sorted(r1):
        first, second = (r1[case]["sufficiency"], r1[case]["severity"]), (r2[case]["sufficiency"], r2[case]["severity"])
        if first == second:
            labels[case] = first[1] if first[0] == "SUFFICIENT" else None
            continue
        row = adjudicated.get(case, {})
        sufficiency = row.get("final_sufficiency", "").strip().upper()
        severity = SEVERITY_CANON.get(row.get("final_severity", "").strip().upper())
        if not row.get("adjudicator_id", "").strip() or sufficiency not in SUFFICIENCY or (sufficiency == "SUFFICIENT" and severity is None):
            missing.append(case)
            continue
        labels[case] = severity if sufficiency == "SUFFICIENT" else None
    if missing:
        raise IncompleteAnnotationError(f"Adjudication incomplete for {len(missing)} disagreement case(s), e.g. {missing[:3]}")
    return labels


def split_dev_test(labels: dict[str, str], seed: int = 20261211) -> tuple[list[str], list[str]]:
    """Stratified 50/50 split of labelled cases (by final severity)."""
    rng = random.Random(seed)
    dev, test = [], []
    for label in SEVERITY_ORDER:
        cases = sorted(c for c, v in labels.items() if v == label)
        rng.shuffle(cases)
        half = len(cases) // 2
        dev += cases[:half]
        test += cases[half:]
    return sorted(dev), sorted(test)


def _macro_f1(truth, predicted) -> float:
    return severity_metrics(truth, predicted)["macro_f1_over_present_classes"] or 0.0


def fit_weights_and_thresholds(components: dict[str, Sequence[float]], truth: dict[str, str], cases: list[str],
                               step: float = 0.05) -> dict:
    """Grid search on the development cases only: weights on the simplex, then increasing thresholds."""
    names = ("P_A", "C_A", "E_X", "I_P", "T_I")
    matrix = np.asarray([components[c] for c in cases], dtype=float)
    y = [truth[c] for c in cases]
    units = int(round(1 / step))
    best = None
    for combo in itertools.product(range(units + 1), repeat=4):
        if sum(combo) > units:
            continue
        weights = np.asarray([*combo, units - sum(combo)], dtype=float) / units
        scores = matrix @ weights
        f1 = _macro_f1(y, [severity_band(s) for s in scores])
        if best is None or f1 > best[0] + 1e-12:
            best = (f1, weights)
    weights = best[1]
    scores = matrix @ weights
    grid = np.round(np.arange(step, 1.0, step), 10)
    best_t = (_macro_f1(y, [severity_band(s) for s in scores]), (0.25, 0.50, 0.75))
    for t in itertools.combinations(grid, 3):
        f1 = _macro_f1(y, [severity_band(s, t) for s in scores])
        if f1 > best_t[0] + 1e-12:
            best_t = (f1, tuple(float(v) for v in t))
    return {"weights": dict(zip(names, weights.tolist())), "thresholds": list(best_t[1]),
            "development_macro_f1": best_t[0], "development_cases": len(cases), "grid_step": step}


def _macro_f1_many(bands: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Macro-F1 over the classes present in ``y`` for every row of ``bands`` (same rule as severity_metrics)."""
    scores = []
    for k in np.unique(y):
        predicted_k = bands == k
        tp = (predicted_k & (y == k)).sum(axis=1)
        n_pred = predicted_k.sum(axis=1)
        precision = np.divide(tp, n_pred, out=np.zeros(len(bands)), where=n_pred > 0)
        recall = tp / (y == k).sum()
        total = precision + recall
        scores.append(np.divide(2 * precision * recall, total, out=np.zeros(len(bands)), where=total > 0))
    return np.mean(scores, axis=0)


def _balanced_accuracy_many(bands: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean per-class recall over the classes present in ``y``, for every row of ``bands``."""
    return np.mean([(bands[:, y == k] == k).mean(axis=1) for k in np.unique(y)], axis=0)


JOINT_OBJECTIVES = {"macro_f1": _macro_f1_many, "balanced_accuracy": _balanced_accuracy_many}


def fit_weights_and_thresholds_joint(components: dict[str, Sequence[float]], truth: dict[str, str], cases: list[str],
                                     weight_step: float = 0.1, threshold_step: float = 0.05,
                                     objective: str = "macro_f1") -> dict:
    """Joint grid search on the development cases only.

    Every weight vector on the simplex (step ``weight_step``) is tried with every strictly increasing
    threshold triple (step ``threshold_step``); the pair with the best development ``objective`` wins
    (first found on ties). ``macro_f1`` is the synopsis metric; ``balanced_accuracy`` (mean per-class
    recall) gives the rare High class the same weight as Low and Medium without counting precision.
    ``fit_weights_and_thresholds`` instead chose the weights while holding the initial thresholds
    0.25/0.50/0.75 fixed, so its weights compensate for those thresholds.
    """
    if objective not in JOINT_OBJECTIVES:
        raise ValueError(f"objective must be one of {sorted(JOINT_OBJECTIVES)}")
    score_many = JOINT_OBJECTIVES[objective]
    names = ("P_A", "C_A", "E_X", "I_P", "T_I")
    matrix = np.asarray([components[c] for c in cases], dtype=float)
    y = np.asarray([SEVERITY_ORDER.index(truth[c]) for c in cases])
    grid = np.round(np.arange(threshold_step, 1.0, threshold_step), 10)
    triples = np.asarray(list(itertools.combinations(grid, 3)), dtype=float)
    units = int(round(1 / weight_step))
    best_f1, best_w, best_t = -1.0, None, None
    for combo in itertools.product(range(units + 1), repeat=4):
        if sum(combo) > units:
            continue
        weights = np.asarray([*combo, units - sum(combo)], dtype=float) / units
        scores = matrix @ weights
        bands = (scores[None, :, None] >= triples[:, None, :]).sum(axis=2)
        value = score_many(bands, y)
        j = int(np.argmax(value))
        if value[j] > best_f1 + 1e-12:
            best_f1, best_w, best_t = float(value[j]), weights, triples[j]
    chosen = ((matrix @ best_w)[None, :, None] >= best_t[None, None, :]).sum(axis=2)
    return {"weights": dict(zip(names, best_w.tolist())), "thresholds": [float(v) for v in best_t],
            "development_macro_f1": float(_macro_f1_many(chosen, y)[0]), "objective": objective,
            "development_objective": best_f1, "development_cases": len(cases),
            "weight_step": weight_step, "threshold_step": threshold_step, "search": "joint"}


def evaluate_severity_model(components: dict[str, Sequence[float]], truth: dict[str, str], cases: list[str],
                            weights: dict[str, float], thresholds: Sequence[float]) -> dict:
    names = ("P_A", "C_A", "E_X", "I_P", "T_I")
    w = np.asarray([weights[n] for n in names])
    predicted = [severity_band(float(np.dot(components[c], w)), tuple(thresholds)) for c in cases]
    return severity_metrics([truth[c] for c in cases], predicted)


# ---------------------------------------------------------------- relevance
def parse_relevance_form(rows: list[dict[str, str]], name: str) -> dict[tuple[str, str], int]:
    parsed, missing = {}, []
    for row in rows:
        value = row.get("relevance", "").strip()
        if not row.get("reviewer_id", "").strip() or value not in {"0", "1", "2"}:
            missing.append(row["item_id"])
            continue
        parsed[(row["case_id"].strip(), row["technique_id"].strip())] = int(value)
    if missing:
        raise IncompleteAnnotationError(f"{name}: {len(missing)} of {len(rows)} items incomplete")
    return parsed


def relevance_study(r1: dict, r2: dict, condition_rows: list[dict[str, str]]) -> dict:
    if set(r1) != set(r2):
        raise ValueError("Relevance forms cover different items.")
    keys = sorted(r1)
    a, b = [str(r1[k]) for k in keys], [str(r2[k]) for k in keys]
    summary = {"items": len(keys), "percent_agreement": percent_agreement(a, b),
               "kappa": cohen_kappa(a, b, ("0", "1", "2")),
               "quadratic_weighted_kappa": cohen_kappa(a, b, ("0", "1", "2"), "quadratic"),
               "rating_counts": {"reviewer_1": {v: a.count(v) for v in "012"}, "reviewer_2": {v: b.count(v) for v in "012"}},
               "relevant_items": {"strict_both_raters_ge_1": sum(r1[k] >= 1 and r2[k] >= 1 for k in keys),
                                  "lenient_either_rater_ge_1": sum(r1[k] >= 1 or r2[k] >= 1 for k in keys)}}
    summary["paired_reciprocal_rank_tests"] = {}
    for rule, relevant_if in (("strict_both_raters_ge_1", lambda x, y: x >= 1 and y >= 1),
                              ("lenient_either_rater_ge_1", lambda x, y: x >= 1 or y >= 1)):
        summary[rule] = _ranking_metrics_per_condition(keys, lambda k: relevant_if(r1[k], r2[k]), condition_rows)
        summary["paired_reciprocal_rank_tests"][rule] = _paired_condition_tests(
            keys, lambda k: relevant_if(r1[k], r2[k]), condition_rows)
    return summary


def relevance_study_single_rater(ratings: dict, condition_rows: list[dict[str, str]]) -> dict:
    """Ranking metrics from ONE rater's judgements. Inter-rater agreement cannot be measured and is not reported."""
    keys = sorted(ratings)
    summary = {"items": len(keys), "raters": 1, "agreement": "not measured: single rater",
               "rating_counts": {v: sum(ratings[k] == int(v) for k in keys) for v in "012"}}
    summary["paired_reciprocal_rank_tests"] = {}
    for rule, relevant_if in (("rater_ge_1", lambda x: x >= 1), ("rater_eq_2", lambda x: x == 2)):
        summary[rule] = _ranking_metrics_per_condition(keys, lambda k: relevant_if(ratings[k]), condition_rows)
        summary["paired_reciprocal_rank_tests"][rule] = _paired_condition_tests(
            keys, lambda k: relevant_if(ratings[k]), condition_rows)
    return summary


def _rankings_and_relevant(keys: list, is_relevant: Callable, condition_rows: list[dict[str, str]]):
    rankings: dict[str, dict[str, list[str]]] = {}
    for row in condition_rows:
        rankings.setdefault(row["condition"], {}).setdefault(row["case_id"], []).append((int(row["rank"]), row["technique_id"]))
    rankings = {cond: {c: [t for _, t in sorted(items)] for c, items in by_case.items()} for cond, by_case in rankings.items()}
    cases = sorted({k[0] for k in keys})
    relevant = {c: {t for (cc, t) in keys if cc == c and is_relevant((cc, t))} for c in cases}
    return cases, relevant, rankings


def _ranking_metrics_per_condition(keys: list, is_relevant: Callable, condition_rows: list[dict[str, str]]) -> dict:
    cases, relevant, rankings = _rankings_and_relevant(keys, is_relevant, condition_rows)
    return {condition: multi_relevant_metrics([by_case.get(c, []) for c in cases], [relevant[c] for c in cases], ks=(1, 3, 5))
            for condition, by_case in rankings.items()}


def _paired_condition_tests(keys: list, is_relevant: Callable, condition_rows: list[dict[str, str]]) -> dict:
    """Every pair of conditions compared on per-flow reciprocal rank (Wilcoxon signed-rank and a case-bootstrap
    95% CI of the mean difference), over the same flows MRR is computed on: those with at least one relevant
    technique. Raw p-values; three conditions give three comparisons."""
    cases, relevant, rankings = _rankings_and_relevant(keys, is_relevant, condition_rows)
    scored = [c for c in cases if relevant[c]]
    if not scored:
        return {}
    rr = {}
    for condition, by_case in rankings.items():
        rr[condition] = []
        for c in scored:
            first = next((i for i, t in enumerate(by_case.get(c, [])) if t in relevant[c]), None)
            rr[condition].append(0.0 if first is None else 1.0 / (first + 1))
    return {f"{a} minus {b}": paired_reciprocal_rank_test(rr[a], rr[b]) for a, b in itertools.combinations(sorted(rr), 2)}


def paired_reciprocal_rank_test(rr_a: Sequence[float], rr_b: Sequence[float], seed: int = 20261211) -> dict:
    """Wilcoxon signed-rank plus case-bootstrap CI of the mean difference (a - b)."""
    from scipy.stats import wilcoxon

    a, b = np.asarray(rr_a, float), np.asarray(rr_b, float)
    diff = a - b
    rng = np.random.default_rng(seed)
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    result = {"n": int(len(diff)), "mean_difference": float(diff.mean()),
              "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
    if np.any(diff != 0):
        stat = wilcoxon(a, b, zero_method="wilcox")
        result.update({"wilcoxon_statistic": float(stat.statistic), "wilcoxon_p": float(stat.pvalue)})
    return result


def require_complete(load: Callable[[], object]):
    try:
        return load()
    except IncompleteAnnotationError as error:
        return {"status": "AWAITING_HUMAN_ANNOTATION", "detail": str(error)}
