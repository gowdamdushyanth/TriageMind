"""Audit A1-A5 feasibility and summarize only already-saved valid results.

This script does not train, predict, tune, call Gemini, or create human labels.
It preserves the exact arm definitions in configs/ablation_matrix.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/ablation_v3.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def adjudicated_retrieval_count(path: Path) -> int:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame.empty:
        return 0
    required = {"query_or_behavior", "adjudicated_acceptable_ids", "annotation_status"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Retrieval annotation template lacks required columns: {sorted(required-set(frame.columns))}")
    eligible = (
        frame["query_or_behavior"].str.strip().ne("")
        & frame["adjudicated_acceptable_ids"].str.strip().ne("")
        & frame["annotation_status"].str.strip().str.casefold().eq("adjudicated")
    )
    return int(eligible.sum())


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    output = ROOT / config["output_directory"]
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output}")
    matrix_path = ROOT / config["arm_definitions_source"]
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    arms = {arm["id"]: arm for arm in matrix["arms"]}
    if set(arms) != {"A1", "A2", "A3", "A4", "A5"}:
        raise ValueError(f"Expected exact configured A1-A5 definitions, found {sorted(arms)}")

    flow_path = ROOT / config["prior_flow_component_result"]
    flow = json.loads(flow_path.read_text(encoding="utf-8"))
    prior_manifest_path = ROOT / config["prior_run_manifest"]
    prior_manifest = json.loads(prior_manifest_path.read_text(encoding="utf-8"))
    template_path = ROOT / config["retrieval_annotation_template"]
    eligible_count = adjudicated_retrieval_count(template_path)
    provisional_path = ROOT / config["provisional_retrieval_benchmark"]
    provisional = [json.loads(line) for line in provisional_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    provisional_statuses = sorted({row.get("mapping_status", "missing") for row in provisional})
    generation_template_path = ROOT / config["generation_annotation_template"]
    generation_template_rows = len(pd.read_csv(generation_template_path, dtype=str, keep_default_na=False))
    archive_path = ROOT / config["authorized_generation_archive"]
    archived_files = sum(1 for p in archive_path.rglob("*") if p.is_file()) if archive_path.is_dir() else 0

    # Preserve the existing protocol language and map only actual prerequisites/results.
    status = {
        "A1": {
            "status": "PARTIAL",
            "hypothesis": arms["A1"]["purpose"],
            "included": arms["A1"]["structured_flow_path"],
            "incident_log_path": arms["A1"]["incident_log_path"],
            "excluded": "No component exclusion beyond the saved definition; flow and incident-log tracks are reported separately.",
            "dataset_split": "UNSW-NB15 official flow split for classifier component; authorized incident inputs/family split for log-RAG track.",
            "comparison_baseline": "A2 for the flow-classification component; paired full system outcomes required for RAG track.",
            "metrics": "Flow: classification metrics; retrieval/grounding: task-native metrics. Never aggregate across tasks.",
            "available_evidence": flow["metrics"],
            "blockers": ["No complete A1 RAG generation/annotation archive; the classifier output alone does not evaluate retrieval or generation."],
        },
        "A2": {
            "status": "COMPONENT_COMPLETE",
            "hypothesis": arms["A2"]["purpose"],
            "included": arms["A2"]["structured_flow_path"],
            "excluded": ["ATT&CK retrieval", "Gemini generation"],
            "dataset_split": "UNSW-NB15 official 82,332-row test split; reused saved one-time result only.",
            "comparison_baseline": "A1 flow-classifier component; the classifier and predictions are identical by architecture.",
            "metrics": "Accuracy, balanced accuracy, macro precision/recall/F1, weighted metrics, per-class report, confusion matrix, runtime.",
            "available_evidence": flow["metrics"],
            "blockers": ["A2 component result does not establish an A1/A2 retrieval contribution; no separate full-system comparison exists."],
        },
        "A3": {
            "status": "BLOCKED",
            "hypothesis": arms["A3"]["purpose"],
            "included": arms["A3"]["structured_flow_path"],
            "excluded": ["Classifier", "Gemini generation"],
            "dataset_split": "At least 50 independently adjudicated family-disjoint behavior queries; development selects alpha, test evaluated once.",
            "comparison_baseline": "Keyword, semantic, RRF, development-selected weighted hybrid on identical adjudicated queries.",
            "metrics": matrix["shared_evaluation_contracts"]["retrieval"]["metrics"],
            "eligible_adjudicated_queries": eligible_count,
            "provisional_query_count_not_eligible": len(provisional),
            "provisional_mapping_statuses": provisional_statuses,
            "blockers": [f"Need at least {config['minimum_adjudicated_retrieval_queries']} adjudicated queries; template currently provides {eligible_count}. The 24-query v2 benchmark is researcher-curated provisional, not adjudicated."],
        },
        "A4": {
            "status": "BLOCKED",
            "hypothesis": arms["A4"]["purpose"],
            "included": arms["A4"]["incident_log_path"],
            "excluded": ["Semantic retrieval; verifier remains enabled"],
            "dataset_split": "Paired identical authorized incident inputs and source-family split, as specified in the protocol.",
            "comparison_baseline": "A1 full RAG on the exact same inputs and frozen generation settings.",
            "metrics": matrix["shared_evaluation_contracts"]["generation"]["metrics"],
            "generation_annotation_template_rows": generation_template_rows,
            "authorized_archived_file_count": archived_files,
            "blockers": ["No paired authorized archived generations and independent annotations; external API calls are disabled."],
        },
        "A5": {
            "status": "BLOCKED",
            "hypothesis": arms["A5"]["purpose"],
            "included": arms["A5"]["incident_log_path"],
            "excluded": ["Post-generation identifier and log-quote gates in the offline shadow arm only"],
            "dataset_split": "Same raw generations as A1, compared offline and paired by identical input/source family.",
            "comparison_baseline": "A1 post-verifier output; raw unverified output must never be displayed as accepted guidance or used for actions.",
            "metrics": matrix["shared_evaluation_contracts"]["generation"]["metrics"],
            "authorized_archived_file_count": archived_files,
            "blockers": ["No paired raw/verified archived generations or human claim/action/citation labels; external API calls are disabled."],
        },
    }

    output.mkdir(parents=True, exist_ok=False)
    (output / "arm_status_and_metrics.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    (output / "protocol_snapshot.json").write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "status": "A1-A5 audit; no new training, inference, generation, tuning, or annotation",
        "arm_matrix_sha256": sha256_file(matrix_path),
        "prior_flow_result_sha256": sha256_file(flow_path),
        "prior_run_manifest_sha256": sha256_file(prior_manifest_path),
        "retrieval_template_adjudicated_count": eligible_count,
        "provisional_retrieval_query_count_not_eligible_for_A3": len(provisional),
        "authorized_generation_archive_exists": archive_path.is_dir(),
        "authorized_generation_archived_file_count": archived_files,
        "api_calls": 0,
        "prior_A2_model_test_metrics_reused": True,
        "prior_ablation_runner_status": prior_manifest["status"],
        "arms": {key: value["status"] for key, value in status.items()},
    }
    (output / "audit_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# A1-A5 Ablation Status v3", "",
        "Definitions are carried verbatim from `configs/ablation_matrix.json`; this audit does not redefine arms.",
        "No new model training, official-test inference, retrieval tuning, Gemini call, or human annotation occurred.", "",
    ]
    for arm_id, data in status.items():
        lines += [f"## {arm_id}: {data['status']}", "", f"- Hypothesis: {data['hypothesis']}",
                  f"- Dataset/split: {data['dataset_split']}", f"- Baseline: {data['comparison_baseline']}",
                  f"- Metrics: {data['metrics']}",
                  f"- Blockers: {'; '.join(data['blockers'])}", ""]
    lines += ["## Reused A2 component result", "",
              f"The saved official-test classifier component result is reused from `{config['prior_flow_component_result']}`: accuracy {flow['metrics']['accuracy']:.6f}, balanced accuracy {flow['metrics']['balanced_accuracy']:.6f}, macro-F1 {flow['metrics']['macro_f1']:.6f}. It is the A1/A2 classifier component only, not a full A1-vs-A2 ablation.", ""]
    (output / "ablation_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"arms={json.dumps(manifest['arms'], sort_keys=True)}")
    print(f"A2_reused_accuracy={flow['metrics']['accuracy']:.6f} balanced_accuracy={flow['metrics']['balanced_accuracy']:.6f} macro_f1={flow['metrics']['macro_f1']:.6f}")
    print(f"A3_adjudicated_queries={eligible_count}/{config['minimum_adjudicated_retrieval_queries']} provisional_queries={len(provisional)}")
    print(f"authorized_generation_archive_exists={archive_path.is_dir()} archived_files={archived_files} api_calls=0")
    print(f"output={output}")


if __name__ == "__main__":
    main()
