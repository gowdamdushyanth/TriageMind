"""Synopsis section 27 Figure 6: grounding reliability and latency by generation condition.

Reads stored results only (no generation, no API call):
  * the latest LIVE run made with the current prompts and pipeline
    results/generation_evaluation_v1/gemini_*/summary.json (machine Fabricated-ID rate, verifier pass
    counts, latency); older runs (before the LLM-only fix and pipeline v2) are refused, and
    the synopsis's four conditions: LLM-only, RAG, RAG + verifier and the complete framework
    (RAG + verifier + confidence abstention, gated with leave-one-out mapping confidence), and
  * the latest COMPUTED grounding study results/human_study_v1/grounding/run_*/summary.json
    (human Grounded Claim Rate / Unsupported Action Rate for all four conditions), if it exists.

Without a live run the script refuses. ``--allow-synthetic --run <mock_folder>`` draws a
pipeline-check figure stamped SYNTHETIC into a folder you name; never report that figure.

Output: results/figures_synopsis_v1/figure_6/<run>/, or <run>_with_human_ratings/ once the grounding study is
computed (new folder; never overwrites).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GEN = ROOT / "results/generation_evaluation_v1"
HUMAN = ROOT / "results/human_study_v1/grounding"
# Fixed condition -> colour mapping (same categorical palette as Figures 1-5).
CONDITIONS = [("llm_only", "LLM only", "#257de0"), ("rag", "RAG", "#f47230"),
              ("rag_verifier", "RAG + verifier", "#00b894"), ("complete_framework", "Complete framework", "#f2a600")]
INK, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"


def latest(folder: Path, pattern: str, current: dict) -> Path | None:
    """Latest finished run made with the current prompts and pipeline."""
    from src.evaluation.generation_protocol import made_with_current_settings

    runs = sorted(p for p in folder.glob(pattern) if (p / "summary.json").exists()) if folder.exists() else []
    runs = [p for p in runs
            if made_with_current_settings(json.loads((p / "summary.json").read_text(encoding="utf-8")), current)]
    return runs[-1] if runs else None


def human_rates_for(run_name: str) -> dict | None:
    if not HUMAN.exists():
        return None
    for folder in sorted(HUMAN.glob("run_*"), reverse=True):
        data = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        if data.get("status") == "COMPUTED" and data.get("generation_run") == run_name:
            return data
    return None


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=INK, pad=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bars(ax, items, fmt, top=None):
    labels = [label for label, _, _ in items]
    values = [value for _, value, _ in items]
    colors = [color for _, _, color in items]
    y = range(len(items))
    ax.barh(list(y), values, color=colors, height=0.55, edgecolor="white", linewidth=2)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    percent_scale = top == 100.0
    top = top or (max(values) if values and max(values) > 0 else 1.0)
    ax.set_xlim(0, top * 1.25)
    if percent_scale:
        ax.set_xticks(range(0, 101, 20))
    for i, value in enumerate(values):
        ax.text(value + top * 0.02, i, fmt(value), va="center", fontsize=8, color=INK)


def placeholder(ax, text):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.5, 0.5, text, ha="center", va="center", color=MUTED, fontsize=9, transform=ax.transAxes)


def human_panel(ax, human, key_rate, key_count, empty_label):
    """One human-judged rate for the four conditions; a condition with nothing to judge is labelled, not hidden."""
    items = []
    for key, label, color in CONDITIONS:
        block = (human.get("rates") or {}).get(key)
        if not isinstance(block, dict):
            continue
        rate = block.get(key_rate)
        n = block.get(key_count, 0)
        items.append((f"{label}\n({empty_label})" if rate is None else f"{label}\n(n = {n})", rate or 0.0, color))
    if items:
        bars(ax, items, lambda v: f"{v:.1f}%", top=100.0)
    else:
        placeholder(ax, "No rates in the grounding study")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="generation run folder name (default: latest gemini_* run)")
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--output-dir", help="required with --allow-synthetic")
    args = parser.parse_args()

    from src.evaluation.generation_protocol import generation_settings, made_with_current_settings

    current = generation_settings()
    run = GEN / args.run if args.run else latest(GEN, "gemini_*", current)
    if run is None or not (run / "summary.json").exists():
        raise SystemExit("No finished live generation run made with the current prompts and pipeline. Run "
                         "scripts/run_generation_evaluation_v1.py --generator gemini --live-approved "
                         "(with TRIAGEMIND_ALLOW_LIVE_LLM=1) first.")
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if not made_with_current_settings(summary, current):
        raise SystemExit(f"Refusing {run.name}: it was made with older prompts or an older pipeline (before the "
                         "LLM-only fix and pipeline v2). Start a new run.")
    synthetic = bool(summary.get("synthetic"))
    if synthetic and not (args.allow_synthetic and args.output_dir):
        raise SystemExit("Refusing: this run is SYNTHETIC. Use --allow-synthetic --output-dir <folder> for a pipeline check.")
    conditions = summary["conditions"]
    if not isinstance(conditions.get("complete_framework"), dict) or "outputs_shown_to_analyst" not in conditions["complete_framework"]:
        raise SystemExit(f"Refusing {run.name}: its summary has no leave-one-out complete-framework result "
                         "(written by scripts/run_generation_evaluation_v1.py since 13 Dec 2026).")
    human = human_rates_for(run.name)
    name = run.name + ("_with_human_ratings" if human else "")
    out = Path(args.output_dir) if synthetic else ROOT / "results/figures_synopsis_v1/figure_6" / name
    out.mkdir(parents=True, exist_ok=False)

    flows = summary.get("flows") or 0
    deployed = (conditions.get("complete_framework_as_deployed") or {}).get("outputs_shown_to_analyst")

    fid = []
    for key, label, color in CONDITIONS:
        block = conditions.get(key)
        if not isinstance(block, dict):
            continue
        result = block.get("fabricated_id", {})
        rate = result.get("fabricated_id_rate_percent")
        detail = "no IDs to check" if rate is None else f"{result.get('unsupported_ids')} of {result.get('generated_ids')} IDs"
        fid.append((f"{label}\n({detail})", rate or 0.0, color))
    # Share of flows whose output reaches the analyst: without the verifier every produced answer is shown.
    produced = {key: sum(n for status, n in conditions[key].get("verifier_status_counts", {}).items()
                         if not str(status).startswith("GENERATION_FAILED"))
                for key in ("llm_only", "rag") if isinstance(conditions.get(key), dict)}
    reach_counts = {**produced,
                    "rag_verifier": (conditions.get("rag_verifier") or {}).get("outputs_passing_verifier"),
                    "complete_framework": conditions["complete_framework"].get("outputs_shown_to_analyst")}
    reach = []
    for key, label, color in CONDITIONS:
        if not flows or reach_counts.get(key) is None:
            continue
        extra = f"; as deployed {deployed}/{flows}" if key == "complete_framework" and deployed is not None else ""
        reach.append((f"{label}\n({reach_counts[key]}/{flows}{extra})", 100.0 * reach_counts[key] / flows, color))
    def seconds(v: float) -> str:
        return f"{v:.1f} s" if v >= 0.1 else f"{v * 1000:.1f} ms"

    latency = []
    for key, label, color in CONDITIONS[:2]:
        block = conditions.get(key) or {}
        value = block.get("generation_latency_seconds_median", block.get("generation_latency_seconds_mean"))
        if value is not None:
            latency.append((f"{label}\n(mean {seconds(block.get('generation_latency_seconds_mean', value))})", value, color))

    fig, grid = plt.subplots(2, 3, figsize=(15, 7.5))
    ax_fid, ax_gcr, ax_uar = grid[0]
    ax_reach, ax_latency, ax_table = grid[1]
    style(ax_fid, "Fabricated technique-ID rate (%)\nmachine-checked, lower is better")
    if fid:
        bars(ax_fid, fid, lambda v: f"{v:.1f}%")
    else:
        placeholder(ax_fid, "No technique IDs generated")
    style(ax_gcr, "Grounded Claim Rate (%)\nhuman-adjudicated, higher is better")
    style(ax_uar, "Unsupported Action Rate (%)\nhuman-adjudicated, lower is better")
    if human:
        human_panel(ax_gcr, human, "grounded_claim_rate_percent", "claims", "no claims")
        human_panel(ax_uar, human, "unsupported_action_rate_percent", "recommendations", "no recommendations")
    else:
        for ax in (ax_gcr, ax_uar):
            placeholder(ax, "Waiting for two human reviewers")
    style(ax_reach, "Outputs that reach the analyst (% of flows)\nthe rest are withheld or sent to human review")
    bars(ax_reach, reach, lambda v: f"{v:.1f}%", top=100.0)
    style(ax_latency, "Median time per generation call (s)\nlive API, including its queueing and retries")
    if latency:
        bars(ax_latency, latency, seconds)
    else:
        placeholder(ax_latency, "No answered calls")

    # Sample sizes behind every bar (the figure's own table view).
    ax_table.axis("off")
    ax_table.set_title("Sample sizes", loc="left", fontsize=10, color=INK, pad=8)
    rows = []
    for key, label, _ in CONDITIONS:
        block = conditions.get(key) if isinstance(conditions.get(key), dict) else {}
        ids = (block.get("fabricated_id") or {}).get("generated_ids", "")
        rates = ((human or {}).get("rates") or {}).get(key) or {}
        rows.append([label, str(reach_counts.get(key, "")), str(ids), str(rates.get("claims", "-")),
                     str(rates.get("recommendations", "-"))])
    table = ax_table.table(cellText=rows, colLabels=["Condition", "Outputs", "IDs", "Claims", "Actions"],
                           colWidths=[0.40, 0.15, 0.15, 0.15, 0.15], loc="upper left", cellLoc="left", colLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.6)
    ax_table.text(0, 0.30, "Outputs: answers produced (LLM only, RAG)\nor shown to the analyst.\nIDs: technique IDs "
                  "the fabricated-ID rate checks.\nClaims, Actions: items judged by both reviewers.",
                  fontsize=7.5, color=MUTED, va="top", transform=ax_table.transAxes)
    for cell in table.get_celld().values():
        cell.set_edgecolor(GRID)
        cell.get_text().set_color(INK)

    caveat = (f"Source: {run.relative_to(ROOT)} ({flows} UNSW-NB15 test flows, model {summary.get('model', 'see run')}, "
              "default sampling: the API ignores the requested temperature 0). RAG + verifier counts only outputs that passed the provenance verifier. The complete "
              "framework also requires the classifier gates and the mapping-confidence gate; C(x) was fitted on these "
              "same flows, so each flow is gated by the model fitted on the other 59 (leave-one-out). 'As deployed' "
              "is the app's own in-sample decision. The LLM's confidence is never used. Human rates for RAG + verifier "
              "and the complete framework are the RAG judgements restricted to the outputs those conditions show. "
              "Call time includes the service's queueing on 13 Dec (free tier) and 19 Dec 2026 (paid tier); the "
              "offline pipeline takes about 0.1 s per flow.")
    if synthetic:
        caveat = "SYNTHETIC MOCK GENERATOR - PIPELINE CHECK ONLY, NOT A RESULT. " + caveat
        fig.suptitle("SYNTHETIC - NOT A RESULT", color="#c0392b", fontsize=12, x=0.99, ha="right")
    fig.text(0.01, 0.01, "\n".join(textwrap.wrap(caveat, 230)), fontsize=7, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    fig.savefig(out / "figure_6_grounding_reliability.png", dpi=200)
    plt.close(fig)

    inventory = {"figure_6": "figure_6_grounding_reliability.png", "synthetic": synthetic,
                 "generation_run": str(run.relative_to(ROOT)),
                 "generation_summary_sha256": hashlib.sha256((run / "summary.json").read_bytes()).hexdigest(),
                 "human_grounding_panel": "COMPUTED" if human else "AWAITING_HUMAN_ANNOTATION"}
    (out / "figure_6_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    print(json.dumps(inventory, indent=2))


if __name__ == "__main__":
    main()
