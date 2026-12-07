# 48-Hour Synopsis-Aligned Completion Sprint

## Reality check

This is a two-day completion push, not a claim that every research-standard validation can be completed in that time. The codebase already has a functioning prototype, saved UNSW-NB15 results, ATT&CK retrieval and verifier code, audit scripts, and a working draft. The remaining research claims depend on independent human labels and must not be filled with generated or assumed labels.

## Critical start-of-day dependencies

1. **Done:** the 2.4 GB GUIDE training CSV is in `data/datasets/guide/GUIDE_Train.csv`; a 400-incident, organization-grouped sample, manifest, private split key, and two separate blind reviewer files have been generated.
2. Assign two people to independently label incident severity with the project rubric. The GUIDE summaries are metadata-only, alert-title values are codes, and asset criticality/raw logs are absent; reviewers must mark insufficient context rather than infer severity from category. Record skipped cases and do not force labels.
3. Assign two reviewers to adjudicate the ATT&CK pilot labels and review a small, clearly bounded query set. Keep this separate from the severity task.

The dataset is now available, but severity validation remains blocked until independent reviewer files are returned. If reviewers cannot complete or the evidence proves insufficient, mark that evaluation as blocked/incomplete in the final report. The system implementation and demo can still be finished.

## Sprint sequence

| Time window | Work | Deliverable / gate |
|---|---|---|
| Hours 0–4 | Freeze the current code/results; capture environment snapshot; confirm dataset and reviewer availability; reproduce the new overlap and retrieval audits | Frozen baseline, inputs checklist, and known-risk list |
| Hours 4–12 | Prepare blinded GUIDE incident sample; reviewers calibrate on a small practice batch; revise rubric only before the main batch; prepare adjudicated retrieval-query sheet | Reviewed rubric and usable annotation packs |
| Hours 12–28 | Independent severity annotation; adjudicate retrieval labels; run controlled duplicate-aware UNSW analyses and the implementable A1–A5 experiments | Label files with agreement and support counts; reproducible experiment tables |
| Hours 28–40 | Annotate a bounded set of archived generated claims/actions; compute grounding/ID/abstention metrics; run latency/resource measurements; perform final app walkthrough | Small-sample results clearly identified as such; demo defects fixed |
| Hours 40–48 | Generate final figures/tables; reconcile every synopsis objective; finalize report, limitations, references, and reproduction commands | Submission bundle with an explicit completed / partial / blocked status per objective |

## Evidence rules for the deadline

- Keep the official UNSW score and the train-unseen audit subset separate. Investigate the observed identical-feature label conflicts; do not silently deduplicate or relabel them.
- Do not choose retrieval alpha using the same ten pilot queries used for the final score. A new small, independently reviewed test set is required for a test claim.
- Do not use GUIDE `IncidentGrade`, `Severity`, `SuspicionLevel`, verdicts, remediation outcomes, or model predictions as the new four-band severity labels.
- Report annotation counts, class supports, inter-rater agreement, excluded/insufficient rows, and uncertainty. If support is inadequate for a class, state that its recall could not be established.
- Label small or convenience samples as pilots; do not present them as broad validation.

## Completion decision at hour 48

The project may be called submission-ready only if each synopsis objective has implemented functionality, a reproducible result or a plainly disclosed evidence limitation, appropriate figures/tables, and a matching report section. If human-label tasks are unfinished, submit a transparent preliminary report rather than claiming validated severity, grounding, calibration, or generalization.
