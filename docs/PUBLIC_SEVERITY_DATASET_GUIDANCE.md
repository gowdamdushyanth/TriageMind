# Public Data Recommendation for Severity Annotation

## GUIDE: useful for triage research, weak for four-band severity evidence

GUIDE is a strong source for its intended SOC triage task, but the local evidence audit found that the current 400-record annotation packet is not sufficient for reliable four-band severity labels. The reviewer packet contains alert/evidence metadata, not readable event narratives, confirmed outcomes, asset criticality, or business impact. The published GUIDE paper says sensitive values are replaced with random IDs and timestamps are perturbed. The local CSV has no four-band `Severity` column.

Keep GUIDE's analyst `IncidentGrade` labels for a separate triage task. Do not convert them into LOW/MEDIUM/HIGH/CRITICAL. If the existing GUIDE packet is used for a small rubric-usability pilot, reviewers must label only what its evidence supports and mark other records insufficient; do not force a target count or claim a validated severity model.

GUIDE is publicly distributed through the [Microsoft Kaggle dataset page](https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction). Its paper describes evidence, alert, and incident levels and reports 13M evidence records, 1.6M alerts, and about 1M incidents with analyst-provided **triage grades**. Those grades answer true positive / false positive / benign positive; they are not the four severity labels required by this synopsis. Preserve that distinction. The published paper also documents anonymization and the CDLA-2.0 release terms. See [the GUIDE paper](https://arxiv.org/abs/2407.09017).

### Recommended annotation design

1. Download `GUIDE_Train.csv` from Kaggle under the published terms. The training file is the only file needed for this annotation task; the test file is not needed. Keep the multi-gigabyte source data out of version control.
2. Follow the synopsis's target of 200–500 labelled **alerts**. For GUIDE, use one selected alert anchor per unique incident and include its parent-incident evidence context, so correlated alerts are not treated as independent review cases. The prepared primary handoff contains 400 such anchors. Preserve source `IncidentId`, `OrgId`, and selected `AlertId` only in the private coordinator key.
3. Blind both evaluators to `IncidentGrade`, any existing product severity field, model output, and the other evaluator's label. Do not treat those fields as the target. Show the de-identified alert/evidence context needed to apply the project's impact rubric.
4. Have both evaluators independently assign the four synopsis bands and document rationale/uncertainty. Calculate kappa before adjudication.
5. Split by incident (and preferably organization) before using labels to tune risk weights or thresholds. Keep a held-out test set unused until final evaluation. Report class counts; if High/Critical support is too small, collect more examples rather than overstate recall.
6. Keep GUIDE's analyst triage grade as a separate variable. It can support a separate TP/BP/FP triage experiment, but it must never be relabelled as severity.

The dataset is large, so review its download size and Kaggle access requirements before acquisition. A 200–500 alert-anchor sample is manageable after relevant alert/evidence rows have been extracted. Record source version, filtering, sampling code, hashes, and any exclusions.

The repository retains the original 400-incident sample and now has a synopsis-sized alert-anchor handoff in `data/risk_assessment/guide_synopsis_alert_review_v1/`. It contains exactly 400 selected alert anchors, one per incident. The parent sample contains 565 associated alerts in total; only the 400 selected anchors are reviewed. The reproducible builder is `scripts/prepare_synopsis_guide_alert_review.py`; it refuses to overwrite an existing output/private directory. The organization-grouped split and original `OrgId`/`IncidentId`/selected `AlertId` mapping stay in the private key. `IncidentGrade`, remediation outcomes, verdicts, suspicion scores, categories, threat-family and ATT&CK labels are withheld. The local source has no `Severity` column. These are coarse metadata summaries, not raw logs; title and detector values are opaque codes, and business-service criticality is absent. Reviewers must mark records insufficient when the context cannot support the rubric.

The full local CSV was scanned: its rows are evidence-level records aggregated into incidents; it contains no `Severity` column. The primary synopsis review is the 400 alert-anchor pack in `guide_synopsis_alert_review_v1/`. The 100-row VCDB/WitFoo pack in `severity_review_v2/` is a separate supplementary incident-level pilot and is not representative of GUIDE. Use `docs/SYNOPSIS_ALERT_REVIEW_GUIDE.md` for the synopsis handoff and `docs/REVIEWER_ANNOTATION_GUIDE.md` only for the supplementary pilot. Both packs are blank; no severity labels have been fabricated.

## Why not use the existing labels as severity ground truth?

The repository's 20 rows are explicitly synthetic. Public intrusion datasets such as UNSW-NB15 and ToN-IoT primarily label traffic/attack categories, not organizational impact severity. A public dataset's `severity` or `suspicion` field may be a product/rule score; it is not automatically an independently reviewed severity label. For example, the Precinct 6 public card states that its event labels are machine-derived rather than analyst-adjudicated, so it should not be treated as gold severity ground truth without new review.

## Practical limitation

This recommendation still requires your two evaluators to create new severity labels. The public data provides evidence and incident context; it does not provide a ready-made, independent four-band severity target that directly satisfies the synopsis.
