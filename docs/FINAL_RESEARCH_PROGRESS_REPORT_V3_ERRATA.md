# Final Research Progress Report v3 — Errata

This addendum preserves the generated v3 report and records two presentation corrections discovered during final artifact review.

1. The grounding report's first Markdown table renderer displayed `None` for five rejected cases because it read a missing summary property. The underlying JSON contains `observed: REJECTED`. The corrected table is [synthetic_grounding_abstention_report_corrected.md](../results/grounding_abstention_v3/synthetic_grounding_abstention_report_corrected.md), and the source JSON remains unchanged.
2. The SHAP diagnostic's prose says six classes exceeded tolerance. Recounting the saved classwise differences against `1e-5` shows seven: Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic and Reconnaissance. The original JSON is preserved; [diagnostic_errata.md](../results/shap_v3/diagnostic_errata.md) records the corrected count. The run remains blocked at maximum additivity error `0.010478509143176662`.

These corrections do not alter experiment inputs, outputs, metrics or conclusions.
