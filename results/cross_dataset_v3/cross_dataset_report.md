# Cross-Dataset Audit v3

Status: **BLOCKED for transfer training**; feature and label audits were executed.

- UNSW predictors audited: 42.
- ToN-IoT mapping statuses: {"NOT_AVAILABLE": 32, "UNVERIFIED": 10}.
- Verified shared predictors: 0.
- BoT-IoT: all 42 rows are `NOT_AVAILABLE` because no permitted processed schema was inspected.
- UNSW training binary/normal-category mismatches: 0 / 175341.
- ToN-IoT binary/normal-category mismatches: 0 / 211043.
- Binary normal/attack mapping is verified within and between UNSW and ToN-IoT, but not sufficient to authorize transfer without verified features.
- Attack-category multiclass mapping is incompatible/unestablished; no taxonomy crosswalk is applied.
- No models were trained and no historical results were modified.
