# Changelog

## 0.1.0 — 2026-12-22
- Initial release: from-scratch stdlib-only implementation, seeded synthetic
  data, deterministic evaluation harness, unit tests, methodology and
  measured-results docs.

## 0.2.0 — 2026-12-22
- Real-data capstone: UCI Online Retail (CC BY 4.0) daily aggregates
  committed with attribution; target is next-7-day cancellation share,
  explicitly a loss proxy, not shrink (`data/REAL_DATA_NOTICE.md`).
- Temporal validation: expanding-window folds with purge, temporal
  conformal coverage, decision-cost audit flagging vs trivial
  policies (`eval/run_real_eval.py`, `docs/REAL_DATA_RESULTS.md`).
  Headline is a negative result: neither model beats the train median
  under temporal validation.
- 8 new tests (22 total); CI runs the real-data eval.
