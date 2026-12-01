# RF→NN cascade intrusion detection — reproducible re-study (NSL-KDD)
Status: **Stages 1–8 done**; peer-review of the manuscript, CICIDS2017 experiments remain (see `docs/05_peer_review_report_preliminary.md`).

Quick start
```
pip install -r requirements.txt
sh scripts/download_data.sh                       # NSL-KDD + SHA-256 check
python -m pytest -q tests                         # 24 tests
python scripts/audit_wts_tables.py                # recompute the original paper's WTS tables
python scripts/run_experiments.py --config configs/nsl_kdd.yaml --out results/nsl_kdd_standard   # ~5 min, 1 core, ~230 MB RSS (measured)
python scripts/summarize_results.py results/nsl_kdd_standard
python scripts/make_figures.py results/nsl_kdd_standard paper/figures
jupyter nbconvert --to notebook --execute --inplace notebooks/01_complete_research_tutorial.ipynb
```
`configs/smoke.yaml` is a plumbing check on a 8% subsample — never report its numbers.

Manuscript: `paper/manuscript.docx` / `.pdf` (numbers exported from result files by `scripts/export_manuscript_numbers.py`; rebuild with `node paper/build_manuscript.js`).

## Headline findings (NSL-KDD, 3 seeds; see `results/nsl_kdd_standard/`)
- iid hold-out: almost every model reaches F1 ≈ 0.998–0.999 — the split cannot discriminate between methods. Shifted KDDTest+: F1 ranges 0.26–0.81 (NN 0.814, original cascade 0.806, RF 0.760).
- Original cascade (τ=0.75): routes 11.7% of shifted records (88% fewer NN calls) and recovers most of the NN's gain over RF, but is still −0.012 F1 behind always-NN. The manuscript's 99.1% / 1.2% FPR are not reproduced on either split.
- Invocation reduction ≠ speed-up: RF costs ≈7× (batch) / ≈90× (single record) an NN call here, so the cascade is slower than always-NN.
- Validation-only threshold selection on an iid validation set degenerates to τ=0.5; it cannot anticipate shift.
- Calibration (fit on iid validation) improves RF Brier/ECE on iid data but worsens them on shifted data.
- WTS ranks models exactly like F1; the manuscript's WTS tables are arithmetically inconsistent (5/7 and 26/28 entries).
- Cost-ratio sweep (`scripts/run_cost_ratio_sweep.py`): batch-mode break-even only for large NNs; never in single-record mode here.
- Pre-registered replication (`docs/08_preregistration_replication.md`, `scripts/run_shift_aware_replication.py`, `scripts/evaluate_replication.py`): all four hypotheses supported.
- Exploratory shift-aware validation (`scripts/run_shift_aware.py`): the calibrated RF *without* the NN scores higher F1 than any cascade but with ~4x the FPR; the ranking by expected cost flips with attack prevalence.
- Recall on attack types unseen in training is only 28–47% → no zero-day claim is supportable.
Limitations: one dataset (CICIDS2017 not executed), sklearn MLP without dropout, small tuning budgets — see `docs/05_peer_review_report_preliminary.md`.
