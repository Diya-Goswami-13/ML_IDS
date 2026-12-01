# Simulated peer review (preliminary — covers code, experiments and notebook; manuscript rewrite is not yet done)

**Recommendation as the work stands: not ready for submission.** It is a sound, reproducible *measurement study on one dataset* whose most
informative results are negative. The strongest honest framing is "A pre-registered evaluation of confidence-gated RF→NN cascades on NSL-KDD under shift".

## Major concerns
1. **Single dataset, and a dated one.** NSL-KDD only; CICIDS2017 not executed. NSL-KDD derives from 1998 traffic, its test set is reused across the literature (hold-out contamination) and it says nothing about cloud environments. *Fix possible only with data access (loader ready).*
2. **Validation design cannot see shift in the main protocol (partly addressed post hoc, see `scripts/run_shift_aware.py`).** The validation split is iid with the training data, so threshold selection degenerates to τ=0.5 in all seeds. The "validated threshold" idea is therefore untested rather than refuted; a shift-aware validation set (hold out whole attack types from `fit`) is the necessary experiment.
3. **The shifted-test sweep is post-hoc.** Statements that "≈14% routing recovers ≈99% of NN F1" come from looking at test results; they are descriptive, not confirmatory.
4. **NN is a scikit-learn MLP without dropout** and the manuscript's PyTorch/dropout configuration was not replicated; tuning budget is ≤3 candidates; 3 seeds only. NN-vs-RF conclusions are setup-specific.
5. **Efficiency conclusions depend on a cost ratio** (RF 200 trees depth ≤30 vs a 3-layer MLP, 1 CPU core). A larger NN or GPU changes the picture; this is stated but not explored (no cost-ratio sweep).
6. **SVM/kNN are single-seed; SVM uses a 15k subsample.** Their rows are not comparable in rigour to the others.

## Minor concerns
- Paired tests and bootstrap CIs use seed 0 only; seed variation reported separately (n=3).
- ECE/Brier on shifted data are computed with calibrators fitted on iid validation; their degradation (H3 not supported on shifted data) is expected, and the test of "calibration improves routing" is confounded by this.
- Cascade PR-AUC mixes two models' scores (kept but flagged).
- Sensitivity of results to the Pearson threshold (0.95) and top-k (30) was not explored.
- Cost parameters ($c_{FN}$, π) are illustrative.
- No adversarial/evasion evaluation; no temporal analysis (NSL-KDD has no timestamps).

## Unsupported claims that must NOT enter the manuscript
Zero-day detection; real-time/cloud readiness; speed-up from invocation reduction; any CICIDS2017 number; "novel" cascade or WTS.

## Mathematical consistency
Metric/WTS/cost implementations are unit-tested against hand calculations; the real `RFNNCascade` equals the offline simulation used for sweeps (checked on test data, seed 0, raw and sigmoid-calibrated). Binary margin/maxprob equivalence is tested.

## Reproducibility
Single command per stage, configs + seeds + environment logged, checksums for data, 24 passing tests, notebook executes top-to-bottom. Library versions changed once during the build (sandbox reset: scikit-learn 1.8→1.9.1); all reported results come from one environment (see `run_metadata.json`).

## Required before submission
(a) Obtain and run CICIDS2017 with a capture-day split; (b) add a shift-aware validation experiment and re-evaluate threshold selection; (c) cost-ratio sweep for the latency claim; (d) more seeds for SVM/kNN and feature-set ablation; (e) manuscript rewrite with verified references and a claim matrix for the new text; (f) optional PyTorch NN with dropout.

## Addendum — manuscript (v1)
- References: all 14 verified against external records (see `paper/references_verification.csv`); the Viola–Jones page range was confirmed through secondary citations only.
- The paper is 5 pages and omits full hyper-parameter tables and pseudocode for calibration/threshold selection (Algorithm 1 is a summary); a supplementary file is not yet written.
- Equations are typeset as plain text, not Word equation objects.
- No reliability diagram or confidence-vs-accuracy table is in the paper (it is in the notebook, Chapter 9).
- Shift-aware experiment is post hoc/exploratory; the conclusion that calibration acts as re-thresholding relies on the added no-NN control. A pre-registered replication (seeds 10-12, one held-out type per family) was then run and supported all four hypotheses; remaining weaknesses: isotonic R2 is partly vacuous (tau stayed 0.5 in two seeds), one extreme split (seed 11), and a single hold-out scheme on a single dataset.
- Supplementary material now exists (`paper/supplementary_material.md`).
