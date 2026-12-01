# Pre-registration of the shift-aware replication (written 2026-11-27 03:07 UTC, BEFORE running scripts/run_shift_aware_replication.py)

Purpose: test whether the exploratory finding (docs/protocol_deviations.md item 10) replicates under a different, fixed design:
validation-set calibration with held-out attack types acts mainly as *re-thresholding of the RF*, not as useful NN routing.

## Design (fixed now)
- New seeds 10, 11, 12 (different train/val/iid splits from every earlier run). KDDTest+ is used for scoring only, as before.
- Held-out attack types per seed (different rule from the exploratory run, which drew a random quarter of eligible types): for each of the families DoS, Probe and R2L, take the attack types that have >= 30 rows in the 'dev' part of KDDTrain+ (U2R has none), sort them alphabetically, and hold out ONE chosen by numpy default_rng(seed + 1000).choice. Held-out types are removed from 'fit' and placed, with 25% of the normal rows, in 'val'.
- Models and hyper-parameters: RF and NN with the hyper-parameters selected in the main run (results/nsl_kdd_standard/hyperparameters_selected.json); calibrators none/sigmoid/isotonic fitted on 'val'; tau by the same validation rule (non-inferiority to always-NN, margin 0.005); controls: calibrated RF with tau = 0.5 (no NN).
- Costs: expected cost per record with c_FP = 1, c_FN = 10 at prevalence pi in {0.5, 0.01}.

## Hypotheses (decided on the mean over the 3 seeds; "consistent" = same direction in all 3 seeds)
- R1: calibrated RF without NN (sigmoid or isotonic) has higher F1 on KDDTest+ than both raw RF and the NN, consistently.
- R2: the validation-selected cascade does NOT exceed its own no-NN control by more than 0.01 F1 (same calibrator), for both sigmoid and isotonic (i.e. routing adds nothing beyond re-thresholding).
- R3: the sigmoid-calibrated RF without NN has FPR at least 0.03 (absolute) above the NN on KDDTest+, and its expected cost is lower than the NN's at pi = 0.5 but higher at pi = 0.01 (ranking flip).
- R4: the validation-selected tau for the sigmoid calibrator is > 0.5 in at least 2 of the 3 seeds (threshold selection no longer degenerate).

Any hypothesis that fails is reported as failed. No design parameter above is changed after results are seen; deviations go to docs/protocol_deviations.md.
