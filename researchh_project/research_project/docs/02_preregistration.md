# Pre-registration (written before any model was trained or any test metric inspected)

Datasets executed: NSL-KDD only (CICIDS2017 was not reachable in the build sandbox).

## Data protocol (fixed)
- `KDDTrain+` (125,973 rows) -> stratified 80% *dev* / 20% *iid_test* (seeded).
- *dev* -> stratified 75% *fit* / 25% *val*. `fit` trains models and ALL preprocessing. `val` is used ONLY for model selection among <=3
  candidates per model, probability calibration, and routing-threshold selection.
- `KDDTest+` (22,544 rows) is the official held-out *shifted* test set (it contains attack types absent from training). Never used for fitting or selection.
- Positive class = attack. Seeds {0,1,2} change the split, model initialisation and bootstraps.

## Operational definitions
- Routing confidence conf(x) = max(p, 1-p), p = (calibrated) RF P(attack). Route to the NN iff conf < tau.
- Final label: NN label (p_NN >= 0.5) if routed, else RF label (p >= 0.5).
- R_NN = mean(routed). Invocation reduction = 1 - R_NN (a *count*, not a latency claim).
- Validation rule ("val-sel"): minimise R_NN s.t. val-recall >= recall(always-NN) - 0.005 and val-FPR <= FPR(always-NN) + 0.005.
- F1 non-inferiority margin 0.005. Holm correction. Exact McNemar on paired errors; paired bootstrap (1000 resamples) for metric differences.

## Hypotheses (reported supported / not supported, whatever the outcome)
- H1 (quality): cascade F1 > max(F1_RF, F1_NN) on KDDTest+ with paired-bootstrap 95% CI of each difference excluding 0.
- H2 (efficiency): cascade F1 >= F1(always-NN) - 0.005 AND invocation reduction >= 0.80 (the paper's claim), on KDDTest+ and iid_test.
- H3 (calibration): calibrated routing (sigmoid or isotonic) lowers RF Brier and ECE on test vs raw AND improves area under F1-vs-R_NN.
- H4 (robustness): H1 and H2 verdicts agree on iid_test and on the shifted KDDTest+.
- H5 (sensitivity): best standalone model's accuracy on iid_test exceeds its accuracy on KDDTest+ by > 0.05.
- H6 (metric): WTS rankings carry information beyond Pareto dominance (rank agreement across weight/cost grids).

Deviations after running are logged in docs/protocol_deviations.md.
