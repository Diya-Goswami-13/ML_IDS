# Supplementary material

All values are generated from `results/` (nothing typed by hand except definitions). Environment: see `results/nsl_kdd_standard/run_metadata.json`.

## S1. Experimental protocol
- Data: KDDTrain+ (125,973) and KDDTest+ (22,544), SHA-256 in `data/CHECKSUMS.sha256`. Positive class = any attack.
- Splits per seed s∈{0,1,2}: KDDTrain+ → dev/iid_test (80/20, stratified, random_state=s); dev → fit/val (75/25, stratified). KDDTest+ only for scoring.
- Preprocessing (fit on `fit` only): median imputation → log1p on numeric columns with train min ≥ 0 and max > 1000 → standardisation; one-hot (unknown ignored) for protocol_type, service, flag; constant filter; Pearson filter |ρ| > 0.95 (keep first of each correlated group). Variants: `full` (constant filter only, 119 features), `corr` (113, main), `corr_rf` (top-30 by RF importance, 100 trees, depth 12).
- Model selection: ≤3 candidates per model by validation F1 (seed 0), reused for other seeds. SVM and kNN: seed 0 only; SVM on ≤15,000-row stratified subsample.
- Statistics: exact McNemar (binomial) on discordant pairs; paired bootstrap (1000 resamples, percentile 95% CI) for ΔF1, ΔRecall, ΔFPR; Holm correction across all cascade-vs-{RF,NN} comparisons within a split; seed 0.

## S2. Definitions
Confusion counts TP, FP, FN, TN. Precision=TP/(TP+FP); Recall=TP/(TP+FN); FPR=FP/(FP+TN); F1=2PR/(P+R); zero denominators → 0.
WTS = αF1 − βFPR + γRecall (α+β+γ=1, ≥0). Expected cost C = π c_FN FNR + (1−π) c_FP FPR + c_NN R_NN.
Brier = mean((p−y)²). ECE (top-label) = Σ_b (n_b/N)|acc_b − conf_b|, 15 equal-width bins on conf=max(p,1−p) ∈ [0.5,1].
Cascade: p=g(RF(z)); conf=max(p,1−p); r=1[conf<τ]; Ĉ = 1[p_NN ≥ .5] if r else 1[p ≥ .5]; R_NN=mean(r). Binary margin |2p−1| and entropy are monotone in conf, hence route identically (unit-tested for margin).
Threshold rule: τ* = argmin R_NN s.t. Recall_val ≥ Recall_val(always-NN) − 0.005 and FPR_val ≤ FPR_val(always-NN) + 0.005; ties → higher val F1.

## S3. Pseudocode
```
PREPROCESS-FIT(fit): fit imputer, log-columns, scaler, one-hot vocab on fit; drop constants; drop j if |ρ(i,j)|>0.95 for an earlier kept i
TRAIN(fit, val): for model in models: for hp in candidates(model)[:3]: fit on fit; score F1 on val; keep best
CALIBRATE(rf, val): g := fit_{none|sigmoid|isotonic}(rf_score(val), y_val)
SELECT-TAU(val): for τ in unique({0.5} ∪ quantiles(conf_val) ∪ {1+1e-9}): simulate cascade on val → (recall,FPR,R_NN); keep feasible; return min R_NN
INFER(x): z := T(x); p := g(RF(z)); if max(p,1-p) < τ*: return 1[NN(z) ≥ .5] else return 1[p ≥ .5]
EVALUATE(model, split): metrics; paired bootstrap & McNemar vs RF and NN on identical rows; Holm
```

## S4. Selected hyper-parameters
```
{
 "dummy": {},
 "lr": {
  "C": 10.0
 },
 "nb": {},
 "dt": {
  "max_depth": null
 },
 "rf": {
  "min_samples_leaf": 1
 },
 "et": {
  "min_samples_leaf": 1
 },
 "hgb": {
  "learning_rate": 0.2
 },
 "mlp": {
  "alpha": 0.0001
 },
 "svm": {
  "C": 10.0,
  "gamma": "scale"
 },
 "knn": {}
}
```
Fit times (seed 0, main variant, 1 core, s) and NN epochs:
| model   |   fit_time_s |   n_features | n_iter   |
|:--------|-------------:|-------------:|:---------|
| dummy   |         0    |          113 | nan      |
| lr      |         2.03 |          113 | [190]    |
| nb      |         0.12 |          113 | nan      |
| dt      |         0.49 |          113 | nan      |
| rf      |         7.72 |          113 | nan      |
| et      |         7.3  |          113 | nan      |
| hgb     |         4.01 |          113 | 95       |
| mlp     |        11.28 |          113 | 32       |
| svm     |         0.4  |          113 | nan      |
| knn     |         0.04 |          113 | nan      |

## S5. Full results (mean over seeds; sd = seed sd; SVM/kNN n=1)
### KDDTest+ (shifted)
| model                    |   n_seeds |   accuracy_mean |   precision_mean |   recall_mean |   fpr_mean |   f1_mean |    f1_sd |   roc_auc_mean |   pr_auc_mean |   r_nn_mean |
|:-------------------------|----------:|----------------:|-----------------:|--------------:|-----------:|----------:|---------:|---------------:|--------------:|------------:|
| mlp                      |         3 |          0.818  |           0.9697 |        0.7021 |     0.029  |    0.8144 |   0.0103 |         0.9231 |        0.9378 |    nan      |
| Cascade[none,orig]       |         3 |          0.8115 |           0.9702 |        0.6901 |     0.028  |    0.8065 |   0.0093 |         0.9605 |        0.9645 |      0.1169 |
| svm                      |         1 |          0.8051 |           0.9666 |        0.6812 |     0.0311 |    0.7992 | nan      |         0.9038 |        0.9323 |    nan      |
| dt                       |         3 |          0.7986 |           0.9502 |        0.6825 |     0.0481 |    0.7942 |   0.0091 |         0.8174 |        0.8292 |    nan      |
| hgb                      |         3 |          0.7956 |           0.9686 |        0.6623 |     0.0284 |    0.7867 |   0.011  |         0.9636 |        0.9681 |    nan      |
| Cascade[isotonic,valsel] |         3 |          0.7884 |           0.9685 |        0.6493 |     0.0279 |    0.7773 |   0.0162 |         0.9151 |        0.9197 |      0      |
| Cascade[sigmoid,valsel]  |         3 |          0.7847 |           0.9682 |        0.6429 |     0.0279 |    0.7725 |   0.0206 |         0.9623 |        0.9651 |      0      |
| et                       |         3 |          0.7843 |           0.9686 |        0.6418 |     0.0275 |    0.772  |   0.0085 |         0.9583 |        0.9612 |    nan      |
| knn                      |         1 |          0.7793 |           0.9681 |        0.6331 |     0.0276 |    0.7656 | nan      |         0.8148 |        0.8332 |    nan      |
| Cascade[none,valsel]     |         3 |          0.777  |           0.9681 |        0.629  |     0.0274 |    0.7624 |   0.018  |         0.9623 |        0.9651 |      0      |
| rf                       |         3 |          0.775  |           0.968  |        0.6254 |     0.0273 |    0.7597 |   0.0167 |         0.9623 |        0.9651 |    nan      |
| lr                       |         3 |          0.7494 |           0.9158 |        0.6164 |     0.0749 |    0.7368 |   0.0085 |         0.8243 |        0.875  |    nan      |
| nb                       |         3 |          0.5127 |           0.967  |        0.1491 |     0.0067 |    0.2583 |   0.0018 |         0.7888 |        0.8736 |    nan      |
| dummy                    |         3 |          0.4308 |           0      |        0      |     0      |    0      |   0      |         0.5    |        0.5692 |    nan      |

### iid hold-out
| model                    |   n_seeds |   accuracy_mean |   precision_mean |   recall_mean |   fpr_mean |   f1_mean |    f1_sd |   roc_auc_mean |   pr_auc_mean |   r_nn_mean |
|:-------------------------|----------:|----------------:|-----------------:|--------------:|-----------:|----------:|---------:|---------------:|--------------:|------------:|
| hgb                      |         3 |          0.9989 |           0.999  |        0.9986 |     0.0008 |    0.9988 |   0.0002 |         1      |        1      |    nan      |
| Cascade[isotonic,valsel] |         3 |          0.9988 |           0.999  |        0.9984 |     0.0009 |    0.9987 |   0.0003 |         0.9999 |        0.9999 |      0      |
| Cascade[sigmoid,valsel]  |         3 |          0.9987 |           0.9989 |        0.9984 |     0.0009 |    0.9986 |   0.0004 |         1      |        1      |      0      |
| rf                       |         3 |          0.9987 |           0.9992 |        0.9979 |     0.0007 |    0.9986 |   0.0004 |         1      |        1      |    nan      |
| Cascade[none,valsel]     |         3 |          0.9987 |           0.9992 |        0.9979 |     0.0007 |    0.9985 |   0.0004 |         1      |        1      |      0      |
| et                       |         3 |          0.9986 |           0.9991 |        0.9978 |     0.0008 |    0.9984 |   0.0001 |         0.9999 |        0.9999 |    nan      |
| Cascade[none,orig]       |         3 |          0.9982 |           0.9988 |        0.9974 |     0.001  |    0.9981 |   0.0002 |         0.9999 |        0.9999 |      0.0037 |
| dt                       |         3 |          0.998  |           0.9976 |        0.9981 |     0.0021 |    0.9979 |   0.0004 |         0.998  |        0.9967 |    nan      |
| mlp                      |         3 |          0.9976 |           0.9979 |        0.997  |     0.0019 |    0.9974 |   0.0002 |         0.9997 |        0.9998 |    nan      |
| knn                      |         1 |          0.9969 |           0.9963 |        0.9969 |     0.0032 |    0.9966 | nan      |         0.9992 |        0.9988 |    nan      |
| svm                      |         1 |          0.9947 |           0.9944 |        0.9942 |     0.0049 |    0.9943 | nan      |         0.9995 |        0.9995 |    nan      |
| lr                       |         3 |          0.9813 |           0.9818 |        0.978  |     0.0158 |    0.9799 |   0.0006 |         0.9974 |        0.9972 |    nan      |
| nb                       |         3 |          0.7075 |           0.9941 |        0.3736 |     0.0019 |    0.5431 |   0.0059 |         0.9745 |        0.9761 |    nan      |
| dummy                    |         3 |          0.5346 |           0      |        0      |     0      |    0      |   0      |         0.5    |        0.4654 |    nan      |

## S6. Exploratory shift-aware validation (not pre-registered)
Whole attack types held out of `fit` and placed in `val` (names per seed below); calibrator and τ selected there. Control rows "RFcal[...] (no NN)" = calibrated RF with τ=0.5. Results: `results/shift_aware/{summary,cost_repricing,threshold_selection}.csv`.
|   seed | held_out_types       |   val_attack_share |   fit_attack_share |
|-------:|:---------------------|-------------------:|-------------------:|
|      0 | teardrop;warezclient |              0.094 |              0.53  |
|      1 | nmap;smurf           |              0.197 |              0.519 |
|      2 | satan;warezclient    |              0.211 |              0.517 |

## S7. Known limitations
See `docs/05_peer_review_report_preliminary.md` and `docs/protocol_deviations.md`.

## S8. Pre-registered replication of the shift-aware result
Pre-registration: `docs/08_preregistration_replication.md` (written before the run). Seeds 10-12; held-out types: {"10": "ipsweep;smurf;warezclient", "11": "guess_passwd;neptune;nmap", "12": "guess_passwd;nmap;smurf"}.
Verdicts: R1 True, R2 True, R3 True, R4 True. Details: `results/shift_aware_replication/hypotheses.json`, `summary_cost.csv`.
Caveats: isotonic calibrator selected tau=0.5 in seeds 10 and 11 (cascade == control there); seed 11's registered rule held out `neptune`.

## S9. Cost-ratio sweep (descriptive)
Files: `results/cost_ratio/component_costs.csv`, `breakeven.csv`; script `scripts/run_cost_ratio_sweep.py`. Break-even rule: cascade faster than always-NN iff R_NN < 1 - t_RF/t_NN.
