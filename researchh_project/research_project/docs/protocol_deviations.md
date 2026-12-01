# Protocol deviations and build notes (all disclosed)
1. NN: scikit-learn `MLPClassifier`, no dropout (no PyTorch/TF available in the sandbox).
2. SVM trained on a stratified ≤15,000-row subsample; SVM and kNN run on seed 0 only (`heavy_seeds: [0]`).
3. Hyper-parameter selection (≤3 candidates/model, by validation F1) performed on seed 0 and reused for seeds 1–2.
4. Validation data is used both for model selection and for calibration/threshold selection (test sets untouched).
5. Feature-set ablations (`full`, `corr_rf`) and efficiency/statistics (paired tests) use seed 0 only.
6. CICIDS2017 not executed (host blocked in the sandbox). Loader is tested on a synthetic fixture only.
7. The sandbox filesystem was reset mid-build; the pre-registration, code and data were recreated unchanged (identical data checksums) *before* the standard run; scikit-learn moved from 1.8 to 1.9.1. A first smoke run (old environment) was discarded; all reported results are from the post-reset environment.
8. A first attempt to run the standard configuration in the background was killed by the sandbox when the tool call ended (no results produced); it was rerun detached.
9. The post-hoc threshold sweep on test data is descriptive and was not used to select anything.
10. `scripts/run_shift_aware.py` (held-out attack types in validation) was designed AFTER the main results were seen and is exploratory; it adds a control (calibrated RF with no NN) that the pre-registration did not contain. Its outcome changes how the calibration result is interpreted (boundary shift, not routing).
11. Replication (docs/08_preregistration_replication.md) was pre-registered before it was run; no design parameter was changed afterwards. Noted consequence of the registered rule: seed 11 held out `neptune`, giving an extreme fit/val split; kept as registered.
