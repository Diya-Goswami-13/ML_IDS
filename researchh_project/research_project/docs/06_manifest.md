# Project manifest

| Path | Purpose |
|---|---|
| `docs/01_forensic_audit.md` | Stage 1 audit: math, experimental, reference and novelty findings + remediation |
| `docs/02_preregistration.md` | Hypotheses/protocol fixed before training |
| `docs/04_claim_verification_original_paper.csv` | Verdict on each claim of the ORIGINAL manuscript against our evidence |
| `docs/05_peer_review_report_preliminary.md` | Simulated rigorous review of the current code/experiments |
| `docs/protocol_deviations.md` | All disclosed deviations and build notes |
| `src/data_loading.py` | NSL-KDD + CICIDS2017 loaders, schema validation, overlap report |
| `src/preprocessing.py` | Leakage-safe pipeline, correlation/importance feature reduction |
| `src/metrics.py` | Metrics, WTS, expected cost, Brier/ECE |
| `src/calibration.py` | Sigmoid/isotonic calibration |
| `src/baselines.py` | Baselines, grids, scores |
| `src/neural_network.py` | MLP definition |
| `src/cascade.py` | RFNNCascade + routing functions |
| `src/threshold_selection.py` | Sweeps and validation-only threshold rule |
| `src/statistical_analysis.py` | McNemar, paired bootstrap, Holm |
| `src/benchmarking.py` | Latency/throughput/memory timing |
| `src/evaluation.py` | Family recall, F1-vs-R_NN area |
| `src/experiment_runner.py` | Config-driven pipeline |
| `src/plotting.py` | Figures from result files |
| `scripts/run_experiments.py` | CLI runner |
| `scripts/summarize_results.py` | Summaries, WTS/cost ranking, hypothesis verdicts |
| `scripts/audit_wts_tables.py` | Recompute original WTS tables |
| `scripts/make_figures.py` | Figure CLI |
| `scripts/build_notebook.py` | Generates the tutorial notebook |
| `scripts/download_data.sh` | Data download + checksum |
| `configs/smoke.yaml` | Plumbing-only config |
| `configs/nsl_kdd.yaml` | Standard reproducible config |
| `notebooks/01_complete_research_tutorial.ipynb` | 18-chapter executed teaching notebook |
| `tests/` | 24 automated tests (metrics, preprocessing, cascade, leakage, loaders) |
| `results/nsl_kdd_standard/` | All measured outputs (CSV/JSON/NPZ, logs; model artefacts excluded from this package for size) |
| `results/audit/` | Recomputed Table IV/VI of the original paper |
| `paper/figures/` | 5 figures generated from results |
| `data/README.md` | Data provenance/instructions |

| `paper/manuscript.docx`, `paper/manuscript.pdf` | 5-page IEEE-style manuscript (two-column) |
| `paper/build_manuscript.js`, `paper/manuscript_numbers.json`, `paper/results_tables.csv` | Builder and the exported numbers every manuscript figure/number derives from |
| `paper/references_verification.csv` | Which references were verified and which were not |
| `docs/07_claim_verification_new_manuscript.csv` | Claim → artifact matrix for the new manuscript |
| `scripts/export_manuscript_numbers.py` | Result files → manuscript numbers |

## Not yet created (do not look for them)
`notebooks/02_error_analysis.ipynb`, a peer review of the manuscript text itself, CICIDS2017 results.

Added: `paper/supplementary_material.md`, `scripts/run_shift_aware.py`, `results/shift_aware/`.
Added: `docs/08_preregistration_replication.md`, `scripts/run_shift_aware_replication.py`, `scripts/evaluate_replication.py`, `results/shift_aware_replication/`.
Added: `scripts/run_cost_ratio_sweep.py`, `results/cost_ratio/`.
Added: `docs/09_notebook_review.md` (notebook review log); notebook now includes Chapters 10b and 14b.
