# Stage 1 — Forensic audit of "Machine Learning-Based Intrusion Detection in Cloud Computing"

Evidence base: the attached manuscript (text, 7 tables, 4 figures, 23 references); recomputation in `scripts/audit_wts_tables.py`
(outputs `results/audit/table4_wts_audit.csv`, `table6_wts_audit.csv`). Nothing below depends on re-running any model.

## A. Verdict in one paragraph
The manuscript contains **no executed experiment that a reader can verify**: no code, no seeds, no hyper-parameters for the NN, no routing
statistics, no confusion matrices, no timing protocol. Its headline numbers are internally inconsistent with its own formulas, its
"sensitivity analysis" cannot be right, one of its central textual claims is contradicted by its own table, and several statements about
"transfer", "zero-day detection" and "80% fewer inferences" are asserted rather than measured.

## B. Mathematical / numerical findings (all recomputed)
| # | Finding | Evidence | Severity |
|---|---|---|---|
| M1 | Reported cascade WTS 0.687 ≠ formula value 0.6825 from the paper's own rounded F1/FPR/Recall | 0.5(0.981)−0.3(0.012)+0.2(0.978)=0.6825; max rounding error of any WTS entry is 0.0005 | High |
| M2 | **5 of 7** Table IV WTS values disagree with the printed formula beyond rounding; KNN, DT, NB are off by 0.011–0.022 | `table4_wts_audit.csv` | High |
| M3 | **26 of 28** Table VI entries disagree with the formula. Weight sets that put *more* weight on recall (Security 0.3/0.2/0.5, Balanced 0.5/0.2/0.3) should give *higher* scores than Default for every model (recall≈F1≈0.9, FPR≈0.01); the table shows lower scores (e.g. cascade 0.664 and 0.632 vs formula 0.781 and 0.782) | `table6_wts_audit.csv` | High |
| M4 | The text says SVM "drops from rank three for raw accuracy to rank four for WTS". Ranking by accuracy and by WTS is **identical** in Table IV (SVM is 4th in both) | rank comparison in audit script | High (false statement) |
| M5 | The text compares cascade "0.687 vs 0.657" under High-Volume weights; 0.687 is the Default column, the High-Vol cascade entry is 0.673 | Table VI vs text | Medium |
| M6 | The cascade weakly dominates every other model on recall, F1 and FPR, so **any** non-negative weighting yields rank 1. The "sensitivity analysis" can therefore not discriminate anything; WTS adds no information beyond Pareto dominance in this table | audit script | High (for the WTS contribution) |
| M7 | "Best WTS" column in Table VI is *lower* than the Default column for several models (RF 0.662 vs 0.664) — a maximum cannot be smaller than one of its members | Table VI | Medium |
| M8 | Accuracy, precision, recall and FPR cannot all hold on one pooled test set: P/R/FPR imply prevalence ≈0.39–0.46 and cascade accuracy 0.984, not 0.991 (NN 0.977 vs 0.985, RF 0.965 vs 0.978). Table V shows pooled values are the *mean of the two datasets' values*, which breaks this identity — i.e. metrics were averaged across datasets with different prevalences | `accuracy_implied_by_P_R_FPR` column | Medium |
| M9 | WTS has range [−0.3, 0.7] for default weights, F1 and Recall are strongly correlated (both reward TP), FPR enters linearly and independent of prevalence. A benchmark-prevalence F1 says nothing about deployment base rates; no cost interpretation exists for the weights | derivation | High (conceptual) |
| M10 | Symbol γ is used both for the WTS recall weight and the RBF-kernel width; Eq. 14 is the hard-margin SVM but C=10 is a soft-margin parameter; Eq. 12 writes RF as a mode of tree outputs but the cascade uses a probability P_RF(x) that is never defined (P(attack)? max-class probability? vote fraction?). With P_RF = P(attack), Eq. 19–20 would route *confidently benign* traffic to the NN | Sec. IV | High |
| M11 | The 80% invocation reduction is derived from an *assumed* 15–20% routing rate ("~15–20% of connections") stated in the method section before any experiment; it is a count, not a latency/cost saving, and RF inference on all records is still paid | Sec. IV-D, V-C | High |

## C. Experimental-design findings
| # | Finding | Severity |
|---|---|---|
| E1 | Protocol is self-contradictory: "5-fold cross-validation on an 80% split" **and** "20% held out as test". Which folds produced the reported means? Where were τ, hyper-parameters and the 23/34-feature subsets chosen? Not stated. | High |
| E2 | Feature selection (correlation filter + RF importance) is described as part of preprocessing with no statement that it was fitted on training data only; the Discussion says 80-feature runs were compared with 34-feature runs "in the earlier testing phases" — i.e. model-selection on unspecified data. | High |
| E3 | NSL-KDD ships with an official train/test split in which the test set contains attack types absent from training; the paper never says which was used. (In our own run: 17 attack types in KDDTest+ are unseen in KDDTrain+; 664 KDDTest+ rows have feature vectors identical to a training row.) | High |
| E4 | CICIDS2017 is treated as clean. Independent work found flow-construction and labelling defects in it (Engelen, Rimmer, Joosen, IEEE S&P Workshops 2021, pp. 7–12, doi:10.1109/SPW53761.2021.00009 — verified). Table I lists 80 features / 2,830,743 rows without discussing duplicates, ±inf/NaN values, or the repeated column. | High |
| E5 | The two datasets have different feature schemas and label semantics. "Δ Acc." between datasets is a difference between two **independent within-dataset experiments**, but the text calls it evidence that the representation "transferred" and is a measure of generalization (Sec. III-D, VII-B). No cross-dataset training/testing was performed. | High (false interpretation) |
| E6 | Training times in Table III are prefixed "~"; no hardware-timing protocol, no repeated measures, no inference latency/throughput despite Problem Statement (C) promising them. NB/DT/KNN rows are listed "baseline" but SVM/RF/NN as "proposed" — standard algorithms are not contributions. | Medium |
| E7 | No class-imbalance evidence: no per-family recall or confusion matrix, yet R2L/U2R failure is asserted and SMOTE proposed. No confidence intervals, tests, or seeds anywhere; "significantly" is used without a test. | High |
| E8 | The datasets are balanced-ish benchmarks (attack prevalence 46–57% in NSL-KDD); the motivating FPR argument assumes 99.9% benign traffic. Reported FPRs cannot be turned into SOC-load claims without re-pricing at that prevalence. | Medium |
| E9 | "Zero-day / polymorphic" detection is claimed in the Abstract and Conclusion. A supervised classifier on a labelled benchmark with attack families in both splits does not evaluate that; only the unseen-attack-type subset of KDDTest+ speaks to it, and the paper never examines it. | High |
| E10 | Conclusion calls the classifiers "SIEM models" and says "all four … proposed SIEM models"; Intro says "four datasets" (two used) and "three classifiers" (seven reported). Signature-IDS appears in Table III but has no results. | Medium |

## D. Reference audit
Verified-looking: [2] Tavallaee et al. 2009; [10] Sharafaldin et al. ICISSP 2018 pp.108–116; [12] Aburomman & Reaz, Appl. Soft Comput. 38:360–372 (2016); [14] Amiri et al., JNCA 34(4):1184–1199 (2011); [17] Diro & Chilamkurti, FGCS 82:761–768 (2018); [19] Modi et al., JNCA 36(1):42–57 (2013); [22] Buczak & Guven, IEEE COMST 18(2):1153–1176 (2016) — *to be re-verified in Stage 8 against DOIs*.
Problems found without any lookup:
- Mixed styles: author–year in Sec. II-B/E vs numeric elsewhere; years disagree with the list (Aburomman "2017" vs 2016; Javaid "2019" vs ref [15] 2016; Amiri "2016" vs ref [14] 2011).
- **Misattributions**: Cortes & Vapnik (1995, SVM) cited for "RF feature importance"; Han, Kamber & Pei [5] cited for NSL-KDD's re-balancing; Aburomman & Reaz [12] (SVM-kNN-PSO ensemble) said to demonstrate Gini-importance feature pruning on NSL-KDD — that is not the subject of that paper as titled; Javaid et al. [15] described as "highest reported improvement over published state-of-the-art".
- Ref [20] Spathoulas & Katsikas: page range given (38–54) to be checked; the statement "3% FPR creates thousands of alarms per hour" is attributed to it but unsupported in the manuscript (it is simple arithmetic that depends on traffic volume).
- Ref [11] (remote-sensing RF) and [3], [4], [13], [18], [21], [23] are listed but several are never cited in the text.
- Table I says NSL-KDD originates from "CAIDA / Univ. of New Brunswick". Verified: NSL-KDD was created at the University of New Brunswick by Tavallaee et al. (CISDA 2009, doi:10.1109/CISDA.2009.5356528) as a de-duplicated selection from KDD'99; CAIDA is not its source.

## E. Novelty audit (preliminary — literature check completes in Stage 8)
- **RF→NN cascade.** Confidence-gated cascades and "reject option / selective classification" are long-established generic ideas (cascaded classifiers; learning with a reject option; selective classification). Using a tree ensemble to gate a neural network is an engineering instance, not a new algorithm. The defensible question is empirical: *does it improve the quality–cost trade-off, and does calibration matter?* — we test exactly that and report negatives.
- **WTS.** A fixed linear combination of F1, FPR and Recall (with 'FPR' sign-flipped) is a composite metric of the same kind as many ad-hoc scores; F1 and Recall are redundant, it has no cost semantics and ignores prevalence. We keep it as a *baseline metric*, show where it agrees/disagrees with a prevalence-aware expected-cost utility (this project's alternative), and make no novelty claim for it.
- **Research gap we can defend:** a leakage-resistant, pre-registered evaluation of confidence-gated cascades that reports invocation *count* vs measured *wall-clock*, calibration effects, and behaviour under benchmark shift (seen vs unseen attack types) — rather than yet another accuracy table.
- References for the above (all now verified, see `paper/references_verification.csv`): Arp et al., "Dos and Don'ts of Machine Learning in Computer Security", USENIX Security 2022; Sommer & Paxson, "Outside the Closed World", IEEE S&P 2010; Axelsson, "The base-rate fallacy and the difficulty of intrusion detection", ACM TISSEC 2000; Guo et al., "On calibration of modern neural networks", ICML 2017; Geifman & El-Yaniv, "Selective classification for deep neural networks", NeurIPS 2017.

## F. Prioritised weaknesses → remediation (what this repository does)
1. Unverifiable results → full pipeline, seeds, configs, logged outputs, CSV/JSON artefacts (`src/`, `configs/`, `results/`).
2. WTS arithmetic errors → recompute from actual predictions (`scripts/summarize_results.py`), unit tests incl. the 0.6825 case (`tests/test_metrics.py`); original formula untouched.
3. WTS has no deployment meaning → prevalence-aware expected-cost utility + sensitivity grid; rank-agreement analysis (H6).
4. Cascade claims unmeasured → real cascade object logging routing, invocation counts, batch & single-record latency; offline simulation proven equal to the real object (`real_equals_simulated`).
5. Protocol/leakage → pre-registered splits, `fit`-only preprocessing in a Pipeline, tests demonstrating that test data cannot alter fitted state.
6. Dataset misuse → NSL-KDD official split respected; iid hold-out vs shifted test; seen/unseen attack-type recall; duplicates reported; CICIDS2017 loader implemented but **not executed** (data unreachable here) and labelled so.
7. Statistics → 3 seeds, paired bootstrap CIs, exact McNemar with Holm correction, effect sizes.
8. Over-claims (zero-day, transfer, SIEM, "four datasets") → removed or scoped in the rewritten manuscript.
9. References → full verification pass in Stage 8.
