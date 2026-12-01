# Notebook review (01_complete_research_tutorial.ipynb)
Method: re-executed top to bottom (62 cells, 22 code cells, 0 errors, all in-notebook assertions pass); every number quoted in markdown prose was compared with the printed cell output.

## Added
- Chapter 10b: exploratory shift-aware validation (with the no-NN control) and the pre-registered replication R1-R4 (asserted in code).
- Chapter 14b: cost-ratio sweep and the break-even rule R_NN < 1 - t_RF/t_NN, evaluated against the observed R_NN.
- Chapter 16: commands for the new experiments; Chapter 17 Q3/Q4 updated.

## Prose corrections found by the review
1. Ch. 15 claimed misses "concentrate on a few unseen attack names". Wrong: the two largest are *seen* types (guess_passwd: all missed; warezmaster: ~2/3 missed). Rewritten (shift also occurs within known types).
2. Ch. 9 understated over-confidence under shift (0.6-0.99 confidence bins have only ~28-41% observed accuracy). Rewritten.
3. Ch. 10b priced the "test prevalence" case at pi=0.5 while the test set is ~57% attacks; wording made precise.
4. Earlier (before this review): Ch. 8 epoch count (17-32, not 30-40) and R2L recall range (1-17%) were already corrected.

## Verified unchanged
Ch. 3 data facts, Ch. 6 feature counts and seed-0 F1s, Ch. 10 routing rates and real==simulated check, Ch. 11 Kendall tau (1.0 vs F1; 0.72-0.77 vs cost), Ch. 13 effect sizes, Ch. 14 RF/NN ratios (7.4x batch, 93x single-record).

## Remaining notebook gaps
`02_error_analysis.ipynb` (planned) is not created; Ch. 15 contains the error analysis inline.
