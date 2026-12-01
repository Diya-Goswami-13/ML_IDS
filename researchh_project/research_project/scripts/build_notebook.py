"""Builds notebooks/01_complete_research_tutorial.ipynb (then execute with: jupyter nbconvert --to notebook --execute --inplace ...)."""
import nbformat as nbf, pathlib
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# From a weak manuscript to a verifiable study: RF→NN cascades for intrusion detection
**How to use this notebook.** Read top to bottom twice. First pass: run it and read the markdown. Second pass: change a number and predict what happens.
Every plot and table is computed from files in `results/nsl_kdd_standard/` (produced by `scripts/run_experiments.py`) or from live demonstrations below.
Numbers quoted in prose come from the executed run; the cells recompute them, so trust the cells over the prose.

**Scope warning.** Only NSL-KDD was executed (CICIDS2017 was unreachable in the build environment; its loader is implemented and unit-tested on a synthetic fixture only).
""")
code(r"""
import sys, json, pathlib, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt
warnings.filterwarnings("ignore"); pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT)); RUN = ROOT / "results" / "nsl_kdd_standard"
assert RUN.exists(), "Run: python scripts/run_experiments.py --config configs/nsl_kdd.yaml --out results/nsl_kdd_standard"
from src import metrics as M
meta = json.load(open(RUN / "run_metadata.json")); print("executed mode:", meta["mode"], "| python", meta["env"]["python"], "| sklearn", meta["env"]["sklearn"], "| CPU cores", meta["env"]["cpu_count"])
""")

# ------------------------------------------------------------------ 1
md(r"""
## Chapter 1 — The research problem
**Learning objectives:** define network flow, IDS, false alarm, missed attack; distinguish signature vs anomaly detection vs supervised classification; know what a benchmark can and cannot show.

A **network flow/connection record** summarises a conversation between two hosts (duration, bytes, flags, error rates ...). An **intrusion detection system (IDS)** labels each record *normal* or *attack*.
- **Signature-based**: matches known patterns; precise on known attacks, blind to new ones.
- **Anomaly-based**: models "normal" and flags deviations; can see novelty but raises false alarms.
- **Supervised classification** (this work): learn from labelled normal/attack records. It generalises to *variants of attacks it has seen*; it is **not** by itself zero-day detection.

Two error types: a **false positive** (benign flagged) costs analyst time; a **false negative** (attack missed) costs a breach. Their relative cost depends on the **base rate**: if only 0.1% of traffic is malicious, even a 1% false-positive rate buries analysts (chapter 4).

**What this project does:** tests whether routing only the uncertain records of a Random Forest (RF) to a Neural Network (NN) gives a better quality/cost trade-off than either alone — under a leakage-resistant, pre-registered protocol.
**What it does not do:** prove real-time cloud readiness, detect true zero-days, or establish anything about CICIDS2017 (not executed).

**Key takeaways:** benchmarks measure *classification under a fixed distribution*; operational claims need base rates, costs, drift and latency evidence.
""")
# ------------------------------------------------------------------ 2
md(r"""
## Chapter 2 — Reading the original paper critically
**Objectives:** see each defect, its evidence, and where this repo fixes it. The full audit is `docs/01_forensic_audit.md`; the numeric part is reproducible here.
""")
code(r"""
t4 = pd.read_csv(ROOT/"results/audit/table4_wts_audit.csv"); t6 = pd.read_csv(ROOT/"results/audit/table6_wts_audit.csv")
print("Table IV: WTS reported vs recomputed from the paper's own formula and its own (rounded) F1/FPR/Recall")
print(t4[["model","wts_reported","wts_recomputed","abs_diff","beyond_rounding","accuracy_reported","accuracy_implied_by_P_R_FPR"]].to_string(index=False))
print("\nTable VI entries inconsistent with the formula (beyond the 0.0005 rounding bound):", int((t6.abs_diff>0.0005).sum()), "of", len(t6))
print(t6[t6.model=="RF-NN Cascade"].to_string(index=False))
""")
md(r"""
Observations (all verified by the cells above): (i) the headline cascade score does not follow from the paper's formula; (ii) the columns of "Security" and "Balanced" weights *should* score higher than "Default" (more weight on recall, and recall > FPR), but the paper shows lower values; (iii) because the cascade is best on recall, F1 **and** FPR simultaneously, *any* non-negative weights rank it first, so a "sensitivity analysis" proves nothing.
Other defects: no code/seeds; contradictory protocol ("5-fold CV on 80%" and "20% test"); no routing statistics although "~15–20% routed" is stated as a design fact; the dataset-to-dataset accuracy difference is called "transfer" although no model was ever trained on one dataset and tested on the other; "zero-day detection" is claimed without a novelty-aware test.

**Takeaway:** each defect maps to a module: metric tests (`tests/test_metrics.py`), leakage tests, real cascade object (`src/cascade.py`), unseen-attack evaluation (Ch. 15), measured latency (Ch. 14).
""")
# ------------------------------------------------------------------ 3
md(r"""
## Chapter 3 — Dataset exploration (NSL-KDD)
**Objectives:** inspect schema, labels, imbalance, duplicates; identify leakage and shift risks.
NSL-KDD ships as `KDDTrain+` (125,973) and `KDDTest+` (22,544). KDDTest+ is *deliberately harder*: it contains attack types absent from training.
""")
code(r"""
from src.data_loading import load_nsl_kdd, NSL_FEATURES, NSL_CATEGORICAL, overlap_report, file_sha256
tr, te = load_nsl_kdd(ROOT/"data/KDDTrain+.txt", ROOT/"data/KDDTest+.txt")
print("shapes:", tr.shape, te.shape); print("sha256 train:", file_sha256(ROOT/"data/KDDTrain+.txt")[:16], "(matches data/CHECKSUMS.sha256)")
fam = pd.DataFrame({"train": tr.family.value_counts(), "test": te.family.value_counts()}).fillna(0).astype(int); fam["train_%"] = (100*fam.train/fam.train.sum()).round(2); fam["test_%"] = (100*fam.test/fam.test.sum()).round(2); print(fam)
print("\nattack prevalence: train %.3f | test %.3f" % (tr.y.mean(), te.y.mean()))
print("missing values:", int(tr.isna().sum().sum()), int(te.isna().sum().sum()))
print("\nduplicate / overlap report:", overlap_report(tr, te, NSL_FEATURES))
unseen = sorted(set(te.label_name) - set(tr.label_name)); print("\nattack types only in KDDTest+ (%d):" % len(unseen), unseen)
print("test rows from unseen attack types:", int(te.label_name.isin(unseen).sum()), "of", len(te))
fig, ax = plt.subplots(1, 2, figsize=(8, 2.6)); fam[["train","test"]].plot.bar(ax=ax[0], logy=True, title="records per family (log)"); tr.label_name.value_counts().head(12).plot.barh(ax=ax[1], title="top train labels"); plt.tight_layout(); plt.show()
""")
md(r"""
**Implications.** (1) Attack prevalence is ~46–57%, nothing like the 0.1% of real networks → FPR/recall transfer to operations only after *re-pricing* (Ch. 4, 11). (2) R2L/U2R are rare in training but R2L is ~13% of KDDTest+ → majority-class accuracy hides failure (Ch. 15). (3) Seventeen unseen attack types make KDDTest+ a built-in **distribution-shift test**; random splits of KDDTrain+ cannot reveal this. (4) Only 16 internal duplicates in train and 664 test rows identical to a training row — modest here, but must always be measured.
**Takeaway:** the protocol therefore uses *two* evaluation sets: an iid hold-out from KDDTrain+ and the shifted KDDTest+.
""")
# ------------------------------------------------------------------ 4
md(r"""
## Chapter 4 — Mathematical foundations
**Objectives:** derive every metric by hand; separate score / calibrated probability / threshold / label; see why accuracy misleads.

Let malicious = **positive**. Confusion counts: $TP, FP, FN, TN$.
$$\mathrm{Precision}=\tfrac{TP}{TP+FP},\quad \mathrm{Recall}=\tfrac{TP}{TP+FN},\quad \mathrm{FPR}=\tfrac{FP}{FP+TN},\quad F_1=\tfrac{2PR}{P+R},\quad \mathrm{Acc}=\tfrac{TP+TN}{N}.$$
Zero denominators return 0 (documented convention, unit-tested). ROC-AUC = P(score of random attack > score of random benign); PR-AUC summarises precision vs recall and is far more sensitive when attacks are rare.
**WTS (original):** $\mathrm{WTS}=\alpha F_1-\beta\,\mathrm{FPR}+\gamma\,\mathrm{Recall}$, $\alpha+\beta+\gamma=1$.
""")
code(r"""
# A hand-checkable example: 8 flows, 3 attacks
y = np.array([1,1,1,0,0,0,0,0]); yhat = np.array([1,1,0,1,0,0,0,0])
tn, fp, fn, tp = M.confusion_counts(y, yhat); print("TN,FP,FN,TP =", tn, fp, fn, tp)
P, R = tp/(tp+fp), tp/(tp+fn); print("precision=2/3=%.4f recall=2/3=%.4f F1=%.4f FPR=1/5=%.2f accuracy=6/8=%.2f" % (P, R, 2*P*R/(P+R), fp/(fp+tn), (tp+tn)/8))
m = M.compute_metrics(y, yhat); assert abs(m["f1"]-2/3) < 1e-12 and abs(m["fpr"]-0.2) < 1e-12
print("WTS of the manuscript's rounded cascade numbers:", round(M.wts(0.981, 0.012, 0.978), 4), "(manuscript prints 0.687)")
# Accuracy paradox: 99.9% benign traffic, a detector that never alarms
y2 = (np.random.default_rng(0).uniform(size=100000) < 0.001).astype(int); never = np.zeros_like(y2); mm = M.compute_metrics(y2, never)
print("never-alarm detector: accuracy=%.4f recall=%.1f" % (mm["accuracy"], mm["recall"]))
# Base rate: false alerts per true alert at deployment prevalence 0.1%
for fpr in (0.05, 0.012, 0.001): print("FPR %.3f, recall 0.98 -> %.1f false alerts per true alert" % (fpr, M.false_alerts_per_true_alert(fpr, 0.98, 0.001)))
""")
md(r"""
**Score vs probability vs threshold vs label.** A classifier emits a *score* $s(x)$. If $s$ is **calibrated**, then among records with $s\approx0.8$, about 80% are attacks (checked with Brier score and expected calibration error, ECE). A **threshold** $t$ turns the score into a **label** $\hat y=\mathbb 1[s\ge t]$. A random forest's vote fraction is a score but *not* automatically a calibrated probability.
**Takeaways:** report FPR *and* recall *and* prevalence-aware costs; accuracy alone is nearly useless under imbalance.
""")
# ------------------------------------------------------------------ 5
md(r"""
## Chapter 5 — Data leakage and evaluation design
**Objectives:** reproduce a leaky workflow, explain it, then do it correctly; understand splits for network data.

**Classic leak:** select features (or scale, impute, tune) using *all* rows, then cross-validate. Demo: 100 samples, 2,000 *pure-noise* features, random labels. True accuracy must be 50%.
""")
code(r"""
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
rng = np.random.default_rng(0); Xn = rng.normal(size=(100, 2000)); yn = rng.integers(0, 2, 100)
leaky = cross_val_score(LogisticRegression(max_iter=1000), SelectKBest(f_classif, k=20).fit_transform(Xn, yn), yn, cv=5).mean()   # selection saw the validation folds
right = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)), Xn, yn, cv=5).mean()      # selection refit inside each training fold
print("leaky CV accuracy: %.2f   correct (pipeline) CV accuracy: %.2f   truth: 0.50" % (leaky, right))
assert leaky > 0.7 and abs(right-0.5) < 0.2
""")
md(r"""
**Network-flow specifics.** Flows from one campaign/host/day are correlated; a random split puts near-twins on both sides and inflates scores. Prefer *group* (capture day, campaign) or *chronological* splits, and report duplicates. NSL-KDD has no host/time field; its official test set is the nearest thing to a shifted split, so we use it as such (CICIDS2017 would need a capture-day split — loader provides `capture_day`).

**This project's protocol** (`docs/02_preregistration.md`, written before any model was trained):
`KDDTrain+` → 80% *dev* / 20% *iid_test*; *dev* → 75% *fit* / 25% *val*. `fit`: all learning and preprocessing. `val`: model choice among ≤3 candidates, calibration, threshold. `KDDTest+`: scoring only.
""")
code(r"""
from src.preprocessing import build_preprocessor, ValidatedPreprocessor
num = [c for c in NSL_FEATURES if c not in NSL_CATEGORICAL]
from sklearn.model_selection import train_test_split
dev, iid = train_test_split(tr, test_size=0.2, stratify=tr.y, random_state=0); fit, val = train_test_split(dev, test_size=0.25, stratify=dev.y, random_state=0)
assert not (set(fit.index)&set(val.index)) and not (set(dev.index)&set(iid.index)); print({k: len(v) for k, v in dict(fit=fit, val=val, iid_test=iid, shifted_test=te).items()})
pre = ValidatedPreprocessor(build_preprocessor(NSL_CATEGORICAL, num, "corr"), NSL_CATEGORICAL, num).fit(fit, fit.y)
sc = pre.pipeline.named_steps["columns"].named_transformers_["num"].named_steps["scale"]; before = sc.mean_.copy(); pre.transform(te); assert np.array_equal(before, sc.mean_)
print("fitted scaler is unchanged by transforming the shifted test set -> no leakage through preprocessing")
""")
md(r"**Takeaways:** every learned quantity lives inside the pipeline and is fitted on `fit` only (tests in `tests/test_no_leakage.py`); the test sets never choose anything.")
# ------------------------------------------------------------------ 6
md(r"""
## Chapter 6 — Feature engineering and selection
**Objectives:** encode, scale, filter; see what filtering does to counts and accuracy.
Pipeline: median-impute → `log1p` on heavy-tailed non-negative columns (fitted rule) → standardise; one-hot for `protocol_type, service, flag` (unknown categories ignored); drop constants; **Pearson filter** $|\rho|>0.95$ keeping the first member of each correlated group; optional top-$k$ RF importance. All fitted on `fit` only; every removal is recorded with a reason.
""")
code(r"""
fr = pd.read_csv(RUN/"feature_report_corr.csv"); print(fr.status.value_counts().to_dict()); print(fr[fr.status=="removed"].to_string(index=False))
fi = pd.read_csv(RUN/"fit_info.csv"); print("\nfeatures used (seed 0):", fi[(fi.seed==0)&(fi.model=="rf")][["variant","n_features"]].to_dict("records"))
ML = pd.read_csv(RUN/"metrics_long.csv"); A = ML[(ML.split=="test")&(ML.seed==0)&ML.model.isin(["rf","mlp","Cascade[none,orig]"])].pivot_table(index="model", columns="variant", values="f1").round(4)
print("\nF1 on shifted KDDTest+, seed 0 only, by feature set (full=119, corr=113, corr_rf=30 features):"); print(A)
""")
md(r"""
**Reading it.** Dropping 6 near-duplicate columns *helped* the NN on the shifted test set (F1 0.782 → 0.823, seed 0) and left the RF almost unchanged; keeping only the 30 most RF-important features hurt the NN. This is **one seed**, so treat it as a lead, not a result (seed-to-seed F1 sd for the NN is ≈0.01). The manuscript's claim that feature selection "mattered more than expected" was never backed by any numbers; here it is at least measured.
**Why selection must live inside training:** the importance ranking and the correlation matrix are learned from labels/data — computing them on test data is the leak of Ch. 5.
""")
# ------------------------------------------------------------------ 7
md(r"""
## Chapter 7 — Baseline models from first principles
**Objectives:** know what each baseline assumes, optimises and how it fails.
| Model | Idea / objective | Main hyper-parameters (grid ≤3) | Typical failure |
|---|---|---|---|
| Dummy | predict class prior | – | sanity floor |
| Logistic regression | $\min \sum \log(1+e^{-y w^\top x}) + \lambda\|w\|^2$ | C | linear boundary only |
| Gaussian NB | $p(y)\prod_j p(x_j\mid y)$, features independent | – | correlated/one-hot features break independence |
| Decision tree | greedy splits minimising Gini $1-\sum_k p_k^2$ | max_depth | high variance, overfits |
| Random forest | bagged, feature-subsampled trees; vote fraction | min_samples_leaf (200 trees, depth ≤30) | confident-but-wrong under shift |
| Extra-trees | random split points | min_samples_leaf | same family as RF |
| HistGradientBoosting | additive trees fit to loss gradients | learning_rate | needs care on shift |
| SVM (RBF) | max-margin, $K=e^{-\gamma\|x-x'\|^2}$ | C, γ | $O(n^2)$ → **fitted on ≤15k-row subsample here** |
| kNN | majority of 5 nearest | k=5 | distance meaningless in high-dim, slow |
| MLP | stacked affine+ReLU, Adam | alpha (L2) | needs scaling, can overfit |
Equal tuning budget: ≤3 candidates each, chosen by validation F1 (seed 0), then reused for other seeds. Heavy baselines (SVM, kNN) run on seed 0 only.
""")
code(r"""
S = pd.read_csv(RUN/"summary.csv"); view = lambda sp: S[S.split==sp].sort_values("f1_mean", ascending=False)[["model","n_seeds","accuracy_mean","recall_mean","fpr_mean","f1_mean","f1_sd","pr_auc_mean","r_nn_mean"]].round(4)
print("== shifted KDDTest+ =="); print(view("test").to_string(index=False)); print("\n== iid hold-out =="); print(view("iid_test").to_string(index=False))
print("\nselected hyper-parameters:", json.load(open(RUN/"hyperparameters_selected.json")))
""")
md(r"**Takeaways:** on the iid hold-out every model except Naive Bayes and (slightly) logistic regression scores ≈0.99+ — that test cannot discriminate between models. The shifted test spreads them from 0.26 to 0.81 F1. Note PR-AUC of cascade rows mixes two models' scores and is not comparable to single-model PR-AUC.")
# ------------------------------------------------------------------ 8
md(r"""
## Chapter 8 — Neural-network internals
**Objectives:** forward pass, loss, backprop, Adam, regularisation, early stopping — and map code to equations.
Architecture used: input $d=113$ → 128 → 64 → 32 → 1 (logistic output). Layer $k$: $h^{(k)}=\mathrm{ReLU}(W^{(k)}h^{(k-1)}+b^{(k)})$; output $\hat p=\sigma(w^\top h^{(L)}+b)$; loss (binary cross-entropy + L2) $\mathcal L=-\tfrac1n\sum[y\log\hat p+(1-y)\log(1-\hat p)]+\tfrac{\alpha}{2n}\sum\|W\|^2$.
Backprop applies the chain rule layer by layer; **Adam** keeps running means of the gradient and its square to scale each step; **early stopping** halts when a held-out 10% of the *fit* data stops improving for 8 epochs; **batch** = 256. *Deviation:* the manuscript's dropout (0.3) is not available in scikit-learn's MLP; we use L2 + early stopping.
""")
code(r"""
from sklearn.neural_network import MLPClassifier
rng = np.random.default_rng(0); X = rng.normal(size=(400, 2)); y = (X[:,0]*X[:,1] > 0).astype(int)
mlp = MLPClassifier(hidden_layer_sizes=(3,), activation="relu", max_iter=2000, random_state=0).fit(X, y)
x = X[:1]; W1, W2 = mlp.coefs_; b1, b2 = mlp.intercepts_
h = np.maximum(0, x @ W1 + b1); z = h @ W2 + b2; p = 1/(1+np.exp(-z))       # the equations, by hand
print("x =", x.round(3)); print("hidden h =", h.round(3)); print("logit z = %.4f  ->  p = %.4f" % (z.item(), p.item()))
assert np.allclose(p.ravel(), mlp.predict_proba(x)[:,1]); print("manual forward pass == sklearn predict_proba")
g = 1.0 - mlp.predict_proba(x)[0,1] if y[0]==1 else mlp.predict_proba(x)[0,1]; print("true label", y[0], "-> dLoss/dz = p - y = %.4f" % (p.item()-y[0]))
""")
code(r"""
fi = pd.read_csv(RUN/"fit_info.csv"); print(fi[(fi.model=="mlp")][["seed","variant","fit_time_s","n_iter","hyperparameters"]].round(2).to_string(index=False))
""")
md(r"**Takeaways:** the NN is a differentiable stack of the same affine+nonlinearity unit; it stopped early (17–32 epochs across runs) rather than at the 60-epoch cap, so training did converge by the early-stopping rule.")
# ------------------------------------------------------------------ 9
md(r"""
## Chapter 9 — Random-forest confidence
**Objectives:** bootstraps, voting, probabilities; why confidence ≠ correctness.
A forest averages $T$ trees trained on bootstrap samples with random feature subsets; $\hat p_{RF}(x)$ is the average leaf class fraction. Confidence $\mathrm{conf}(x)=\max(\hat p,1-\hat p)$. Under *shift*, trees can agree on a wrong answer — agreement is not truth.
""")
code(r"""
z = np.load(RUN/"predictions_seed0.npz", allow_pickle=True)
def conf_table(split):
    p, y = z[f"p_rf_raw|{split}"], z[f"y|{split}"]; conf = np.maximum(p, 1-p); pred = (p>=.5).astype(int)
    bins = pd.cut(conf, [0.5, .6, .7, .8, .9, .99, 1.0001], include_lowest=True); d = pd.DataFrame({"bin": bins, "correct": pred==y})
    return d.groupby("bin", observed=True).correct.agg(["size","mean"]).rename(columns={"size":"n","mean":"observed_accuracy"})
for sp in ("iid_test","test"): print("RF confidence vs accuracy,", sp); print(conf_table(sp).round(4)); print()
p, y = z["p_rf_raw|test"], z["y|test"]; hc_wrong = int((((p>=.5)!=y) & (np.maximum(p,1-p)>=.99)).sum()); print("shifted test: errors made with RF confidence >= 0.99:", hc_wrong)
""")
md(r"""
**Reading it.** On the iid hold-out confidence tracks accuracy closely. On the shifted set the RF is badly **over-confident**: in the 0.6–0.99 confidence bins the observed accuracy is only ≈28–41% (the table above), and even the ≥ 0.99 bin is not error-free, leaving a few hundred errors made with confidence ≥ 0.99. Those can **never** be rescued by a cascade that only forwards *low*-confidence records. This is the structural limit of confidence-gated routing.
""")
# ------------------------------------------------------------------ 10
md(r"""
## Chapter 10 — The RF→NN cascade
**Objectives:** trace the routing by hand; understand calibration, the sweep, validation-only thresholds, and invocation-vs-wall-clock.

$$p(x)=\text{(calibrated) }\hat P_{RF}(\text{attack}\mid x),\quad \mathrm{conf}(x)=\max(p,1-p),\quad r(x)=\mathbb 1[\mathrm{conf}(x)<\tau]$$
$$C(x)=\begin{cases}\mathbb 1[p_{NN}(x)\ge .5] & r(x)=1\\ \mathbb 1[p(x)\ge .5] & r(x)=0\end{cases}\qquad R_{NN}=\tfrac1N\sum_i r(x_i),\quad \text{invocation reduction}=1-R_{NN}.$$
The manuscript never said what $P_{RF}$ is; if it were $P(\text{attack})$, confidently-*benign* flows (small $P$) would be routed. We use max-class probability. In the binary case margin $|2p-1|$ and entropy are monotone functions of it, so they route identically — extra "confidence measures" only matter in multiclass or with a different signal.

**Hand trace** (mirrors `tests/test_cascade.py`):
""")
code(r"""
from src.cascade import RFNNCascade, confidence_from_prob
class StubRF:
    def __init__(s, p): s.p = np.array(p)
    def predict_proba(s, X): return np.c_[1-s.p, s.p]
class StubNN:
    def __init__(s): s.rows_seen = 0
    def predict_proba(s, X): s.rows_seen += len(X); return np.c_[np.zeros(len(X)), np.ones(len(X))]   # NN always says "attack"
P = [0.99, 0.60, 0.10, 0.45]; nn = StubNN(); out = RFNNCascade(StubRF(P), nn, tau=0.75).predict_detailed(np.zeros((4,2)))
print(pd.DataFrame({"P(attack)": P, "conf": confidence_from_prob(np.array(P)).round(2), "routed": out.routed, "final": out.y_pred}))
print("NN invoked on", nn.rows_seen, "of 4 records -> R_NN =", out.nn_rate)
assert out.routed.tolist() == [False, True, False, True] and nn.rows_seen == 2
""")
code(r"""
SW = pd.read_csv(RUN/"threshold_sweep.csv"); sel = pd.read_csv(RUN/"threshold_selection.csv")
print(sel[sel.variant=="corr"].groupby("model")[["tau","val_r_nn"]].agg(["min","max"]).round(3)); print("\nreal cascade == offline simulation:", sel.real_equals_simulated.dropna().all())
fig = plt.figure(); 
for cal in ("none","sigmoid","isotonic"):
    d = SW[(SW.variant=="corr")&(SW.split=="test")&(SW.seed==0)&(SW.calibrator==cal)]; plt.plot(d.r_nn, d.f1, label=cal)
d = SW[(SW.variant=="corr")&(SW.split=="val")&(SW.seed==0)&(SW.calibrator=="none")]; plt.plot(d.r_nn, d.f1, "k--", label="validation (iid)")
plt.xlabel("NN routing rate R_NN"); plt.ylabel("F1"); plt.title("Routing sweep. Validation is flat; the shifted test is not"); plt.legend(); plt.show()
E = pd.read_csv(RUN/"efficiency.csv"); print(E[["component","batch_us_per_record","batch_throughput_rps","single_p50_ms","r_nn"]].round(4).to_string(index=False))
""")
md(r"""
**What the numbers say.**
1. *Validation-only threshold selection:* the rule "minimise $R_{NN}$ s.t. non-inferiority to always-NN on validation" returned $\tau=0.5$ (never route) in every seed and for every calibrator, because the iid validation set cannot distinguish RF from NN (flat dashed line). A threshold chosen on iid validation data therefore **cannot anticipate distribution shift** — an honest negative result for the "validated threshold" idea.
2. The fixed $\tau=0.75$ from the manuscript routes ≈12% of the shifted test records (≈0.4% on iid) — an invocation reduction of ≈88%, so the "≈80%" claim is plausible *in count terms on this data* — and recovers most of the NN's advantage over the RF.
3. **Invocation reduction is not a speed-up:** the cascade must still run the RF on every record, and here one RF prediction costs ≈7× more than an NN prediction in batch and ≈90× in single-record mode. The cascade's latency is therefore ≈ RF latency and *higher* than always-NN. The premise "the NN is the expensive stage" is false for this small MLP and this RF.
""")
# ------------------------------------------------------------------ 10b
md(r"""
## Chapter 10b — Shift-aware validation: an exploratory run and a pre-registered replication
**Objectives:** understand why the validation split mattered; separate *routing* from *re-thresholding*; read a replication honestly.

In Chapter 10 the validation rule picked $\tau=0.5$ because the validation set looked like the training set. We therefore ran a variant in which **whole attack types are held out of `fit` and placed only in `val`**; calibrators and $\tau$ are chosen there. This was designed *after* seeing the main results, so it is **exploratory** (`scripts/run_shift_aware.py`). It also contains a **control** the main run lacked: the calibrated RF *alone* (threshold $0.5$ on calibrated probability, the NN never invoked).
""")
code(r"""
SA = ROOT/"results/shift_aware"; sm = pd.read_csv(SA/"summary.csv"); cr = pd.read_csv(SA/"cost_repricing.csv").set_index("model")
t = sm[sm.split=="test"].set_index("model")[["accuracy","recall","fpr","f1","r_nn","unseen_recall"]].round(3)
print("EXPLORATORY shift-aware validation, KDDTest+ (mean of 3 seeds):"); print(t.to_string())
cas, ctl, nnm = "Cascade[sigmoid,valsel]", "RFcal[sigmoid] (no NN)", "mlp"
print("\nsigmoid cascade F1 %.3f | calibrated RF WITHOUT NN F1 %.3f | NN F1 %.3f" % (t.loc[cas,"f1"], t.loc[ctl,"f1"], t.loc[nnm,"f1"]))
print("FPR: control %.3f vs NN %.3f" % (t.loc[ctl,"fpr"], t.loc[nnm,"fpr"]))
assert t.loc[ctl,"f1"] > t.loc[cas,"f1"] > t.loc[nnm,"f1"] and t.loc[ctl,"fpr"] > 3*t.loc[nnm,"fpr"]
print("\nexpected cost per record (c_FN=10, c_FP=1):"); print(cr.loc[[nnm, ctl, cas], ["cost_pi0.5_cFN10","cost_pi0.01_cFN10"]].round(3).to_string())
""")
md(r"""
**Reading it.** The calibrated cascade beats the NN on F1, which looks like a win for routing — until the control shows that the *no-NN* calibrated RF is better still. The calibrator, fitted on validation data containing novel attacks, moves the RF's decision boundary toward "attack". That raises recall **and** the false-positive rate (several times the NN's). Because F1 depends on prevalence, the ranking changes when costs are priced at a realistic attack rate: at $\pi=1\%$ the NN is cheapest; at $\\pi=0.5$ (close to the test set's ≈57% attack share) the re-thresholded RF is. *A control condition is what separated "routing helps" from "re-thresholding helps".*

**Pre-registered replication.** To avoid trusting a post-hoc result, `docs/08_preregistration_replication.md` fixed — before running — new seeds (10–12), a different hold-out rule (one eligible type per family DoS/Probe/R2L) and four hypotheses R1–R4. Evaluate them yourself:
""")
code(r"""
RP = ROOT/"results/shift_aware_replication"; h = json.load(open(RP/"hypotheses.json")); rs = pd.read_csv(RP/"summary_cost.csv").set_index("model")
print({k: h[k]["supported"] for k in ("R1","R2","R3","R4")}); print("held-out types per seed:", h["held_out_types"])
print("\nR1 calibrated-RF-without-NN F1 per seed (sigmoid):", h["R1"]["sigmoid"]["f1_ctl"], "| raw RF:", h["R1"]["sigmoid"]["f1_rf"], "| NN:", h["R1"]["sigmoid"]["f1_nn"])
print("R2 cascade minus its own no-NN control, mean F1:", {c: round(h["R2"][c]["mean_cascade_minus_control_f1"],4) for c in ("sigmoid","isotonic")}, "per seed (isotonic):", h["R2"]["isotonic"]["per_seed"])
print("R3 FPR control %.3f vs NN %.3f | cost pi=.5: %.3f vs %.3f | cost pi=.01: %.3f vs %.3f" % (h["R3"]["fpr_ctl"], h["R3"]["fpr_nn"], h["R3"]["cost_ctl_pi0.5"], h["R3"]["cost_nn_pi0.5"], h["R3"]["cost_ctl_pi0.01"], h["R3"]["cost_nn_pi0.01"]))
print("R4 sigmoid tau per seed:", h["R4"]["tau_sigmoid"])
assert all(h[k]["supported"] for k in ("R1","R2","R3","R4"))
""")
md(r"""
**Honest caveats (also in the paper).** (i) For the isotonic calibrator the selected $\tau$ stayed at 0.5 in two seeds, so "cascade = control" there is true by construction — R2 is only informative for sigmoid. (ii) The registered rule held out the very large `neptune` type in one seed, giving an extreme split; it was kept as registered. (iii) Still one dataset and one hold-out scheme.
**Takeaways:** always add the *no-NN control*; a result designed after seeing data needs a pre-registered replication before you trust it; report F1 *and* prevalence-priced cost.
""")
# ------------------------------------------------------------------ 11
md(r"""
## Chapter 11 — The scoring metric: WTS vs a cost-based utility
**Objectives:** compute WTS from predictions; test whether it adds information; see weight sensitivity.
Problems with $\mathrm{WTS}=\alpha F_1-\beta\mathrm{FPR}+\gamma\mathrm{Recall}$: $F_1$ and Recall both reward true positives (redundant); weights have no cost meaning; no dependence on attack prevalence; range $[-0.3,0.7]$ makes differences look tiny.
Alternative (defined and tested here): expected cost per record at deployment prevalence $\pi$:
$$C=\pi\,c_{FN}\,\mathrm{FNR}+(1-\pi)\,c_{FP}\,\mathrm{FPR}+c_{NN}R_{NN}.$$
FPR and FNR do not depend on test prevalence, so a benchmark result can be re-priced for a realistic $\pi$. Units: cost of one false alarm ($c_{FP}=1$); $c_{FN}$ is "how many false alarms one missed attack is worth".
""")
code(r"""
W = pd.read_csv(RUN/"wts_and_cost.csv"); R = pd.read_csv(RUN/"rank_agreement.csv")
t = W[(W.split=="test")&(W.model!="dummy")].set_index("model")[["f1","fpr","recall","wts_default","wts_high_vol","wts_security","wts_balanced","cost_pi0.01_r10","cost_pi0.001_r100"]].round(4)
print("WTS recomputed from ACTUAL outputs (shifted test, mean of seeds) and cost at pi=1% (c_FN=10) and pi=0.1% (c_FN=100):"); print(t.sort_values("wts_default", ascending=False).to_string())
print("\nRank agreement (Kendall tau) between WTS-default and other rankings:"); print(R.round(3).to_string(index=False))
""")
md(r"""
**Reading it.** Ranking by WTS-default is *identical* to ranking by F1 (Kendall τ = 1) on both evaluation sets: WTS adds no ranking information here. A prevalence-aware cost ranking disagrees (τ ≈ 0.7–0.77): at 0.1% prevalence and $c_{FN}=100$ the best model on the iid set changes (see `top1_by_cost`). Whether the *differences* matter is a separate question (Ch. 13): at the iid set they are ≈0.0001 F1.
**Takeaway:** keep WTS only as a reproduced baseline; use explicit costs and a Pareto view (recall, FPR, $R_{NN}$, latency) for decisions.
""")
# ------------------------------------------------------------------ 12
md(r"""
## Chapter 12 — Reproducible experiments
**Objectives:** run the pipeline, read configs/logs/artifacts, rerun without contaminating the test set.
```
python scripts/download_data.sh            # NSL-KDD + checksum
python scripts/run_experiments.py --config configs/smoke.yaml --out results/smoke          # plumbing only (never report!)
python scripts/run_experiments.py --config configs/nsl_kdd.yaml --out results/nsl_kdd_standard
python scripts/summarize_results.py results/nsl_kdd_standard ; python scripts/make_figures.py results/nsl_kdd_standard paper/figures
```
""")
code(r"""
import yaml; print(yaml.safe_load(open(RUN/"config_used.yaml"))); print(sorted(p.name for p in RUN.iterdir()))
print("\nlog tail:"); print("".join(open(RUN/"run.log").readlines()[-3:]))
""")
md(r"""
**Rules for rerunning honestly.** (1) Change hyper-parameters, features or thresholds only by looking at `val` — never at `iid_test` / `KDDTest+`. (2) If you do look at test results and then change something, record it in `docs/protocol_deviations.md` and treat that test set as spent. (3) Seeds change splits, initialisation and bootstraps; the run uses 3. (4) The saved artifact `artifacts/cascade_seed0.joblib` bundles preprocessor + RF + NN + calibrators + thresholds + environment, so inference reproduces the same transforms.
""")
# ------------------------------------------------------------------ 13
md(r"""
## Chapter 13 — Evaluation and statistical reasoning
**Objectives:** confusion matrices, CIs, paired tests, effect sizes, practical vs statistical significance.
Models are compared on the **same test rows**: exact **McNemar** test on discordant pairs (A right/B wrong vs the reverse), **paired bootstrap** for F1/recall/FPR differences (1000 resamples), **Holm** correction over all comparisons. Seeds are repeated *training* runs, not independent experiments; the sd over 3 seeds is a rough indicator only.
""")
code(r"""
P = pd.read_csv(RUN/"paired_stats.csv"); print(P[P.split=="test"][["a","b","a_only_correct","b_only_correct","p_holm","f1_diff","f1_ci_low","f1_ci_high","recall_diff","fpr_diff"]].round(4).to_string(index=False))
print("\niid hold-out:"); print(P[P.split=="iid_test"][["a","b","a_only_correct","b_only_correct","p_holm","f1_diff","f1_ci_low","f1_ci_high"]].round(5).to_string(index=False))
hyp = json.load(open(RUN/"hypotheses.json")); print("\nH1 (cascade beats both RF and NN on F1), shifted:", {k: v["supported"] for k, v in hyp["test"]["H1"].items()})
print("H2 (F1 within 0.005 of always-NN AND >=80% fewer invocations), shifted:", {k: (round(v["f1_delta_vs_always_nn"],4), round(v["invocation_reduction"],3), v["supported"]) for k, v in hyp["test"]["H2"].items()})
print("H5:", hyp["H5"])
""")
md(r"""
**Interpretation (shifted KDDTest+, seed 0).** The original cascade beats the RF by ≈+0.044 F1 (CI excludes 0, p_Holm≈0) and is *worse* than always-NN by ≈−0.012 F1 (CI excludes 0). So **H1 is not supported** (cascade does not exceed the better single model) and **H2 narrowly fails**: invocation reduction ≈88% satisfies the 80% claim but the F1 deficit exceeds the pre-registered 0.005 margin. On the iid set the differences between RF, cascade and NN are ≈0.0001–0.001 F1: statistically detectable with 25k rows for some pairs, practically irrelevant.
**Takeaway:** a p-value tells you a difference is not zero, not that it matters; always report effect sizes with CIs and the operating cost.
""")
# ------------------------------------------------------------------ 14
md(r"""
## Chapter 14 — Efficiency and deployment
**Objectives:** interpret latency/throughput/memory honestly; list what live deployment needs.
Measurement protocol (`src/benchmarking.py`): 1 warm-up + 5 repeats (median, IQR) for batch inference on all 22,544 KDDTest+ rows; 300 randomly chosen single records for per-record latency (p50/p95); `tracemalloc` peak for Python allocations; single CPU core, no concurrency. Batch and single-record numbers must never be compared with each other.
""")
code(r"""
E = pd.read_csv(RUN/"efficiency.csv"); print(E.round(4).to_string(index=False)); print("\nenvironment:", meta["env"])
nn_, rf_ = E[E.component=="NN"].iloc[0], E[E.component=="RF"].iloc[0]; print("\nRF/NN cost ratio: batch %.1fx, single-record %.0fx" % (rf_.batch_us_per_record/nn_.batch_us_per_record, rf_.single_p50_ms/nn_.single_p50_ms))
""")
md(r"""
**Deployment is more than a benchmark.** A live cloud IDS needs flow extraction at line rate, feature parity between training and production (training/serving skew), model/threshold versioning, drift monitoring and retraining, adversarial robustness (evasion, poisoning), SOC integration and alert triage, and multi-tenant data governance. An offline benchmark on a 1998-era-derived dataset establishes none of these. Also note the caveat on cost: a *larger* NN, GPU-bound inference or a 1000-tree forest would change the RF/NN cost ratio — the cascade's value is therefore a property of the cost ratio, not of the idea.
""")
# ------------------------------------------------------------------ 14b
md(r"""
## Chapter 14b — When would the cascade actually be faster? (cost-ratio sweep)
**Objectives:** derive and test a break-even condition. Let $t_{RF}$ and $t_{NN}$ be per-record inference costs. The cascade costs $t_{RF}+R_{NN}\,t_{NN}$ (RF on every record, NN on a fraction), so it beats always-NN iff $$R_{NN} < 1-\frac{t_{RF}}{t_{NN}}.$$ We timed forests (25–200 trees) against MLPs (128-64-32 up to 2048-1024-512) with `scripts/run_cost_ratio_sweep.py` (descriptive; the MLPs were trained for two epochs only because inference cost does not depend on convergence).
""")
code(r"""
CR = ROOT/"results/cost_ratio"; cc = pd.read_csv(CR/"component_costs.csv"); be = pd.read_csv(CR/"breakeven.csv")
print(cc.round(3).to_string(index=False)); b = be[be.rf=="200 trees"].set_index("nn")[["batch_ratio_nn_over_rf","breakeven_Rnn_batch","single_ratio_nn_over_rf","breakeven_Rnn_single"]].round(3)
print("\n200-tree forest: break-even R_NN (cascade faster iff observed R_NN is below it)"); print(b.to_string())
R_obs = pd.read_csv(RUN/"summary.csv").query("split=='test' and model=='Cascade[none,orig]'").r_nn_mean.iloc[0]
print("\nobserved R_NN on shifted data: %.3f" % R_obs); print("faster than always-NN in BATCH mode?", {k: bool(R_obs < v) for k, v in b.breakeven_Rnn_batch.items()})
print("faster than always-NN in SINGLE-RECORD mode?", {k: bool(R_obs < v) for k, v in b.breakeven_Rnn_single.items()})
assert not any(R_obs < v for v in b.breakeven_Rnn_single)
""")
md(r"""
**Reading it.** In batch mode the cascade wins only when the NN is large enough (break-even rises from ≈0 for small MLPs to a large fraction for the widest ones). In single-record mode — typical for streaming alerts — scikit-learn's forest per-call overhead keeps the NN cheaper even at the widest size, so the cascade is never faster here. Absolute timings in this sweep come from a later session and differ slightly from Chapter 14; use the *ratios*. **Takeaway:** the cascade's value is a property of the cost ratio, not of the idea.
""")
# ------------------------------------------------------------------ 15
md(r"""
## Chapter 15 — Failure analysis and limitations
**Objectives:** inspect real false negatives/positives; tie claims to evidence; list untested assumptions.
""")
code(r"""
F = pd.read_csv(RUN/"per_family.csv"); f = F[F.split=="test"].groupby("model").mean(numeric_only=True)
cols = ["normal_specificity","DoS_recall","Probe_recall","R2L_recall","U2R_recall","seen_attack_types_recall","unseen_attack_types_recall"]
print(f.loc[["rf","hgb","mlp","svm","dt","Cascade[none,orig]","Cascade[sigmoid,valsel]"], cols].round(3).to_string())
pred = z["Cascade[none,orig]|test"]; y = z["y|test"]; fn_mask = (y==1)&(pred==0); fp_mask = (y==0)&(pred==1)
fn = te[fn_mask].label_name.value_counts().rename("missed"); tot = te[te.y==1].label_name.value_counts().rename("total"); tab = pd.concat([fn, tot], axis=1).dropna(); tab["miss_rate"] = (tab.missed/tab.total).round(3); tab["seen_in_train"] = tab.index.isin(set(tr.label_name))
print("\nCascade[orig] false negatives by attack name (top 12 by count):"); print(tab.sort_values("missed", ascending=False).head(12).to_string())
print("\nfalse positives:", int(fp_mask.sum()), "of", int((y==0).sum()), "benign; most frequent services:", te[fp_mask].service.value_counts().head(5).to_dict())
""")
md(r"""
**What the evidence supports.** Recall on **R2L is ≈1–17%** for single models and on **attack types never seen in training ≈28–47%** for single models; no model reaches even 50% on unseen types. Hence "zero-day detection" is **not supported**; what is supported is *partial* detection of novel variants by a supervised classifier. Misses concentrate on a handful of attack names (table above): several are unseen types (`processtable`, `snmpguess`, `mailbomb`, `snmpgetattack`, `httptunnel`), but the two largest are **seen** in training — `guess_passwd` (every record missed) and `warezmaster` (≈2/3 missed). So being in the training set does not guarantee detection: KDDTest+ also shifts the distribution *within* known types. Both effects are properties of how KDDTest+ was constructed.
**Limitations (all untested here):** CICIDS2017 not executed; no temporal/host grouping available in NSL-KDD; NN is scikit-learn MLP without dropout; SVM trained on a 15k subsample; hyper-parameter budgets tiny (≤3); 3 seeds; no adversarial evaluation; the NSL-KDD test set is itself reused by the whole literature (hold-out contamination); no live-traffic or streaming evaluation; cost parameters are illustrative.
""")
# ------------------------------------------------------------------ 16
md(r"""
## Chapter 16 — Reproducing the research
1. `python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt`
2. `sh scripts/download_data.sh` (NSL-KDD; checks `data/CHECKSUMS.sha256`). For CICIDS2017 see `data/README.md` (not executed here).
3. `python -m pytest -q tests` → expect **24 passed**.
4. `python scripts/run_experiments.py --config configs/smoke.yaml --out results/smoke` (≈3 s; plumbing only).
5. `python scripts/run_experiments.py --config configs/nsl_kdd.yaml --out results/nsl_kdd_standard` (**measured ≈5 min** on 1 core, ≈230 MB peak RSS, in the build sandbox).
6. `python scripts/summarize_results.py results/nsl_kdd_standard`; `python scripts/make_figures.py results/nsl_kdd_standard paper/figures`.
7. `python scripts/run_shift_aware.py results/shift_aware` (exploratory) and `python scripts/run_shift_aware_replication.py results/shift_aware_replication && python scripts/evaluate_replication.py results/shift_aware_replication` (pre-registered; needs `results/nsl_kdd_standard/hyperparameters_selected.json`); then `python scripts/run_cost_ratio_sweep.py results/cost_ratio`.
8. `jupyter nbconvert --to notebook --execute --inplace notebooks/01_complete_research_tutorial.ipynb`.
**Troubleshooting.** *Different numbers by ±0.01 F1*: library versions (see `run_metadata.json`); RF/MLP results depend on sklearn version and BLAS. *`SchemaError`*: input columns differ from the expected schema — that is intended behaviour. *Memory*: use `configs/smoke.yaml` or reduce `n_trees`.
""")
# ------------------------------------------------------------------ 17
md(r"""
## Chapter 17 — Research defense (questions a reviewer would ask)
**Q1. Is the cascade novel?** No as an algorithm: confidence-gated cascades/selective classification are generic. The contribution here is an *evaluation*: it measures when gating helps (shifted data, ≈12% routing recovers most of the NN gain), when it cannot (confident errors, Ch. 9) and when it is pointless (iid data; RF ≥ NN).
**Q2. Why is $\tau$ not tuned on the test set?** Pre-registration: τ is either the manuscript's fixed 0.75 or chosen on validation. The post-hoc sweep on the test set is descriptive only.
**Q3. Your validation rule chose τ=0.5. Isn't that a failure?** In the main protocol it is a finding: iid validation data cannot reveal shift sensitivity. We then tried a shift-aware validation set (held-out attack *types*; Chapter 10b) — exploratory first, then replicated under a pre-registered design. τ becomes non-degenerate, but the control shows the gain is re-thresholding of the RF (with a much higher FPR), not NN routing.
**Q4. Why isn't latency improved?** Because the RF runs on every record and costs ≈7–90× an NN call here. Invocation reduction is a count, not time. Chapter 14b gives the break-even: batch-mode gains need a large NN; single-record mode never favours the cascade in this setup.
**Q5. Is the NN comparison fair?** Same split, same features, ≤3-candidate validation tuning each; but the NN is an sklearn MLP (no dropout), tuning is tiny, 3 seeds. Conclusions about NN vs RF are specific to this setup.
**Q6. Why keep WTS?** To reproduce the baseline and show it ranks exactly like F1 here; alternative: prevalence-aware cost.
**Q7. Do the CIs reflect all uncertainty?** No: bootstraps resample test rows for a fixed trained model (seed 0); seed variation is reported separately (n=3). Neither covers dataset-selection or hyper-parameter uncertainty.
**Q8. Does this say anything about cloud security?** No more than the dataset does: NSL-KDD is derived from 1998 DARPA traffic, not cloud traffic. Statements are limited to this benchmark.
**Q9. Are results comparable to published 99% accuracy?** Our iid hold-out reaches ≈99.9% — and that number is what makes published accuracies unreliable: the same models get ≈78–82% on KDDTest+.
""")
# ------------------------------------------------------------------ 18
md(r"""
## Chapter 18 — Self-assessment (with checked solutions)
Try each before running the solution cell.
1. A detector has TP=90, FN=10, FP=50, TN=850. Compute precision, recall, FPR, F1.
2. Same detector, but attacks are 0.1% of traffic (recall and FPR unchanged). False alerts per true alert?
3. RF probabilities [0.97, 0.52, 0.08, 0.30] and τ=0.75: which rows go to the NN, and what is $R_{NN}$?
4. Why is "scale on all data, then split" a leak even though labels are not used?
5. A paper reports WTS 0.687 from F1=.981, FPR=.012, Recall=.978, weights (.5,.3,.2). Is that right?
6. Model A: F1 0.9990, Model B: F1 0.9988 on 25,000 rows. Is A "better"?
7. A paper claims "80% fewer NN inferences". Which three additional measurements are needed before claiming a speed-up?
""")
code(r"""
tp, fn_, fp_, tn_ = 90, 10, 50, 850; P = tp/(tp+fp_); R = tp/(tp+fn_); FPR = fp_/(fp_+tn_); print("1) precision %.3f recall %.3f FPR %.4f F1 %.3f" % (P, R, FPR, 2*P*R/(P+R)))
print("2) %.1f false alerts per true alert" % M.false_alerts_per_true_alert(FPR, R, 0.001))
p = np.array([0.97, 0.52, 0.08, 0.30]); conf = np.maximum(p, 1-p); routed = conf < 0.75; print("3) conf", conf.round(2), "routed rows", np.where(routed)[0].tolist(), "R_NN", routed.mean()); assert routed.tolist() == [False, True, False, True]
print("4) scaler mean/variance (and imputation, one-hot vocab) learned from test rows leak test distribution into training; fit inside the training fold only.")
print("5) recomputed %.4f != 0.687 -> the reported value is not reproducible from the stated formula" % M.wts(.981,.012,.978))
from src.statistical_analysis import paired_bootstrap
print("6) differences of 0.0002 F1 on 25k rows are far below seed-to-seed sd (~0.0002-0.0004 here): not evidence of superiority without a paired test and a cost argument.")
print("7) (i) per-record latency of RF+NN stages, (ii) end-to-end throughput vs always-NN under the same batching, (iii) quality at the routed rate on a shifted set / confidence-calibration check.")
""")
md(r"""
**Final takeaways.** (1) Evaluate on both iid and shifted data; (2) compute everything from predictions; (3) a cascade's benefit is conditional on cost ratio and shift; (4) pre-register, then report negative results.
""")
nb = nbf.v4.new_notebook(); nb.cells = C; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
pathlib.Path("notebooks").mkdir(exist_ok=True); nbf.write(nb, "notebooks/01_complete_research_tutorial.ipynb"); print("cells:", len(C))
