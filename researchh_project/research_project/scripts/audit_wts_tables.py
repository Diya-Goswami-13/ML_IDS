"""Forensic recomputation of the original manuscript's Tables IV and VI (numbers as printed, rounded). Output: results/audit/*.csv"""
from __future__ import annotations
import csv, pathlib
OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "audit"; OUT.mkdir(parents=True, exist_ok=True)
T4 = {"RF-NN Cascade": (.991,.984,.978,.981,.012,.687), "Neural Network": (.985,.972,.969,.970,.018,.673),
      "Random Forest": (.978,.965,.958,.961,.029,.664), "SVM": (.942,.931,.924,.927,.053,.632),
      "KNN": (.924,.910,.903,.906,.071,.601), "Decision Tree": (.913,.901,.895,.898,.085,.581),
      "Naive Bayes": (.886,.863,.851,.857,.112,.543)}            # acc, precision, recall, f1, fpr, WTS(default)
T6 = {"RF-NN Cascade": [.687,.673,.664,.632], "Neural Network": [.673,.657,.651,.621], "Random Forest": [.664,.648,.645,.614],
      "SVM": [.632,.614,.603,.571], "KNN": [.601,.582,.570,.539], "Decision Tree": [.581,.564,.551,.521], "Naive Bayes": [.543,.524,.510,.480]}
CONFIGS = {"Default": (.5,.3,.2), "High-Vol": (.4,.4,.2), "Security": (.3,.2,.5), "Balanced": (.5,.2,.3)}
BOUND = 0.0005   # max WTS error from rounding F1/FPR/Recall to 3 d.p. (weights sum to 1)
wts = lambda f1, fpr, rec, a, b, g: a*f1 - b*fpr + g*rec
r4, r6 = [], []
for m,(acc,p,r,f1,fpr,rep) in T4.items():
    c = wts(f1,fpr,r,.5,.3,.2); odds = (p/(1-p))*fpr/r; pi = odds/(1+odds)
    r4.append(dict(model=m, wts_reported=rep, wts_recomputed=round(c,4), abs_diff=round(abs(rep-c),4), beyond_rounding=abs(rep-c)>BOUND,
        f1_from_P_R=round(2*p*r/(p+r),4), f1_reported=f1, implied_prevalence=round(pi,3), accuracy_implied_by_P_R_FPR=round(pi*r+(1-pi)*(1-fpr),4), accuracy_reported=acc))
for m,rep in T6.items():
    _,_,r,f1,fpr,_ = T4[m]
    for (n,(a,b,g)),rv in zip(CONFIGS.items(), rep):
        c = wts(f1,fpr,r,a,b,g); r6.append(dict(model=m, config=n, alpha=a, beta=b, gamma=g, wts_reported=rv, wts_recomputed=round(c,4), abs_diff=round(abs(rv-c),4)))
for fn, rows in (("table4_wts_audit.csv",r4),("table6_wts_audit.csv",r6)):
    with open(OUT/fn,"w",newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"Table IV: {sum(x['beyond_rounding'] for x in r4)}/7 WTS values disagree with the printed formula beyond rounding")
print(f"Table VI: {sum(x['abs_diff']>BOUND for x in r6)}/28 entries disagree beyond rounding")
print("rank by accuracy == rank by recomputed WTS:", sorted(T4,key=lambda m:-T4[m][0]) == sorted(T4,key=lambda m:-wts(T4[m][3],T4[m][4],T4[m][2],.5,.3,.2)))
print("cascade weakly dominates all models on recall, F1, FPR:", all(T4["RF-NN Cascade"][i]>=T4[m][i] for m in T4 for i in (2,3)) and all(T4["RF-NN Cascade"][4]<=T4[m][4] for m in T4))
