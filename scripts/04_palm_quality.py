"""Palm-vein quality measures, sample utility, validity, ROI failures and the utility-trained quality model.

Outputs (outputs/palm/):
  <ds>_quality.json    per-sample values of the seven measures, the background fraction, U and U_std
  <ds>_validity.json   Spearman correlation of every measure with U and U_std (Fig. 3A)
  roi_failures.json    operational ROI failures and their sensitivity to the darkness threshold
  quality_inputs.json  palm-vein quality per sample used by the fusion models:
                       frangi (Eq. 4), utility_model (utility-trained) and handcrafted (GBM baselines)
    python scripts/04_palm_quality.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpab import io, metrics, paths, protocol as P  # noqa: E402
from fpab.palm import miura, quality as Q, roi  # noqa: E402

SIGMA = io.load_json("palm", "sigma_selection.json")["sigma"]
inputs = {"frangi": {}, "utility_model": {}, "handcrafted": {}}
failures = {"rule": f"more than {100 * roi.ROI_FAILURE_SHARE:.0f}% of the ROI darker than {roi.ROI_FAILURE_DARK} grey levels"}
for ds in paths.DATASETS:
    C, V = io.crops(ds), io.veins(ds)
    sids = sorted(C)
    X = np.stack([C[s] for s in sids])
    Vm = np.stack([V[s] for s in sids])
    hands = np.array([P.hand_of(s) for s in sids])
    sess = np.array([P.session_of(s, ds) for s in sids])
    M = Q.all_measures(X, Vm)
    M["Background fraction (negated)"] = -Q.background_fraction(X)
    # utility from the scores within each hand; standardised utility from the all-ROI score matrix
    U = np.zeros(len(sids))
    for h in sorted(set(hands)):
        k = np.flatnonzero(hands == h)
        U[k] = Q.utility(miura.similarity(Vm[k], Vm[k]), hands[k], sess[k], ds == "vera")
    za = io.load_npz("palm", f"{ds}_all_scores.npz")
    assert za["sids"].tolist() == sids
    Ustd = Q.standardised_utility(za["S"].astype(np.float64), hands, sess, ds == "vera")
    io.save_json({"sids": sids, "U": U.tolist(), "U_std": Ustd.tolist(), **{k: v.tolist() for k, v in M.items()}},
                 "palm", f"{ds}_quality.json")
    val = {k: {"U": round(metrics.spearman(v, U), 6), "U_std": round(metrics.spearman(v, Ustd), 6),
               "n_distinct": int(len(np.unique(np.round(v, 6))))} for k, v in M.items()}
    if ds == "casia":                                     # CASIA ROIs contain essentially no background pixels
        val["Background fraction (negated)"].update({"U": None, "U_std": None})
    val["rho_U_std_vs_U"] = round(metrics.spearman(Ustd, U), 6)
    io.save_json(val, "palm", f"{ds}_validity.json")
    for k, v in val.items():
        print(ds, k, v)
    # ROI failures
    frac = Q.background_fraction(X)
    fail = roi.roi_failures(X)
    pu = (rankdata(U) - 1) / (len(U) - 1)
    failures[ds] = {"n_rois": len(sids), "n_fail": int(fail.sum()), "pct_fail": round(100 * float(fail.mean()), 2),
                    "n_hands": int(len(set(hands[fail]))), "fail_ids": [s for s, f in zip(sids, fail) if f],
                    "mean_utility_percentile": round(float(pu[fail].mean()), 3) if fail.any() else None,
                    "sensitivity": {f"dark<{d}": int(((X.reshape(len(X), -1) < d).mean(1) > roi.ROI_FAILURE_SHARE).sum())
                                    for d in (25, 30, 35, 40)},
                    "background_median_range_in_failures": [float(np.median(x[x < roi.ROI_FAILURE_DARK])) for x in X[fail]]
                    if fail.any() else None,
                    "p0.1_of_other_rois": float(np.percentile(X[~fail], 0.1)),
                    "share_max": round(float(frac.max()), 4)}
    print(ds, "ROI failures", {k: v for k, v in failures[ds].items() if k != "fail_ids"})
    # quality inputs of the fusion models
    inputs["frangi"][ds] = {s: float(q) for s, q in zip(sids, M[Q.MEASURES[0]])}
    pool_b = P.pool_samples(ds, "B")
    pop = sorted(set(pool_b) | ({f"{h}_{n:02d}" for h in P.sigma_selection_hands() for n in range(1, 7)} if ds == "casia" else set()))
    inputs["handcrafted"][ds] = {s: v for s, v in Q.handcrafted_quality({s: C[s] for s in pop}).items() if s in set(pool_b)}

# ---------------------------------------------------------------- utility-trained quality (trained on CASIA Pool A)
C = io.crops("casia")
train = [f"{h}_{n:02d}" for h in P.sigma_selection_hands() for n in range(1, 7)]
V = io.veins("casia")
Vt = np.stack([V[s] for s in train])
S = miura.similarity(Vt, Vt)
S = (S + S.T) / 2
hands = np.array([P.hand_of(s) for s in train])
target = np.array([(S[k, (hands == hands[k]) & (np.arange(len(train)) != k)].mean() - S[k, hands != hands[k]].mean())
                   / (S[k, hands != hands[k]].std() + 1e-9) for k in range(len(train))])
F = np.array([Q.utility_features(C[s], SIGMA) for s in train])
model, oof = Q.fit_utility_model(F, target, hands)
print("utility model, hand-grouped 5-fold CV Spearman:", round(metrics.rank_corr(oof, target), 3))
oof = dict(zip(train, oof))
for ds in paths.DATASETS:
    Cd = io.crops(ds)
    need = sorted(set(P.pool_samples(ds, "A")) | set(P.pool_samples(ds, "B")))
    pred = model.predict(np.array([Q.utility_features(Cd[s], SIGMA) for s in need]))
    inputs["utility_model"][ds] = {s: float(oof.get(s, v)) for s, v in zip(need, pred)}
io.save_json(inputs, "palm", "quality_inputs.json")
io.save_json(failures, "palm", "roi_failures.json")
