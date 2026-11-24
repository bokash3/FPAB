"""Analyses behind Figs. 2, 5 and 7 and the error-versus-discard, diagnostic and common-test-set tables.

  face_edc.json            face error-versus-discard on the CASIA pairings (all comparisons and distinct ones)
  palm_edc.json            comparison-level error-versus-discard of the palm vein with the Frangi quality
  score_shape.json         ArcFace genuine and impostor scores by eDifFIQA(L) quintile (Fig. 5A)
  llr_curves.json          fitted face LLR curves (Fig. 5D) and the support of the impostor calibration scores
  high_score_check.json    effect of the extrapolated region above the impostor range on the reported errors
  diagnostics_<ds>.json    error attribution, oracle, quality ranks of the failing trait, errors by quintile (Fig. 7)
  fused_edc.json           fused error-versus-discard (selective evaluation, Fig. 7C)
  common_test_set.json     per-pairing EER (mean and SD) and FNMR over the 20 pairings

    python scripts/10_analyses.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpab import io, metrics, paths, protocol as P  # noqa: E402
from fpab.fusion import llr as L  # noqa: E402
from fpab.fusion.calibration import face_calibration_pairs  # noqa: E402

FQ = io.load_json("face", "quality.json")
FD = io.face_data()
NAMES = {"hand": "Hand-crafted", "norm": "ArcFace feature norm", "T": "eDifFIQA(T)", "S": "eDifFIQA(S)", "M": "eDifFIQA(M)", "L": "eDifFIQA(L)"}

# ---------------------------------------------------------------- face EDC (CASIA pairings, threshold at FMR 1%)
gs, gp, imp, G, I = [], [], [], {}, {}
for s in range(P.N_PAIRINGS):
    R = P.face_records("casia", s)
    for i in R:
        for q in R[i]["test"]:
            for j in R:
                for e in R[j]["enrollment"]:
                    v = FD.score(q, e)
                    (G if i == j else I)[tuple(sorted((q, e)))] = v
                    if i == j:
                        gs.append(v)
                        gp.append((q, e))
                    else:
                        imp.append(v)
gs, imp = np.array(gs), np.array(imp)
thr = np.quantile(imp, 0.99)
grid = np.arange(0, 0.31, 0.05)
gu = list(G)
gus, imu = np.array([G[k] for k in gu]), np.array(list(I.values()))
thr_u = np.quantile(imu, 0.99)
edc = {"n_genuine": len(gs), "n_impostor": len(imp), "n_distinct_genuine": len(gu), "discard": grid.round(2).tolist()}
for m in [m for m in NAMES if m in FQ]:
    Q = FQ[m]
    gq = np.array([min(Q[a], Q[b]) for a, b in gp])
    o = np.argsort(gq)
    c = [100 * np.mean(gs[o[int(round(d * len(o))):]] < thr) for d in grid]
    gq_u = np.array([min(Q[a], Q[b]) for a, b in gu])
    ou = np.argsort(gq_u)
    cu = [100 * np.mean(gus[ou[int(round(d * len(ou))):]] < thr_u) for d in [0, .1, .2, .3]]
    edc[NAMES[m]] = {"EDC": [round(float(x), 6) for x in c], "spearman": round(metrics.rank_corr(gq, gs), 6),
                     "reduction_at_30": round(100 * (c[0] - c[-1]) / c[0], 6),
                     "distinct": {"EDC": [round(float(x), 6) for x in cu], "spearman": round(metrics.rank_corr(gq_u, gus), 6)}}
    print("face EDC", NAMES[m], edc[NAMES[m]]["EDC"], edc[NAMES[m]]["spearman"])
io.save_json(edc, "analysis", "face_edc.json")

# ---------------------------------------------------------------- palm comparison-level EDC (Frangi, one pairing)
pedc = {}
for ds in paths.DATASETS:
    S0 = io.load_pickle("llr", f"{ds}_L_frangi_ten.pkl")[0]
    y, sv, qp = S0["lab"], S0["sV"], S0["qp"]
    t = np.quantile(sv[~y], 0.99)
    g, gq = sv[y], qp[y]
    o = np.argsort(gq, kind="mergesort")
    c = [100 * np.mean(g[o[int(round(d * len(o))):]] < t) for d in [0, .1, .2, .3]]
    rng = np.random.default_rng(0)
    rnd = [np.mean([100 * np.mean(g[rng.permutation(len(g))[int(round(d * len(g))):]] < t) for _ in range(200)]) for d in [0, .1, .2, .3]]
    pedc[ds] = {"EDC": [round(float(x), 6) for x in c], "random": [round(float(x), 6) for x in rnd],
                "spearman": round(metrics.rank_corr(gq, g), 6), "n_genuine": int(y.sum()), "distinct_q": int(len(np.unique(gq)))}
io.save_json(pedc, "analysis", "palm_edc.json")

# ---------------------------------------------------------------- score distributions by face-quality quintile
q = FQ["L"]
keys = sorted(set(FD.emb) & set(q))
by = {}
for k in keys:
    by.setdefault(P.face_identity(k), []).append(k)
GP = [(a, b) for ks in by.values() for i, a in enumerate(ks) for b in ks[i + 1:]]
r = np.random.default_rng(0)
IP = [(keys[a], keys[b]) for a, b in zip(r.integers(0, len(keys), 200000), r.integers(0, len(keys), 200000))
      if P.face_identity(keys[a]) != P.face_identity(keys[b])]
sg, qg = np.array([FD.score(a, b) for a, b in GP]), np.array([min(q[a], q[b]) for a, b in GP])
si, qi = np.array([FD.score(a, b) for a, b in IP]), np.array([min(q[a], q[b]) for a, b in IP])
edges = np.quantile(np.r_[qg, qi], [0, .2, .4, .6, .8, 1])
tg = np.quantile(si, 0.99)
shape = []
for k in range(5):
    gm = (qg >= edges[k]) & (qg <= edges[k + 1])
    im = (qi >= edges[k]) & (qi <= edges[k + 1])
    shape.append({"quintile": k + 1, "n_gen": int(gm.sum()), "gen_mean": round(float(sg[gm].mean()), 6), "gen_sd": round(float(sg[gm].std()), 6),
                  "imp_mean": round(float(si[im].mean()), 6), "imp_sd": round(float(si[im].std()), 6),
                  "imp_p99.9": round(float(np.quantile(si[im], .999)), 6), "EER_within": round(metrics.eer(sg[gm], si[im]), 6),
                  "FNMR@global_FMR1%": round(100 * float((sg[gm] < tg).mean()), 6), "FMR@global_thr": round(100 * float((si[im] >= tg).mean()), 6)})
io.save_json(shape, "analysis", "score_shape.json")

# ---------------------------------------------------------------- face LLR curves and calibration support (CASIA, pairing 0)
used = set(P.face_identity_of_subject("casia", 0).values())
pairs, y = face_calibration_pairs(FD, used, np.random.default_rng(0))
s = np.array([FD.score(a, b) for a, b in pairs])
qq = np.array([min(q[a], q[b]) for a, b in pairs])
M = {k: L.fit(np.c_[s, qq], y, kind) for k, kind in [("add", "add"), ("tensor", "ten")]}
levels = np.quantile(qq[y == 1], [.1, .3, .5, .7, .9])
grid_s = np.linspace(-0.1, 0.85, 96)
curves = {"q_levels": levels.tolist(), "s_grid": grid_s.round(3).tolist()}
for k, m in M.items():
    curves[k] = {f"q{i}": L.llr(m, np.c_[grid_s, np.full_like(grid_s, lv)]).round(2).tolist() for i, lv in enumerate(levels)}
Gs, Is = s[y == 1], s[y == 0]
b = np.digitize(qq, np.quantile(qq, [.2, .4, .6, .8]))
curves["support"] = {"n_gen": int(len(Gs)), "n_imp": int(len(Is)), "imp_max": round(float(Is.max()), 4),
                     "imp_p99_9": round(float(np.percentile(Is, 99.9)), 4), "n_gen_above_imp_max": int((Gs > Is.max()).sum()),
                     "gen_p99_by_quintile": {f"Q{k + 1}": round(float(np.percentile(s[(b == k) & (y == 1)], 99)), 3) for k in range(5)}}
io.save_json(curves, "analysis", "llr_curves.json")

# ---------------------------------------------------------------- high-score region (face score above 0.6)
hs = {}
for ds in paths.DATASETS:
    hs[ds] = {}
    for tag, cfg in [("tensor", "L_frangi_ten"), ("additive", "L_frangi_add")]:
        S = io.load_pickle("llr", f"{ds}_{cfg}.pkl")
        lab = np.concatenate([x["lab"] for x in S])
        sF = np.concatenate([x["sF"] for x in S]).astype(float)
        Lb = np.concatenate([x["llr_bothq"] for x in S]).astype(float)
        LF = np.concatenate([x["LF1"] for x in S]).astype(float)
        im = np.sort(Lb[~lab])[::-1]
        t01 = im[int(1e-3 * len(im))]
        o = np.argsort(-Lb)
        ll = lab[o]
        tpr, far = np.cumsum(ll) / ll.sum(), np.cumsum(~ll) / (~ll).sum()
        teer = Lb[o][np.argmin(np.abs(far - (1 - tpr)))]
        hi = sF > 0.6
        hs[ds][tag] = {"n_gen": int((hi & lab).sum()), "n_imp": int((hi & ~lab).sum()), "min_face_llr_gen": round(float(LF[hi & lab].min()), 2),
                       "errors_at_EER": int(((Lb < teer) & lab & hi).sum() + ((Lb >= teer) & ~lab & hi).sum()),
                       "errors_at_FMR0.1%": int(((Lb < t01) & lab & hi).sum() + ((Lb >= t01) & ~lab & hi).sum())}
io.save_json(hs, "analysis", "high_score_check.json")

# ---------------------------------------------------------------- fusion diagnostics and fused EDC
fedc = {}
for ds in paths.DATASETS:
    S = io.load_pickle("llr", f"{ds}_L_frangi_ten.pkl")
    cnt = {k: 0 for k in ["FM", "FNM", "FM_face", "FM_palm", "FM_both", "FNM_face", "FNM_palm", "FNM_both", "both_right_fused_wrong",
                          "single_trait_errors", "failing_trait_lower_q"]}
    wq = {"face": [], "palm": []}
    O = {"noq": [], "oracle": [], "drop_face_lowest10": []}
    rows = []
    for x in S:
        y, f, v, F = x["lab"], x["LF0"], x["LV0"], x["llr_noq"]
        tF, tf, tv = (metrics.eer_threshold(a[y], a[~y]) for a in (F, f, v))
        err = (F >= tF) != y
        fr, vr = (f >= tf) == y, (v >= tv) == y
        rq = lambda z: np.argsort(np.argsort(z)) / len(z)
        pf, pv = rq(x["qf"]), rq(x["qp"])
        for kind, m in (("FM", err & ~y), ("FNM", err & y)):
            cnt[kind] += int(m.sum())
            cnt[f"{kind}_face"] += int((m & ~fr & vr).sum())
            cnt[f"{kind}_palm"] += int((m & fr & ~vr).sum())
            cnt[f"{kind}_both"] += int((m & ~fr & ~vr).sum())
        cnt["both_right_fused_wrong"] += int((err & fr & vr).sum())
        one = err & (fr != vr)
        cnt["single_trait_errors"] += int(one.sum())
        cnt["failing_trait_lower_q"] += int(((~fr & vr & (pf < pv)) | (fr & ~vr & (pv < pf)))[one].sum())
        wq["face"] += pf[err & ~fr & vr].tolist()
        wq["palm"] += pv[err & fr & ~vr].tolist()
        O["noq"].append(metrics.eer(F[y], F[~y]))
        zf, zv = f - tf, v - tv
        orc = np.where(fr & ~vr, zf, np.where(vr & ~fr, zv, zf + zv))
        O["oracle"].append(metrics.eer(orc[y], orc[~y]))
        qs = np.where(pf < 0.1, zv, zf + zv)
        O["drop_face_lowest10"].append(metrics.eer(qs[y], qs[~y]))
        Fq = x["llr_bothq"]
        tq = [np.quantile(a[~y], 0.99) for a in (f, v, F, Fq)]
        b = np.digitize(x["qf"], np.quantile(x["qf"], [.2, .4, .6, .8]))
        rows.append([[100 * (a[y & (b == k)] < t).mean() for a, t in zip((f, v, F, Fq), tq)] + [int((y & (b == k)).sum())] for k in range(5)])
    io.save_json({"errors": cnt, "mean_quality_percentile_of_failing_trait": {k: round(float(np.mean(v)), 6) for k, v in wq.items()},
                  "EER_mean_over_pairings": {k: float(np.mean(v)) for k, v in O.items()},
                  "fnmr_by_face_quality_quintile": {"cols": ["face", "palm", "LLR no quality", "LLR tensor both", "genuine per pairing"],
                                                    "rows": np.mean(rows, 0).round(6).tolist()}}, "analysis", f"diagnostics_{ds}.json")
    res = {}
    for key in ("llr_noq", "llr_bothq"):
        R = []
        for x in S:
            y, F, qf = x["lab"], x[key], x["qf"]
            r = []
            for d in [0, .05, .1, .2, .3]:
                k = qf >= np.quantile(qf, d)
                r.append([metrics.fnmr_at_quantile(F[y & k], F[~y & k], 1e-2), metrics.fnmr_at_quantile(F[y & k], F[~y & k], 1e-3)])
            R.append(r)
        m = np.mean(R, 0)
        res[key] = {"discard": [0, 5, 10, 20, 30], "FNMR@1e-2": m[:, 0].round(6).tolist(), "FNMR@1e-3": m[:, 1].round(6).tolist()}
    fedc[ds] = res
    print(ds, "diagnostics", cnt)
io.save_json(fedc, "analysis", "fused_edc.json")

# ---------------------------------------------------------------- common test set (metrics per pairing)
ct = {}
for ds in paths.DATASETS:
    Q = io.load_pickle("llr", f"{ds}_L_frangi_ten.pkl")
    A = io.load_pickle("llr", f"{ds}_L_frangi_add.pkl")
    zL = io.load_npz("baselines", f"{ds}_L_frangi_subject.npz")
    zH = io.load_npz("baselines", f"{ds}_hand_hand_subject.npz")
    methods = {"Face only": lambda s, kb, ib: Q[s]["face_only"][ib], "Palm vein only": lambda s, kb, ib: Q[s]["palm_only"][ib],
               "Sum rule": lambda s, kb, ib: zL[f"p{s}_sum"][kb], "LogReg": lambda s, kb, ib: zL[f"p{s}_logreg"][kb],
               "GBM": lambda s, kb, ib: zL[f"p{s}_gbm"][kb], "GBM + hand-crafted quality": lambda s, kb, ib: zH[f"p{s}_gbm_q"][kb],
               "GBM + quality": lambda s, kb, ib: zL[f"p{s}_gbm_q"][kb], "LLR, no quality": lambda s, kb, ib: Q[s]["llr_noq"][ib],
               "LLR additive, both qualities": lambda s, kb, ib: A[s]["llr_bothq"][ib],
               "LLR tensor, face quality": lambda s, kb, ib: Q[s]["llr_faceq"][ib], "LLR tensor, both qualities": lambda s, kb, ib: Q[s]["llr_bothq"][ib]}
    per = {m: [] for m in methods}
    for s in range(P.N_PAIRINGS):
        keys = [tuple(k.split("|")) for k in zL[f"p{s}_keys"].tolist()]
        keys = [(a, int(t), b, int(e)) for a, t, b, e in keys]
        kb = zL[f"p{s}_test"].astype(bool)
        qi = {k: n for n, k in enumerate(P.comparison_keys(ds, s))}
        ib = np.array([qi[k] for k, m in zip(keys, kb) if m])
        y = Q[s]["lab"][ib]
        for m, get in methods.items():
            v = get(s, kb, ib).astype(np.float64)
            per[m].append([metrics.eer(v[y], v[~y]), *metrics.rates(v, y, fmrs=(1e-2, 1e-3))[1:]])
    ct[ds] = {m: {"EER_mean": float(np.mean(np.array(v)[:, 0])), "EER_sd": float(np.std(np.array(v)[:, 0], ddof=1)),
                  "FNMR@1e-2": float(np.mean(np.array(v)[:, 1])), "FNMR@1e-3": float(np.mean(np.array(v)[:, 2]))} for m, v in per.items()}
    print(ds, {m: round(v["EER_mean"], 3) for m, v in ct[ds].items()})
io.save_json(ct, "analysis", "common_test_set.json")
