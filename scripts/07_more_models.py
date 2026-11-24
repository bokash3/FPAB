"""Further fusion models on the same Pool-B comparisons as the tensor LLR fusion (outputs/llr/<ds>_L_frangi_ten.pkl).

  GMM likelihood ratio     per-trait Gaussian-mixture LR without and with quality (Nandakumar et al., 2008)
  comparison quality       tensor face LLR with the mean of the two sample qualities, or with the minimum and the
                           absolute difference as two inputs (palm-vein LLR without quality)
  data-regime ablation     the spline LLR models fitted on the half-A comparisons of each pairing, and GBM fitted on
                           external calibration data formed by pairing face and palm-vein calibration comparisons
                           at random

Output: outputs/llr/<ds>_more.pkl (one dict per pairing) and <ds>_more_info.json (GMM components).
    python scripts/07_more_models.py [--datasets casia vera]
"""
import sys
import argparse
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpab import io, metrics, paths, protocol as P  # noqa: E402
from fpab.fusion import llr as L  # noqa: E402
from fpab.fusion.baselines import gbm  # noqa: E402
from fpab.fusion.calibration import face_calibration_pairs, face_qualities_of_comparisons, palm_calibration  # noqa: E402
from fpab.fusion.gmm import GMMLR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="*", default=list(paths.DATASETS))
args = ap.parse_args()

FQ = io.load_json("face", "quality.json")["L"]
FD = io.face_data()
PQ = io.load_json("palm", "quality_inputs.json")["frangi"]
for ds in args.datasets:
    z = io.load_npz("palm", f"{ds}_poolA_scores.npz")
    sv, qv, yv = palm_calibration(ds, z["gallery"].tolist() + z["probe"].tolist(), z["S"], PQ[ds])
    Pg0, Pg1 = GMMLR(sv[:, None], yv), GMMLR(np.c_[sv, qv], yv)
    info = {"palm_gmm_components": [Pg0.components, Pg1.components], "face_gmm_components": []}
    T = io.load_pickle("llr", f"{ds}_L_frangi_ten.pkl")
    rng = np.random.default_rng(0)
    OUT = []
    for seed in range(P.N_PAIRINGS):
        used = set(P.face_identity_of_subject(ds, seed).values())
        pairs, y = face_calibration_pairs(FD, used, rng)
        y = y.astype(int)
        s = np.array([FD.score(a, b) for a, b in pairs])
        qa, qb = np.array([FQ[a] for a, _ in pairs]), np.array([FQ[b] for _, b in pairs])
        qmin, qmean, qdif = np.minimum(qa, qb), (qa + qb) / 2, np.abs(qa - qb)
        QP, QG = face_qualities_of_comparisons(ds, seed, FQ)
        S0 = T[seed]
        assert np.allclose(np.minimum(QP, QG), S0["qf"], atol=1e-5)
        sF, qf, sV, qp = (S0[k].astype(np.float64) for k in ("sF", "qf", "sV", "qp"))
        lab = S0["lab"]
        r = {}
        # comparison quality alternatives
        r["face_mean"] = L.llr(L.fit(np.c_[s, qmean], y, "ten"), np.c_[sF, (QP + QG) / 2]) + S0["LV0"]
        r["face_pair"] = L.llr(L.fit(np.c_[s, qmin, qdif], y, "ten2"), np.c_[sF, qf, np.abs(QP - QG)]) + S0["LV0"]
        # GMM likelihood ratio
        Fg0, Fg1 = GMMLR(s[:, None], y), GMMLR(np.c_[s, qmin], y)
        info["face_gmm_components"].append([Fg0.components, Fg1.components])
        r["gmm_noq"] = Fg0(sF[:, None]) + Pg0(sV[:, None])
        r["gmm_both"] = Fg1(np.c_[sF, qf]) + Pg1(np.c_[sV, qp])
        r["gmm_face"] = Fg1(np.c_[sF, qf]) + Pg0(sV[:, None])
        # data-regime ablation (a): spline LLR fitted on half A of the pairing
        trA, teB = P.half_masks(ds, seed)
        yl = lab[trA].astype(int)
        for kind in ("noq", "add", "ten"):
            Xf = sF[:, None] if kind == "noq" else np.c_[sF, qf]
            Xv = sV[:, None] if kind == "noq" else np.c_[sV, qp]
            r[f"halfA_{kind}"] = L.llr(L.fit(Xf[trA], yl, kind), Xf) + L.llr(L.fit(Xv[trA], yl, kind), Xv)
        # data-regime ablation (b): GBM on external data, face and palm calibration comparisons paired at random
        gi_f, ii_f = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        gi_v, ii_v = np.flatnonzero(yv == 1), np.flatnonzero(yv == 0)
        pv_g = rng.choice(gi_v, len(gi_f), replace=True)
        pv_i = rng.choice(ii_v, len(ii_f), replace=False)
        Xe = np.r_[np.c_[s[gi_f], sv[pv_g], qmin[gi_f], qv[pv_g]], np.c_[s[ii_f], sv[pv_i], qmin[ii_f], qv[pv_i]]]
        ye = np.r_[np.ones(len(gi_f)), np.zeros(len(ii_f))]
        r["gbmX_scores"] = gbm().fit(Xe[:, :2], ye).predict(np.c_[sF, sV], raw_score=True)
        r["gbmX_q"] = gbm().fit(Xe, ye).predict(np.c_[sF, sV, qf, qp], raw_score=True)
        r["trainA"], r["testB"] = trA, teB
        OUT.append({k: (v.astype(np.float32) if v.dtype != bool else v) for k, v in r.items()})
        g = lab
        print(ds, seed, "EER all Pool B: GMM both %.2f, tensor %.2f | half B: half-A tensor %.2f, external GBM+q %.2f" % (
            metrics.eer(r["gmm_both"][g], r["gmm_both"][~g]), metrics.eer(S0["llr_bothq"][g], S0["llr_bothq"][~g]),
            metrics.eer(r["halfA_ten"][teB & g], r["halfA_ten"][teB & ~g]), metrics.eer(r["gbmX_q"][teB & g], r["gbmX_q"][teB & ~g])),
            flush=True)
    io.save_pickle(OUT, "llr", f"{ds}_more.pkl")
    io.save_json(info, "llr", f"{ds}_more_info.json")
