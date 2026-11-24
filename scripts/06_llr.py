"""Per-trait likelihood-ratio fusion on all Pool-B comparisons of every pairing.

Configurations (face quality / palm-vein quality / model / palm calibration):
  {hand, norm, T, S, M, L} / frangi / {additive, tensor} / same sensor   face-quality validity and fused gain
  L / frangi / monotone GBM / same sensor                                 alternative per-trait model
  L / frangi / tensor / other sensor                                      cross-sensor palm calibration
  L / Miura peak sharpness / tensor / same and other sensor               comparison-level palm confidence
  L / utility model / additive / same sensor                              utility-trained palm quality
No fusion parameter is fitted on Pool B.

Output: outputs/llr/<ds>_<config>.pkl, a list over the 20 pairings of dicts with the comparison labels and subjects,
the trait scores and qualities, the per-trait LLRs (LF0, LF1, LV0, LV1) and the fused scores
(face_only, palm_only, sum_z, llr_noq, llr_faceq, llr_palmq, llr_bothq).

    python scripts/06_llr.py [--datasets casia vera] [--configs ...]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpab import io, metrics, paths, protocol as P  # noqa: E402
from fpab.fusion import llr as L  # noqa: E402
from fpab.fusion.calibration import face_calibration_pairs, palm_calibration, pool_b_comparisons  # noqa: E402

FACE_MEASURES = ["hand", "norm", "T", "S", "M", "L"]
CONFIGS = {f"{f}_frangi_{k}": (f, "frangi", k, "same") for f in FACE_MEASURES for k in ("add", "ten")}
CONFIGS.update({"L_frangi_gbm": ("L", "frangi", "gbm", "same"), "L_frangi_ten_xcal": ("L", "frangi", "ten", "other"),
                "L_conf_ten": ("L", "conf", "ten", "same"), "L_conf_ten_xcal": ("L", "conf", "ten", "other"),
                "L_utility_add": ("L", "utility_model", "add", "same")})

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="*", default=list(paths.DATASETS))
ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
ap.add_argument("--pairings", type=int, default=P.N_PAIRINGS)
args = ap.parse_args()

FQ = io.load_json("face", "quality.json")
FD = io.face_data()
PQ = io.load_json("palm", "quality_inputs.json")
used_by = {ds: set().union(*[set(P.face_identity_of_subject(ds, s).values()) for s in range(P.N_PAIRINGS)])
           for ds in paths.DATASETS}


def palm_models(ds_eval, palm_q, kind, cal):
    """Palm-vein models (without and with quality) fitted on the Pool-A comparisons of the calibration dataset."""
    cds = ds_eval if cal == "same" else ("vera" if ds_eval == "casia" else "casia")
    z = io.load_npz("palm", f"{cds}_poolA_scores.npz")
    sids = z["gallery"].tolist() + z["probe"].tolist()
    if palm_q == "conf":
        s, _, y = palm_calibration(cds, sids, z["S"])
        q = z["z"].ravel()
    else:
        qd = PQ[palm_q][cds] if palm_q == "frangi" else PQ[palm_q][ds_eval]
        s, q, y = palm_calibration(cds, sids, z["S"], qd)
    m0, m1 = L.trait_models(s, q, y, kind)
    return m0, m1, s.mean(), s.std()


for ds in args.datasets:
    S, idx, Zb = io.palm_scores(ds)
    cfgs = {c: CONFIGS[c] for c in args.configs}
    palm = {c: palm_models(ds, pq, kind, cal) for c, (_, pq, kind, cal) in cfgs.items()}
    out = {c: [] for c in cfgs}
    rng = np.random.default_rng(0)
    t = time.time()
    for seed in range(args.pairings):
        used = set(P.face_identity_of_subject(ds, seed).values())
        pairs, y = face_calibration_pairs(FD, used, rng)
        s = np.array([FD.score(a, b) for a, b in pairs])
        face0 = L.fit(s[:, None], y, "noq")
        mu_f, sd_f = s.mean(), s.std()
        face1 = {}
        for c, (fm, _, kind, _) in cfgs.items():
            if (fm, kind) not in face1:
                q = np.array([min(FQ[fm][a], FQ[fm][b]) for a, b in pairs])
                face1[(fm, kind)] = L.fit_monotone_gbm(np.c_[s, q], y) if kind == "gbm" else L.fit(np.c_[s, q], y, kind)
        for c, (fm, pq, kind, cal) in cfgs.items():
            FD.quality = FQ[fm]
            R = pool_b_comparisons(ds, seed, FD, S, idx, palm_pair_quality=(Zb, idx)) if pq == "conf" else \
                pool_b_comparisons(ds, seed, FD, S, idx, palm_quality=PQ[pq][ds])
            sF, qf, sV, qp, lab = R["sF"], R["qF"], R["sV"], R["qV"], R["lab"]
            pm0, pm1, mu_v, sd_v = palm[c]
            LF0, LF1 = L.llr(face0, sF[:, None]), L.llr(face1[(fm, kind)], np.c_[sF, qf])
            LV0, LV1 = L.llr(pm0, sV[:, None]), L.llr(pm1, np.c_[sV, qp])
            keys = P.comparison_keys(ds, seed)
            sc = {"face_only": sF, "palm_only": sV, "sum_z": (sF - mu_f) / sd_f + (sV - mu_v) / sd_v,
                  "llr_noq": LF0 + LV0, "llr_faceq": LF1 + LV0, "llr_palmq": LF0 + LV1, "llr_bothq": LF1 + LV1}
            out[c].append({"lab": lab, "probe": np.array([k[0] for k in keys]), "enrol": np.array([k[2] for k in keys]),
                           **{k: v.astype(np.float32) for k, v in sc.items()},
                           **{k: v.astype(np.float32) for k, v in dict(sF=sF, qf=qf, sV=sV, qp=qp, LF0=LF0, LF1=LF1, LV0=LV0, LV1=LV1).items()}})
        r = out[next(iter(cfgs))][-1]
        print(ds, seed, f"{len(pairs) - int((y == 0).sum())} genuine face calibration pairs",
              f"EER no quality {metrics.eer(r['llr_noq'][r['lab']], r['llr_noq'][~r['lab']]):.2f}%", f"{time.time() - t:.0f}s", flush=True)
    for c in cfgs:
        io.save_pickle(out[c], "llr", f"{ds}_{c}.pkl")
