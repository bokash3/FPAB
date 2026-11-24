"""Cluster bootstrap of every contrast reported in the paper, and Holm adjustment of the four key contrasts.

parts
  pooled  all Pool-B comparisons of the 20 pairings pooled (one EER and one FMR = 0.1% threshold);
          person-level bootstrap for all contrasts, two-way bootstrap for the key ones; C_llr; aggregation table
  common  the common test set (half B of every pairing), metrics per pairing averaged over the pairings
  split   GBM with and without quality features under the comparison-level and subject-disjoint splits

    python scripts/09_bootstrap.py [--parts pooled common split] [--B 10000]
Output: outputs/stats/<ds>_<part>.json and outputs/stats/holm.json
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpab import io, metrics, paths, protocol as P, stats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--parts", nargs="*", default=["pooled", "common", "split"])
ap.add_argument("--datasets", nargs="*", default=list(paths.DATASETS))
ap.add_argument("--B", type=int, default=stats.B_DEFAULT)
args = ap.parse_args()


def cat(runs, k):
    return np.concatenate([r[k] for r in runs]).astype(np.float64)


def face_ids(ds):
    return {(s, h): f for s in range(P.N_PAIRINGS) for h, f in P.face_identity_of_subject(ds, s).items()}


LLR = {"T": "L_frangi_ten", "A": "L_frangi_add", "G": "L_frangi_gbm", "xF": "L_frangi_ten_xcal", "cS": "L_conf_ten",
       "cX": "L_conf_ten_xcal", "U": "L_utility_add",
       **{f"{m}{k[0].upper()}": f"{f}_frangi_{k}" for m, f in [("h", "hand"), ("n", "norm"), ("t", "T"), ("s", "S"), ("m", "M")]
          for k in ("ten", "add")}}
POOLED_CONTRASTS = [("addF", "noq"), ("addB", "noq"), ("addP", "noq"), ("tenF", "noq"), ("tenP", "noq"), ("tenB", "noq"),
                    ("tenF", "addF"), ("tenB", "addB"), ("noq", "sumcal"), ("gbmF", "noq"), ("gbmP", "noq"), ("gbmB", "noq"),
                    ("x_F", "x_noq"), ("x_P", "x_noq"), ("c_P", "c_noq"), ("cx_P", "cx_noq"), ("u_P", "u_noq"),
                    ("tenF", "h_tenF"), ("tenF", "n_tenF"), ("h_tenB", "noq"), ("gmm_noq", "noq"), ("gmm_face", "noq"),
                    ("gmm_both", "noq"), ("gmm_both", "tenB"), ("gmm_face", "tenF"), ("gmm_both", "gmm_noq"),
                    ("face_mean", "tenF"), ("face_pair", "tenF")]
POOLED_CONTRASTS += [(f"{m}_{k}F", "noq") for m in ["h", "n", "t", "s", "m"] for k in ["ten", "add"]]
TWO_WAY_POOLED = [("tenF", "noq"), ("tenB", "noq"), ("addF", "noq"), ("tenF", "addF"), ("tenB", "addB"), ("tenF", "h_tenF"),
                  ("gmm_both", "tenB")]


def pooled(ds):
    S = {k: io.load_pickle("llr", f"{ds}_{v}.pkl") for k, v in LLR.items()}
    E = io.load_pickle("llr", f"{ds}_more.pkl")
    T = S["T"]
    lab = cat(T, "lab").astype(bool)
    pr, en = np.concatenate([r["probe"] for r in T]), np.concatenate([r["enrol"] for r in T])
    seed = np.concatenate([np.full(len(r["lab"]), i) for i, r in enumerate(T)])
    V = {"noq": cat(T, "llr_noq"), "sumcal": cat(T, "sum_z"), "palm": cat(T, "palm_only"), "face": cat(T, "face_only"),
         "addF": cat(S["A"], "llr_faceq"), "addB": cat(S["A"], "llr_bothq"), "addP": cat(S["A"], "llr_palmq"),
         "tenF": cat(T, "llr_faceq"), "tenB": cat(T, "llr_bothq"), "tenP": cat(T, "llr_palmq"),
         "gbmF": cat(S["G"], "llr_faceq"), "gbmP": cat(S["G"], "llr_palmq"), "gbmB": cat(S["G"], "llr_bothq"),
         "x_noq": cat(S["xF"], "llr_noq"), "x_F": cat(S["xF"], "llr_faceq"), "x_P": cat(S["xF"], "llr_palmq"),
         "c_noq": cat(S["cS"], "llr_noq"), "c_P": cat(S["cS"], "llr_palmq"), "cx_noq": cat(S["cX"], "llr_noq"),
         "cx_P": cat(S["cX"], "llr_palmq"), "u_noq": cat(S["U"], "llr_noq"), "u_P": cat(S["U"], "llr_palmq")}
    for m in ["h", "n", "t", "s", "m"]:
        V[f"{m}_tenF"] = cat(S[m + "T"], "llr_faceq")
        V[f"{m}_addF"] = cat(S[m + "A"], "llr_faceq")
    V["h_tenB"] = cat(S["hT"], "llr_bothq")
    for k in ["gmm_noq", "gmm_face", "gmm_both", "face_mean", "face_pair"]:
        V[k] = cat(E, k)
    persons = sorted({P.person_of(h) for h in set(pr)})
    pi = {p: i for i, p in enumerate(persons)}
    fid = face_ids(ds)
    FP = np.array([fid[(s, h)] for s, h in zip(seed, pr)])
    FE = np.array([fid[(s, h)] for s, h in zip(seed, en)])
    faces = sorted(set(FP) | set(FE))
    fi = {f: i for i, f in enumerate(faces)}
    bs = stats.PooledBootstrap(lab, np.array([pi[P.person_of(h)] for h in pr]), np.array([pi[P.person_of(h)] for h in en]),
                               np.array([fi[f] for f in FP]), np.array([fi[f] for f in FE]))
    base = {k: metrics.weighted(np.argsort(-v, kind="mergesort"), lab, np.ones(len(lab))) for k, v in V.items()}
    res = {"n_persons": len(persons), "n_hands": len(set(pr)), "n_faces": len(faces),
           "pooled": {k: [round(float(x), 6) for x in v] for k, v in base.items()},
           "Cllr": {k: [round(metrics.cllr(V[k], lab), 6), round(metrics.cllr_min(V[k], lab), 6)]
                    for k in ["noq", "addF", "addB", "tenF", "tenB", "gmm_noq", "gmm_both", "face_mean", "face_pair"]}}
    teB = np.concatenate([e["testB"] for e in E])
    res["aggregation"] = {k: {"pooled_allB": round(float(base[k][0]), 6),
                              "mean_pairings_allB": round(float(np.mean([metrics.eer(V[k][(seed == s) & lab], V[k][(seed == s) & ~lab]) for s in range(P.N_PAIRINGS)])), 6),
                              "pooled_halfB": round(float(metrics.eer(V[k][teB & lab], V[k][teB & ~lab])), 6),
                              "mean_pairings_halfB": round(float(np.mean([metrics.eer(V[k][(seed == s) & teB & lab], V[k][(seed == s) & teB & ~lab]) for s in range(P.N_PAIRINGS)])), 6)}
                          for k in ["noq", "tenB", "sumcal"]}
    _, res["persons"] = bs.run(V, POOLED_CONTRASTS, args.B)
    _, res["persons+faces"] = bs.run(V, TWO_WAY_POOLED, args.B, two_way=True)
    return res


def per_pairing_inputs(ds, mode):
    """Comparison keys and test mask of every pairing for the common test set ('subject') or the comparison split."""
    meta = {}
    for s in range(P.N_PAIRINGS):
        rk = P.runner_keys(ds, s)
        if mode == "subject":
            ha = P.half_a(ds, s)
            rk = [k for k in rk if (k[0] in ha) == (k[2] in ha)]
            test = np.array([k[0] not in ha for k in rk])
        else:
            test = ~P.comparison_level_train_mask(len(rk))
        meta[s] = (rk, test, {k: n for n, k in enumerate(P.comparison_keys(ds, s))})
    return meta


def build(ds, meta, getters):
    hands = sorted({k[0] for s in meta for k in meta[s][0]})
    persons = sorted({P.person_of(h) for h in hands})
    pi = {p: i for i, p in enumerate(persons)}
    fid = face_ids(ds)
    faces = sorted({fid[(s, k[0])] for s in meta for k in meta[s][0]})
    fi = {f: i for i, f in enumerate(faces)}
    lab_T = io.load_pickle("llr", f"{ds}_L_frangi_ten.pkl")
    per = []
    for s in range(P.N_PAIRINGS):
        keys, test, qi = meta[s]
        tk = [k for k, m in zip(keys, test) if m]
        idx = np.array([qi[k] for k in tk])
        per.append({"y": lab_T[s]["lab"][idx].astype(bool), "P": np.array([pi[P.person_of(k[0])] for k in tk]),
                    "E": np.array([pi[P.person_of(k[2])] for k in tk]), "FP": np.array([fi[fid[(s, k[0])]] for k in tk]),
                    "FE": np.array([fi[fid[(s, k[2])]] for k in tk]),
                    "scores": {n: get(s, test, idx).astype(np.float64) for n, get in getters.items()}})
    return per, len(persons), len(faces)


def common(ds):
    meta = per_pairing_inputs(ds, "subject")
    Q = io.load_pickle("llr", f"{ds}_L_frangi_ten.pkl")
    A = io.load_pickle("llr", f"{ds}_L_frangi_add.pkl")
    E = io.load_pickle("llr", f"{ds}_more.pkl")
    z = io.load_npz("baselines", f"{ds}_L_frangi_subject.npz")
    zb = lambda k: (lambda s, test, idx: z[f"p{s}_{k}"][test])
    qq = lambda X, k: (lambda s, test, idx: X[s][k][idx])
    G = {"sum": zb("sum"), "lr": zb("logreg"), "gbm": zb("gbm"), "gbmq": zb("gbm_q"), "noq": qq(Q, "llr_noq"), "addB": qq(A, "llr_bothq"),
         "tenF": qq(Q, "llr_faceq"), "tenB": qq(Q, "llr_bothq"), "palm": qq(Q, "palm_only"), "face": qq(Q, "face_only")}
    G.update({k: qq(E, v) for k, v in {"gmm_noq": "gmm_noq", "gmm_both": "gmm_both", "llrA_noq": "halfA_noq", "llrA_add": "halfA_add",
                                       "llrA_ten": "halfA_ten", "gbmX_scores": "gbmX_scores", "gbmX_q": "gbmX_q"}.items()})
    per, n_p, n_f = build(ds, meta, G)
    for s, d in enumerate(per):                   # the baseline scores and the LLR rows refer to the same comparisons
        assert np.corrcoef(d["scores"]["face"], z[f"p{s}_face_only"][meta[s][1]])[0, 1] > 0.999
    use = [("tenB", "sum"), ("noq", "sum"), ("tenB", "noq"), ("tenB", "gbmq"), ("gbmq", "gbm"), ("gbm", "sum"), ("lr", "sum"),
           ("gmm_both", "tenB"), ("gmm_noq", "noq"), ("llrA_ten", "tenB"), ("llrA_noq", "noq"), ("llrA_ten", "llrA_noq"),
           ("llrA_add", "llrA_noq"), ("gbmX_q", "gbmq"), ("gbmX_scores", "gbm"), ("gbmX_q", "gbmX_scores"), ("llrA_noq", "sum")]
    return stats.PerPairingBootstrap(per, n_p, n_f).run(list(G), use, args.B, two_way=[("tenB", "sum")])


SPLIT_RUNS = [("hand_hand_comparison", "comparison"), ("hand_hand_subject", "subject"), ("hand_frangi_subject", "subject"),
              ("T_hand_subject", "subject"), ("T_frangi_comparison", "comparison"), ("T_frangi_subject", "subject"),
              ("L_frangi_subject", "subject")]


def split(ds):
    out = {}
    metas = {m: per_pairing_inputs(ds, m) for m in ("subject", "comparison")}
    for run, mode in SPLIT_RUNS:
        z = io.load_npz("baselines", f"{ds}_{run}.npz")
        G = {"gbm": lambda s, test, idx, z=z: z[f"p{s}_gbm"][test], "gbmq": lambda s, test, idx, z=z: z[f"p{s}_gbm_q"][test]}
        per, n_p, _ = build(ds, metas[mode], G)
        r = stats.PerPairingBootstrap(per, n_p).run(["gbm", "gbmq"], [("gbmq", "gbm")], args.B)
        r["mode"] = mode
        out[run] = r
        print(ds, run, r["contrasts"], flush=True)
    return out


for ds in args.datasets:
    for part in args.parts:
        res = {"pooled": pooled, "common": common, "split": split}[part](ds)
        io.save_json(res, "stats", f"{ds}_{part}.json")
        print(ds, part, "done", flush=True)

# Holm adjustment of the four key EER contrasts, separately for each resampling scheme
try:
    key = []
    for ds in paths.DATASETS:
        c, a = io.load_json("stats", f"{ds}_common.json"), io.load_json("stats", f"{ds}_pooled.json")
        key.append({"dataset": ds, "contrast": "tenB-sum (common test set)", "p": c["contrasts"]["tenB-sum"]["EER"]["p2"],
                    "p_two_way": c["two_way"]["tenB-sum"]["EER"]["p2"]})
        key.append({"dataset": ds, "contrast": "tenF-noq (all Pool B)", "p": a["persons"]["tenF-noq"]["EER"]["p2"],
                    "p_two_way": a["persons+faces"]["tenF-noq"]["EER"]["p2"]})
    for k, v in zip(key, stats.holm([k["p"] for k in key])):
        k["p_holm"] = v
    for k, v in zip(key, stats.holm([k["p_two_way"] for k in key])):
        k["p_two_way_holm"] = v
    io.save_json(key, "stats", "holm.json")
    print(key)
except FileNotFoundError:
    pass
