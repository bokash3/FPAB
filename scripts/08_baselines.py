"""Sum rule, LogReg and GBM trained inside the chimeric set.

Runs (face quality + palm-vein quality, training split):
  hand+hand comparison-level, hand+hand subject-disjoint, hand+frangi subject-disjoint,
  T+hand subject-disjoint, T+frangi comparison-level, T+frangi subject-disjoint, L+frangi subject-disjoint
(hand: hand-crafted measures, in [0, 1]; T, L: eDifFIQA(T), eDifFIQA(L), min-max scaled to [0, 1] over the face images
of the dataset; frangi: Frangi block entropy divided by its 95th percentile over the Pool-B samples and clipped to
[0.001, 1]).

Output: outputs/baselines/<ds>_<run>.npz with per pairing the comparison keys, labels, test mask and scores.
    python scripts/08_baselines.py [--datasets casia vera] [--runs ...]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpab import io, metrics, paths, protocol as P  # noqa: E402
from fpab.fusion.baselines import run_pairing  # noqa: E402

RUNS = {"hand_hand_comparison": ("hand", "handcrafted", "comparison"), "hand_hand_subject": ("hand", "handcrafted", "subject"),
        "hand_frangi_subject": ("hand", "frangi", "subject"), "T_hand_subject": ("T", "handcrafted", "subject"),
        "T_frangi_comparison": ("T", "frangi", "comparison"), "T_frangi_subject": ("T", "frangi", "subject"),
        "L_frangi_subject": ("L", "frangi", "subject")}

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="*", default=list(paths.DATASETS))
ap.add_argument("--runs", nargs="*", default=list(RUNS))
args = ap.parse_args()

FQ = io.load_json("face", "quality.json")
FD = io.face_data()
PQ = io.load_json("palm", "quality_inputs.json")
for ds in args.datasets:
    S, idx, _ = io.palm_scores(ds)
    for run in args.runs:
        fm, pm, split = RUNS[run]
        fq = FQ[fm]
        if fm != "hand":                        # eDifFIQA scores min-max scaled to [0, 1] over the faces of the dataset
            fu = P.faces_used(ds)
            lo, hi = min(fq[k] for k in fu), max(fq[k] for k in fu)
            fq = {k: (fq[k] - lo) / (hi - lo) for k in fu}
        pq = PQ[pm][ds]
        if pm == "frangi":                      # scaled to [0.001, 1] by the 95th percentile over the Pool-B samples
            pb = P.pool_samples(ds, "B")
            p95 = np.percentile([pq[s] for s in pb], 95)
            pq = {s: float(np.clip(pq[s] / p95, 1e-3, 1)) for s in pb}
        arrays, eers = {}, []
        for seed in range(P.N_PAIRINGS):
            r = run_pairing(ds, seed, FD.emb, fq, S, idx, pq, split)
            arrays[f"p{seed}_keys"] = np.array([f"{a}|{t}|{b}|{e}" for a, t, b, e in r["keys"]])
            for k in ("labels", "test", "face_only", "palm_only", "sum", "logreg", "gbm", "gbm_q"):
                arrays[f"p{seed}_{k}"] = r[k].astype(np.float32) if r[k].dtype.kind == "f" else r[k]
            te, y = r["test"], r["labels"]
            eers.append([metrics.eer(r[m][te & y], r[m][te & ~y]) for m in ("gbm", "gbm_q")])
        io.save_npz("baselines", f"{ds}_{run}.npz", **arrays)
        print(ds, run, "mean test EER: GBM %.2f, GBM+q %.2f" % tuple(np.mean(eers, 0)), flush=True)
