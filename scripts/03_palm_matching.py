"""Vein maps and Miura scores.

1. Maximum Curvature scale: sigma in {1.5, 2, 3, 4, 5} with the lowest palm-vein EER on 70 CASIA Pool-A hands
   (images 1-3 gallery, 4-6 probe, identity score = maximum over the gallery images of the identity).
2. Binary vein maps of every ROI at the chosen sigma.
3. Pool-A calibration scores (probe x gallery) with the peak sharpness of the Miura shift surface.
4. Pool-B scores among all protocol samples, with the peak sharpness.
5. Scores among all ROIs of a dataset (sample utility); skip with --no-all.

    python scripts/03_palm_matching.py [--workers 2] [--no-all]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpab import io, metrics, paths, protocol as P  # noqa: E402
from fpab.fusion.calibration import pool_a_gallery_probe  # noqa: E402
from fpab.palm import miura, veins  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--no-all", action="store_true", help="skip the all-ROI score matrices")
args = ap.parse_args()

# ---------------------------------------------------------------- 1. sigma
C = io.crops("casia")
items = [(h, n) for h in P.sigma_selection_hands() for n in range(1, 7)]
X = np.stack([C[f"{h}_{n:02d}"] for h, n in items])
ids = np.array([h for h, _ in items])
gal = np.array([n <= 3 for _, n in items])
res = {}
for sg in [1.5, 2, 3, 4, 5]:
    v = veins.extract(X, sg, args.workers)
    S = miura.similarity(v[~gal], v[gal])
    pid, gid = ids[~gal], ids[gal]
    u = sorted(set(gid))
    PI = np.stack([S[:, gid == k].max(1) for k in u], 1)
    true = np.array([u.index(x) for x in pid])
    r = np.arange(len(PI))
    m = np.ones_like(PI, bool)
    m[r, true] = False
    res[sg] = metrics.eer(PI[r, true], PI[m])
    print(f"sigma {sg}: EER {res[sg]:.2f}% on 70 CASIA Pool-A hands", flush=True)
SIGMA = min(res, key=res.get)
io.save_json({"sigma": SIGMA, "eer": res, "hands": P.sigma_selection_hands()}, "palm", "sigma_selection.json")

for ds in paths.DATASETS:
    C = io.crops(ds)
    sids = sorted(C)
    t = time.time()
    V = veins.extract(np.stack([C[s] for s in sids]), SIGMA, args.workers)
    io.save_npz("palm", f"{ds}_veins.npz", sids=np.array(sids), veins=V)
    vi = {s: i for i, s in enumerate(sids)}
    print(ds, "veins", len(sids), f"{time.time() - t:.0f}s", flush=True)
    # ------------------------------------------------------------ 3. Pool A
    ga, pr = pool_a_gallery_probe(ds, [s for s in sids if s in set(P.pool_samples(ds, "A"))])
    Vg, Vp = V[[vi[s] for s in ga]], V[[vi[s] for s in pr]]
    S = miura.similarity(Vp, Vg)
    _, Z = miura.similarity_surface(Vp, Vg)
    io.save_npz("palm", f"{ds}_poolA_scores.npz", gallery=np.array(ga), probe=np.array(pr), S=S, z=Z)
    print(ds, "Pool A", S.shape, f"{time.time() - t:.0f}s", flush=True)
    # ------------------------------------------------------------ 4. Pool B
    pb = P.pool_samples(ds, "B")
    Vb = V[[vi[s] for s in pb]]
    S = miura.similarity(Vb, Vb)
    _, Z = miura.similarity_surface(Vb, Vb)
    io.save_npz("palm", f"{ds}_poolB_scores.npz", sids=np.array(pb), S=S, z=Z)
    print(ds, "Pool B", S.shape, f"{time.time() - t:.0f}s", flush=True)
    # ------------------------------------------------------------ 5. all ROIs
    if not args.no_all:
        S = miura.similarity_blocks(V, V)
        io.save_npz("palm", f"{ds}_all_scores.npz", sids=np.array(sids), S=S.astype(np.float32))
        print(ds, "all ROIs", S.shape, f"{time.time() - t:.0f}s", flush=True)
