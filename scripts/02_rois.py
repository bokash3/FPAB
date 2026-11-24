"""Palm ROIs: 128x128 crops of every Pool-A and Pool-B sample.

By default the crops are cut from the ROI squares in protocol/roi_squares.json (localised with UniRot-ROI).
With --localise, the squares are first recomputed with UniRot-ROI (requires UNIROT_DIR and PyTorch).

    python scripts/02_rois.py [--localise]
Output: outputs/rois/<dataset>.npz (sids, crops)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpab import io, paths, protocol as P  # noqa: E402
from fpab.palm import roi  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--localise", action="store_true", help="recompute the ROI squares with UniRot-ROI")
ap.add_argument("--seed", type=int, default=42, help="UniRot-ROI checkpoint (stage{1,2,3}_seed<N>.pt)")
args = ap.parse_args()

sq_file = paths.PROTOCOL / "roi_squares.json"
squares = {} if args.localise else json.load(open(sq_file))
model = roi.UniRotROI(seed=args.seed) if args.localise else None
for ds in paths.DATASETS:
    files = P.palm_samples(ds)
    sids = sorted(set(P.pool_samples(ds, "A")) | set(P.pool_samples(ds, "B")))
    t, crops = time.time(), []
    for k, s in enumerate(sids):
        frame = roi.load_frame(files[s], ds)
        if model is not None:
            squares[s] = model.square(frame)
        crops.append(roi.oriented_crop(frame, *squares[s]))
        if k % 500 == 0:
            print(ds, k, f"{time.time() - t:.0f}s", flush=True)
    io.save_npz("rois", f"{ds}.npz", sids=np.array(sids), crops=np.stack(crops))
    print(ds, len(sids), "ROIs")
if args.localise:
    io.save_json(squares, "rois", "roi_squares.json")
