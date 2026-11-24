"""Face embeddings and face quality for every LFW image drawn by a pairing (3,243 images of 310 identities).

Outputs (outputs/face/):
  embeddings.npz   keys, unit ArcFace embeddings (XQLFW) and the pre-normalisation feature norm
  landmarks.json   SCRFD landmarks of the centre face in the original LFW image (pose term)
  quality.json     per-image quality: hand (hand-crafted), norm (ArcFace feature norm), T, S, M, L (eDifFIQA)

    python scripts/05_face.py [--skip S M L]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpab import io, paths, protocol as P  # noqa: E402
from fpab.face import embed, quality as FQ  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--skip", nargs="*", default=[], help="eDifFIQA variants to skip (S, M, L are slow on CPU)")
args = ap.parse_args()

keys = sorted(set().union(*[P.faces_used(ds) for ds in paths.DATASETS]))
print(len(keys), "face images of", len({P.face_identity(k) for k in keys}), "identities", flush=True)
E = embed.embed(keys)
io.save_npz("face", "embeddings.npz", keys=np.array(keys), emb=np.stack([E[k][0] for k in keys]),
            norm=np.array([E[k][1] for k in keys]))
lm = embed.centre_face_landmarks(keys)
io.save_json(lm, "face", "landmarks.json")
q = {"hand": {k: FQ.handcrafted(cv2.imread(str(paths.XQLFW_DIR / k)), lm.get(k)) for k in keys},
     "norm": {k: E[k][1] for k in keys}}
q["T"] = FQ.ediffiqa_t(keys)
for v in "SML":
    if v not in args.skip:
        q[v] = FQ.ediffiqa_large(v, keys)
        print("eDifFIQA", v, "done", flush=True)
io.save_json(q, "face", "quality.json")
