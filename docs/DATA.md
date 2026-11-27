# Datasets and models

None of the images are included in this repository. The files in `protocol/` contain only sample identifiers,
LFW file names and ROI coordinates.

## Datasets

| Dataset | Where to obtain it | Terms |
|---|---|---|
| **LFW** — Labeled Faces in the Wild (Huang et al., 2007) | `lfw.tgz` (all images, original 250×250): https://ndownloader.figshare.com/files/5976018 (mirror of the original release; http://vis-www.cs.umass.edu/lfw/ is currently unreachable) | research use |
| **XQLFW** — Cross-Quality LFW (Knoche et al., 2021) | https://martlgap.github.io/xqlfw/ → Download → *Aligned Database* (`xqlfw_aligned_112.zip`) | see the providers' page |
| **CASIA-MS** — CASIA Multi-Spectral Palmprint Database V1.0 | http://biometrics.idealtest.org/dbDetailForUser.do?id=6 (registration required) | licence agreement of CASIA |
| **VERA PalmVein** (Tome and Marcel, 2015) | https://www.idiap.ch/dataset/vera-palmvein (Zenodo record 4575454, doi:10.34777/rzp7-1321; access on request) | EULA, non-commercial research |

Only the 850-nm CASIA-MS images and the raw VERA images are used.

## Expected layout

```
data/
  lfw/<Name>/<Name>_NNNN.jpg            original LFW images (SCRFD landmarks for the pose term of the
                                        hand-crafted face quality)
  xqlfw/<Name>/<Name>_NNNN.jpg          XQLFW aligned 112x112 images (matching and all other face measures)
  casia_ms/**/NNN_{l,r}_850_NN.jpg      CASIA-MS, 850 nm (768x576)
  vera/**/NNN_{L,R}_{1,2}_{1..5}.png    VERA PalmVein raw images (subject, hand, session, shot)
```

Sub-folders are searched recursively, so the archives can be extracted as distributed. `scripts/01_protocol.py`
checks that the listings reproduce the pools and pairings in `protocol/`.

## Models

| Model | Source | Path under `models/` |
|---|---|---|
| ArcFace `w600k_r50` and SCRFD `det_10g` | InsightFace model pack `buffalo_l` (https://github.com/deepinsight/insightface/tree/master/python-package) | `buffalo_l/w600k_r50.onnx`, `buffalo_l/det_10g.onnx` |
| eDifFIQA(T) | OpenCV Model Zoo, `face_image_quality_assessment_ediffiqa` (https://github.com/opencv/opencv_zoo) | `ediffiqa/ediffiqa_tiny_jun2024.onnx` |
| eDifFIQA(S/M/L) | code: https://github.com/LSIbabnikz/eDifFIQA; weights: https://huggingface.co/LSIbabnikz (`eDifFIQA_S`, `eDifFIQA_M`, `eDifFIQA_L`) | `ediffiqa/src/` (clone of the code), `ediffiqa/eDifFIQA_{S,M,L}/pytorch_model.bin` |
| UniRot-ROI (optional) | Almaktari et al., *Int. J. Innov. Res. Technol.* 13(6), 2026, doi:10.64643/IJIRT210748 | `UniRot-ROI/` or `UNIROT_DIR` |

The UniRot-ROI localiser is needed only to recompute `protocol/roi_squares.json` (`02_rois.py --localise`).
