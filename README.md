# FPAB — quality-aware fusion of face and palm-vein biometrics

Code for the paper

> A. Almaktari, M. Bokash, A. M. Al-Hejri, W. Ghaban and V. T. Humbe, *Conditions for effective quality-aware fusion of face and
> palm-vein biometrics under acquisition asymmetry*.

The repository reproduces every table and figure of the paper from the public datasets: the chimeric
face/palm-vein protocol, the palm-vein and face matchers, the face- and palm-vein-quality measures and their validity,
the fusion methods (sum rule, logistic regression, gradient boosting, GMM and spline likelihood-ratio fusion with
additive or tensor quality conditioning) and the cluster-bootstrap statistics.

## Overview

| Component | Implementation |
|---|---|
| Face | XQLFW (aligned 112×112) matched with ArcFace (InsightFace `w600k_r50`), cosine similarity |
| Palm vein | CASIA-MS (850 nm) and VERA PalmVein; 128×128 ROIs from UniRot-ROI; Maximum Curvature vein maps (σ selected on Pool A) and the Miura matcher (±8-pixel shifts) |
| Face quality | hand-crafted (sharpness, pose, illumination), ArcFace feature norm, eDifFIQA(T/S/M/L) |
| Palm-vein quality | Frangi block entropy (primary) and six further measures, validated against Miura sample utility; utility-trained model; Miura peak sharpness |
| Protocol | person-disjoint Pool A (calibration) and Pool B (evaluation); 20 chimeric pairings per palm dataset; symmetric all-pairs scoring |
| Fusion | sum of z-scores, logistic regression, LightGBM (with/without quality), GMM likelihood ratio, spline LLR (additive / tensor) calibrated on independent data |
| Statistics | person-level cluster bootstrap (primary), two-way bootstrap over persons and face identities, Holm adjustment |

## Repository layout

```
fpab/                 library
  protocol.py         pools, pairings, comparison keys and splits
  palm/               ROI cropping, Maximum Curvature, Miura matcher, palm-vein quality
  face/               ArcFace embeddings, face-quality measures
  fusion/             calibration data, LLR models, GMM, trained baselines
  metrics.py          EER, FNMR at fixed FMR, error-versus-discard, C_llr
  stats.py            cluster bootstrap and Holm adjustment
  report.py           rounding and number formatting of the reported values
scripts/              numbered pipeline stages (01–12)
protocol/             pools, the 20 pairings of each dataset and the ROI squares used in the paper
docs/DATA.md          how to obtain the datasets and models, expected folder layout
tests/                unit tests of the metrics and protocol invariants
```

## Installation

Python ≥ 3.10.

```bash
git clone https://github.com/bokash3/FPAB.git
cd FPAB
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch is needed only for eDifFIQA(S/M/L) and for re-localising the ROIs (`02_rois.py --localise`).
All stages run on a CPU.

## Data and models

The datasets are not redistributed; obtain them from their providers under their licences
(see [docs/DATA.md](docs/DATA.md) for links and the expected layout):

| Data | Source |
|---|---|
| LFW | original images (`lfw.tgz`): https://ndownloader.figshare.com/files/5976018 (mirror; the original site http://vis-www.cs.umass.edu/lfw/ is currently unreachable) |
| XQLFW (aligned 112×112) | https://martlgap.github.io/xqlfw/ |
| CASIA-MS palmprint (850 nm images) | http://biometrics.idealtest.org/ |
| VERA PalmVein | https://www.idiap.ch/dataset/vera-palmvein |

Place the data under `data/` and the model weights under `models/`, or point to them with environment
variables:

```bash
export FPAB_DATA=/path/to/data       # lfw/, xqlfw/, casia_ms/, vera/
export FPAB_MODELS=/path/to/models   # buffalo_l/, ediffiqa/
export FPAB_OUT=/path/to/outputs     # default: ./outputs
```

## Running the pipeline

```bash
bash run_all.sh            # all stages in order
```

or stage by stage:

| Stage | Script | Produces |
|---|---|---|
| 1 | `scripts/01_protocol.py` | verifies `protocol/` against the raw data (`--write` regenerates it) |
| 2 | `scripts/02_rois.py` | 128×128 palm ROIs from `protocol/roi_squares.json` |
| 3 | `scripts/03_palm_matching.py` | σ selection, vein maps, Miura scores (Pool A, Pool B, all ROIs) |
| 4 | `scripts/04_palm_quality.py` | palm-vein quality measures, sample utility, validity, ROI failures |
| 5 | `scripts/05_face.py` | ArcFace embeddings and face-quality measures |
| 6 | `scripts/06_llr.py` | spline LLR fusion (all configurations) |
| 7 | `scripts/07_more_models.py` | GMM fusion, comparison-quality variants, data-regime ablation |
| 8 | `scripts/08_baselines.py` | sum rule, logistic regression and GBM trained inside the chimeric set |
| 9 | `scripts/09_bootstrap.py` | cluster-bootstrap contrasts and Holm adjustment |
| 10 | `scripts/10_analyses.py` | error-versus-discard, score shape, LLR curves, diagnostics, common test set |
| 11 | `scripts/11_tables.py` | result tables as CSV (`outputs/tables/`) |
| 12 | `scripts/12_figures.py` | Figures 1–7 (`outputs/figures/`) |

### Outputs and the article

| Output (`outputs/tables/`) | Article |
|---|---|
| `gbm_split.csv` | Table 3 |
| `additive_vs_tensor.csv` | Table 4 |
| `key_contrasts.csv` | Table 5 |
| `face_quality_validity_and_gain.csv` | Table 6 |
| `common_test_set.csv` | Table 7 |
| `data_regime_ablation.csv` | Table S4 |
| `aggregation.csv` | Table S8 |
| `face_edc.csv` | Table S9 |
| `palm_quality_validity.csv` | Table S10 |
| `comparison_quality.csv` | Table S5 |
| `fused_edc.csv` | Table S7 |
| `fusion_diagnostics.csv` | Table S11 |
| `palm_quality_in_fusion.csv` | Table S12 |

Tables 1 and 2 (data partitions, fusion methods) and Tables S1–S3 and S6 (literature, research gaps, notation) are
descriptive. Figures 1–7 are written by `12_figures.py` under the same numbers.

The ROI squares used in the paper are provided in `protocol/roi_squares.json`, so the pipeline does not require
the ROI localiser. `02_rois.py --localise` recomputes them with UniRot-ROI (Almaktari et al., *Int. J. Innov. Res.
Technol.* 13(6), 2026, doi:10.64643/IJIRT210748) when its code is available in `UNIROT_DIR`.

eDifFIQA(S/M/L) need PyTorch and the authors' code and weights (docs/DATA.md) and are the slowest step on a CPU.
`05_face.py --skip S M L` omits them; `06_llr.py --configs ...` then selects the configurations that do not use
them.

## Reproducibility

* All random choices are seeded: pools (`random.Random(1234)`), pairings (`random.Random(10000 + seed)`),
  half A / half B (`numpy.random.default_rng(1000 + seed)`), calibration draws and bootstrap (`default_rng(0)`).
  Repeated runs give identical outputs.
* `scripts/09_bootstrap.py --B 10000` reproduces the reported confidence intervals and *p* values; a smaller `--B`
  gives a quick check with slightly different intervals.
* No fusion parameter of the LLR and GMM models is fitted on Pool B; the trained baselines use half A of each
  pairing (subject-disjoint) or a comparison-level split, as stated in each output.
* Intermediate statistics are stored with six decimals and rounded once for reporting, half away from zero
  (`fpab/report.py`), so ties such as a difference of exactly 0.125 percentage points are reported as in the paper.

### Run time

Single-threaded stages on a two-core CPU without a GPU (approximate):

| Stage | Time |
|---|---|
| 03 palm matching (incl. all-ROI matrices) | 20 min |
| 04 palm-vein quality | 10 min |
| 05 face (ArcFace, SCRFD, eDifFIQA(T)) | 25 min; eDifFIQA(S/M/L) longer |
| 06 LLR fusion | 3 min |
| 07 further models | 35 min |
| 08 trained baselines | 50 min |
| 09 bootstrap, B = 10,000 | about 1.2 h per dataset (pooled part) + 15 min |
| 10–12 analyses, tables, figures | 10 min |

Stages 07–09 accept `--datasets` (08 also `--runs`, 09 `--parts`), so independent parts can run in parallel.

## Citation

If you use this code, please cite the paper (see [CITATION.cff](CITATION.cff)).

## Licence

The code is released under the MIT licence ([LICENSE](LICENSE)). The datasets and the pretrained models are subject
to the licences of their providers.
