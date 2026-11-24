"""Evaluation protocol: sample identifiers, person-disjoint pools, chimeric pairings and data partitions.

Identifiers
    CASIA-MS palm sample   '001_l_03'      person 001, left hand, image 3 (images 1-3 and 4-6 are the two halves)
    VERA palm sample       'v001_l_s2_04'  person 001, left hand, session 2, image 4
    hand identity          '001_l' / 'v001_l' (the two palms of a person are different identities)
    face image             'Subject_Name/Subject_Name_0004.jpg' (LFW file name, also used for XQLFW)

Pools and pairings (data-partition table of the paper)
    The persons of each palm-vein dataset are split once, 70/30, into Pool A (matcher choice and palm-vein
    calibration) and Pool B (evaluation). Each of the 20 pairings assigns every Pool-B hand to a different LFW
    identity with at least six images; the combination is a virtual subject with three enrolment and two test
    samples per trait.

Comparisons
    Every test sample of a virtual subject is compared with every enrolment sample of every virtual subject
    (symmetric all-pairs scoring). A comparison is identified by (i, t, j, e): probe subject i, its test sample t,
    enrolled subject j, enrolment sample e. The canonical order used by all score files is
    for i in subjects, for t in 0..1, for j in subjects, for e in 0..2, with subjects in sorted order.
"""
from __future__ import annotations

import glob
import json
import random
from collections import defaultdict
from pathlib import Path, PureWindowsPath

import numpy as np

from . import paths

N_ENROL, N_VAL, N_TEST = 3, 1, 2
N_SAMPLES = N_ENROL + N_VAL + N_TEST
N_PAIRINGS = 20
POOL_B_FRACTION = 0.30
POOL_SPLIT_SEED = 1234          # person-level Pool A / Pool B split (fixed for all pairings)
PAIRING_SEED_OFFSET = 10_000    # pairing s uses random.Random(10000 + s)
HALF_SPLIT_SEED_OFFSET = 1000   # half A / half B of pairing s uses np.random.default_rng(1000 + s)
COMPARISON_SPLIT_SEED = 0       # comparison-level split (same permutation in every pairing)


# ----------------------------------------------------------------------------- identifiers
def hand_of(sid: str) -> str:
    """'001_l_03' -> '001_l';  'v001_l_s2_04' -> 'v001_l'."""
    return "_".join(sid.split("_")[:2])


def person_of(hand: str) -> str:
    return hand.rsplit("_", 1)[0]


def session_of(sid: str, dataset: str) -> int:
    if dataset == "casia":
        return 1 if int(sid.split("_")[2]) <= 3 else 2
    return int(sid.split("_")[2][1:])


def face_key(path: str) -> str:
    """Any LFW/XQLFW path -> 'Subject/Subject_NNNN.jpg'."""
    p = PureWindowsPath(str(path).replace("/", "\\"))
    return f"{p.parent.name}/{p.name}"


def face_identity(key: str) -> str:
    return key.split("/")[0]


# ----------------------------------------------------------------------------- raw sample listings
def casia_samples(root: Path | None = None) -> dict[str, str]:
    """sample id -> path of the 850-nm CASIA-MS image."""
    root = Path(root or paths.CASIA_DIR)
    out = {}
    for f in sorted(glob.glob(str(root / "**" / "*_850_*.jpg"), recursive=True)):
        s, h, _, n = Path(f).stem.split("_")
        out[f"{int(s):03d}_{h.lower()}_{int(n):02d}"] = f
    return out


def vera_samples(root: Path | None = None) -> dict[str, str]:
    """sample id -> path of the VERA PalmVein raw image."""
    root = Path(root or paths.VERA_DIR)
    out = {}
    for f in sorted(glob.glob(str(root / "**" / "*.png"), recursive=True)):
        parts = Path(f).stem.split("_")
        if len(parts) != 4:
            continue
        subj, hand, sess, n = parts
        out[f"v{subj}_{hand.lower()}_s{sess}_{int(n):02d}"] = f
    return out


def palm_samples(dataset: str) -> dict[str, str]:
    return casia_samples() if dataset == "casia" else vera_samples()


def lfw_listing(root: Path | None = None, min_images: int = N_SAMPLES) -> dict[str, list[str]]:
    """LFW identities with at least `min_images` images -> sorted face keys."""
    root = Path(root or paths.XQLFW_DIR)
    out = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(f.name for f in d.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if len(files) >= min_images:
            out[d.name] = [f"{d.name}/{f}" for f in files]
    return out


# ----------------------------------------------------------------------------- pools and pairings
def _cross_session(sessions: dict[int, list[str]]):
    s1, s2 = sessions.get(1, []), sessions.get(2, [])
    if len(s1) < N_ENROL or len(s2) < N_VAL + N_TEST:
        return None
    return s1[:N_ENROL], s2[:N_VAL], s2[N_VAL:N_VAL + N_TEST]


def build_protocol(dataset: str, sample_ids, lfw: dict[str, list[str]], n_pairings: int = N_PAIRINGS):
    """Return (pools, pairings) for one palm-vein dataset.

    Enrolment uses CASIA images 1-3 or the first VERA session; test uses CASIA images 5-6 or images 2-3 of the second
    VERA session. CASIA image 4 and the first second-session VERA image are kept as unused validation samples.
    """
    by_hand: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    for sid in sample_ids:
        by_hand[hand_of(sid)][session_of(sid, dataset)].append(sid)
    valid = {}
    for h, sess in by_hand.items():
        sp = _cross_session({k: sorted(v) for k, v in sess.items()})
        if sp is not None:
            valid[h] = sp
    persons = sorted({person_of(h) for h in valid})
    shuffled = persons[:]
    random.Random(POOL_SPLIT_SEED).shuffle(shuffled)
    n_b = round(len(shuffled) * POOL_B_FRACTION)
    pool_b_persons, pool_a_persons = set(shuffled[:n_b]), set(shuffled[n_b:])
    pool_a = sorted(h for h in valid if person_of(h) in pool_a_persons)
    pool_b = sorted(h for h in valid if person_of(h) in pool_b_persons)
    pools = {"dataset": dataset, "pool_a_persons": sorted(pool_a_persons), "pool_b_persons": sorted(pool_b_persons),
             "pool_a_hands": pool_a, "pool_b_hands": pool_b}
    identities = sorted(lfw)
    labels = ["enrollment"] * N_ENROL + ["validation"] * N_VAL + ["test"] * N_TEST
    pairings = []
    for seed in range(n_pairings):
        rng = random.Random(PAIRING_SEED_OFFSET + seed)
        order = identities[:]
        rng.shuffle(order)
        subjects = {}
        for h, ident in zip(pool_b, order[:len(pool_b)]):
            enrol, val, test = valid[h]
            faces = rng.sample(lfw[ident], N_SAMPLES)
            subjects[h] = {"lfw_identity": ident,
                           "face": [{"file": f, "split": s} for f, s in zip(faces, labels)],
                           "palm_vein": ([{"sample_id": x, "split": "enrollment"} for x in enrol]
                                         + [{"sample_id": x, "split": "validation"} for x in val]
                                         + [{"sample_id": x, "split": "test"} for x in test])}
        pairings.append({"dataset": dataset, "pairing": seed, "virtual_subjects": subjects})
    return pools, pairings


def save_protocol(dataset: str, pools: dict, pairings: list[dict], root: Path | None = None) -> None:
    root = Path(root or paths.PROTOCOL) / dataset
    root.mkdir(parents=True, exist_ok=True)
    json.dump(pools, open(root / "pools.json", "w"), indent=1)
    for p in pairings:
        json.dump(p, open(root / f"pairing_{p['pairing']:02d}.json", "w"), indent=1)


_CACHE: dict = {}


def load_pools(dataset: str) -> dict:
    key = ("pools", dataset)
    if key not in _CACHE:
        _CACHE[key] = json.load(open(paths.PROTOCOL / dataset / "pools.json"))
    return _CACHE[key]


def load_pairing(dataset: str, seed: int) -> dict:
    key = ("pairing", dataset, seed)
    if key not in _CACHE:
        _CACHE[key] = json.load(open(paths.PROTOCOL / dataset / f"pairing_{seed:02d}.json"))
    return _CACHE[key]


def subjects(dataset: str, seed: int) -> list[str]:
    """Virtual subjects of a pairing (Pool-B hands), sorted."""
    return sorted(load_pairing(dataset, seed)["virtual_subjects"])


def palm_records(dataset: str) -> dict[str, dict[str, list[str]]]:
    """hand -> split -> palm sample ids. The palm side is identical in all pairings."""
    vs = load_pairing(dataset, 0)["virtual_subjects"]
    out = {}
    for h in sorted(vs):
        r: dict[str, list[str]] = {}
        for rec in vs[h]["palm_vein"]:
            r.setdefault(rec["split"], []).append(rec["sample_id"])
        out[h] = r
    return out


def face_records(dataset: str, seed: int) -> dict[str, dict[str, list[str]]]:
    """hand -> split -> face keys for one pairing."""
    vs = load_pairing(dataset, seed)["virtual_subjects"]
    out = {}
    for h in sorted(vs):
        r: dict[str, list[str]] = {}
        for rec in vs[h]["face"]:
            r.setdefault(rec["split"], []).append(rec["file"])
        out[h] = r
    return out


def face_identity_of_subject(dataset: str, seed: int) -> dict[str, str]:
    return {h: v["lfw_identity"] for h, v in load_pairing(dataset, seed)["virtual_subjects"].items()}


def faces_used(dataset: str) -> set[str]:
    """Face images drawn by at least one pairing of a dataset."""
    out = set()
    for s in range(N_PAIRINGS):
        for r in face_records(dataset, s).values():
            for v in r.values():
                out.update(v)
    return out


def pool_samples(dataset: str, pool: str) -> list[str]:
    """All palm sample ids of the hands in Pool A or Pool B (Pool B: only the protocol samples)."""
    if pool == "B":
        return sorted({s for r in palm_records(dataset).values() for v in r.values() for s in v})
    hands = load_pools(dataset)["pool_a_hands"]
    if dataset == "casia":
        return [f"{h}_{n:02d}" for h in hands for n in range(1, 7)]
    return [f"{h}_s{s}_{n:02d}" for h in hands for s in (1, 2) for n in range(1, 6)]


def sigma_selection_hands() -> list[str]:
    """The 70 CASIA Pool-A hands used to choose the Maximum Curvature scale (every second Pool-A hand)."""
    return sorted(load_pools("casia")["pool_a_hands"])[::2][:70]


# ----------------------------------------------------------------------------- comparisons and partitions
def comparison_keys(dataset: str, seed: int) -> list[tuple]:
    """(i, t, j, e) for all comparisons of a pairing, in canonical order."""
    vs = subjects(dataset, seed)
    return [(i, t, j, e) for i in vs for t in range(N_TEST) for j in vs for e in range(N_ENROL)]


def runner_keys(dataset: str, seed: int) -> list[tuple]:
    """Order used when training the learned baselines: all genuine comparisons first, then all impostor ones."""
    vs = subjects(dataset, seed)
    gk = [(i, t, i, e) for i in vs for t in range(N_TEST) for e in range(N_ENROL)]
    ik = [(i, t, j, e) for i in vs for t in range(N_TEST) for j in vs if j != i for e in range(N_ENROL)]
    return gk + ik


def half_a(dataset: str, seed: int) -> set[str]:
    """Virtual subjects in half A of a pairing (random 50% split by virtual subject)."""
    vs = subjects(dataset, seed)
    return set(np.random.default_rng(HALF_SPLIT_SEED_OFFSET + seed).permutation(vs)[:len(vs) // 2])


def half_masks(dataset: str, seed: int, keys: list[tuple] | None = None):
    """Boolean masks over `keys` (default canonical order): both subjects in half A; both in half B (test set)."""
    keys = keys if keys is not None else comparison_keys(dataset, seed)
    ha = half_a(dataset, seed)
    a = np.array([(k[0] in ha) and (k[2] in ha) for k in keys])
    b = np.array([(k[0] not in ha) and (k[2] not in ha) for k in keys])
    return a, b


def comparison_level_train_mask(n: int) -> np.ndarray:
    """Comparison-level split: a random half of all comparisons, not stratified by class (True = training)."""
    rng = np.random.default_rng(COMPARISON_SPLIT_SEED)
    idx = np.arange(n)
    rng.shuffle(idx)
    m = np.zeros(n, bool)
    m[idx[:int(n * 0.5)]] = True
    return m
