"""Invariants of the distributed protocol files (no image data needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpab import paths, protocol as P  # noqa: E402

DS = [d for d in paths.DATASETS if (paths.PROTOCOL / d / "pools.json").exists()]


@pytest.mark.parametrize("ds", DS)
def test_pools_person_disjoint(ds):
    pools = P.load_pools(ds)
    a, b = set(pools["pool_a_persons"]), set(pools["pool_b_persons"])
    assert a and b and not (a & b)
    assert {P.person_of(h) for h in pools["pool_a_hands"]} <= a
    assert {P.person_of(h) for h in pools["pool_b_hands"]} <= b


@pytest.mark.parametrize("ds", DS)
def test_pairings(ds):
    poolb = set(P.pool_samples(ds, "B"))
    for seed in range(P.N_PAIRINGS):
        subj = P.subjects(ds, seed)
        faces = P.face_records(ds, seed)
        ident = P.face_identity_of_subject(ds, seed)
        assert len(set(ident.values())) == len(subj)            # one LFW identity per virtual subject
        for s in subj:
            f = faces[s]
            assert [len(f[k]) for k in ("enrollment", "validation", "test")] == [P.N_ENROL, P.N_VAL, P.N_TEST]
            assert len(set(f["enrollment"] + f["validation"] + f["test"])) == P.N_SAMPLES
        palm = P.palm_records(ds)
        assert all(x in poolb for s in subj for split in ("enrollment", "test") for x in palm[s][split])


@pytest.mark.parametrize("ds", DS)
def test_halves_disjoint_in_subjects(ds):
    for seed in (0, 7, 19):
        a = P.half_a(ds, seed)
        subj = set(P.subjects(ds, seed))
        assert a < subj and len(a) == len(subj) // 2
        keys = P.comparison_keys(ds, seed)
        ma, mb = P.half_masks(ds, seed, keys)
        assert not np.any(ma & mb)
