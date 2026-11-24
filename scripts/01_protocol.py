"""Person-disjoint pools and the 20 chimeric pairings of each palm-vein dataset.

The protocol files used in the paper are included in protocol/; this script regenerates them from the raw data
listings and checks that they are identical.

    python scripts/01_protocol.py            # verify protocol/ against the raw data
    python scripts/01_protocol.py --write    # (re)write protocol/
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpab import paths, protocol as P  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--write", action="store_true")
args = ap.parse_args()

lfw = P.lfw_listing()
print(f"LFW identities with >= {P.N_SAMPLES} images: {len(lfw)} ({sum(map(len, lfw.values()))} images)")
for ds in paths.DATASETS:
    pools, pairings = P.build_protocol(ds, list(P.palm_samples(ds)), lfw)
    print(f"{ds}: Pool A {len(pools['pool_a_persons'])} persons / {len(pools['pool_a_hands'])} hands, "
          f"Pool B {len(pools['pool_b_persons'])} persons / {len(pools['pool_b_hands'])} hands")
    if args.write:
        P.save_protocol(ds, pools, pairings)
        continue
    same = json.load(open(paths.PROTOCOL / ds / "pools.json")) == pools and all(
        json.load(open(paths.PROTOCOL / ds / f"pairing_{p['pairing']:02d}.json")) == p for p in pairings)
    print(f"  identical to protocol/{ds}: {same}")
    if not same:
        sys.exit(1)
