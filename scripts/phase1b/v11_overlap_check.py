"""Step 1 of the V11 groups: the overlap table (rule approved 11 Dec 2026).

Reads the trial atlas folder (``<atlas>/2mm_parcellations/{receptor,genetics}``)
and writes, for every pair of the 32 networks (within and across the two
splits), the maximum overlap coefficient of their halves (shared voxels /
voxels of the smaller half) and whether it is strong (>= 0.5). Writes the
table's md5 next to it (``<out>.md5``) and prints the md5 with the seed, which
are posted together before the draw (step 2, ``v11_draw_groups.py``).

CPU only; reads the atlas, no patient data.

    python scripts/phase1b/v11_overlap_check.py --atlas-dir <atlases> \\
        --out outputs/phase1b/v11_overlap_table.csv
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from neurocausalpfn.phase1b.v11_groups import (GROUPS_SEED, GROUPS_SEED_SOURCE, STRONG,  # noqa: E402
                                               read_overlap_table, strong_pairs,
                                               write_overlap_table)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atlas-dir", required=True, help="folder containing 2mm_parcellations/")
    ap.add_argument("--out", default=os.path.join("outputs", "phase1b", "v11_overlap_table.csv"))
    args = ap.parse_args(argv)
    md5 = write_overlap_table(args.atlas_dir, args.out)
    rows = read_overlap_table(args.out, md5)
    sp = strong_pairs(rows)
    print(f"overlap table: {args.out} ({len(rows)} pairs, {len(sp)} strong at >= {STRONG})")
    for a, b, c in sp:
        print(f"  strong: {a[0]} {a[1]} - {b[0]} {b[1]}  {c:.3f}")
    print(f"table md5: {md5}")
    print(f"seed: {GROUPS_SEED} (sha256 of {GROUPS_SEED_SOURCE!r} mod 2**32)")
    print("Post the table, its md5 and the seed; then run v11_draw_groups.py with --table-md5.")
    return md5


if __name__ == "__main__":
    main()
