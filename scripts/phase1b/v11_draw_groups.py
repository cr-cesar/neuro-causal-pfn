"""Step 2 of the V11 groups: the draw (rule approved 11 Dec 2026; one joint
draw over both splits, César, 22 Dec 2026).

Refuses to run unless the overlap table from step 1 exists and its md5 is
given and matches (the md5 posted with the seed). Jointly over the two splits
(``--mode joint``, the default), keeps the pairs (8 of the 16 receptor
networks, 8 of the 16 genetics networks) that leave every cluster of strongly
overlapping networks whole, within and across the splits (or, if none does,
those that split the fewest strong pairs), picks one with the fixed seed, and
writes the groups file (``--mode per_split``: the same within each split
alone, as written on 11 Dec): V11a's and V11b's
training networks, the held-out networks flagged for overlapping a trained
network (left out of the decisive V11-vs-V1 comparison), the seed and the
table's md5. V11a and V11b read this file.

    python scripts/phase1b/v11_draw_groups.py \\
        --table outputs/phase1b/v11_overlap_table.csv --table-md5 <posted md5> \\
        --out configs/phase1b/v11_groups.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from neurocausalpfn.phase1b.v11_groups import (DEFAULT_GROUPS_FILE, GROUPS_SEED,  # noqa: E402
                                               draw_groups, write_groups)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True, help="the overlap table written by v11_overlap_check.py")
    ap.add_argument("--table-md5", required=True, help="the table's md5, as posted with the seed")
    ap.add_argument("--out", default=DEFAULT_GROUPS_FILE)
    ap.add_argument("--mode", default="joint", choices=["joint", "per_split"],
                    help="joint (César, 22 Dec 2026; default) or per_split (the 11 Dec wording)")
    args = ap.parse_args(argv)
    groups = draw_groups(args.table, args.table_md5, GROUPS_SEED, mode=args.mode)
    md5 = write_groups(groups, args.out)
    print(json.dumps({k: groups[k] for k in ("draw", "seed", "table_md5", "joint", "per_split",
                                             "train_networks", "excluded")}, indent=1))
    print(f"groups file: {args.out}  md5 {md5}")
    return groups


if __name__ == "__main__":
    main()
