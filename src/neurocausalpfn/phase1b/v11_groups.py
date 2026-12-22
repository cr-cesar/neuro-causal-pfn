"""The two network groups of the coverage head (V11a, V11b; amendment A3).

Rule approved by César on 11 Dec 2026, in two steps that must run in order:

Step 1, the overlap check (``overlap_table``, ``write_overlap_table``).
    Two networks overlap strongly if a half of one shares at least half of
    its voxels with a half of the other: shared voxels / voxels of the
    smaller half >= 0.5 (the overlap coefficient). The check covers all 32
    networks (16 per split, receptor and genetics), within each split and
    across the two splits, and writes a table with every pair's maximum
    overlap coefficient over the four pairings of halves, and whether the
    pair is strong. The table's md5 is published together with the seed
    below, before any draw.

Step 2, the draw (``draw_groups``, ``write_groups``). It refuses to run
    unless it is given the table and the table's md5, and the md5 matches.
    - Clusters: within each split, strongly overlapping networks join into
      clusters (transitively).
    - Within each split, every choice of 8 of the 16 networks (12,870) is
      listed in lexicographic order; those that leave every cluster whole
      (all in or all out) are kept, and one is picked with the fixed seed.
      Group A = the 8 picked; group B = the other 8.
    - If no choice keeps every cluster whole, only the choices that split the
      fewest strong pairs of that split are kept, and one is picked with the
      seed; the groups stay 8 and 8.
    - Every held-out network that still overlaps strongly a trained network
      (of its own split or of the other split) is flagged: it is scored and
      reported, but left out of the decisive V11-vs-V1 comparison, for the
      V11 run and for V1 alike. The flags are written with the groups.
    V11a trains on group A (both splits) and V11b on group B.

Joint draw (César, Board, 22 Dec 2026, 09:50 and 10:12). The overlap check
on the trial atlas (12 Dec, table md5 f5446e0c4bfed11b37b9432d81b85513)
found no strong overlap within a split and 16 across the two splits
(receptor network n with genetics network n, for every n). The per-split
draw above would then split those pairs between the groups. The joint draw
(``draw_groups(..., mode="joint")``, now the default) makes the same rule
act on all 32 networks at once:
    - Clusters are formed over the 32 networks, from every strong pair,
      within and across the splits.
    - Every pair (choice of 8 of the 16 receptor networks, choice of 8 of
      the 16 genetics networks), listed in lexicographic order of the
      receptor choice and then the genetics choice, that leaves every
      cluster whole is kept, and one is picked with the same fixed seed.
    - If none leaves every cluster whole, only the pairs that split the
      fewest strong pairs (within and across) are kept, and one is picked
      with the seed; the groups stay 8 and 8 in each split.
    - The flags and checks are those of the per-split draw.
The per-split draw stays available (``mode="per_split"``), as the 11 Dec
rule was written.

The pick is ``sha256(f"{seed}:{split}") mod (number of kept choices)`` per
split, and ``sha256(f"{seed}:joint") mod (number of kept pairs)`` for the
joint draw: it
needs no random-number generator, so it gives the same groups on any Python
or NumPy version.

The checks in ``check_groups`` run before the groups file is written and
again whenever a run reads it: 8 networks per group per split, the groups
disjoint, their union 1..16, and V11b's training group equal to V11a's
held-out group.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

SPLITS = ("receptor", "genetics")
N_NETWORKS = 16
GROUP_SIZE = 8
STRONG = 0.5

# The seed, fixed on 11 Dec 2026 before the overlap table exists, and posted
# with the table's md5 before the draw:
#   sha256("V11 groups 11 Dec 2026") mod 2**32 = 667738721
GROUPS_SEED_SOURCE = "V11 groups 11 Dec 2026"
GROUPS_SEED = 667738721
assert GROUPS_SEED == int(hashlib.sha256(GROUPS_SEED_SOURCE.encode()).hexdigest(), 16) % 2 ** 32

# Where the draw writes the groups by default, and where V11a/V11b read them
# (relative to the repository root). The file does not exist until the draw
# has run; until then V11a and V11b refuse to start.
DEFAULT_GROUPS_FILE = "configs/phase1b/v11_groups.json"

TABLE_COLUMNS = ["split_a", "network_a", "split_b", "network_b", "max_overlap",
                 "half_a", "half_b", "shared_voxels", "smaller_half_voxels", "strong"]

REPO_ROOT = Path(__file__).resolve().parents[3]


class GroupsError(ValueError):
    """The groups (or the order table -> seed -> draw) break the approved rule."""


def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Step 1: the overlap check
# --------------------------------------------------------------------------- #
def _halves(atlas_dir: str) -> Dict[Tuple[str, int], List[np.ndarray]]:
    """(split, network) -> the two halves (atlas labels 1 and 2) as flat
    boolean masks, read with the trials' own loader."""
    from ..prior.giles_replica import load_atlas_pairs

    out, shape = {}, None
    for split in SPLITS:
        pairs = load_atlas_pairs(atlas_dir, split)
        for n in range(1, N_NETWORKS + 1):
            masks = [np.asarray(m).astype(bool) for m in pairs[n].masks]
            if shape is None:
                shape = masks[0].shape
            if masks[0].shape != shape:
                raise GroupsError(f"{split} network {n}: grid {masks[0].shape} differs from {shape}")
            out[(split, n)] = [m.reshape(-1) for m in masks]
    return out


def overlap_table(atlas_dir: str, strong: float = STRONG) -> List[Dict]:
    """One row per unordered pair of the 32 networks (496 rows): the maximum,
    over the four pairings of halves, of shared voxels / voxels of the
    smaller half, and whether it reaches ``strong``."""
    halves = _halves(atlas_dir)
    nets = [(s, n) for s in SPLITS for n in range(1, N_NETWORKS + 1)]
    rows = []
    for a, b in itertools.combinations(nets, 2):
        best = None
        for ia, ha in enumerate(halves[a], start=1):
            for ib, hb in enumerate(halves[b], start=1):
                small = int(min(ha.sum(), hb.sum()))
                if small == 0:
                    raise GroupsError(f"{a[0]} network {a[1]} or {b[0]} network {b[1]}: an empty half")
                shared = int(np.count_nonzero(ha & hb))
                coef = shared / small
                if best is None or coef > best[0]:
                    best = (coef, ia, ib, shared, small)
        coef, ia, ib, shared, small = best
        rows.append({"split_a": a[0], "network_a": a[1], "split_b": b[0], "network_b": b[1],
                     "max_overlap": round(coef, 6), "half_a": ia, "half_b": ib,
                     "shared_voxels": shared, "smaller_half_voxels": small,
                     "strong": int(coef >= strong)})
    return rows


def write_overlap_table(atlas_dir: str, out_csv: str, strong: float = STRONG) -> str:
    """Write the table and ``<out_csv>.md5``; return the md5."""
    rows = overlap_table(atlas_dir, strong)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TABLE_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    md5 = md5_file(out_csv)
    with open(out_csv + ".md5", "w") as f:
        f.write(f"{md5}  {os.path.basename(out_csv)}\n")
    return md5


def read_overlap_table(table_csv: str, table_md5: str) -> List[Dict]:
    """The table's rows, only if its md5 is the one posted with the seed."""
    if not table_md5:
        raise GroupsError("the draw needs the md5 of the overlap table posted with the seed")
    if not os.path.isfile(table_csv):
        raise GroupsError(f"no overlap table at {table_csv}: run the overlap check first")
    actual = md5_file(table_csv)
    if actual != table_md5.strip().lower():
        raise GroupsError(f"overlap table md5 is {actual}, not the posted {table_md5}: refusing to draw")
    with open(table_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or list(rows[0].keys()) != TABLE_COLUMNS:
        raise GroupsError(f"{table_csv} is not an overlap table (columns {TABLE_COLUMNS})")
    return rows


def strong_pairs(rows: Iterable[Dict]) -> List[Tuple[Tuple[str, int], Tuple[str, int], float]]:
    return [((r["split_a"], int(r["network_a"])), (r["split_b"], int(r["network_b"])),
             float(r["max_overlap"])) for r in rows if int(r["strong"])]


# --------------------------------------------------------------------------- #
# Step 2: the draw
# --------------------------------------------------------------------------- #
def clusters(pairs: Sequence[Tuple[int, int]], n: int = N_NETWORKS) -> List[List[int]]:
    """Connected components (transitive) of networks 1..n under ``pairs``."""
    parent = list(range(n + 1))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(a)] = find(b)
    comp: Dict[int, List[int]] = {}
    for k in range(1, n + 1):
        comp.setdefault(find(k), []).append(k)
    return sorted(comp.values())


def _pick(choices: List[Tuple[int, ...]], seed: int, split: str) -> Tuple[int, ...]:
    h = int(hashlib.sha256(f"{seed}:{split}".encode()).hexdigest(), 16)
    return choices[h % len(choices)]


def draw_split(pairs: Sequence[Tuple[int, int]], seed: int, split: str) -> Dict:
    """Group A of one split, and how it was reached."""
    comps = clusters(pairs)
    allc = list(itertools.combinations(range(1, N_NETWORKS + 1), GROUP_SIZE))
    whole = [c for c in allc if all(set(k) <= set(c) or not set(k) & set(c) for k in comps)]
    fallback = not whole
    if fallback:
        def n_split(c):
            s = set(c)
            return sum((a in s) != (b in s) for a, b in pairs)
        counts = [n_split(c) for c in allc]
        least = min(counts)
        kept = [c for c, k in zip(allc, counts) if k == least]
    else:
        kept, least = whole, 0
    a = _pick(kept, seed, split)
    return {"A": sorted(a), "B": sorted(set(range(1, N_NETWORKS + 1)) - set(a)),
            "clusters": [k for k in comps if len(k) > 1], "fallback": fallback,
            "strong_pairs_split": least, "choices_kept": len(kept), "choices_total": len(allc)}


def _components32(pairs) -> List[List[Tuple[str, int]]]:
    """Clusters over the 32 networks from every strong pair (within and
    across the splits)."""
    nodes = [(s, n) for s in SPLITS for n in range(1, N_NETWORKS + 1)]
    idx = {v: i for i, v in enumerate(nodes)}
    parent = list(range(len(nodes)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in pairs:
        parent[find(idx[a])] = find(idx[b])
    comp: Dict[int, List[Tuple[str, int]]] = {}
    for v in nodes:
        comp.setdefault(find(idx[v]), []).append(v)
    return sorted(comp.values(), key=lambda c: (SPLITS.index(c[0][0]), c[0][1]))


def draw_joint(pairs, seed: int) -> Dict:
    """Group A of both splits at once (the joint draw of 22 Dec 2026)."""
    r_split, g_split = SPLITS
    choices = list(itertools.combinations(range(1, N_NETWORKS + 1), GROUP_SIZE))
    masks = np.array([sum(1 << (n - 1) for n in c) for c in choices], dtype=np.int64)
    bits = {n: (masks >> (n - 1)) & 1 for n in range(1, N_NETWORKS + 1)}       # per network, 0/1 per choice
    within = {sp: [(a[1], b[1]) for a, b, _ in pairs if a[0] == sp and b[0] == sp] for sp in SPLITS}
    cross = [(a[1], b[1]) if a[0] == r_split else (b[1], a[1])
             for a, b, _ in pairs if a[0] != b[0]]                              # (receptor n, genetics m)
    split_within = {sp: sum((bits[a] != bits[b]).astype(np.int64) for a, b in within[sp])
                    if within[sp] else np.zeros(len(choices), dtype=np.int64) for sp in SPLITS}
    # the number of strong pairs a (receptor choice i, genetics choice) splits,
    # one receptor choice at a time (all pairs at once would need 1.3 GB)
    def n_split_row(i):
        row = split_within[r_split][i] + split_within[g_split]
        for rn, gm in cross:
            row = row + (bits[gm] != bits[rn][i]).astype(np.int64)
        return row
    mins = np.empty(len(choices), dtype=np.int64)
    at_min = np.empty(len(choices), dtype=np.int64)
    for i in range(len(choices)):
        row = n_split_row(i)
        mins[i] = row.min()
        at_min[i] = int((row == mins[i]).sum())
    least = int(mins.min())
    counts = np.where(mins == least, at_min, 0)
    total = int(counts.sum())
    h = int(hashlib.sha256(f"{seed}:joint".encode()).hexdigest(), 16) % total
    i = int(np.searchsorted(np.cumsum(counts), h, side="right"))
    before = int(counts[:i].sum())
    j = int(np.flatnonzero(n_split_row(i) == least)[h - before])
    comps = [c for c in _components32(pairs) if len(c) > 1]
    A = {r_split: sorted(choices[i]), g_split: sorted(choices[j])}
    B = {sp: sorted(set(range(1, N_NETWORKS + 1)) - set(A[sp])) for sp in SPLITS}
    return {"A": A, "B": B,
            "clusters": [[f"{sp}:{n}" for sp, n in c] for c in comps],
            "fallback": least > 0, "strong_pairs_split": least,
            "choices_kept": total, "choices_total": len(choices) ** 2}


def flags(train: Dict[str, List[int]], held: Dict[str, List[int]],
          pairs: Sequence[Tuple[Tuple[str, int], Tuple[str, int], float]]) -> List[Dict]:
    """Held-out networks that overlap strongly a trained network (either split)."""
    trained = {(s, n) for s, ns in train.items() for n in ns}
    heldset = {(s, n) for s, ns in held.items() for n in ns}
    hits: Dict[Tuple[str, int], List] = {}
    for a, b, coef in pairs:
        for h, t in ((a, b), (b, a)):
            if h in heldset and t in trained:
                hits.setdefault(h, []).append({"split": t[0], "network": t[1], "max_overlap": coef})
    return [{"split": s, "network": n, "overlaps_trained": sorted(v, key=lambda d: (d["split"], d["network"]))}
            for (s, n), v in sorted(hits.items())]


DRAW_MODES = ("joint", "per_split")


def draw_groups(table_csv: str, table_md5: str, seed: int = GROUPS_SEED, mode: str = "joint") -> Dict:
    """The groups, from the table whose md5 was posted and the fixed seed;
    ``mode`` "joint" (César, 22 Dec 2026; the default) or "per_split" (the
    rule as written on 11 Dec)."""
    if seed != GROUPS_SEED:
        raise GroupsError(f"the seed was fixed at {GROUPS_SEED} before the draw, not {seed}")
    if mode not in DRAW_MODES:
        raise GroupsError(f"draw mode must be one of {DRAW_MODES}, not {mode!r}")
    rows = read_overlap_table(table_csv, table_md5)
    sp = strong_pairs(rows)
    per = {}
    for split in SPLITS:
        within = [(a[1], b[1]) for a, b, _ in sp if a[0] == split and b[0] == split]
        per[split] = draw_split(within, seed, split)
    if mode == "joint":
        joint = draw_joint(sp, seed)
        A, B = joint["A"], joint["B"]
    else:
        joint = None
        A = {s: per[s]["A"] for s in SPLITS}
        B = {s: per[s]["B"] for s in SPLITS}
    runs = {"V11a": (A, B), "V11b": (B, A)}
    excluded, reasons, decisive = {}, {}, {}
    for run, (tr, ho) in runs.items():
        f = flags(tr, ho, sp)
        reasons[run] = f
        excluded[run] = {s: sorted(x["network"] for x in f if x["split"] == s) for s in SPLITS}
        decisive[run] = {s: [n for n in ho[s] if n not in excluded[run][s]] for s in SPLITS}
    groups = {
        "rule": ("joint draw, César, 22 Dec 2026; rule approved 11 Dec 2026 "
                 "(see neurocausalpfn.phase1b.v11_groups)") if mode == "joint" else
                "approved by César, 11 Dec 2026 (see neurocausalpfn.phase1b.v11_groups)",
        "draw": mode,
        "seed": seed, "seed_source": f"sha256({GROUPS_SEED_SOURCE!r}) mod 2**32",
        "strong_threshold": STRONG,
        "table_file": os.path.basename(table_csv), "table_md5": table_md5.strip().lower(),
        "n_strong_pairs": len(sp),
        "per_split": {s: {k: per[s][k] for k in ("clusters", "fallback", "strong_pairs_split",
                                                 "choices_kept", "choices_total")} for s in SPLITS},
        "joint": joint and {k: joint[k] for k in ("clusters", "fallback", "strong_pairs_split",
                                                  "choices_kept", "choices_total")},
        "groups": {"A": A, "B": B},
        "train_networks": {"V11a": A, "V11b": B},
        "held_out": {"V11a": B, "V11b": A},
        "excluded": excluded,
        "excluded_why": reasons,
        "decisive_networks": decisive,
    }
    check_groups(groups)
    return groups


def write_groups(groups: Dict, out_json: str) -> str:
    check_groups(groups)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    # "\n" line ends on every platform, so the file's md5 is the same everywhere
    with open(out_json, "w", newline="\n") as f:
        json.dump(groups, f, indent=1, sort_keys=False)
        f.write("\n")
    return md5_file(out_json)


# --------------------------------------------------------------------------- #
# Checks and reading
# --------------------------------------------------------------------------- #
def check_groups(groups: Dict) -> None:
    """Raise GroupsError unless: 8 per group per split; disjoint; union 1..16;
    V11b's training group = V11a's held-out group (and the reverse)."""
    try:
        tr = groups["train_networks"]
        a, b = tr["V11a"], tr["V11b"]
    except (KeyError, TypeError):
        raise GroupsError("groups need train_networks for V11a and V11b")
    if set(a) != set(SPLITS) or set(b) != set(SPLITS):
        raise GroupsError(f"groups need both splits {SPLITS}")
    full = set(range(1, N_NETWORKS + 1))
    for s in SPLITS:
        ga, gb = [int(x) for x in a[s]], [int(x) for x in b[s]]
        if len(ga) != GROUP_SIZE or len(set(ga)) != GROUP_SIZE:
            raise GroupsError(f"{s}: V11a trains on {len(set(ga))} distinct networks, not {GROUP_SIZE}")
        if len(gb) != GROUP_SIZE or len(set(gb)) != GROUP_SIZE:
            raise GroupsError(f"{s}: V11b trains on {len(set(gb))} distinct networks, not {GROUP_SIZE}")
        if set(ga) & set(gb):
            raise GroupsError(f"{s}: the groups share networks {sorted(set(ga) & set(gb))}")
        if set(ga) | set(gb) != full:
            raise GroupsError(f"{s}: the groups' union is not networks 1..{N_NETWORKS}")
        held_a = groups.get("held_out", {}).get("V11a", {}).get(s)
        if held_a is not None and sorted(int(x) for x in held_a) != sorted(gb):
            raise GroupsError(f"{s}: V11b's training group is not V11a's held-out group")
        held_b = groups.get("held_out", {}).get("V11b", {}).get(s)
        if held_b is not None and sorted(int(x) for x in held_b) != sorted(ga):
            raise GroupsError(f"{s}: V11a's training group is not V11b's held-out group")


def resolve_groups_file(path: str) -> str:
    """An absolute path as given; a relative one against the working folder
    if it exists there, else against the repository root."""
    if os.path.isabs(path) or os.path.exists(path):
        return path
    return str(REPO_ROOT / path)


def load_groups(path: str) -> Dict:
    """The drawn groups, checked; refuses a file drawn with another seed."""
    with open(path) as f:
        groups = json.load(f)
    check_groups(groups)
    if groups.get("seed") != GROUPS_SEED:
        raise GroupsError(f"{path}: drawn with seed {groups.get('seed')}, not the fixed {GROUPS_SEED}")
    return groups
