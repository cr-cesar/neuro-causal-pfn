#!/bin/bash
# Scenario grid of Brief 19 task 5, job G1: the launcher of the 33 cells not yet run (protocol section 2.3 minus the
# 16 of section 8). DRAFT 10, auditor, 9 Dec 2026. Refuses a tree with local changes or uncommitted code, records the
# commit and the md5 of every code file, names only the 33 cells, validation pseudo-folds only (grid_run.py stops
# otherwise). A rerun skips what exists, so the stop guard may stop and restart it at any point.
#
#   PHASE=cpu   CPU only: labels (step 0 point 2 again; volume and centroid must equal the 16 cells' run), shares,
#               residual SD (must equal the 16 cells' run), the package versions (must equal the 16 cells' run),
#               same16 (the 16 cells' truths and draws equal draft 9's on these inputs), and rule C's calibration
#               (skipped while rule_grid.RULE_C is None). No GPU.
#   PHASE=gpu   the anchor gate again at this commit (run 1's draws, R = 1), then the GPU cells ONE AT A TIME, each its
#               own process, in the order of rule_grid.CELLS33, with the R, seed and inputs of the 16 cells' run.
#               Rungs a and e of a rule whose binary cell ran among the 16 are taken from that run (protocol 2.2:
#               computed once per rule), never refitted. After each cell a line in $O/logs/cell_report.tsv (cell, md5
#               of its result file, wall seconds = GPU time of a cell that holds the card alone). Then the tables of
#               the cells of this folder and the tables of the 49 (tables49).
#               While rule C is open the three C cells are skipped and the run ends "WITHOUT the C cells".
#   ONLY_C=1    once rule C is answered (a new commit): with a NEW folder O and O30 = the folder of the 30 cells, run
#               PHASE=cpu then PHASE=gpu again; only the three C cells run, and tables49 joins the three folders.
#   DRY_RUN=1   print the checks and the plan; run nothing.
#
# Run the GPU phase under siena's stop guard (grid_runner_d9c.sh, the watcher that frees the card when memory is low),
# with its launch command pointed at this file instead of grid16_launch.sh.
#
#   PHASE=cpu O=... O16=... VENV=... SRC=... IMAGES=... ATLAS=... GROUPS_FILE=... L0=... COV=... RULE=... \
#     LABELS_R=... LABELS_G=... CKPT0=... CKPT1=... CKPT2=... FINAL_CONT=no bash grid33_launch.sh
#   O16: the output folder of the 16 cells (draft 9, commit 6391c6c): its R.json, nmf_val/, residual_sd.csv,
#        lesion_scalars.npz, free/, cells/ and provenance are read, never written.
#   GROUPS_FILE, not GROUPS: bash reserves GROUPS (the user's group ids) and ignores a value given to it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PHASE="${PHASE:?set PHASE to cpu or gpu}"
O="${O:?set O to a new output folder for these cells, not the folder of the 16}"
O16="${O16:?set O16 to the output folder of the 16 cells (draft 9)}"
DRY_RUN="${DRY_RUN:-0}"
ONLY_C="${ONLY_C:-0}"
D9=6391c6c
TAB=$'\t'
CELLS33="H-S1-T5-cont H-S2-T5-cont H-S3-T5-cont \
H-S1-T3-bin H-S1-T3-cont H-S2-T3-bin H-S2-T3-cont H-S3-T3-bin H-S3-T3-cont H-S0-T3-cont H-S4-T3-cont \
H-S1-T8-bin H-S1-T8-cont H-S2-T8-bin H-S2-T8-cont H-S3-T8-bin H-S3-T8-cont H-S0-T8-cont H-S4-T8-cont \
V-S1-bin V-S2-bin V-S3-bin P-S1-bin P-S2-bin P-S3-bin V-S0-cont V-S4-cont P-S0-cont P-S4-cont \
N-cont \
C-graded-bin C-graded-cont C-discrete-bin"
CODE="rule_grid.py grid_measures.py grid_run.py bind_siena.py grid16_launch.sh coverage_score_rule.py grid33_launch.sh decomposition.py"

# ---- the tree: clean, committed, recorded
git -C "$HERE" rev-parse HEAD >/dev/null 2>&1 || { echo "$HERE is not in a git tree" >&2; exit 1; }
[ "$(git -C "$HERE" status --porcelain --untracked-files=no | wc -l)" -eq 0 ] || { echo "$HERE has local changes" >&2; exit 1; }
for f in $CODE; do
    git -C "$HERE" ls-files --error-unmatch "$f" >/dev/null 2>&1 || { echo "$f is not committed" >&2; exit 1; }
done
COMMIT="$(git -C "$HERE" rev-parse HEAD)"

# ---- folders, absolute (the stages run from $HERE)
[ -d "$O16" ] || { echo "no folder $O16" >&2; exit 1; }
O16="$(cd "$O16" && pwd)"
mkdir -p "$O/logs"
O="$(cd "$O" && pwd)"
[ "$O" != "$O16" ] || { echo "O and O16 are the same folder: these cells write to a folder of their own" >&2; exit 1; }
if [ "$ONLY_C" = "1" ]; then
    O30="${O30:?ONLY_C=1 needs O30, the folder of the 30 cells}"; O30="$(cd "$O30" && pwd)"
    [ "$O" != "$O30" ] || { echo "ONLY_C=1 writes to a new folder, not to the 30 cells'" >&2; exit 1; }
fi
{
    echo "phase $PHASE, $(date -u +%Y-%m-%dT%H:%M:%SZ), commit $COMMIT, clean; 16 cells' folder $O16; ONLY_C=$ONLY_C"
    for f in $CODE; do echo "  $(md5sum "$HERE/$f")"; done
} | tee -a "$O/logs/launch_provenance.txt"

# ---- R and seed of the 16 cells' run (protocol section 2.4: R is reset once, after the anchor cell)
[ -s "$O16/R.json" ] || { echo "no $O16/R.json: the 16 cells' run is needed first" >&2; exit 1; }
read_r() {  # the R.json of the 16 cells' run: its commit and seed checked
python3 - "$1" "$2" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
if not str(r.get("commit", "")).startswith(sys.argv[2]):
    sys.exit("%s was made at commit %s, not at %s" % (sys.argv[1], r.get("commit"), sys.argv[2]))
if r.get("seed") != 0 or not 3 <= int(r["R"]) <= 10:
    sys.exit("%s: seed %s or R %s outside the registered rule" % (sys.argv[1], r.get("seed"), r.get("R")))
print(int(r["R"]))
EOF
}
R="$(read_r "$O16/R.json" "$D9")" || { echo "R could not be read from $O16/R.json" >&2; exit 1; }
if [ "$ONLY_C" = "1" ]; then RUN_CELLS="C-graded-bin C-graded-cont C-discrete-bin"; else RUN_CELLS="$CELLS33"; fi

if [ "$DRY_RUN" = "1" ]; then
    echo "DRY_RUN: phase $PHASE, R = $R (from $O16/R.json), would run:"
    if [ "$PHASE" = "cpu" ]; then echo "  labels shares residual_sd versions same16 rule_c(if RULE_C is answered)"
    else echo "  anchor_gate; then one at a time: $RUN_CELLS; tables; tables49"; fi
    exit 0
fi

VENV="${VENV:?set VENV}"; SRC="${SRC:?set SRC to the scorer and per-fold trees on PYTHONPATH}"
COMMON=(--images-dir "${IMAGES:?}" --atlas-dir "${ATLAS:?}" --groups "${GROUPS_FILE:?set GROUPS_FILE, not GROUPS}"
        --l0-folds "${L0:?}" --cov-cache "${COV:?}" --rule-npz "${RULE:?}" --out "$O" --threads "${THREADS:-2}" --seed 0)
PY() { (cd "$HERE" && PYTHONPATH="$SRC:$HERE" "$VENV/bin/python" "$@"); }
py() {  # stage, log name, extra arguments
    local st="$1" lg="$2"; shift 2
    echo "== $(date -u +%H:%M) $st $lg"
    PY grid_run.py --stage "$st" "${COMMON[@]}" "$@" > "$O/logs/$lg.log" 2>&1 \
        || { echo "$st failed: see $O/logs/$lg.log" >&2; exit 1; }
}
rule_c_open() { PY -c "import sys, rule_grid; sys.exit(0 if rule_grid.RULE_C is None else 1)"; }
wall_of() {  # the seconds a cell's own run recorded in its provenance, or NA
PY - "$1" "$2" <<'EOF' 2>/dev/null || echo NA
import json, sys
t = json.load(open(sys.argv[1])).get("timing_s", {}).get(sys.argv[2])
print(int(t) if t else "NA")
EOF
}
# the inputs of the 16 cells' run, read as they were (their md5 enter every cell's settings)
IN16=(--lesion-scalars "$O16/lesion_scalars.npz" --nmf-val "$O16/nmf_val" --residual-sd "$O16/residual_sd.csv")

if [ "$PHASE" = "cpu" ]; then
    py labels labels --labels "${LABELS_R:?}" "${LABELS_G:?}"
    PY - "$O/provenance_labels.json" "$O/lesion_scalars.npz" "$O16/lesion_scalars.npz" <<'EOF' || { echo "labels: flags differ from the step, or volume and centroid differ from the 16 cells' run" >&2; exit 1; }
import json, sys
import numpy as np
r = json.load(open(sys.argv[1]))["labels_check"]
a, b = np.load(sys.argv[2]), np.load(sys.argv[3])
same = all(np.array_equal(a[k], b[k]) for k in ("vol", "centroid")) and str(a["names_md5"]) == str(b["names_md5"])
sys.exit(0 if r["disagree_val"] == 0 and r["scalars_equal_across_splits"] and same else 1)
EOF
    py shares shares
    py residual_sd residual_sd
    PY - "$O/residual_sd.csv" "$O16/residual_sd.csv" <<'EOF' || { echo "residual SD differs from the 16 cells' run: stop and report" >&2; exit 1; }
import csv, sys
rd = lambda p: {int(r["column"]): float(r["sd"]) for r in csv.DictReader(open(p))}
a, b = rd(sys.argv[1]), rd(sys.argv[2])
sys.exit(0 if a.keys() == b.keys() and max(abs(a[k] - b[k]) for k in a) <= 1e-12 else 1)
EOF
    PY - "$O16/provenance_anchor_gate.json" <<'EOF' || { echo "package versions differ from the 16 cells' run: stop and report" >&2; exit 1; }
import json, sys
import numpy as np
import grid_run as gr
old = json.load(open(sys.argv[1]))
new = dict(gr.package_versions(), numpy=np.__version__)
keys = ("numpy", "scikit-learn", "tabpfn", "torch", "tabpfn_model_version")
diff = {k: (old.get(k), new.get(k)) for k in keys if old.get(k) != new.get(k)}
print("versions", {k: new.get(k) for k in keys}, "DIFFER" if diff else "equal to the 16 cells' run", diff or "")
sys.exit(1 if diff else 0)
EOF
    py same16 same16 "${IN16[@]}" --replicates "$(( R > 5 ? R : 5 ))" --rep-start 0
    for f in "$O16"/nmf_val/fold*.npz; do echo "  NMF-50 input $(md5sum "$f")"; done | tee -a "$O/logs/launch_provenance.txt"
    if rule_c_open; then
        [ "$ONLY_C" = "0" ] || { echo "ONLY_C=1 but rule C is still open" >&2; exit 1; }
        echo "== rule C is open (rule_grid.RULE_C_QUESTIONS): stage rule_c skipped; the C cells wait" \
            | tee -a "$O/logs/launch_provenance.txt"
    else
        py rule_c rule_c "${IN16[@]}"
    fi
    echo "== $(date -u +%H:%M) CPU part done; PHASE=gpu next, under the stop guard"
    exit 0
fi

[ "$PHASE" = "gpu" ] || { echo "unknown PHASE $PHASE" >&2; exit 1; }
PY - "$O/same16.json" "$COMMIT" <<'EOF' || { echo "no passed same16 record of this commit: run PHASE=cpu first" >&2; exit 1; }
import json, sys
r = json.load(open(sys.argv[1]))
sys.exit(0 if r["commit"] == sys.argv[2] and r["same16"]["passed"] else 1)
EOF
FC="${FINAL_CONT:?set FINAL_CONT to yes or no, as in the run of the 16}"
PY - "$O16/cells/H-S0-T5-bin_r0-4.json" "$FC" <<'EOF' || { echo "FINAL_CONT differs from the 16 cells' run" >&2; exit 1; }
import json, sys
sys.exit(0 if json.load(open(sys.argv[1]))["final_continuous"] == sys.argv[2] else 1)
EOF
FINAL=(--final-ckpt "${CKPT0:?}" "${CKPT1:?}" "${CKPT2:?}" --final-continuous "$FC")
py anchor_gate anchor_gate "${IN16[@]}" "${FINAL[@]}"
PY - "$O/provenance_anchor_gate.json" "$COMMIT" <<'EOF' || { echo "the anchor gate did not pass at this commit: nothing runs" >&2; exit 1; }
import json, sys
r = json.load(open(sys.argv[1]))
sys.exit(0 if r["commit"] == sys.argv[2] and r["anchor_gate"]["passed"] else 1)
EOF
C_READY=0
if ! rule_c_open && [ -s "$O/rule_c.json" ]; then C_READY=1; fi
REPORT="$O/logs/cell_report.tsv"
[ -s "$REPORT" ] || printf "cell\tfile\tmd5\twall_s\tstarted_utc\tended_utc\tR\tcommit\tstatus\n" > "$REPORT"
WAITED=""
for c in $RUN_CELLS; do
    EXTRA=(--free-from "$O16" --free-from-commit "$D9")
    if [ "${c%%-*}" = "C" ]; then
        if [ "$C_READY" = "0" ]; then echo "== $c waits: rule C is open"; WAITED="$WAITED $c"; continue; fi
        EXTRA+=(--rule-c "$O/rule_c.json")
    fi
    f="$O/cells/${c}_r0-$((R - 1)).csv.gz"
    if [ -s "$f" ]; then
        # written before a stop: reported once, with the time its own run recorded (NA if that record was lost)
        if cut -f1 "$REPORT" | grep -qx -- "$c"; then echo "== $c done earlier"; continue; fi
        w="$(wall_of "$O/provenance_cells_${c}_r0-$((R - 1)).json" "$c")"
        echo "$c${TAB}$(basename "$f")${TAB}$(md5sum "$f" | cut -d' ' -f1)${TAB}$w${TAB}NA${TAB}NA${TAB}$R${TAB}$COMMIT${TAB}ran before a restart" >> "$REPORT"
        continue
    fi
    t0="$(date -u +%s)"; s0="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    py cells "cell_$c" "${IN16[@]}" "${EXTRA[@]}" "${FINAL[@]}" --cells "$c" --replicates "$R" --rep-start 0
    t1="$(date -u +%s)"
    [ -s "$f" ] || { echo "$c: no result file $f" >&2; exit 1; }
    echo "$c${TAB}$(basename "$f")${TAB}$(md5sum "$f" | cut -d' ' -f1)${TAB}$((t1 - t0))${TAB}$s0${TAB}$(date -u +%Y-%m-%dT%H:%M:%SZ)${TAB}$R${TAB}$COMMIT${TAB}ran" >> "$REPORT"
done
py tables tables
if [ "$ONLY_C" = "1" ]; then
    C30="$(PY -c "import json,sys; print(json.load(open(sys.argv[1]))['commit'])" "$O30/provenance_anchor_gate.json")"
    py tables tables49 --cells16-dir "$O16" --cells16-commit "$D9" --join "$O30" "$C30"
else
    py tables tables49 --cells16-dir "$O16" --cells16-commit "$D9"
fi
if [ -n "$WAITED" ]; then
    echo "== $(date -u +%H:%M) G1 done WITHOUT the C cells ($WAITED ): rule C is open; $REPORT; tables in $O/tables and $O/tables49"
else
    echo "== $(date -u +%H:%M) G1 done; $REPORT; tables in $O/tables and $O/tables49 (aggregates only leave siena)"
fi
