#!/bin/bash
# Scenario grid of Brief 19 task 5: the launcher of the 16 cells of protocol section 8 (need 9). DRAFT 1, auditor,
# 24 Nov 2026; DRAFT 2 the same day (gate and R tied to this commit). Refuses a tree with local changes, records the commit, runs only the 16 cells, in the order of
# section 8, validation pseudo-folds only (grid_run.py stops otherwise). A rerun skips the files that exist.
#
#   PHASE=step0  step 0 of the request: labels check, residual SD, shares near the cut, NMF-50 refit, the anchor
#                gate (run 1's draws), the anchor cell with R = 5 (timing and sigma_hat), the reset of R. Then STOP:
#                the go or stop is read by the auditor and decided by Cesar, and Gladys gives the hours.
#   PHASE=grid   the other 15 cells with that R, the anchor cell's extra replicates if R > 5, the tables.
#   DRY_RUN=1    print the checks and the plan; run nothing.
#
#   PHASE=step0 VENV=... SRC=... IMAGES=... ATLAS=... GROUPS=... L0=... COV=... RULE=... \
#     LABELS_R=... LABELS_G=... CKPT0=... CKPT1=... CKPT2=... FINAL_CONT=no O=... bash grid16_launch.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PHASE="${PHASE:?set PHASE to step0 or grid}"
O="${O:?set O to the output folder}"
DRY_RUN="${DRY_RUN:-0}"
CELLS16="H-S0-T5-bin H-S1-T5-bin H-S2-T5-bin H-S3-T5-bin H-S4-T5-bin N-bin H-S0-T3-bin H-S4-T3-bin H-S0-T8-bin \
H-S4-T8-bin H-S0-T5-cont H-S4-T5-cont V-S0-bin V-S4-bin P-S0-bin P-S4-bin"
CODE="rule_grid.py grid_measures.py grid_run.py bind_siena.py grid16_launch.sh"

# ---- the tree: clean, committed, recorded (as the launchers of runs 1 to 4)
git -C "$HERE" rev-parse HEAD >/dev/null 2>&1 || { echo "$HERE is not in a git tree" >&2; exit 1; }
[ "$(git -C "$HERE" status --porcelain --untracked-files=no | wc -l)" -eq 0 ] || { echo "$HERE has local changes" >&2; exit 1; }
for f in $CODE; do
    git -C "$HERE" ls-files --error-unmatch "$f" >/dev/null 2>&1 || { echo "$f is not committed" >&2; exit 1; }
done
COMMIT="$(git -C "$HERE" rev-parse HEAD)"
mkdir -p "$O/logs"
{
    echo "phase $PHASE, $(date -u +%Y-%m-%dT%H:%M:%SZ), commit $COMMIT, clean"
    for f in $CODE; do echo "  $(md5sum "$HERE/$f")"; done
} | tee -a "$O/logs/launch_provenance.txt"

if [ "$DRY_RUN" = "1" ]; then
    echo "DRY_RUN: phase $PHASE would run:"
    if [ "$PHASE" = "step0" ]; then echo "  labels residual_sd shares nmf anchor_gate cells[H-S0-T5-bin, R=5] reset_r"
    else echo "  cells[$(echo $CELLS16 | cut -d' ' -f2-)] with R from $O/R.json; anchor replicates beyond 5; tables"; fi
    exit 0
fi

VENV="${VENV:?set VENV}"; SRC="${SRC:?set SRC to the scorer and per-fold trees on PYTHONPATH}"
COMMON=(--images-dir "${IMAGES:?}" --atlas-dir "${ATLAS:?}" --groups "${GROUPS:?}" --l0-folds "${L0:?}"
        --cov-cache "${COV:?}" --rule-npz "${RULE:?}" --out "$O" --threads "${THREADS:-2}" --seed 0)
FINAL=(--final-ckpt "${CKPT0:?}" "${CKPT1:?}" "${CKPT2:?}" --final-continuous "${FINAL_CONT:?set FINAL_CONT to yes or no (step 0 point 5)}")
py() {  # stage, log name, extra arguments
    local st="$1" lg="$2"; shift 2
    echo "== $(date -u +%H:%M) $st $lg"
    (cd "$HERE" && PYTHONPATH="$SRC:$HERE" "$VENV/bin/python" grid_run.py --stage "$st" "${COMMON[@]}" "$@") \
        > "$O/logs/$lg.log" 2>&1 || { echo "$st failed: see $O/logs/$lg.log" >&2; exit 1; }
}

if [ "$PHASE" = "step0" ]; then
    py labels labels --labels "${LABELS_R:?}" "${LABELS_G:?}"
    python3 - "$O/provenance_labels.json" <<'EOF' || { echo "step 0 point 2 failed: flags differ from the step" >&2; exit 1; }
import json, sys
r = json.load(open(sys.argv[1]))["labels_check"]
sys.exit(0 if r["disagree_val"] == 0 and r["scalars_equal_across_splits"] else 1)
EOF
    py residual_sd residual_sd
    py shares shares
    [ -s "$O/nmf_val/fold9.npz" ] || py nmf nmf
    EXTRA=(--lesion-scalars "$O/lesion_scalars.npz" --nmf-val "$O/nmf_val" --residual-sd "$O/residual_sd.csv")
    py anchor_gate anchor_gate "${EXTRA[@]}" "${FINAL[@]}"
    py cells cell_anchor_r0-4 "${EXTRA[@]}" "${FINAL[@]}" --cells H-S0-T5-bin --replicates 5 --rep-start 0
    py reset_r reset_r
    echo "== step 0 done: read $O/R.json, provenance_*.json and logs; the grid waits for the go"
    exit 0
fi

[ "$PHASE" = "grid" ] || { echo "unknown PHASE $PHASE" >&2; exit 1; }
[ -s "$O/R.json" ] || { echo "no $O/R.json: run PHASE=step0 first" >&2; exit 1; }
[ -s "$O/provenance_anchor_gate.json" ] || { echo "no anchor gate record" >&2; exit 1; }
for f in "$O/R.json" "$O/provenance_anchor_gate.json"; do
    c="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['commit'])" "$f")"
    [ "$c" = "$COMMIT" ] || { echo "$f was made at commit $c, this tree is $COMMIT: rerun PHASE=step0" >&2; exit 1; }
done
R="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['R'])" "$O/R.json")"
python3 -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['anchor_gate']['passed'] else 1)" \
    "$O/provenance_anchor_gate.json" || { echo "the anchor gate did not pass: the grid does not run" >&2; exit 1; }
EXTRA=(--lesion-scalars "$O/lesion_scalars.npz" --nmf-val "$O/nmf_val" --residual-sd "$O/residual_sd.csv")
for c in $(echo $CELLS16 | cut -d' ' -f2-); do
    py cells "cell_$c" "${EXTRA[@]}" "${FINAL[@]}" --cells "$c" --replicates "$R" --rep-start 0
done
if [ "$R" -gt 5 ]; then
    py cells cell_anchor_r5 "${EXTRA[@]}" "${FINAL[@]}" --cells H-S0-T5-bin --replicates $((R - 5)) --rep-start 5
fi
py tables tables
echo "== $(date -u +%H:%M) grid done; tables in $O/tables (aggregates only leave siena)"
