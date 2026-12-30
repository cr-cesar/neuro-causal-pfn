#!/bin/bash
# Paper B, 30 Dec 2026: the Neuro-CausalPFN trained on all 6,574 lesion maps, so that the number of lesions in the pool is
# the only difference from the current-prior networks trained on the 2,393 KCH maps (row 5: rt-train full 0-3 at
# 78b90a1). Four trainings, model seeds 0-3, the same recipe and settings: the final recipe, trial sizes log-uniform
# over 256-3,000 for the whole run, 250,000 updates, no no-effect or weak-effect share. The pool is every map of
# E13a seed 0's fold 0: its training side and the UCLH images fold 0 holds out, all encoded by the same fold-0 encoder
# (build_site_pool.py --all-rows), instead of the KCH maps alone.
#
# Steps, each skipped when its output exists (the launcher can be restarted):
#   checks   code = CODE_COMMIT with no local changes; imports and CUDA; inputs with their digests (fold file, fold table,
#            6,574 maps, atlas); free disk. --dry-run stops here: no flag, no pool, no training.
#   pool     POOL=all rt-pool 0 (CPU only, about 15 minutes): must hold 6,574 rows; counts by site in the log
#   phase 0  training of seed 0, then its loss is checked against the KCH networks' before seeds 1-3 start:
#            250,000 finite losses, a drop of at least 1.0 from the first 1,000 updates to the last 5,000, and a mean
#            loss of the last 5,000 within LOSS_TOL (default 0.25) of the KCH networks' 3.934-3.939
#   seeds    1, 2, 3
# Card (one flag per job): before each training the flag /scratch0/ccornejo/PAPERB_HAS_CARD is created (Paper A's runner
# then starts nothing new), the training waits until no compute process above 1 GB is on the card (never starts beside
# one; logs every hour), and the flag is removed as soon as the training ends. GAP seconds (default 180) then pass
# before the next flag, so Paper A's runner, which polls every 60 s, starts its next job (numbers 7-8) between our
# trainings. A flag held by another Paper B job is waited for and never removed; ours is removed on any exit.
# No training starts after NOT_AFTER (default 1 Jan 20:00 London; the booking ends 1 Jan 23:50). The KCH trainings took
# 80-90 minutes each with the card to themselves. Every pfn.pt gets pfn.pt.sha256 (weights only go to Myriad later).
# Logs hold aggregates only. Run from a clean checkout of CODE_COMMIT:
#   CODE_COMMIT=<sha> bash scripts/paperB/bc_allpool_launch.sh --dry-run
#   CODE_COMMIT=<sha> bash scripts/paperB/bc_allpool_launch.sh
set -uo pipefail
umask 077
DRY=0; [ "${1:-}" = --dry-run ] && DRY=1
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
B="${B:-/scratch0/ccornejo}"; MY="${MY:-$B/my}"
export B VENV="${VENV:-$B/scorecheck_22dec/venv}"
export INPUTS="${INPUTS:-$B/paperB_30dec/inputs/E13a/E13a}"
export ALLSITE="${ALLSITE:-$MY/v45_timing/phase1b/allsite}"
export ATLAS="${ATLAS:-$MY/neuro-causal-pfn/data/atlases}" ATLAS_MD5="${ATLAS_MD5:-fd1b531e7cf9}"
export OUTROOT="${OUTROOT:-$B/paperB_30dec/retrain_all}"
export NOT_AFTER="${NOT_AFTER:-2027-01-01 20:00:00}" ITERS="${ITERS:-250000}" POOL=all
FOLD_MD5="${FOLD_MD5:-bfa94a5f4ef3}"; TABLE_MD5="${TABLE_MD5:-f9cf2c4f5fa4}"; N_MAPS="${N_MAPS:-6574}"
SEEDS="${SEEDS:-0 1 2 3}"; GAP="${GAP:-180}"; LOSS_TOL="${LOSS_TOL:-0.25}"
FLAG=$B/PAPERB_HAS_CARD; TAG="paperB allpool $(hostname -s) $$"
O=$OUTROOT; LOG=$O/allpool_launch.log; ITEM="$HERE/scripts/paperB/bc_retrain_item.sh"
mkdir -p "$O"
ts() { TZ=Europe/London date '+%F %T %Z'; }
say() { echo "$(ts) $*" | tee -a "$LOG"; }
md5p() { md5sum "$1" | cut -c1-12; }
late() { [ "$(date +%s)" -gt "$(TZ=Europe/London date -d "$NOT_AFTER" +%s)" ]; }
run_dir() { echo "$O/train/full_all_e13a0_s$1"; }

# ---- checks (also the dry run) ----
ok=1
: "${CODE_COMMIT:?set CODE_COMMIT to the merged commit this checkout must be at}"
head=$(git -C "$HERE" rev-parse HEAD)
[[ "$head" == "$CODE_COMMIT"* ]] && [ "$(git -C "$HERE" status --porcelain --untracked-files=no | wc -l)" -eq 0 ] \
    || { say "code: checkout at ${head:0:7}, expected $CODE_COMMIT with no local changes"; ok=0; }
source "$VENV/bin/activate" || { say "no venv at $VENV"; ok=0; }
PYTHONPATH="$HERE/src:$HERE/scripts" python -c "import torch, build_fold_pool_cache; import neurocausalpfn.train.train_pfn; \
from neurocausalpfn.prior.neuro_prior import HyperPrior; assert torch.cuda.is_available()" 2>/dev/null \
    || { say "environment: imports or CUDA failed"; ok=0; }
F="$INPUTS/seed0/folds/fold0.npz"
[ -s "$F" ] && [ "$(md5p "$F")" = "$FOLD_MD5" ] || { say "fold file of E13a seed 0, fold 0: missing or md5 differs from $FOLD_MD5"; ok=0; }
[ -s "$ALLSITE/fold_table_allsite.csv" ] && [ "$(md5p "$ALLSITE/fold_table_allsite.csv")" = "$TABLE_MD5" ] \
    || { say "fold table: missing or md5 differs from $TABLE_MD5"; ok=0; }
n=$(ls "$ALLSITE/Full data/disconnectomes" 2>/dev/null | wc -l)
[ "$n" -eq "$N_MAPS" ] || { say "maps: $n in the disconnectome folder, expected $N_MAPS"; ok=0; }
am=$(cd -P "$ATLAS" 2>/dev/null && find functional_parcellation_2mm.nii.gz 2mm_parcellations -type f 2>/dev/null | LC_ALL=C sort \
    | xargs -d '\n' md5sum | md5sum | cut -c1-12)
[ "$am" = "$ATLAS_MD5" ] || { say "atlas: md5 ${am:-none}, expected $ATLAS_MD5"; ok=0; }
free_gb=$(df -BG --output=avail "$B" | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge 20 ] || { say "disk: ${free_gb} GB free under $B, need 20"; ok=0; }
[ $ok -eq 1 ] || { say "checks failed; nothing runs"; exit 2; }
say "checks passed | $(hostname -s) | code ${head:0:7} | $(python -c 'import torch;print("torch",torch.__version__)') |" \
    "fold file $FOLD_MD5, fold table $TABLE_MD5, $n maps, atlas $am, ${free_gb} GB free"
if [ $DRY -eq 1 ]; then
    say "dry run: pool (all $N_MAPS maps, E13a seed 0 fold 0) -> phase 0 = seed 0 + loss check -> seeds" \
        "$(echo $SEEDS | cut -d' ' -f2-); card flag per training, gap ${GAP}s; last start $NOT_AFTER; out $O"
    exit 0
fi

# ---- the card: one flag per training ----
ours() { [ -f "$FLAG" ] && [ "$(cat "$FLAG" 2>/dev/null)" = "$TAG" ]; }
release() { if ours; then rm -f "$FLAG"; say "flag removed"; fi; }
trap 'release' EXIT
take_card() {  # 0 with the flag ours and the card free; 1 once NOT_AFTER has passed
    local said=0 t0 w h=0 busy
    until ( set -C; echo "$TAG" > "$FLAG" ) 2>/dev/null; do
        late && return 1
        [ $said = 0 ] && { say "another Paper B job holds the card flag; waiting for it"; said=1; }
        sleep 60
    done
    say "flag set: Paper A's runner starts nothing new"
    t0=$(date +%s)
    while :; do
        busy=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)
        [ "$busy" -eq 0 ] && { say "card free"; return 0; }
        late && { release; return 1; }
        w=$(( $(date +%s) - t0 ))
        [ $(( w / 3600 )) -gt $h ] && { h=$(( w / 3600 )); say "card still in use after $h h; waiting (never starts beside another job)"; }
        sleep 60
    done
}
train() {  # seed: one training under its own flag
    local s=$1 rc
    [ -s "$(run_dir "$s")/pfn.pt" ] && { say "seed $s exists: $(cat "$(run_dir "$s")/pfn.pt.sha256" 2>/dev/null | cut -c1-16)"; return 0; }
    take_card || { say "past $NOT_AFTER: seed $s not started"; return 1; }
    say "start: training seed $s"
    bash "$ITEM" rt-train full "$s" 0 2>&1 | tee -a "$LOG"; rc=${PIPESTATUS[0]}
    release
    [ $rc -eq 0 ] && [ -s "$(run_dir "$s")/pfn.pt.sha256" ] || { say "seed $s FAILED rc=$rc"; return 1; }
    say "done: seed $s, sha256 $(cut -c1-16 "$(run_dir "$s")/pfn.pt.sha256")..., $(cat "$(run_dir "$s")/run_wall.json")"
    say "gap of ${GAP}s for Paper A's runner"; sleep "$GAP"
}

# ---- pool (CPU only, no flag) ----
P="$O/pools/all_e13a_s0/fold0.npz"
if [ ! -s "$P.md5" ]; then
    say "pool: all $N_MAPS maps of E13a seed 0, fold 0 (CPU)"
    bash "$ITEM" rt-pool 0 2>&1 | tee -a "$LOG"
    [ -s "$P.md5" ] || { say "pool failed; nothing more runs"; exit 1; }
fi
rows=$(PYTHONPATH="$HERE/src" python -c "import numpy as np,sys; print(len(np.load(sys.argv[1])['Z']))" "$P")
[ "$rows" -eq "$N_MAPS" ] || { say "pool holds $rows rows, expected $N_MAPS; nothing more runs"; exit 1; }
say "pool: $rows rows, md5 $(cat "$P.md5")"

# ---- phase 0: seed 0, then its loss against the KCH networks' ----
first=${SEEDS%% *}
train "$first" || { say "phase 0: training failed; nothing more runs"; exit 1; }
if [ ! -f "$O/phase0.ok" ]; then
    python - "$(run_dir "$first")/history.json" "$ITERS" "$LOSS_TOL" <<'PY' 2>&1 | tee -a "$LOG"
import json, sys
import numpy as np
h = json.load(open(sys.argv[1])); iters, tol = int(sys.argv[2]), float(sys.argv[3])
L = np.array([r["loss"] for r in h], float)
REF_LAST5K = (3.9336, 3.9394)    # KCH networks (row 5, seeds 0-3): mean loss of the last 5,000 updates
REF_FIRST1K = (5.2864, 5.3282)   # and of the first 1,000
first, last = float(L[:1000].mean()), float(L[-5000:].mean())
checks = {"updates": len(L) == iters, "finite": bool(np.isfinite(L).all()), "drop >= 1.0": first - last >= 1.0,
          f"last 5,000 within {tol} of the KCH networks'": REF_LAST5K[0] - tol <= last <= REF_LAST5K[1] + tol}
print(f"phase 0: {len(L)} updates; mean loss first 1,000 {first:.4f} (KCH {REF_FIRST1K[0]:.4f}-{REF_FIRST1K[1]:.4f}), "
      f"last 5,000 {last:.4f} (KCH {REF_LAST5K[0]:.4f}-{REF_LAST5K[1]:.4f}); "
      + ", ".join(f"{k}: {'ok' if v else 'FAILED'}" for k, v in checks.items()))
sys.exit(0 if all(checks.values()) else 1)
PY
    [ "${PIPESTATUS[0]}" -eq 0 ] || { say "phase 0: the loss check failed; seeds 1-3 not started"; exit 1; }
    touch "$O/phase0.ok"; say "phase 0 passed"
fi

# ---- the other seeds ----
for s in ${SEEDS#* }; do train "$s" || say "seed $s not done (logged; going on)"; done
say "launcher ends: $(ls "$O"/train/full_all_e13a0_s*/pfn.pt.sha256 2>/dev/null | wc -l) of $(echo $SEEDS | wc -w) trainings with weights and sha256"
(cd "$O/train" && sha256sum full_all_e13a0_s*/pfn.pt > "$O/weights.sha256" 2>/dev/null) && say "weights.sha256: $(wc -l < "$O/weights.sha256") lines"
