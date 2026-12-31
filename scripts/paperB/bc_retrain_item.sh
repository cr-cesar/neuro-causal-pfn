#!/bin/bash
# Paper B, 28-29 Dec 2026: the Neuro-CausalPFN retrained on Paper A's base encoder (E13a), on beachcomber's
# RTX 4090. One queue item per call, so Paper B's runner (pb_runner_bc_28dec.sh) can take them one at a time:
#
#   rt-pool  <S>                       the full KCH pool: the 2,393 KCH rows of E13a seed S's fold-0 training latents
#                                      (Ztr; KCH maps have fold -1) with their anatomy (CPU only, about 15 minutes)
#   rt-train <variant> <seed> [S]      one training of the final recipe on that pool (GPU, 250,000 updates), with
#                                      trial sizes log-uniform over 256-3,000 for the whole run (decision of 21 Dec):
#                                        full      the final model's prior
#                                        nullweak  plus no-effect (share NULL, default 0.2) and weak-effect (share
#                                                  WEAK, default 0.3, TE uniform on WEAK_TE, default 0.1:0.9) trials
#   rt-score <variant> <seed> <L> [S]  its pfn.pt scored on the VALIDATION images with E13a seed L's latents,
#                                      receptor then genetics, per-image predictions kept (Paper B's scoring code:
#                                      core 18da31a + perfold a0c946e, as the other estimators)
#   rt-toy   <seed>                    the toy-prior check on the same whole-range recipe (mixed precision, as the
#                                      retraining), with its checkpoints scored (GPU; simulated data only)
#
# POOL (30 Dec): kch (default, the pool above) or all: every map of E13a seed S's fold 0, its training side and the
# UCLH images fold 0 holds out, all encoded by the fold-0 encoder (6,574 maps: build_site_pool.py --all-rows). With
# POOL=all the pool and run folders get "all" in their names, so nothing of the KCH runs is touched:
#   POOL=all rt-pool 0;  POOL=all rt-train full <seed>
# Scoring guard (31 Dec): with POOL=all, rt-score refuses to run (exit 2). The all-maps network was trained on the
# latents of every UCLH image, the 1,291 validation images and all 2,828 test images of folds 0-9 included, so it may be
# scored only on external images. rt-score scores UCLH validation images (ncpfold.score scores only UCLH validation or
# test images), so it never scores this network; its external scoring runs elsewhere, from the copied weights.
# Every finished training also writes pfn.pt.sha256 (the weights' checksum, for copying them elsewhere).
#
# S (the encoder seed of the pool) defaults to 0: E13a seed 0's fold-0 encoder, as the final model's pool.
# Every item skips what already exists and refuses to start a GPU item after NOT_AFTER (London time), so it ends
# before the booking does. Logs hold aggregates only (counts, md5 prefixes, losses, PEHE); never a file name.
# Paths default to beachcomber's (B=/scratch0/ccornejo); each can be overridden from the environment.
set -uo pipefail
umask 077
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
B="${B:-/scratch0/ccornejo}"
VENV="${VENV:-$B/scorecheck_22dec/venv}"                    # torch 2.5.1+cu118, tabpfn 9.2.0, tabicl 2.2.0
ATLAS="${ATLAS:-$B/atlases_ng_27dec}"                       # full atlas, md5 fd1b531e7cf9 (the final model's)
ATLAS_MD5="${ATLAS_MD5:-fd1b531e7cf9}"
SCORE_ATLAS="${SCORE_ATLAS:-$B/anchor2/atlases}"            # the atlas Paper B's other scorings read
ALLSITE="${ALLSITE:-$B/anchor/allsite}"                     # fold_table_allsite.csv and "Full data"
INPUTS="${INPUTS:-$B/score_inputs_26dec/E13a/E13a}"         # seed<S>/folds/fold<k>.npz + meta.json
VALTABLE="${VALTABLE:-$B/anchor/fold_table.csv}"
SCORE_CODE="${SCORE_CODE:-$B/code_redraw_26dec}"            # neuro-causal-pfn 18da31a + neuro-causal-pfn-perfold a0c946e
O="${OUTROOT:-$B/paperB_28dec/retrain}"
ITERS="${ITERS:-250000}"                                    # the final model's budget: 1M simulated trials
NULL="${NULL:-0.2}"; WEAK="${WEAK:-0.3}"; WEAK_TE="${WEAK_TE:-0.1:0.9}"
NOT_AFTER="${NOT_AFTER:-2026-12-29 19:30:00}"               # last start of a GPU item (booking ends 23:20)
mkdir -p "$O/logs" "$O/pools" "$O/train" "$O/score" "$O/toy"
ts() { TZ=Europe/London date '+%F %T %Z'; }
md5p() { md5sum "$1" | cut -c1-12; }
late() { [ "$(date +%s)" -gt "$(TZ=Europe/London date -d "$NOT_AFTER" +%s)" ]; }
POOL="${POOL:-kch}"
case "$POOL" in kch) PK="" ;; all) PK="all_" ;; *) echo "POOL must be kch or all" >&2; exit 2 ;; esac
pool_path() { if [ "$POOL" = all ]; then echo "$O/pools/all_e13a_s$1/fold0.npz"; else echo "$O/pools/kch_e13a_s$1_full/fold0.npz"; fi; }
run_dir() { echo "$O/train/$1_${PK}e13a$3_s$2"; }          # variant seed S
source "$VENV/bin/activate"
clean() {  # the training checkout must be committed as it is
    [ "$(git -C "$HERE" status --porcelain --untracked-files=no | wc -l)" -eq 0 ] || { echo "$(ts) $HERE has local changes" >&2; return 1; }
}

item_pool() {
    local S=${1:?rt-pool needs the encoder seed} P; P=$(pool_path "$1")
    if [ -s "$P" ] && [ -s "$P.md5" ]; then echo "$(ts) pool s$S exists, md5 $(cat "$P.md5")"; return 0; fi
    local F="$INPUTS/seed$S/folds/fold0.npz"
    [ -s "$F" ] || { echo "$(ts) no fold file for E13a seed $S" >&2; return 1; }
    mkdir -p "$(dirname "$P")"
    PYTHONPATH="$HERE/src" CUDA_VISIBLE_DEVICES="" python "$HERE/scripts/paperB/build_site_pool.py" \
        --fold-file "$F" --fold-table "$ALLSITE/fold_table_allsite.csv" \
        --images-dir "$ALLSITE/Full data/disconnectomes" --atlas-dir "$ATLAS" $([ "$POOL" = all ] && echo --all-rows) \
        ${REF_POOL:+--reference "$REF_POOL"} --out "$P" > "$O/logs/pool_${PK}s$S.log" 2>&1
    local rc=$?
    grep -E "^(fold file|site rows|all rows|  by |pool:|against|wrote|images:)" "$O/logs/pool_${PK}s$S.log" | sed 's|/[^ ]*/|.../|g'
    [ $rc -eq 0 ] || { echo "$(ts) pool s$S failed rc=$rc (see $O/logs/pool_${PK}s$S.log)"; return 1; }
    md5p "$P" > "$P.md5"; echo "$(ts) pool s$S md5 $(cat "$P.md5")"
}

item_train() {
    local V=${1:?variant} s=${2:?seed} S=${3:-0} P D extra=()
    P=$(pool_path "$S"); D=$(run_dir "$V" "$s" "$S")
    if [ -s "$D/pfn.pt" ]; then echo "$(ts) $V s$s exists, checkpoint $(md5p "$D/pfn.pt")"; return 0; fi
    late && { echo "$(ts) past $NOT_AFTER: not starting the training $V s$s"; return 1; }
    clean || return 1
    case $V in
        full) ;;
        nullweak) extra=(RUN_NULL="$NULL" RUN_WEAK="$WEAK" RUN_WEAK_TE="$WEAK_TE") ;;
        *) echo "$(ts) variant must be full or nullweak" >&2; return 1 ;;
    esac
    [ -s "$P" ] && [ "$(md5p "$P")" = "$(cat "$P.md5" 2>/dev/null)" ] || { echo "$(ts) pool s$S missing or changed: run rt-pool $S first" >&2; return 1; }
    [ -e "$HERE/data/atlases" ] || { mkdir -p "$HERE/data" && ln -s "$ATLAS" "$HERE/data/atlases"; }
    local am; am=$(cd -P "$ATLAS" && find functional_parcellation_2mm.nii.gz 2mm_parcellations -type f | LC_ALL=C sort \
        | xargs -d '\n' md5sum | md5sum | cut -c1-12)
    [ "$am" = "$ATLAS_MD5" ] || { echo "$(ts) atlas md5 $am, expected $ATLAS_MD5" >&2; return 1; }
    echo "$(ts) train $V s$s: code $(git -C "$HERE" rev-parse --short HEAD), pool s$S md5 $(cat "$P.md5"), atlas md5 $am," \
         "$ITERS updates, $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader | head -1)"
    local t0; t0=$(date +%s)
    (cd "$HERE" && env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VENV="$VENV" OBJECTIVE=new FAMILY_W="0 1" \
        ATLAS_SRC="$ATLAS" SEED="$s" RUN_ITERS="$ITERS" RUN_CURRICULUM=loguniform ${extra[@]+"${extra[@]}"} \
        JOBNAME="pb-e13a-$V-${PK}s$s" CACHE="$P" OUT="$D" bash scripts/audit_20261028/g4c_launch.sh) > "$O/logs/train_${V}_${PK}s$s.log" 2>&1
    local rc=$? w=$(( $(date +%s) - t0 ))
    grep -E "^(code_commit|launch tag|effective composition)|prior gate|iter (1|[0-9]*0000)/" "$O/logs/train_${V}_${PK}s$s.log" | tail -8
    if [ $rc -ne 0 ] || [ ! -s "$D/pfn.pt" ]; then echo "$(ts) train $V s$s FAILED rc=$rc wall_s=$w"; return 1; fi
    printf '{"variant": "%s", "seed": %s, "pool_seed": %s, "wall_s": %s, "gpu_hours": %s, "checkpoint_md5": "%s"}\n' \
        "$V" "$s" "$S" "$w" "$(awk -v w="$w" 'BEGIN{printf "%.3f", w/3600}')" "$(md5p "$D/pfn.pt")" > "$D/run_wall.json"
    (cd "$D" && sha256sum pfn.pt > pfn.pt.sha256)
    echo "$(ts) train $V s$s done: wall_s=$w, checkpoint $(md5p "$D/pfn.pt"), $(grep -c -iE "traceback|nan loss" "$O/logs/train_${V}_${PK}s$s.log") error lines"
}

item_score() {
    local V=${1:?variant} s=${2:?seed} L=${3:?latent seed} S=${4:-0} D C F m rc t
    if [ "$POOL" = all ]; then
        echo "$(ts) rt-score refused: POOL=all. The all-maps network was trained on the latents of every UCLH image" \
             "(all validation and all test images), so it may be scored only on external images; rt-score scores UCLH" \
             "validation images. Nothing was run." >&2
        return 2
    fi
    D=$(run_dir "$V" "$s" "$S"); C="$O/score/${V}_${PK}e13a${S}_s${s}_on_e13a$L"; F="$INPUTS/seed$L/folds"
    [ -f "$C/DONE" ] && { echo "$(ts) score $V s$s on E13a s$L exists"; return 0; }
    late && { echo "$(ts) past $NOT_AFTER: not starting the scoring"; return 1; }
    [ -s "$D/pfn.pt" ] || { echo "$(ts) no checkpoint for $V s$s: run rt-train first" >&2; return 1; }
    [ "$(ls "$F"/fold?.npz 2>/dev/null | wc -l)" -eq 10 ] && [ -f "$F/meta.json" ] || { echo "$(ts) inputs incomplete for E13a s$L" >&2; return 1; }
    [ "$(git -C "$SCORE_CODE/neuro-causal-pfn" rev-parse --short HEAD)" = 18da31a ] \
        && [ "$(git -C "$SCORE_CODE/neuro-causal-pfn-perfold" rev-parse --short HEAD)" = a0c946e ] \
        || { echo "$(ts) scoring code is not core 18da31a + perfold a0c946e" >&2; return 1; }
    for m in receptor genetics; do
        t=$(date +%s)
        ( cd "$SCORE_CODE/neuro-causal-pfn-perfold" \
          && PYTHONPATH="$SCORE_CODE/neuro-causal-pfn/src:$SCORE_CODE/neuro-causal-pfn-perfold" python -m ncpfold.score \
             --reps "$F" --data-dir "$ALLSITE/Full data" --atlas-dir "$SCORE_ATLAS" \
             --fold-table "$ALLSITE/fold_table_allsite.csv" --score-on validation --validation-table "$VALTABLE" \
             --modality $m --estimators "$D/pfn.pt" --only-estimators --save-predictions --out-root "$C/$m" ) \
          > "$O/logs/score_${V}_${PK}s${s}_on${L}_$m.log" 2>&1 < /dev/null
        rc=$?; echo "$(ts) score $V s$s on E13a s$L $m rc=$rc wall_s=$(( $(date +%s) - t ))"
        grep -iE "pehe" "$O/logs/score_${V}_${PK}s${s}_on${L}_$m.log" | grep -v -E "[0-9a-f]{12}|sub-" | tail -3
        [ $rc -eq 0 ] || return 1
    done
    date +%FT%T > "$C/DONE"
}

item_toy() {
    local s=${1:?seed}
    [ -s "$O/toy/wholerange_amp_d50_s$s/pfn.pt" ] || { late && { echo "$(ts) past $NOT_AFTER: not starting the toy s$s"; return 1; }; }
    clean || return 1
    (cd "$HERE" && O="$O/toy" TOY_SEEDS="$s" TOY_PRECISION=amp bash scripts/toy_prior/run_controls.sh wholerange) \
        > "$O/logs/toy_s$s.log" 2>&1
    local rc=$?
    grep -E "gpu_hours|recovered|gap" "$O/logs/toy_s$s.log" | tail -6
    echo "$(ts) toy s$s rc=$rc"; return $rc
}

k=${1:-}; shift || true
case "$k" in
    rt-pool) item_pool "$@" ;;
    rt-train) item_train "$@" ;;
    rt-score) item_score "$@" ;;
    rt-toy) item_toy "$@" ;;
    *) echo "item must be rt-pool, rt-train, rt-score or rt-toy" >&2; exit 2 ;;
esac
