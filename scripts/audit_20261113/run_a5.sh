#!/bin/bash
# Brief 13 analysis 5: the wide-prior checkpoints (pfn_stage1/F*, commit cc83a62) on the 20 weak-data cells of
# analysis 3 (efficacy 1/0.75/0.5/0.25 x contexts 32-512, the same 5 arm-balanced draws). Scoring only.
# The comparators are the stored rows of analysis 3 and are not rescored.
#   bash run_a5.sh JOBS LOG [PARALLEL]     (JOBS from make_jobs_a5.sh; a job whose two result files exist is skipped)
B=$HOME/p2_bcb/brief13
one() { L=$1; c=$2; cap=$3; d=$4; env=$5; shift 5
  f=$B/val/$L/genetics/replica/E13a/E13a/seed0/disconnectome-extrasclean/replica_results.csv
  [ -s "$f" ] && [ -s "${f/genetics/receptor}" ] && { echo "$L skip"; return; }
  if env CUDA_VISIBLE_DEVICES= GILES_CONTEXT_CAP=$((10#$cap)) GILES_CONTEXT_DRAW=$d PY=$HOME/$env/bin/python \
       bash $B/score_b13.sh "$L" --scenario "$c" "$@" > /dev/null 2>&1; then echo "$L ok $(date +%H:%M)"; else echo "$L FAILED $(date +%H:%M)"; fi; }
export -f one; export B
xargs -P "${3:-3}" -L 1 bash -c 'one "$@"' _ < "$1" > "$2" 2>&1
echo "ALL DONE $(date +%H:%M)" >> "$2"
