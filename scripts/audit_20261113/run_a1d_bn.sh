#!/bin/bash
# Request of 13 Nov (Cesar), item 3: rung d of analysis 1 with Brainnetome-246 (246 coverages, resampled through
# the headers onto the network grid). Oracle (TabPFN-3.5 regressor, true effect) and the outcome panel on the GPU,
# one job at a time. No CausalPFN row: it takes at most 99 features. Usage: bash run_a1d_bn.sh JOBS LOG
B=$HOME/p2_bcb/brief13
one() { kind=$1; L=$2; shift 2
  if [ "$kind" = oracle ]; then
    feat=$1; learner=$2; env=$3; shift 3
    out=$B/a1/oracle; [ -s "$out/oracle_cells_$L.csv" ] && { echo "$L skip"; return; }
    log=$B/logs/a1_oracle_$L.log; cpu=""; [ "$env" = env_panel ] || cpu=1
    { echo "b13 oracle $L $(date -u +%FT%TZ) per-fold $(git -C $HOME/ncp_pf_b13 rev-parse HEAD) scorer $(git -C $HOME/ncp_b13 rev-parse HEAD) python $HOME/$env/bin/python"
      cd $HOME/ncp_b13 && env ${cpu:+CUDA_VISIBLE_DEVICES=} PYTHONPATH=$HOME/ncp_b13/src:$HOME/ncp_pf_b13 OMP_NUM_THREADS=4 nice -n 10 \
        $HOME/$env/bin/python scripts/audit_20261112/b13_oracle.py --rep $HOME/p2_bcb/e13/E13a/E13a/seed0/folds \
        --features $feat --features-npz $B/features/v3/b13_features_bn246.npz --images-dir "$HOME/export_bcb/Full data/disconnectomes" \
        --atlas-dir $HOME/export_bcb/atlases --groups $HOME/export_bcb/fold_table.csv --out $out --tag $L --learner $learner "$@"
    } > $log 2>&1 && [ -s "$out/oracle_cells_$L.csv" ] && echo "$L ok $(date +%H:%M)" || echo "$L FAILED $(date +%H:%M)"
  else
    reps=$1; splits=$2; env=$3; shift 3
    [ "$splits" = all ] && splits="receptor genetics"
    n=0; for m in $splits; do [ -n "$(find $B/val/$L/$m/replica -name replica_results.csv 2>/dev/null)" ] && n=$((n+1)); done
    [ $n -eq $(echo $splits | wc -w) ] && { echo "$L skip"; return; }
    cpu=""; [ "$env" = env_panel ] || cpu=1
    if env ${cpu:+CUDA_VISIBLE_DEVICES=} B13_SPLITS="$splits" B13_REPS=$reps PY=$HOME/$env/bin/python \
         bash $B/score_b13.sh "$L" --scenario ideal "$@" > /dev/null 2>&1; then echo "$L ok $(date +%H:%M)"; else echo "$L FAILED $(date +%H:%M)"; fi
  fi; }
export -f one; export B
xargs -P 1 -L 1 bash -c 'one "$@"' _ < "$1" > "$2" 2>&1; echo "GPU DONE $(date +%H:%M)" >> "$2"
