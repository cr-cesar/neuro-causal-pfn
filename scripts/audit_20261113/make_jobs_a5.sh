#!/bin/bash
# One job per (variant, cell, context, draw, seed): bash make_jobs_a5.sh F3 [F4 ...] > jobs.txt
for F in "$@"; do for c in ideal noisy_te075 noisy_te050 noisy_te025; do for cap in 032 064 128 256 512; do
  for d in 0 1 2 3 4; do for s in 0 1 2; do
    echo "a5_${c}_cap${cap}_d${d}_${F}_s${s} $c $cap $d env --estimators $HOME/p2_bcb/pfn_stage1/$F/s$s/pfn.pt --only-estimators"
done; done; done; done; done
