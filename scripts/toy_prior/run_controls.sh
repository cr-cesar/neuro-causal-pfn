#!/bin/bash
# Toy-prior controls of 18 Dec 2026: the three controls for the amortisation
# term of Paper B. No patient data: every covariate is simulated.
#   bash scripts/toy_prior/run_controls.sh timing      # 2 x 1,000 updates; sizes the run
#   bash scripts/toy_prior/run_controls.sh tabpfn      # control 1: TabPFN on the same 1,000 toy trials
#   bash scripts/toy_prior/run_controls.sh small       # control 2: the recipe on 5 covariates
#   bash scripts/toy_prior/run_controls.sh ownsizes    # control 3: the recipe on the toy prior's own trial sizes
#   bash scripts/toy_prior/run_controls.sh sums        # checksum list of every output
# O (default ~/toy_controls) is the output folder. Run from a clean checkout.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[ "$(git status --porcelain --untracked-files=no | wc -l)" -eq 0 ] || { echo "uncommitted changes: refusing to run" >&2; exit 1; }
O="${O:-$HOME/toy_controls}"; mkdir -p "$O/logs"
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=4
# LOCK (18 Dec): a file lock shared with other jobs on the same card; every GPU
# step below waits for it and holds it, so two jobs never use the card at once
LOCK="${LOCK:-}"
gpu() { if [ -n "$LOCK" ]; then flock "$LOCK" "$@"; else "$@"; fi; }
echo "code_commit=$(git rev-parse HEAD) out=$O step=${1:-}"
score_ckpts() {   # run folder, d
    for c in "$O/$1"/pfn_it*.pt "$O/$1/pfn.pt"; do
        [ -s "$c" ] || continue
        n=$(basename "$c" .pt)
        gpu python scripts/toy_prior/score_toy.py --d "$2" --estimator pfn --ckpt "$c" --out "$O/$1/rows_$n.csv"
    done
}
case "${1:-}" in
timing)
    gpu python scripts/toy_prior/train_toy.py --out "$O/timing_d50" --d 50 --curriculum loguniform --iters 1000 --timing 2>&1 | tee "$O/logs/timing_d50.log"
    gpu python scripts/toy_prior/train_toy.py --out "$O/timing_d5" --d 5 --curriculum context --iters 1000 --timing 2>&1 | tee "$O/logs/timing_d5.log" ;;
tabpfn)
    python scripts/toy_prior/score_toy.py --d 50 --estimator none --out "$O/bayes_d50.csv"
    python scripts/toy_prior/score_toy.py --d 5 --estimator none --out "$O/bayes_d5.csv"
    for k in s t; do
        gpu python scripts/toy_prior/score_toy.py --d 50 --estimator tabpfn_$k --out "$O/tabpfn_${k}_d50.csv" 2>&1 | tee "$O/logs/tabpfn_${k}_d50.log"
    done ;;
small)
    gpu python scripts/toy_prior/train_toy.py --out "$O/small_d5_s0" --d 5 --curriculum context --seed 0 2>&1 | tee "$O/logs/small_d5_s0.log"
    score_ckpts small_d5_s0 5 2>&1 | tee "$O/logs/score_small_d5_s0.log" ;;
ownsizes)
    gpu python scripts/toy_prior/train_toy.py --out "$O/ownsizes_d50_s0" --d 50 --curriculum loguniform --seed 0 2>&1 | tee "$O/logs/ownsizes_d50_s0.log"
    score_ckpts ownsizes_d50_s0 50 2>&1 | tee "$O/logs/score_ownsizes_d50_s0.log" ;;
sums)
    (cd "$O" && find . -type f ! -name SHA256SUMS.txt | LC_ALL=C sort | xargs -d '\n' sha256sum > SHA256SUMS.txt && wc -l SHA256SUMS.txt) ;;
*) echo "step must be timing, tabpfn, small, ownsizes or sums" >&2; exit 1 ;;
esac
