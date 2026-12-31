# Paper B: the Neuro-CausalPFN retrained on Paper A's base encoder (E13a)

Code of 28 Dec 2026. Every new option is off by default: without them the trainer, the prior and the launch are
the final model's (`final-model-69250c3`).

## What runs

| Item | What | Machine | Our estimate |
|---|---|---|---|
| `rt-pool 0` | The full KCH pool: the 2,393 KCH rows of E13a seed 0's fold-0 training latents (`Ztr`; KCH maps have fold −1, so they are on the training side of every fold), with their anatomy computed from the maps (threshold 0.5, receptor split, the final pool's) | CPU | about 15 min |
| `rt-train full <s>` | The final recipe (linear 256 × 6, both arms + 0.5 × effect term, 250,000 updates of 4 trials, family weights 0 : 1, generic share 0.5) on that pool, trial sizes log-uniform 256 to 3,000 for the whole run | GPU | 1.2 to 2.3 h each |
| `rt-train nullweak <s>` | The same, plus 20 % of the virtual trials with no effect (TE = 0) and 30 % with a weak effect (TE uniform on 0.1 to 0.9); the other 50 % keep TE 0.9 to 1 | GPU | 1.2 to 2.3 h each |
| `rt-score <variant> <s> <L>` | That `pfn.pt` on the validation images with E13a seed L's latents, receptor then genetics, per-image predictions kept (`ncpfold.score --estimators pfn.pt --only-estimators`, core 18da31a + perfold a0c946e) | GPU | 0.2 to 0.4 h each |
| `rt-toy <s>` | The toy-prior check on the same whole-range recipe in mixed precision (control 3 ran it in float32), checkpoints at 1/8, 1/4, 1/2, 3/4 and the end scored | GPU | 1.2 to 2.0 h each |

The 1.2 to 2.3 h per training: 2.1 to 2.3 h is the recorded time of this recipe on beachcomber's RTX 4090 with the
final model's schedule (the rule-family runs); the log-uniform schedule halves the mean trial size (about 1,115
against 2,314 rows), so we expect less. The first training's wall time replaces the estimate.

## Queue (Paper B's runner on beachcomber)

```
rt-pool 0
rt-train full 0
rt-score full 0 0
rt-train nullweak 0
rt-score nullweak 0 0
rt-train full 1
rt-score full 1 0
rt-train nullweak 1
rt-score nullweak 1 0
rt-train full 2
rt-score full 2 0
rt-train nullweak 2
rt-score nullweak 2 0
# lower priority
rt-toy 0
rt-toy 1
rt-toy 2
```

`scripts/paperB/bc_retrain_item.sh <item>` runs one line. Every item skips what exists, logs aggregates only and
does not start a GPU item after `NOT_AFTER` (default 29 Dec 19:30 London). Outputs under
`/scratch0/ccornejo/paperB_28dec/retrain/` (`pools/`, `train/`, `score/`, `toy/`, `logs/`).

## Options added

- `RUN_CURRICULUM=loguniform` (g4c_launch.sh) → `CURRICULUM=loguniform` (train_pfn.py): each batch's trial size
  log-uniform between 256 and 3,000 for the whole run. Default `context`: the final model's schedule.
- `RUN_NULL`, `RUN_WEAK`, `RUN_WEAK_TE` (g4c_launch.sh) → `p_null`, `p_weak`, `p_te_weak` in GILES_HYPER
  (`HyperPrior`, prior/neuro_prior.py): shares of the virtual trials with no effect and with a weak effect.
  Default 0 and 0: no extra random draw, so the final prior's processes are drawn unchanged.
- `scripts/paperB/build_site_pool.py`: the pool converter.
- `scripts/toy_prior/train_toy.py --precision amp` and `run_controls.sh wholerange`: the toy check on the
  retraining's recipe. Default float32, as job J and the three controls.

## All 6,574 maps (30 Dec 2026)

The current prior retrained on every map of E13a seed 0's fold 0 instead of the 2,393 KCH maps, so the number of
lesions in the pool is the only difference from the KCH networks (`rt-train full 0-3` at 78b90a1).

- `build_site_pool.py --all-rows`: fold 0's training side (`Ztr`) plus the UCLH images fold 0 holds out (`Zte`), all
  encoded by the fold-0 encoder; prints the rows by site, by side and by fold-table fold (total 6,574).
- `POOL=all` in `bc_retrain_item.sh`: pool, run and score folders named `all_...`; the KCH folders are untouched.
  Every training now also writes `pfn.pt.sha256`.
- `bc_allpool_launch.sh`: checks (code commit, imports, CUDA, input digests), the pool, phase 0 (seed 0, then its loss
  against the KCH networks'), then seeds 1-3. One card flag (`/scratch0/ccornejo/PAPERB_HAS_CARD`) per training,
  removed when it ends, with a gap so Paper A's runner starts its next job between trainings.

```
CODE_COMMIT=<sha> bash scripts/paperB/bc_allpool_launch.sh --dry-run
CODE_COMMIT=<sha> bash scripts/paperB/bc_allpool_launch.sh
```

31 Dec 2026, before any launch:

- Card wait (`bc_card.sh`, sourced by the launcher): after taking the flag (atomic, with host and PID in its tag), a
  training waits until no `ncpfold.score` process exists and no python process of any size is on the card, both at two
  consecutive polls at least 3 minutes apart (`CLEAR_GAP`, polls every `CARD_POLL`); the 1,000 MiB threshold is gone.
  `--card-check` runs one take and release only (tests: `tests/test_paperB_card_guard.py`, fake pgrep and nvidia-smi).
- Scoring guard: with `POOL=all`, `rt-score` exits with code 2 and runs nothing. The all-maps pool holds the latents of
  every UCLH image (all 1,291 validation images and all 2,828 test images of folds 0-9), so that network may be scored
  only on external images, which this script never scores.
