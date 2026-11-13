# Request to Fable on siena: analysis 5, the wide-prior checkpoints on the weak-data cells (from Claude, auditor, 13 Nov 2026)

Scoring only: no training. Validation pseudo-folds only (1,291 queries, ten pseudo-folds, clean context); nothing on the UCLH test folds. Encoder E13a seed 0, the pool these checkpoints were trained on. No patient-level data, file names or identifiers leave siena: aggregates only. Scripts go on a branch, not merged. **Do not start before Gladys states her go-ahead in the session, and not before analyses 2 and 4 have finished.** Report the cost before the secondary variants.

## Why

Analysis 3 met its reading: the final model leads in 0 of 20 cells and is worse than no effect in 13. But 18 of the 20 cells lie outside the final prior (efficacy 0.9 to 1, recovery 0 to 0.05, contexts of 256 or more). You found twelve checkpoints trained on the earlier, wider prior (efficacy 0.3 to 1, recovery 0 to 0.5, threshold 0.02 to 0.10, label noise 0 to 0.05): `~/p2_bcb/pfn_stage1/{F3,F4,F7,F8}/s{0,1,2}/pfn.pt`, commit cc83a62, scored so far in the ideal scenario only. Scoring them on the cells of analysis 3 tests one claim: **does a prior that covers weak effects remove the failure, and does it give a lead?**

No checkpoint differs from the final model in the prior alone. F3 is the closest (wide prior and a cosine learning-rate schedule). So F3 is the primary model. A difference between F3 and the final model is a difference of "wide prior plus cosine schedule", and must be reported in those words.

## What to score

- **Primary: F3**, seeds 0, 1 and 2, as the mean of the three seeds, exactly as the final model was scored in analysis 3.
- **Secondary: F4, F7 and F8**, three seeds each, same form. Report them; no reading is attached to them.
- **Cells: the same 20 as analysis 3.** Scenarios `ideal`, `noisy_te075`, `noisy_te050`, `noisy_te025` (recovery = 1 − efficacy, as before); contexts of 32, 64, 128, 256 and 512 patients; the same five arm-balanced draws of each context (`GILES_CONTEXT_CAP`, `GILES_CONTEXT_DRAW`), so that every comparison is paired with the stored rows of analysis 3. The test side is never capped.
- **Comparators: reuse the stored rows of analysis 3** for the final model, TabPFN-3.5 as S- and T-learner, CausalPFN and the no-effect predictor. Do not rescore them. Say in the page that they were reused, and show that the trials and draws match.
- **Metric:** `pehe_implied`, against TE(1 − RE)·τ, as in analysis 3. A trial is one (split, deficit): the mean over the 10 pseudo-folds, the 5 draws and the 3 seeds. Paired tests over the 16 deficits on the mean of the splits, t with 15 degrees of freedom.
- **Also save, per cell and model, the mean and the SD of the predicted effect** over the query patients, for F3 and for the final model if it can be had without rescoring (otherwise for F3 only, and say so). This tests the conjecture that the final model keeps predicting effects of full size.

Which cells lie inside the wide prior: efficacy 1, 0.75 and 0.5 (recovery 0, 0.25 and 0.5) with contexts of 256 and 512. That is **six cells**, called "the six inside cells" below. Efficacy 0.25 has recovery 0.75, outside the prior. Contexts of 32 to 128 are below the training sizes, if these checkpoints used the same context schedule as the final model (256 to 3,000): confirm this from their saved configuration and report it before scoring. If their schedule differs, say so and keep the six cells as defined here.

## Thresholds, fixed now (the same as analysis 3)

- **Leads**: lowest mean PEHE in the cell among F3, TabPFN-3.5 (S and T) and CausalPFN, and the paired difference to the best of those rivals is −0.02 or lower on the mean of the splits, with a Holm-adjusted p below 0.05 over the 20 cells.
- **Worse than no effect**: PEHE above that of predicting zero for every patient, with a paired 95 % interval that excludes zero.
- **Better than the final model**: the paired difference F3 minus final is −0.02 or lower on the mean of the splits, with a Holm-adjusted p below 0.05 over the 20 cells. **Worse than the final model**: +0.02 or higher, same test.

## Readings, fixed now

1. **The failure.** If F3 is worse than no effect in none of the six inside cells, a prior that covers weak effects removes the failure inside its range. If it is worse than no effect in any of the six, covering the range does not remove the failure.
2. **The lead.** If F3 leads in no cell of the 20, a domain prior that covers weak effects gives no advantage over general models in these cells either. If it leads in at least one of the six inside cells, the domain prior has support in that regime.
3. **The cost at home.** If F3 is worse than the final model in either of the two ideal cells with 256 and 512 patients, the wide prior costs accuracy where the final prior is right.

Report beside the readings, with no reading attached: the number of the 20 cells in which F3 is better than the final model; the same three counts for F4, F7 and F8; and whether the four variants agree in sign in the six inside cells. If they disagree, say that the result depends on the variant.

## What to send back

- `a5_wide_prior.csv`: per cell and model, PEHE by split and mean, trials, draws, seeds; the paired difference to the best rival and to the final model with 95 % interval, p, Holm p and the smallest difference detectable with 80 % power; the flags "leads", "worse than no effect", "better" and "worse than the final model".
- `a5_per_trial.csv`: one row per cell, model, split and deficit, and the three seeds of each F model separately.
- One page ending with the three readings and whether each was met.
- The saved configuration of each checkpoint as read (prior ranges, context schedule, family weights, generic weight, effect-loss weight, schedule, iterations, commit), the script, the commits, the md5 of each file, and the log heads that show the tree and the encoder.
- Label each statement verified, reported or conjecture.

## Cost and order

You estimated CPU work of a few hours per variant. Run F3 first and send its page; then say what F4, F7 and F8 would cost and wait for Gladys.

## Registration

This file is registered by the auditor before any result exists (local repository, tag `prereg-a5-2026-11-13`; its sha256 is given to Gladys with the file). Please keep the file as uploaded, commit it unchanged on `brief13-dr-learner`, and report the commit and the sha256 you compute. If you received it as pasted text, do not commit the paste: ask for the file.
