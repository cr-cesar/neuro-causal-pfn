# Brief 19, task 5: a scenario grid that makes the rule's sharpness a measured axis

An ADEMP protocol (aims, data-generating mechanisms, estimands, methods, performance measures; R, Morris, White and Crowther 2019, Statistics in Medicine), to be registered before any score of the grid exists. Draft for the auditor, 19 November 2026. Design only: nothing here was run, and no code was written.

**Request version, 24 November 2026.** This file asks for the 16 cells of section 8 ("If the budget is cut to a third") only. It is the protocol of 19 November with the changes that writing the code forced; each is marked [change n] where it sits and listed in section 13. The code is `04_auditoria_claude\brief19\grid_code\draft2\` (checked by a second instance; `grid_code\AUDIT.md`). Nothing was run on real data.

**Revision 2, 24 November 2026.** The same request after step 0's read-only answers from siena (`grid_code\step0\grid_step0_answers.md`) and the audit of siena's binding (`grid_code\step0\AUDIT_binding.md`). Two changes, 20 and 21, marked where they sit and listed in section 13. The code is now `grid_code\draft3\` (siena's binding applied, with the audit's conditions; checked by a second instance). Section 12 gives the md5 of every code file and the registration note. Nothing has been scored.

Labels: **V** Verified (file and place), **R** Reported, **C** Conjecture or my calculation. Source names as in `estimands.md`, section 0, plus:

| Name | File and place |
|---|---|
| run 1 supplement | `04_auditoria_claude\brief14\run1\a1_supplement.md`, section 1c and line 80 |
| queue | `04_auditoria_claude\brief18\GPU_queue_preliminary.md`, section 4; `brief18\QUEUE.md` line 3 |
| run 5 | `04_auditoria_claude\brief14\run5\a5_page_exploratory.md` line 99 |
| job G | `04_auditoria_claude\brief18\request_job_G_rule_families.md` |

Standing rules that bind every line below: validation pseudo-folds only (1,291 images, ten pseudo-folds, clean context); nothing on the UCLH test folds; the held-back half of KCH unused; aggregates only leave the compute server; code changes are Cesar's.

---

## 1. Aims

- **A1 (primary).** Measure how the representation loss (rung e − rung a) changes as the rule goes from the 5 % step to smooth rises and to a linear rule, on the same lesions and encoder.
- **A2.** Measure whether the threshold's position (3, 5, 8 %) changes that loss, and whether the change follows the share of patients near the cut.
- **A3.** Check whether the pattern of A1 holds for other effect structures: the graded coverage-score rule, and rules on lesion volume and on the centroid.
- **A4.** Measure the cost of learning from outcomes (rung f − rung e, and rung b − rung a) along the same axes, for binary and continuous outcomes.
- **A5.** Measure whether NMF-50 overtakes E1-bin where the rule is smooth.
- **A6 (secondary).** Place the Neuro-CausalPFN in each cell, labelled inside or outside its prior, and read the decision measures (wrong side, regret, calibration, concordance) beside PEHE (task 6).

---

## 2. Data-generating mechanisms

### 2.1 Fixed in every cell

- **Lesions and folds.** The validation set, ten pseudo-folds, clean context, as runs 1 to 4 (V, run 1 "Scope").
- **Trials.** The 16 networks × 2 splits (receptor, gene expression) = 32 virtual trials (V, register section 3).
- **Enrolment.** Unchanged in every cell: a lesion enters the trial of network k if one half is covered above 5 % (V, code `giles_replica.py`, `deficit_slice`, lines 168 to 177). Fixed so that the cohort does not move with the factors. Consequence: at 3 % the cut is crossed only by the less covered half of an enrolled lesion (C; stated as a limit, section 10).
- **Allocation.** 1:1 at random (BIAS 0), as the ideal scenario (V, code lines 70 to 72).
- **Contexts.** Full contexts, as rung f of run 1.
- **Encoders.** E1-bin (code id E13a), seed 0, as runs 1 to 4; and NMF-50 fitted on the binarised maps on each stored fold's training side, the images E1-bin's encoder was trained on, and read as E1-bin's latents are read (rows of that training side) [change 1]. Building the NMF-50 refit reads and binarises all 4,119 listed images, as `oracle_nmf_floor.py` does (R, step 0 point 7). Only the stored fold's training side enters the fit; only validation images are transformed and scored [change 20].
- **Common random numbers.** One uniform U per patient and arm, and one allocation per patient, per replicate, shared by every cell, factor level and estimator. A binary outcome is Y = 1[U < P(Y = 1 | arm)]; a continuous one uses the normal quantile of U. Then the cells differ only by the rule, and paired contrasts lose most of the outcome noise. There is one stream of draws per (replicate, split, network): shared by every cell, level and estimator of a trial, and independent across trials, so the 16 deficits stay separate units. A draw belongs to the image: it is the same on every training side the image sits on [change 2].
- **Coverage.** c_A and c_B, the share of each half covered by the disconnectome binarised at 0.5, as continuous values. The step at 5 % recomputed from them must equal the stored hit flags for every validation lesion, in the label_images tables of both splits (a count, step 0) [change 3].

### 2.2 The factors

**Sharpness, S (five levels).** The response probability of half h is s_h = g(c_h):

| Level | g(c) | Width of the 10 to 90 % rise | Why this width |
|---|---|---|---|
| S0 step | 1[c > t] (as the code: covered voxels > round(t × half volume); V, code line 162) | 0 | Today's rule |
| S1 logistic, narrow | 1 / (1 + exp(−(c − t)/w)), w = 0.1422 pp | 0.625 pp | Half of the quarter band around 5 % |
| S2 logistic, middle | same, w = 0.5689 pp | 2.5 pp | The quarter band, 3.75 to 6.25 % (V, brief task 1(a)) |
| S3 logistic, wide | same, w = 1.1378 pp | 5 pp | The half band, 2.5 to 7.5 %, where the side is read correctly 77 % of the time (V, data facts line 313) |
| S4 linear | min(c / (2t), 1) | 0.8 × 2t (8 pp at t = 5 %) | Zero damage to twice the threshold |

w = width / (2 ln 9). pp is a percentage point of coverage. The logistic widths are fixed in pp at every threshold; the linear rule scales with t.

**Threshold position, T (three levels).** t = 3 %, 5 %, 8 %. All three lie inside the range the final prior draws (C: the register gives 0.03 to 0.08, V register section 2; the code's default is 0.02 to 0.10, V `neuro_prior.py` line 47; which one the final training used is read from its saved configuration at step 0). T applies to structure H only.

**Effect structure, X (four levels and a null).**

| Level | The effect τ | Outcome probability |
|---|---|---|
| H, the two halves | s_A − s_B, with g of the S level | P(Y = 1 | a) = s_a (ideal scenario: TE 1, RE 0) |
| C, the graded coverage-score rule | cβD(S_A − S_B) as in `InterSynthTheoryDGP` with a second arm (V, `intersynth_theory.py` lines 12, 33 to 35, 69 to 70); parameters fixed at the midpoints of its ranges (α 0.25, β 0.30; V lines 55 to 56), γ at its default, effect headroom on, and the scale c chosen so √E[τ²] equals that of cell H-S0-T5. Two forms: as defined (graded), and its "discrete" form, which binarises each susceptibility at a pool quantile (V, line 103), with that quantile set to the share of enrolled lesions with a half above 5 % | μ0 + effect per arm, as the class defines |
| V, volume | Rank q of lesion volume within the trial's enrolled lesions (average ranks for ties), taken over the trial's enrolled validation lesions of all ten pseudo-folds together, so a lesion's effect does not depend on the pseudo-fold [change 4]. q = (r − 0.5)/n; S4 is the graded shape of `feature_rules.py`, (2r − n − 1)/(n − 1), and S0 its threshold shape [change 5]. s_hi = g_r(q − 2/3), s_lo = g_r(1/3 − q); τ = s_hi − s_lo. S0 is run 2's threshold rule; S4 is τ = 2q − 1, run 2's graded rule (V, run 2 "Rules"). g_r: S1 to S3 logistic with 10 to 90 % widths 0.025, 0.10, 0.20 in rank units | P(Y = 1 | A) = 0.5 + τ/2, P(Y = 1 | B) = 0.5 − τ/2, as run 2 |
| P, centroid | As V, on the centroid's coordinate on the first principal axis of the enrolled lesions' centroids; the axis's sign fixed so its largest component is positive, as `feature_rules.py` fixes it [change 6] | As V |
| N, null | τ = 0 for everyone | P = 0.5 in both arms |

Computing V and P inside each of the 32 trials (rather than on run 2's random subsets of the whole listing) keeps every cell paired over the same 16 networks. Run 2's own replicate scheme is not repeated. This is a deliberate departure from run 2.

**Outcome type, O (two levels).**
- **Binary:** Y = 1[U < P(Y = 1 | arm)]. Under H-S0 in the ideal scenario this is noise-free: P is 0 or 1 (C, from the formula).
- **Continuous:** Y = P(Y = 1 | arm) + 0.25 Φ⁻¹(U), so E[Y | arm, x] is the same as for binary and the CATE is unchanged. σ = 0.25 is half the largest Bernoulli SD. Under the step it adds noise where binary has none; under the linear rule it has less noise than a Bernoulli draw near s = 0.5 (C). Prediction 7 rests on this.

The truth τ depends on S, T and X, never on O. So rungs a and e (fitted to τ) are computed once per (S, T, X) and shared by the two outcome types.

### 2.3 Which cells: a full factorial where the question needs it, a fraction elsewhere

| Block | Cells | Design | Why |
|---|---|---|---|
| 1. Two halves | S (5) × T (3) × O (2) = 30 | Full factorial | The primary aims (A1, A2, A4) need the interactions: position changes the share near the cut, and outcome type is predicted to interact with sharpness (P7). The block is also the one the papers cite |
| 2. Volume and centroid | X (2) × S (5), binary = 10; plus S0 and S4 continuous = 4 | Fraction: position does not apply (cuts at tertiles); outcome type only at the two ends, since A4 is tested in block 1 | A3 asks only whether the shape of the curve recurs |
| 3. Coverage-score rule | graded and discrete, binary = 2; graded continuous = 1 | Fraction | One contrast (graded against its discrete form) answers A3 for this structure |
| 4. Null | binary, continuous = 2 | – | Invented effects (P9) and a check of scale |
| **Total** | **49 cells** | | |

Optional, outside the budget below: enrolment that moves with t (H-S0 at T3 and T8, 2 cells), and encoder seeds 1 and 2 at H-S0-T5 and H-S4-T5 binary (4 cells), once job E has latents for those seeds.

### 2.4 Replicates

- **Mechanisms.** The 16 networks are 16 rules on the same lesions. They are the unit of every interval: paired over the 16 deficits, on the mean of the two splits, t with 15 degrees of freedom, as runs 1, 3 and 4 (V, run 1 "Metric").
- **Monte Carlo replicates.** Rungs a and e use no outcome: one fit per (trial, pseudo-fold) and cell. Estimators fitted to outcomes are run on R = 5 replicates of allocation and outcome draws per trial.
- **Why R = 5.** In run 2, one replicate's PEHE of TabPFN-3.5 S-learner had SD about 0.017 (V: SE 0.0029 to 0.0031 over 32 replicates, run 2 table; C: × √32). Over 32 trials × R replicates, the Monte Carlo SE of a cell's mean PEHE is about 0.017/√(32R): 0.0030 at R = 1, 0.0013 at R = 5 (C). Target: 0.0015, below a tenth of the project's smallest margin of interest (0.02; V, brief "Why", Phase 1). Run 2's replicates were small subsets (about 800 and 30 per pseudo-fold); full trials should be less noisy, so R = 5 is conservative (C).
- **Registered rule.** After the anchor cell, R is reset to ⌈(σ̂ / (0.0015 √32))²⌉, between 3 and 10, with σ̂ the SD of a replicate's PEHE for TabPFN-3.5 S-learner: the SD over replicates of a trial's PEHE, pooled over the 32 trials as the root mean of the variances [change 7]. The anchor cell is scored with R = 5 in step 0 to give σ̂ [change 8]. The new R is reported before any other cell is scored.
- **Precision of contrasts.** In run 1 the paired difference final − rung e had a 95 % interval of half-width 0.0105 over 16 deficits (V, run 1), so the SD of a paired difference across networks is about 0.020 and the smallest difference detectable with 80 % power is about 0.015 (C: (2.131 + 0.866) × 0.020/4). Run 3 found 0.008 to 0.036 (V, run 3, column MDD80).

---

## 3. Estimands

As `estimands.md`. Per cell: the CATE given the lesion (primary), the CATE given the representation (through the bound), the sign, the policy value, the ranking, the calibration. The truth is computed from the true coverage, volume or centroid and the cell's rule.

---

## 4. Methods

### The four fits of the ladder (Map 4's rungs; V, run 1)

| Code | Rung | Inputs | Label | Learner |
|---|---|---|---|---|
| M-a | a | The true quantities the cell's rule reads: c_A and c_B (H); the coverages D and S read (C); volume (V); the centroid coordinate (P) | True effect | TabPFN-3.5 regressor, ensemble 8 |
| M-e | e | 50 latents of E1-bin | True effect | TabPFN-3.5 regressor |
| M-f1 | f | 50 latents of E1-bin | Outcomes | TabPFN-3.5 S-learner (classifier for binary, regressor for continuous). The regressor form is new code: run 1 had none (R, step 0 point 9). It copies run 1's one-model form and classifier settings, with TabPFN-3.5's regressor in place of the classifier; predictions are not clipped [change 21] |
| M-f2 | f | 50 latents of E1-bin | Outcomes | The Neuro-CausalPFN (final model), three seeds; mean PEHE of the seeds, as registered in run 1; the ensemble of the three as a secondary row |

### What else must be included for the comparison to mean something

| Code | What | Why |
|---|---|---|
| M-eN, M-f1N | M-e and M-f1 on NMF-50 | A5. NMF-50 reads coverage better (R² 0.96 against 0.93) but misreads the band as often (30 % against 33 %) (V, data facts lines 312 to 313). Without it, "the representation" means one encoder |
| M-b | TabPFN-3.5 S-learner on the true quantities, fitted to outcomes | Separates the cost of outcomes from the representation (b − a). Run 1: 0.0268 (V) |
| M-a′ | M-a on the true quantities plus noise of the size the latents leave (the residual SD of coverage predicted from the latents on the training side, per half, a step 0 aggregate). The SD: gradient boosting (max_iter 200, random_state 0), cross-fitted in 5 folds on the trial's enrolled rows of each pseudo-fold's training side, root mean square over the pseudo-folds. The noise: Gaussian, drawn once per image and half, added to training and held-out rows, not clipped. Two-halves cells only [change 9] | Tests speculation 1 directly: if a′ ≈ e in every S level, the latents behave like noisy coverage, and the loss at the cut is measurement error turned into flips (C) |
| M-T | TabPFN-3.5 T-learner on E1-bin (for continuous outcomes, the regressor in run 1's two-model form: new code [change 21]) | The best estimator fitted to outcomes changed between cells in runs 1 to 4 (V, run 2 table, run 3 "best rival") |
| M-0 | The predictor of no effect | Each cell's scale: its PEHE is √E[τ²]. The null cell fits no rung without outcomes (τ = 0 for all): its rows are M-0 and the estimators fitted to outcomes [change 10] |
| M-K | The constant-effect logistic model of the scoring pass (binary cells) | The risk-based view (PATH) inside the virtual trials (`estimands.md`, section 4; V, scoring pass, step 0 point 3) |

Not included, to save cost: the doubly robust learner (CPU-bound in run 1, V run 1 supplement line 81), CausalPFN, LR and ExtraTrees learners. They were never best in runs 1 and 2 except the DR learner on two of run 2's rules (V, run 2 table). They can be added to the anchor cell only.

**Inside or outside the prior.** The Neuro-CausalPFN is inside its prior only in block 1 at S0 with binary outcomes (3 cells: t = 3, 5 and 8 %). The final prior has no smooth coverage rule, weight 0 on the coverage-score rule (V, register section 2), no continuous outcomes by default (V, `neuro_prior.py` line 64, `continuous_outcome = 0.0`), and no volume or centroid rules (V, job G, "The question"). Every other cell is labelled outside its prior. Its trend along S therefore mixes sharpness with prior mismatch; A1 is read on the ladder of TabPFN fits only.

**Continuous outcomes and the final model.** Its predictions are clipped to [0, 1] (V, `pfn/estimator.py` at 69250c3, lines 179, 197, 237, 343). Whether it accepts context outcomes outside [0, 1] is a step 0 question. If not, it gets no row in continuous cells; nothing is clipped to fit it.

---

## 5. Performance measures

All per trial, on the test side of each pseudo-fold, then averaged over pseudo-folds, replicates and (for M-f2) seeds; then over the 16 deficits on the mean of the two splits.

| # | Measure | Definition |
|---|---|---|
| 1 | PEHE | RMSE of τ̂ against τ (V, register section 4) |
| 2 | Normalised representation loss (primary) | L = (PEHE_e − PEHE_a) / PEHE_0, with PEHE_0 the no-effect PEHE of the cell; computed per trial, and per deficit as the mean of the two splits' ratios [change 11] |
| 3 | Outcome cost | (PEHE_f − PEHE_e) / PEHE_0 and (PEHE_b − PEHE_a) / PEHE_0 |
| 4 | Distance to the CATE given the representation (bound) | √max(0, PEHE_f² − PEHE_e²), per trial; for M-f1 (and M-f1N against M-eN), M-f2 and M-T [change 12] |
| 5 | Band share | The share of squared error from patient-trials with either half in t ± t/4; also by the bands of brief task 1(c), taken relative to t. Distance: the nearer half's |c − t_h| / t_h, with t_h the half's exact cut round(t v)/v; bands 0 to 0.25, 0.25 to 0.5, 0.5 to 1, 1 to 2, 2 and above (those of `coverage_diagnostic.py`, taken as task 1(c)'s). Two-halves cells only [change 13] |
| 6 | Wrong-side rate | As the scoring pass, statistic C, overall and in the band. Not rebuilt in the grid code: read from the scoring-pass branch. A plain share (sign of τ̂ against the sign of τ where τ ≠ 0) is reported apart as `wrong_side_all` [change 15] |
| 7 | Invented effect | Mean |τ̂| where τ = 0; under the null rule, the RMS of τ̂ |
| 8 | Policy regret | E[|τ| 1{wrong side}] + ½ E[|τ| 1{|τ̂| < 10⁻⁶}], and divided by E|τ| |
| 9 | Calibration of the effect | Slope of τ on τ̂ over the test side; mean τ − mean τ̂ |
| 10 | Concordance for benefit | Both forms of the scoring pass, statistic B |

Measures 5 and 7 to 9 are pooled over a trial's ten held-out sides; PEHE is the mean of the pseudo-fold values, as run 1 [change 14].

**Monte Carlo SE.** For every mean: SD over the 16 deficits / 4, which holds both mechanism and Monte Carlo variation; and, apart, the Monte Carlo SE alone, SD over the R replicates / √R averaged over trials, so a reader sees how much of each interval is simulation noise (R, the reporting asked by Morris et al. 2019). For ratios (measure 2), intervals by the paired t on the per-deficit ratio.

---

## 6. Registered predictions

Each has three outcomes: **supported**, **refuted**, or **undecided** (the interval holds the boundary). Intervals are paired t intervals at 95 % over the 16 deficits. No correction for multiplicity across predictions; the page says so. All are read on block 1 at t = 5 %, binary, unless stated.

| # | Prediction | Supported if | Refuted if | Basis |
|---|---|---|---|---|
| P1 | L falls as the rule smooths: L(S0) > L(S1) > L(S2) > L(S3) > L(S4) | L(S4) − L(S0) < 0 and no adjacent step S(i+1) − S(i) is positive, intervals excluding zero | L(S4) − L(S0) ≥ 0 with the interval excluding zero, or any adjacent step positive with the interval excluding zero | Run 2: threshold against graded on volume and centroid (V) |
| P2 | At S4, L is at most half of L at S0 | D = L(S4) − 0.5 L(S0) has its interval below 0 | D's interval above 0 | Run 2, normalised: 0.05/0.19 (volume), 0.09/0.22 (centroid) (C from V) |
| P3 | At S0 the band share (measure 5) is above 0.5, and at S4 it is below 0.3 | Both lower and upper limits on the right side | Either limit on the wrong side | 55 to 60 % on the test set (V, data facts line 314); its validation value is unknown |
| P4 | At S0, NMF-50 does not beat E1-bin by 0.02 in L × PEHE_0 (raw loss); at S4, NMF-50's loss is lower | S0: the interval of NMF − E1 lies above −0.02; S4: NMF − E1 < 0 with the interval excluding zero | S4: NMF − E1 ≥ 0 with the interval excluding zero | Cesar's example in the brief; R² 0.96 against 0.93 (V) |
| P5 | Across t = 3, 5, 8 % at S0, L follows the share of patient-trials in t ± t/4 (counted at step 0, before scoring) | The rank order of L equals that of the share, every discordant pair absent | A pair ordered against the share, with the interval of its difference excluding zero | Speculation 1 (V, brief) |
| P6 | The outcome cost of TabPFN-3.5 (measure 3, f − e) rises as the rule smooths, binary | f − e at S4 minus at S0 > 0, interval excluding zero | That difference < 0, interval excluding zero | Under the ideal step a binary outcome is noise-free; smooth rules add Bernoulli noise where 0 < s < 1 (C) |
| P7 | Outcome type and sharpness interact: at S0 continuous outcomes cost more than binary (f − e); at S4 less | Both signs as predicted, intervals excluding zero | Either sign reversed, interval excluding zero | Section 2.2, "Outcome type" (C) |
| P8 | The Neuro-CausalPFN is within 0.02 of TabPFN-3.5 S-learner in PEHE inside its prior (block 1, S0, binary), and further behind outside it (block 1, S1 to S4, binary) | (a) mean gap inside below 0.02 (upper limit); (b) mean gap outside minus inside > 0, interval excluding zero | (a) lower limit above 0.02; (b) difference < 0, interval excluding zero | Run 1: +0.0095 (V); run 2, out of family: +0.066 to +0.168 (V) |
| P9 | Under the null rule the Neuro-CausalPFN invents effects of RMS above 0.2; TabPFN-3.5 S-learner below 0.02 | Both | Either on the other side | Run 2: 0.356 and 0.0015 (V). A replication check |
| P10 | The graded coverage-score rule loses less than its discrete form (L) | Graded − discrete < 0, interval excluding zero | > 0, interval excluding zero | As P1, on another structure (C) |
| P11 | Volume and centroid reproduce P1's direction: L(S4) < L(S0) for each | Both, intervals excluding zero | Either reversed, interval excluding zero | Run 2 (V); the grid recomputes it inside the 32 trials |
| P12 | M-a′ (true quantities with the latents' noise) is within 0.02 of M-e in PEHE at every S level of block 1 at 5 %, binary | Every interval of a′ − e inside ±0.02 | Any interval wholly outside ±0.02 | Speculation 1 (V, brief); a test of "the latents are noisy coverage" |

**Anchor gate, before any prediction is read.** Cell H-S0-T5 binary with R = 1 and run 1's seeds must reproduce run 1 to four decimals. Run 1's seeds are its own allocation and outcomes for each training side, given by the binding to run 1's code; the code checks that those outcomes equal the rule module's for every training row and stops otherwise. The grid's own anchor cell then uses the common random numbers [change 8]: M-a 0.0096, M-e 0.2413, M-f1 0.2693, M-f2 0.2788 (V, run 1, `a1_ladder.csv`). If not, stop and report.

**Reported without a reading.** Every other cell and measure; the policy regret, calibration and concordance of every estimator; the PATH comparator; the Kendall rank agreement between PEHE and regret over the panel, per cell (speculation 16, V brief).

**What is read on validation only.** Everything. No cell is scored on the UCLH test folds. The test-set data facts (28 and 24 %, 60 and 55 %) are not re-measured on test; their validation counterparts are step 0 aggregates.

---

## 7. Step 0, before any score (sent back first; aggregates only)

1. The commit and the scorer tree; the encoder path; whether NMF-50 latents exist for the validation pseudo-folds (`scripts/audit_20261028/oracle_nmf_floor.py` at 69250c3 refits NMF-50 per fold on the benchmark folds, the test side; V, its docstring). If they do not exist, the cost of fitting them.
2. The count of lesions whose 5 % step recomputed from continuous coverage disagrees with the stored hit flags. Must be zero.
3. Per t: the share of enrolled patient-trials with a half within t ± t/4 and t ± t/2, per split. These fix P5 before scoring.
4. The residual SD of coverage predicted from the latents on the training side, per half and split (for M-a′).
5. The final prior's threshold range from its saved configuration; whether the final model accepts real-valued context outcomes.
6. The run time of the anchor cell, by estimator, as GPU and CPU hours; σ̂ for the rule of section 2.4.
7. The interfaces that exist only on siena, each named by file, function and line: run 1's learners bound in `bind_siena.py`, the NMF refit, the fold helpers, the label_images tables, the final-model checkpoints [change 16]. The numbered list sent to the siena agent is in `grid_code\AUDIT.md`.

**Go or stop.** Go if point 2 is zero, the anchor gate passes and the forecast from point 6 is within the hours Gladys grants. Otherwise stop and report; Cesar decides.

---

## 8. Compute

### Timing facts used

| Fact | Value | Source |
|---|---|---|
| Run 1, ladder rungs a to f, 32 trials × 10 pseudo-folds | 2.9 h of GPU wall time (overlapping jobs) | V, run 1 supplement line 80 |
| Runs 1, 3, 4 together | 6.4 h of GPU wall time, 15.5 process-hours, against 26 to 28 forecast | V, run 1 supplement line 80 |
| Run 2, 5 rules × 32 replicates × 10 pseudo-folds, about 12 estimators | nine jobs, 02:49 to 04:55 UTC on 13 Nov (about 2.1 h wall) | V, run 2 "Provenance" |
| The scoring pass on run 2's rules | about 5 GPU hours | R, the server on 16 Nov (queue, section 4) |
| The DR learner | CPU-bound in TabPFN preprocessing, GPU near 0 % | V as reported, run 1 supplement line 81 |
| A rung on 246 regional features | oracle 15 to 25 min GPU; panel with DR 20 to 40 min GPU | R, run 1 supplement section 1c |
| 300 CPU scoring jobs, 3 at a time | about 2.5 h wall | V, run 5 line 99 |

No training is needed: the grid scores fixed models.

### Per cell (C)

- TabPFN-3.5 fits per (trial, pseudo-fold): 4 without outcomes (M-a, M-a′, M-e, M-eN), shared by the two outcome types; and 5 per replicate with outcomes (M-b, M-f1, M-f1N, M-T as two fits), × R = 5. About 29 fits, × 320 (trial, pseudo-fold) units = about 9,300 fits; plus 3 × 5 × 320 forward passes of the final model.
- Run 1 made about 78 TabPFN fits per unit (rungs a to f with the panel and the DR learner's cross-fitting) in 2.9 GPU wall hours: about 8,600 fits per GPU hour (C, from V).
- So **about 1 GPU hour per cell** (range 0.5 to 1.5), and **0.5 to 1 CPU hour** (rules, coverage bands, the logistic comparator, the statistics).

### Total (C)

| | Cells | GPU hours | CPU hours |
|---|---|---|---|
| Step 0 and the anchor gate | 1 | 1 to 2 | 2 to 4 (NMF-50 fits if missing: Conjecture, not timed anywhere) |
| Block 1 | 30 | 25 to 40 (rungs a and e shared by O) | 15 to 30 |
| Block 2 | 14 | 7 to 21 | 7 to 14 |
| Block 3 | 3 | 2 to 5 | 2 to 3 |
| Block 4 | 2 | 1 to 3 | 1 to 2 |
| **All** | **49** | **about 36 to 70; central 50** | **about 27 to 53** |

### If the budget is cut to a third (about 17 GPU hours, 16 cells), in this order

1. Step 0 and the anchor gate (H-S0-T5 binary).
2. H at t = 5 %, binary, S1 to S4 (4 cells): P1, P2, P3, P4, P6, P12.
3. The null rule, binary (1): P9.
4. H at t = 3 % and 8 %, binary, S0 and S4 (4): P5.
5. H at t = 5 %, continuous, S0 and S4 (2): P7.
6. V and P, binary, S0 and S4 (4): P11.

The order follows the papers: steps 1 and 2 give paper A its curve; 3 and the in-prior cells give paper B's P8; 4 to 6 test generality.

### The 16 cells, counted from the code (C) [change 17]

- Per (trial, pseudo-fold) unit, TabPFN fits without outcomes: 9 two-halves rules × 4 (M-a, M-a′, M-e, M-eN) + 4 volume and centroid rules × 3 = 48, shared by the binary and continuous cells of one rule.
- With outcomes, per replicate: 15 cells × 5 (M-b, M-f1, M-f1N, M-T as two) + the null cell × 4 = 79; at R = 5, 395.
- Anchor gate: 3 per unit (M-a, M-e, M-f1).
- Total about 446 × 320 units = 142,700 fits: about 16.6 GPU hours at run 1's 8,600 fits per GPU hour; range 11 to 33 at half to one and a half times that rate. The final model adds 3 × 14 × 5 × 320 = 67,200 forward passes (14 cells if it refuses real-valued outcomes), not timed separately in run 1: 0.5 to 2 GPU hours.
- If σ̂ resets R to 10, the fits with outcomes double: about 31 GPU hours at run 1's rate.
- CPU outside the GPU jobs: the residual SD (64 halves × 10 pseudo-folds × 5 boosted fits) about 0.3 to 1 hour; the NMF-50 refit 2 to 6 hours (not timed anywhere); the logistic comparator and the tables under 2 hours.

---

## 9. Code needed (proposals; nothing written; code changes are Cesar's)

Status on 24 November [change 18]: Cesar accepted on 24 November that the auditor writes and checks this code (Board decisions, rev 208). Needs 2, 3, 5, 6, 8 and 9 are written for the 16 cells in `grid_code\draft2\`, and need 7's TabPFN part in `grid_code\draft3\` [change 21]; need 4 (the coverage-score rule) is not, as no cell of the 16 uses it; need 7 is a step 0 question. The code changes no file of the repository and nothing in the final model.

Read at commits 69250c3 (final model) and 0386acf (job G's branch tip).

| # | Need | Exists? | Proposal |
|---|---|---|---|
| 1 | Continuous coverage per half for validation lesions | Partly. The labeller stores only hit flags at a threshold (V, `giles_replica.py` lines 128 to 166). Run 1's rung a used the two true coverages on siena, and `scripts/audit_20261028/two_stage_diagnostic.py` writes a coverage cache (V, named in `oracle_nmf_floor.py`'s docstring) | Reuse the cache; add a count check against the flags (step 0, point 2) |
| 2 | A rule module: g for S0 to S4, τ = s_A − s_B, threshold t, outcome draws by common random numbers, binary and continuous | No | New module `scoring/rule_grid.py`, with tests: S0 at t = 5 % equals the flags; S4 is linear; logistic widths give 10 % and 90 % at t ∓ width/2 |
| 3 | Volume and centroid rules with S levels, inside each trial | Partly. Threshold and graded shapes on ranks exist for the prior (V, 0386acf `src/neurocausalpfn/prior/feature_rules.py`, docstring). Run 2's scorer `scripts/audit_20261112/b13_rules.py` exists only on siena (V, run 2 "Provenance"; not in any local branch) | Extend the rank rule with the logistic shapes; reuse the rank and tie handling of `feature_rules.py` |
| 4 | The coverage-score rule applied to validation lesions with fixed parameters | Partly. `InterSynthTheoryDGP` defines it, with a second arm and a discrete form (V, `intersynth_theory.py`) | A thin adaptor that fixes the parameters and returns τ per lesion |
| 5 | Scoring against a graded τ | To check. Run 3 scored `pehe_implied` against TE(1 − RE)τ (V, run 3 "Metric"), on siena | Step 0 confirms that the scorer takes any τ per patient |
| 6 | Measures 4, 5, 8, 9 | No. Measures 6, 7 and 10 exist on the scoring-pass branch on siena (V, scoring pass) | Add regret, calibration slope, band shares and the bound to that branch |
| 7 | Continuous outcomes for TabPFN-3.5 S-learner (regressor) and the final model | TabPFN: no regressor form in run 1's panel (R, step 0 point 9). Final model: accepts real-valued outcomes numerically; prior without continuous outcomes, outputs clipped (R, step 0 point 8; V, section 4) | The S- and T-learner regressor forms, written in `grid_code\draft3\bind_siena.py` [change 21]; no change to the model |
| 8 | NMF-50 on the validation pseudo-folds | Unknown (step 0, point 1) | If missing, fit with the settings of `oracle_nmf_floor.py` on each training side |
| 9 | A launcher that refuses to run on a tree with local changes and records the commit, as runs 1 to 4 did (V, run 2 "Provenance") | Yes, as a pattern | Reuse |

---

## 10. What the grid cannot show

- The 16 networks are 16 rules on one cohort and one encoder seed. A result is about these lesions and E1-bin seed 0 (job E may widen it).
- Fixed enrolment at 5 % means the 3 % cut is crossed only by the less covered half. The optional cells test enrolment that moves with t.
- The Neuro-CausalPFN's rows outside its prior mix sharpness with prior mismatch. A1 rests on the TabPFN ladder.
- The continuous outcome is one choice (σ = 0.25). Other noise levels are not covered.
- The continuous S- and T-learners (M-f1, M-f1N, M-b, M-T in the two continuous cells) are new code with no anchor of their own. The regressor inside them is the one the gate checks through M-a and M-e; only the one- and two-model wrapping is new. So the continuous rows are checked against no earlier run. In A4 and P7 a change of outcome type is also a change from classifier to regressor: the contrast of binary and continuous cells mixes the two. Their regressor predictions are not clipped to [0, 1], while the classifier's probabilities lie in it. They take X raw, as run 1's classifier does, while rungs a and e standardise it. Their ensemble size is TabPFN's "auto", taken to be 8 as in run 1's logs for rungs a and e (R); it is not recorded per fit [change 21].
- E1-bin's encoder and NMF-50 are fitted on the stored fold's training side, which holds every validation image without its label; neither has seen an outcome [change 19].
- The centroid axis is taken over the trial's enrolled validation lesions, held-out ones included; no label enters it [change 19].
- M-a′ adds Gaussian noise of one SD per half; the latents' real error may depend on coverage [change 19].
- A graded rule is a modelling choice, as the step is (V, brief, speculation 14). The grid measures what each choice costs; it does not say which one stroke follows.

---

## 11. The request to the Board, as one item

> **Item: the scenario grid of Brief 19, task 5 (scoring only, validation only).**
> *Question.* How much of the representation loss is the 5 % step? The grid scores the four fits of the ladder (true coverages and latents, each fitted to the true effect; TabPFN-3.5 and the Neuro-CausalPFN fitted to outcomes), with NMF-50, the true coverages fitted to outcomes and a risk-based comparator, on 49 cells: five sharpness levels (step, three logistic rises, linear) × three thresholds (3, 5, 8 %) × binary and continuous outcomes for the two halves; volume, centroid and coverage-score rules as a fraction; and a null rule.
> *Readings.* Twelve predictions, registered with what refutes each (protocol, section 6), behind a gate: the anchor cell must reproduce run 1 to four decimals.
> *Settings.* Validation pseudo-folds only, clean context, E1-bin seed 0, R = 5 replicates (reset once from the anchor cell by a fixed rule). No training. Aggregates only. Nothing on the UCLH test folds; the KCH half unused.
> *Cost.* About 50 GPU hours (36 to 70) and 27 to 53 CPU hours, forecast from runs 1 and 2; step 0 gives the measured figure before any cell is scored. At a third of the budget, 16 cells in the order of section 8.
> *Needs first.* Code items 2, 3, 4 and 6 of section 9 (Cesar's), a second-instance check of the protocol, registration with its sha256, and Gladys's word on the hours and the card.
> *Settles.* Paper A's main figure (the loss as a function of sharpness); for paper B, whether the in-prior gap holds and how it grows out of prior; for task 4, whether speculations 1, 13 and 16 survive.

## 12. Registration

Checked once by a second instance before registration, as for job G (V, job G "Registration"). Registered by the auditor before any cell of the grid is scored; committed unchanged on a branch of its own; the sha256 given to Gladys with the file.

**Code files (revision 2).** `grid_code\draft3\`, LF line endings; md5 (V):

| File | md5 |
|---|---|
| `rule_grid.py` | 9520b0db6ef7ca69794e67cc66362363 |
| `grid_measures.py` | 6e8964a07908b51ededc561ef066eb49 |
| `grid_run.py` | d24f5e072fcbb828b03a4e2495cc129a |
| `bind_siena.py` | aa982b52aaa13991dff7ca21387692c8 |
| `grid16_launch.sh` | 2af6ecde08f2122d4f0909a29ef57af9 |
| `test_rule_grid.py` | c01e51b13e415db4522b4a63004d3abd |
| `test_grid_measures.py` | 8be1063af21cd537f9fcb78f95299385 |
| `test_grid_run.py` | 94a43869f1f3b016bf3419c314d80b0c |
| `test_bind_siena.py` | 9140083837c31e71b6cd15c65d509749 |

Tests: 88 passed, 1 skipped (the siena-only check) locally on synthetic arrays (V, `grid_code\test_output_draft3.txt`). On siena the nine files must be committed unchanged and the tests run before `PHASE=step0`, with `NCP_REPO` set and `GRID_ON_SIENA=1`: 89 passed expected.

**Registration note (revision 2).** Since the version with sha256 a987422f94b96d6aac46777e10fa896b94fac5d17a374ad7c6affa3a0d434dc1, two things changed: change 20 (NMF-50 reads every listed image; only the stored training side is fitted) and change 21 (the continuous S- and T-learners are new code, with what that limits). The code moved from draft2 to draft3. The cells, rule shapes, thresholds, measures, predictions, gate values and standing rules did not change. Nothing had been scored when this revision was written: step 0's answers were read-only, and no `PHASE=step0` or grid job had run (R, step 0 answers). M-K's binding (`risk_model`) is unverified until siena answers four questions (`grid_code\step0\AUDIT_binding.md`, section 1); it has no anchor.

## 13. Changes from the protocol of 19 November (all forced by the code, 24 November 2026)

1. NMF-50 is fitted on the stored fold's training side, as E1-bin's encoder and `oracle_nmf_floor.py`, not on the pseudo-fold's training side; the two encoders then see the same images. (Section 2.1.)
2. The common random numbers are one stream per (replicate, split, network), shared by every cell, level and estimator of a trial, independent across trials; a draw belongs to the image. (Section 2.1.)
3. The flag count of step 0 is over the validation lesions, against the label_images tables of both splits. (Section 2.1.)
4. Volume and centroid ranks are taken over the trial's enrolled validation lesions of all pseudo-folds together. (Section 2.2.)
5. Rank rules: q = (r − 0.5)/n for S1 to S3; S0 and S4 are the threshold and graded shapes of `feature_rules.py`. (Section 2.2.)
6. The centroid axis's sign: largest component positive, as `feature_rules.py`. (Section 2.2.)
7. σ̂ is defined: SD over replicates of a trial's PEHE, pooled over trials. (Section 2.4.)
8. The anchor gate uses run 1's own allocation and outcomes, checked equal to the rule's; the grid's anchor cell is scored with R = 5 in step 0 for σ̂. (Sections 2.4 and 6.)
9. M-a′ is specified: the SD's learner and folds, the noise's form, two-halves cells only. (Section 4.)
10. The null cell fits no rung without outcomes. (Section 4.)
11. L per trial, per deficit the mean of the two splits' ratios. (Section 5.)
12. The bound is reported for M-f1, M-f1N, M-f2 and M-T. (Section 5.)
13. The band distance and the five bands are specified; two-halves cells only. (Section 5.)
14. Measures 5 and 7 to 9 are pooled over a trial's held-out sides; PEHE stays the mean of pseudo-fold values. (Section 5.)
15. Measure 6 is read from the scoring-pass branch; a plain wrong-side share is reported apart. (Section 5.)
16. Step 0 gains point 7, the siena-only interfaces. (Section 7.)
17. The 16 cells counted from the code, with GPU and CPU hours as Conjecture. (Section 8.)
18. The status of section 9. (Section 9.)
19. Three limits added. (Section 10.)

### Revision 2 (24 November 2026, after step 0's answers)

20. Building the NMF-50 refit reads and binarises every listed image, test-fold images included; only the stored fold's training side is fitted, and only validation images are transformed and scored. (Section 2.1.)
21. The continuous S- and T-learners are new code with no anchor of their own; what that limits. (Sections 4, 9 and 10.)

Nothing else changed: the cells, rule shapes, thresholds, measures, predictions, gate values and standing rules are those of 19 November.
