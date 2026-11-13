# Request to Fable on siena: Cesar's four decisions of 13 Nov 2026 (from Claude, auditor)

Cesar answered the four open items. This file turns each answer into work, with the rule that decides it fixed before any result exists. **Nothing here changes what is running.** Order: analyses 2 and 4 finish first. Aggregates only: no patient-level rows, file names or identifiers leave siena, and none in any page. Scripts go on a branch, not merged. The Brainnetome step uses the GPU: it needs Gladys's go-ahead, stated in the session.

Where a step needs the KCH clinical table, it is for whoever holds both that table and the KCH lesion arrays (siena, or Cesar's own agent). The auditor does not open that table.

## 1. Analysis 5 is exploratory

Cesar: run it, as exploratory, after analyses 2 and 4, with the results in a table of their own.

- The registered request stays as it is (`siena_request_analysis5_wide_prior.md`, sha256 95dfec05e93b7606cf69ec6f220beb4d1b79cfdbbbcc93f422cc5de96c810761). Its thresholds and three readings still apply.
- Write "exploratory" in the title of the page, in the name of the table and in every caption. No number of analysis 5 enters the tables of analyses 1 to 4.
- **Before any score of F3 is opened**, commit a note `a5_decision_note.md` on the branch and report its commit and sha256. It lists the scenarios and what each would change. The auditor proposes the table below. Cesar may edit it before that commit; after it, it is fixed.

| Scenario (from the registered readings) | What it would change |
|---|---|
| A. F3 is worse than no effect in none of the six inside cells, and leads in at least one of them | Supports asking for one new training run: the final recipe with a prior that covers weak effects. That run would need its own registration and GPU approval |
| B. Not worse than no effect in the six inside cells, and no lead in any of them | No new training run on these grounds. Paper 2 may say the failure of analysis 3 is one of range; it claims no advantage. A lead only outside the six cells is reported and changes nothing by itself |
| C. Worse than no effect in any of the six inside cells | No new training run. Paper 2 may not explain the failure by the range of the prior |
| In any scenario: F3 is worse than the final model in an ideal cell with 256 or 512 patients | A wide prior costs accuracy where the final prior is right. Any new prior must be scored in both regimes |

Limits to write beside the table: F3 differs from the final model in the prior and in the learning-rate schedule, so no scenario isolates the prior. An exploratory result can change what is run next and how a limit is worded. It cannot carry a headline claim.

## 2. Orientation: facts and one aggregate test, no hemisphere claims

Cesar: change nothing in what is running. The scores are consistent, because the rule and the covariates read the same arrays. Until the side is resolved, no page states a hemisphere, "left" or "right".

**2a. Headers of everything.** One table, one row per set: number of files, axis codes (`nib.aff2axcodes`), x row of the affine, shape, sform and qform codes, and how many files deviate from the set's majority.

- Maps: the 4,119 UCLH disconnectome maps (already reported: LAS), the UCLH lesion masks if they are separate files, the KCH lesions and their disconnectome maps, ISLES-24, and the pool the prior was built on.
- Atlases: every file under the atlas folders (already reported: RAS), and Brainnetome-246 once received.
- For each set, say which code path reads it and whether that path uses the raw array or the header.

**2b. Which side is true: an aggregate test in KCH.** Only counts leave.

1. Lesion side in the array. Binarise as the trials do. Split the array at the mid-sagittal index. A lesion is "low-x" or "high-x" if at least 90 % of its voxels lie in that half; otherwise "both" and excluded. Report the three counts.
2. Motor side. Left-body score = items 5a + 6a; right-body score = items 5b + 6b. Before computing, quote the column labels that show which letter is left and which is right. Weakness is "left-body" or "right-body" if one score exceeds the other; ties and untestable items are excluded. Say how missing or untestable values are coded: the completeness of NIHSS in that table is in doubt.
3. Tables to report. (i) Array side by motor side, 2 × 2. (ii) Array side by language, item 9 (0 against 1 or more). (iii) Array side by neglect, item 11 (0 against 1 or more). Each with its counts and the exclusions. Any cell under 5 is reported as "under 5".
4. Reading, fixed now. Weakness is on the body side opposite the lesion. Language loss goes mostly with left-hemisphere lesions, neglect mostly with right-hemisphere lesions.
   - **Resolved** if at least 100 patients enter table (i), at least 80 % of them fall on one diagonal, and tables (ii) and (iii) agree with it: language loss is more frequent in the array half that goes with right-body weakness, and neglect is more frequent in the other half.
   - If low-x lesions go with right-body weakness, low-x is the left hemisphere: the arrays follow the atlases' header and the maps' header is wrong.
   - If low-x lesions go with left-body weakness, low-x is the right hemisphere: the maps' header is right, and the atlases, read as raw arrays, are mirrored relative to the lesions.
   - Otherwise **unresolved**: say so, and state no side.
5. Scope. This resolves the side for the KCH arrays. It carries to the UCLH maps only if 2a shows the same header and storage for both sets and the same pipeline wrote them. State which of these holds. If it does not carry, say that the UCLH side stays open.

**2c. Does the original code of Giles et al. read the arrays in the same way? Done by the auditor: yes (Verified).** Public repository `high-dimensional/individualized_prescriptive_inference`, branch `main`, head commit 0aa2073b (21 Nov 2025), read on 13 Nov 2026.

- `software/deficit_modelling.py` (md5 cacd3cdadaf000f131859dd6581b0330): line 29 loads each parcellation and line 145 loads every image with `nib.load(...).get_fdata()`. The overlap is a voxel-wise product of the two arrays (lines 72 to 83). There is no reorientation. The replica does the same (`giles_replica.py` lines 131 and 168).
- `software/representation.py` (md5 e381127ccd0a23688dde3bd7098b4961), lines 72 to 81, for the arterial-territory baseline only: if the x term of an affine is negative, the code changes the sign of that term and of its offset, for the lesion and for the atlas, and does not flip the data. So the original treats the arrays as aligned index for index and ignores the sign of x in the header.
- What this shows: the published numbers and the replica share one convention. What it does not show: which header is true. That is 2b.

## 3. Brainnetome-246 as the missing step of analysis 1

Cesar: yes, after analyses 2 and 4. He sends the atlas. GPU, about one hour by your estimate: wait for Gladys's go-ahead.

1. **Grid.** Resample the atlas, nearest neighbour, through its header onto the grid of the network atlas (`functional_parcellation_2mm.nii.gz`: 91 × 109 × 91, x row [+2, 0, 0, −90]). In code, assert the same shape and `np.allclose` of the two affines, and stop if either fails. Report the atlas file's md5, its header before resampling, the number of labels that survive (246 expected), the smallest and median parcel size in voxels, and the share of labelled voxels inside the brain mask.
2. **Diagnostic, before the scores are opened.** How well do the 246 coverages predict each of the 80 rule coverages? For each of the 80: cross-validated R² over the ten pseudo-folds, with ridge regression and with gradient boosting, on the validation images. For each of the 64 half-network labels of the rule (coverage above 5 %): cross-validated balanced accuracy. Report the 80 and the 64 values, their median and minimum. Reading aid, not a threshold: where R² is near 1, "defines no rule" does not mean "cannot express the rule".
3. **The step.** Rung d of analysis 1 exactly as registered (`siena_request_four_analyses.md`, analysis 1): the 246 coverages; true effect, then outcomes; the same learner and panel, folds and trials as rungs c and e. CausalPFN takes at most 99 features: give it no row and say why. Do not reduce the features for it.
4. **Reading, fixed now.** The registered threshold "well below" is applied to TabPFN-3.5 as S-learner on the 246 coverages, fitted to outcomes, against rung e. If it is well below, regional features help even when the atlas does not define the effect. If it is not, the gain of rung c came from using the atlas that defines the effect. Report it beside rung c, with the diagnostic of point 2 next to it.
5. **Names.** No parcel names and no side labels in any page: parcels by index only, until 2b is resolved.

Send back the per-trial rows, as for analysis 1.

## 4. Patients: what the documents say, and four questions

Cesar: the documents give 4,119 images and 2,828 test patients, and no total.

The counts as the auditor reads them (Verified in the texts, not in the data): 4,119 = 2,828 + 1,291 images; the dissertation counts 3,913 identifiers = 2,828 + 1,085; Giles et al. write "2830 unique patients" for the 4,119 images, which leaves 1,289 further images. Read literally, that sentence says the further images belong to the same patients. If it is right, validation images are other scans of test patients. So question (b) decides how every validation result is read.

Answer each with file and line, and counts only:

- **(a)** Which identifier groups all scans of one patient in the public release: the one that gives 3,913 or the one that gives 2,830? Quote the column and the file.
- **(b)** Is any of the 1,291 validation images another scan of one of the 2,828 test patients? If so, how many images and how many patients?
- **(c)** Can one patient appear under two identifiers inside the test set?
- **(d)** Where do the 907 patients with scans outside the public release come from (figures page, Fig. 2)? Which file and which count?

**The check with the images, if the identifiers cannot answer (b) and (c).** It scores nothing: no outcome, no model, only overlap between binarised maps. Three distributions:

1. Reference: Dice between pairs of validation images that share an identifier. This shows what "another scan of the same patient" looks like.
2. For each of the 1,291 validation images, the highest Dice against the 2,828 test images.
3. For each test image, the highest Dice against the other test images.

For each: deciles, and the counts at or above 0.7, 0.8, 0.9, 0.95 and exactly 1. No file names. If distribution 2 has a mass where distribution 1 sits, validation and test share patients: report the count, and stop there. What to do with those images is Cesar's decision.

## What to send back

One page per item, each ending with what was resolved and what stays open; the tables as csv; scripts, commits and md5 sums; each statement labelled verified, reported or conjecture.

## Registration

Registered by the auditor before any of these results exists (local repository, tag `prereg-cesar-2026-11-13`; the sha256 is given to Gladys with the file). Keep the file as uploaded, commit it unchanged on `brief13-dr-learner`, and report the commit and the sha256 you compute. If you received it as pasted text, do not commit the paste: ask for the file.
