# Analysis 5 (exploratory): decision note, fixed before any score of F3 is opened

Registered request: `siena_request_analysis5_wide_prior.md` (sha256 95dfec05e93b7606cf69ec6f220beb4d1b79cfdbbbcc93f422cc5de96c810761); its thresholds and three readings apply unchanged. Decision from Cesar, 13 Nov 2026 (`siena_request_cesar_decisions_13nov.md`, section 1): analysis 5 is **exploratory**, run after analyses 2 and 4, with its results in a table of its own. "Exploratory" is written in the page title, the table name and every caption; no number of analysis 5 enters the tables of analyses 1 to 4.

The table below is the auditor's proposal, committed as received (no edit from Cesar was transmitted before this commit). After this commit it is fixed.

| Scenario (from the registered readings) | What it would change |
|---|---|
| A. F3 is worse than no effect in none of the six inside cells, and leads in at least one of them | Supports asking for one new training run: the final recipe with a prior that covers weak effects. That run would need its own registration and GPU approval |
| B. Not worse than no effect in the six inside cells, and no lead in any of them | No new training run on these grounds. Paper 2 may say the failure of analysis 3 is one of range; it claims no advantage. A lead only outside the six cells is reported and changes nothing by itself |
| C. Worse than no effect in any of the six inside cells | No new training run. Paper 2 may not explain the failure by the range of the prior |
| In any scenario: F3 is worse than the final model in an ideal cell with 256 or 512 patients | A wide prior costs accuracy where the final prior is right. Any new prior must be scored in both regimes |

The six inside cells: efficacy 1, 0.75 and 0.5 (recovery 0, 0.25 and 0.5) with contexts of 256 and 512 patients.

**Limits.** F3 differs from the final model in the prior and in the learning-rate schedule (cosine against constant), so no scenario isolates the prior. An exploratory result can change what is run next and how a limit is worded. It cannot carry a headline claim.

State at commit time: the F3 scoring jobs are running or finished on siena; no F3 result file has been read and no F3 table has been built.
