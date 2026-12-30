"""Faithful replica of the Giles et al. (2025) virtual-trial evaluation.

Ports the ground-truth simulation and the PEHE scale of
``high-dimensional/individualized_prescriptive_inference`` (Nature
Communications 16:8968; code CC BY-NC-SA 4.0, adapted here with citation) so
that any lesion representation — theirs or ours — can be scored on the SAME
scale as the published headline (disconnectome VAE-50: PEHE 0.349, 95% CI
[0.33, 0.37], random allocation, averaged over the 16 functional networks,
classifier not stated in the main text; Supplementary Table 8g, "ideal
experimental conditions", gives 0.305 for VAE-50 with logistic regression
two-model, i.e. the ideal cell, not the confounded one. Under location bias
the paper publishes no single cell: Supplementary Table 5 gives grid means
over TE x RE x bias, and Supplementary Figs. 77-78 the heatmaps).

The mechanism, exactly as in their code:

- Each of the 16 functional networks has two subnetworks (labels 1 and 2 in
  the parcellation nifti). A lesion is "susceptible" to the treatment mapped
  to a subnetwork when it covers > 5% of that subnetwork's volume (binarised
  at 0.5 for disconnectomes). The LARGER subnetwork maps to treatment 1.
- Per network, the true label y_true is 1 (W1-susceptible), 0
  (W0-susceptible) or 0.5 (both) — this y_true IS the ground-truth ITE.
- A virtual trial assigns treatment W with allocation bias BIAS in [0, 1]:
  'observed' bias sorts patients along the spatial axis that best separates
  the two subnetwork centroids; 'unobserved' bias allocates towards y_true
  directly. Treated-susceptible patients respond with probability TE
  (population fraction), and an RE fraction of everyone responds
  spontaneously. Seeds are deterministic: seed = fold * 10000, incrementing.
- Estimation fits classifiers (one-model / two-model, a.k.a. S-/T-learner)
  on the train fold and predicts both counterfactuals on the test fold;
  pred_ITE = sigmoid(p1 - p0); PEHE = RMSE(pred_ITE, y_true_test).

Folds. ``image_folds`` splits by image (the original evaluation; two images of
one patient can straddle the split). ``group_folds`` splits by patient with
the lesion->patient table received from Giles (``load_group_table``): only
the earliest image of each patient is tested, and the ``paper`` table marks
his single-acquisition patients, which gives his test set (2,828 patients).
``table_folds`` reads the folds stored in a fold table (``load_fold_table``:
filename, group, rank, fold) instead of recomputing them, so the partition does
not depend on how the files are named or sorted.

Encoders. A frozen encoder trained on the full lesion set has seen the test
images (anatomical leakage; outcomes are simulated after the fact, so there is
no outcome leakage). The per-fold study (neuro-causal-pfn-perfold) retrains
the encoder inside each fold and removes it. Estimator fitting is always
train-fold-only.

Headline selection. ``headline_aggregate`` picks the classifier x learner cell
by the released-code PEHE (sigmoid scale, column ``pehe``) and reports that
cell on every scale; the paper-scale value of the cell chosen on the paper
scale is reported alongside as ``pehe_paper_selected``.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFICIT_NAMES = ['hearing', 'language', 'introspection', 'cognition', 'mood',
                 'memory', 'aversion', 'coordination', 'interoception', 'sleep',
                 'reward', 'visual recognition', 'visual perception',
                 'spatial reasoning', 'motor', 'somatosensory']

ROI_THRESH = 0.05        # lesion must cover >5% of the subnetwork volume
DISCO_THRESH = 0.5       # binarisation threshold for continuous inputs

# The headline cells of the paper (Figure 6 text): "ideal" is large treatment
# effect, infrequent spontaneous recovery, random allocation; "location_bias"
# is the strongest observed (centroid-axis) allocation bias.
HEADLINE_SCENARIOS = {
    "ideal": {"TE": 1.0, "RE": 0.0, "BIAS": 0.0, "BIASTYPE": "observed"},
    "location_bias": {"TE": 1.0, "RE": 0.0, "BIAS": 1.0, "BIASTYPE": "observed"},
}
# the location-bias sweep (F30): BIAS = 1 is deterministic allocation with
# positivity violated, the worst case; the intermediate cells give the curve.
# 0.4 added for Paper B on 31 Dec 2026 (the last strength below 0.5 at which
# every enrolled patient still has both arms possible: 0.1 <= P <= 0.9)
for _b in (0.25, 0.4, 0.5, 0.75, 0.95):
    HEADLINE_SCENARIOS[f"location_bias_{int(round(_b * 100)):03d}"] = {
        "TE": 1.0, "RE": 0.0, "BIAS": float(_b), "BIASTYPE": "observed"}
del _b
# the paper's noisy cells (27 Oct): lower treatment efficacy with spontaneous
# recovery, TE + RE = 1 as in its grid, randomised allocation. The true effect
# stays y_true in {0, 0.5, 1} (tau in {-1, 0, +1}) in the paper's code and
# here: these cells measure robustness to noisy outcomes, not calibration to
# the smaller identifiable effect TE * (1 - RE).
for _te in (0.75, 0.5, 0.25):
    HEADLINE_SCENARIOS[f"noisy_te{int(round(_te * 100)):03d}"] = {
        "TE": float(_te), "RE": float(round(1.0 - _te, 2)), "BIAS": 0.0, "BIASTYPE": "observed"}
del _te


# --------------------------------------------------------------------------- #
# Ground truth: atlas pairs, susceptibility labels, per-lesion features
# --------------------------------------------------------------------------- #
@dataclass
class RoiPair:
    masks: List[np.ndarray]          # [roi1, roi2] binary masks
    vols: List[int]
    treatments: List[str]            # "1"/"0" per mask; larger subnetwork -> "1"
    centroids: Tuple[List[float], List[float], List[float]]   # x, y, z per mask


def load_atlas_pairs(atlas_dir: str, modality: str = "receptor") -> Dict[int, RoiPair]:
    """The 16 subnetwork pairs of ``atlas_dir/2mm_parcellations/<modality>``,
    with volumes, treatment mapping and centroids, as in deficit_modelling."""
    import nibabel as nib

    roipath = os.path.join(atlas_dir, "2mm_parcellations", modality)
    pairs: Dict[int, RoiPair] = {}
    files = os.listdir(roipath)
    for idx in range(1, 17):
        match = [f for f in files if f.startswith(f"{idx}_") and "nii" in f]
        if not match:
            raise FileNotFoundError(f"no parcellation file for pair {idx} in {roipath}")
        arr = nib.load(os.path.join(roipath, match[0])).get_fdata()
        masks = [(arr == 1).astype(int), (arr == 2).astype(int)]
        vols = [int(m.sum()) for m in masks]
        treatments = ["1", "0"] if int(np.argmax(vols)) == 0 else ["0", "1"]
        cx, cy, cz = [], [], []
        for m in masks:
            inds = np.where(m == 1)
            cx.append(float(inds[0].mean()))
            cy.append(float(inds[1].mean()))
            cz.append(float(inds[2].mean()))
        pairs[idx] = RoiPair(masks, vols, treatments, (cx, cy, cz))
    return pairs


def label_images(files: Sequence[str], pairs: Dict[int, RoiPair],
                 roi_thresh: float = ROI_THRESH,
                 disco_thresh: float = DISCO_THRESH,
                 progress: bool = True,
                 graded_map: bool = False,
                 coverage: bool = False):
    """Susceptibility labels and spatial features for a list of nifti files.

    Returns a pandas DataFrame with one row per file: filename, vol,
    centroid_x/y/z (of the binarised image) and, per deficit,
    ``{name}_W0`` / ``{name}_W1`` hits — the exact columns the Giles trial
    simulator consumes.

    Paper A's construct-shift check (28 Dec 2026), both off by default (then
    every column is exactly as before): ``graded_map`` reads a half's coverage
    from the map itself, without binarising it (the sum of the map's values in
    the half against the same voxel count, round(roi_thresh * half volume));
    vol and centroids stay those of the binarised map. ``coverage`` adds
    ``{name}_cov_W0`` / ``{name}_cov_W1``, each half's covered fraction (covered
    voxels, or the map's sum with ``graded_map``, over the half's volume), which
    the graded coverage rules of ``trial_rules`` read.
    """
    import nibabel as nib
    import pandas as pd

    rows = []
    iterator = files
    if progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(files, desc="labelling lesions")
        except ImportError:
            pass
    for path in iterator:
        img = nib.load(path).get_fdata()
        binary = (img > disco_thresh).astype(int)
        inds = np.where(binary == 1)
        row = {"filename": os.path.basename(path),
               "vol": int(binary.sum()),
               "centroid_x": float(inds[0].mean()) if binary.sum() else 0.0,
               "centroid_y": float(inds[1].mean()) if binary.sum() else 0.0,
               "centroid_z": float(inds[2].mean()) if binary.sum() else 0.0}
        for idx, pair in pairs.items():
            name = DEFICIT_NAMES[idx - 1]
            for mask, vol, treatment in zip(pair.masks, pair.vols, pair.treatments):
                thresh = int(np.round(vol * roi_thresh))
                covered = float((img * mask).sum()) if graded_map else int((binary * mask).sum())
                row[f"{name}_W{treatment}"] = 1 if covered > thresh else 0
                if coverage:
                    row[f"{name}_cov_W{treatment}"] = float(covered) / vol if vol else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def deficit_slice(df, deficit_idx: int):
    """The sub-cohort susceptible to network ``deficit_idx`` (1..16), with the
    ground-truth y_true in {0, 0.5, 1}; None when the slice is empty."""
    name = DEFICIT_NAMES[deficit_idx - 1]
    sl = df.loc[(df[f"{name}_W0"] == 1) | (df[f"{name}_W1"] == 1)].reset_index(drop=True).copy()
    if not len(sl):
        return None
    sl.loc[sl[f"{name}_W1"] == 1, "y_true"] = 1.0
    sl.loc[sl[f"{name}_W0"] == 1, "y_true"] = 0.0
    sl.loc[(sl[f"{name}_W0"] == 1) & (sl[f"{name}_W1"] == 1), "y_true"] = 0.5
    return sl


# --------------------------------------------------------------------------- #
# The virtual trial (port of ground_truth_simulation)
# --------------------------------------------------------------------------- #
# Monte Carlo redraws (Phase 1b design, Section 8.5: "the allocation and a
# patient subset of trial size redrawn three times per trial"). Redraw r of
# fold k seeds its allocation at k * 10000 + r * REDRAW_SEED_STRIDE. A trial
# takes at most one seed per patient plus two, far fewer than 10000, so the
# streams of different folds and redraws never meet. Redraw 0 is the original
# trial, seed for seed.
REDRAW_SEED_STRIDE = 1_000_000


def redraw_rows(n: int, fraction: float, k: int, deficit: int, redraw: int) -> np.ndarray:
    """The rows of a trial's training slice (length ``n``) enrolled in a
    redraw: all of them when ``fraction`` is 1, otherwise ``round(fraction * n)``
    rows drawn without replacement (sorted). The draw is seeded by fold,
    deficit and redraw only, so every representation scored on the same slice
    enrols the same patients and paired comparisons stay paired. Without
    replacement, so no patient appears twice (once in each arm)."""
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError(f"redraw subset fraction must be in (0, 1], got {fraction}")
    if float(fraction) == 1.0:
        return np.arange(n)
    m = max(1, int(round(float(fraction) * n)))
    rng = np.random.default_rng([20261224, int(k), int(deficit), int(redraw)])
    return np.sort(rng.choice(n, size=m, replace=False))


class GilesTrial:
    """Port of ``ground_truth_simulation``: allocation bias + treatment and
    recovery effects, with the original deterministic seeding. ``redraw`` > 0
    starts a separate seed stream (see ``REDRAW_SEED_STRIDE``)."""

    def __init__(self, TE: float, RE: float, BIAS: float, BIASTYPE: str, k: int,
                 redraw: int = 0):
        if int(redraw) < 0:
            raise ValueError(f"redraw must be >= 0, got {redraw}")
        self.TE, self.RE, self.BIAS, self.BIASTYPE = TE, RE, BIAS, BIASTYPE
        self.seed = k * 10000 + int(redraw) * REDRAW_SEED_STRIDE

    def _bias_by_axis(self, train, axis: str) -> list:
        train = train.sort_values(by=f"centroid_{axis}")
        inds = train.index
        n = len(train)
        if self.BIAS == 0:
            np.random.seed(self.seed); self.seed += 1
            sel = np.random.choice([0, 1], n)
            return [inds[i] for i in range(n) if sel[i] == 1]
        if self.BIAS <= 0.5:
            probs = np.linspace(0.5 - self.BIAS, 0.5 + self.BIAS, n)
            alloc = []
            for i in range(n):
                np.random.seed(self.seed); self.seed += 1
                if np.random.choice([0, 1], p=[1 - probs[i], probs[i]]) == 1:
                    alloc.append(inds[i])
            return alloc
        # BIAS > 0.5: a fixed deterministic block plus graded probabilities
        alloc = []
        median = int(np.round(n / 2))
        lowhalf, uphalf = train.iloc[:median], train.iloc[median:]
        fix = 2 * self.BIAS - 1
        alloc.append(list(uphalf.iloc[int(np.round(len(uphalf) * (1 - fix))):].index))
        up_iter = uphalf.iloc[:int(np.round(len(uphalf) * (1 - fix)))]
        probs = np.linspace(0.5, 1, len(up_iter))
        for i, ind in enumerate(up_iter.index):
            np.random.seed(self.seed); self.seed += 1
            if np.random.choice([0, 1], p=[1 - probs[i], probs[i]]) == 1:
                alloc.append([ind])
        low_iter = lowhalf.iloc[-1:] if fix == 1 else lowhalf.iloc[-int(np.round(len(lowhalf) * (1 - fix))):]
        probs = np.linspace(0, 0.5, len(low_iter))
        for i, ind in enumerate(low_iter.index):
            np.random.seed(self.seed); self.seed += 1
            if np.random.choice([0, 1], p=[1 - probs[i], probs[i]]) == 1:
                alloc.append([ind])
        return [x for sub in alloc for x in (sub if isinstance(sub, list) else [sub])]

    def _bias_agnostic(self, train) -> list:
        inds = train.index
        towards = train["y_true"].to_numpy()
        if self.BIAS == 0:
            np.random.seed(self.seed); self.seed += 1
            sel = np.random.choice([0, 1], len(train))
            return [inds[i] for i in range(len(train)) if sel[i] == 1]
        alloc = []
        for i in range(len(train)):
            p1 = self.BIAS if towards[i] == 1 else (1 - self.BIAS if towards[i] == 0 else 0.5)
            np.random.seed(self.seed); self.seed += 1
            if np.random.choice([0, 1], 1, p=[1 - p1, p1]):
                alloc.append(inds[i])
        return alloc

    def propensity(self, train, roi_centroids, evaluation=None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """The TRUE propensity P(W = 1) of every row of ``train`` (in its order after ``reset_index``) under
        this trial's allocation, read from the same rules as ``simulate`` without drawing anything (Paper B,
        31 Dec 2026). Observed bias: the rows are ranked by their centroid on the axis of the pair's widest
        span, as ``_bias_by_axis`` ranks them; BIAS <= 0.5 gives the linear probabilities 0.5 - BIAS .. 0.5 +
        BIAS of being allocated, BIAS > 0.5 its fixed block (1), graded parts and remainder (0); W = 1 is the
        allocated group when that group is treatment "1", else the other one. Unobserved bias: BIAS for
        y_true = 1, 1 - BIAS for 0, 0.5 for both.

        ``evaluation`` (optional, with the same centroid columns, or y_true for unobserved bias): the
        propensity a row there would have, i.e. that of the training rank it would take (the first training
        row at or above its centroid). Returns (train propensities, evaluation propensities or None)."""
        train = train.reset_index(drop=True)
        n = len(train)
        if self.BIASTYPE == "unobserved":
            def _p(df):
                y = df["y_true"].to_numpy(dtype=float)
                if self.BIAS == 0:
                    return np.full(len(df), 0.5)
                return np.where(y == 1, self.BIAS, np.where(y == 0, 1 - self.BIAS, 0.5))
            return _p(train), (None if evaluation is None else _p(evaluation.reset_index(drop=True)))
        cx, cy, cz = roi_centroids
        span = [abs(cx[0] - cx[1]), abs(cy[0] - cy[1]), abs(cz[0] - cz[1])]
        axis = "xyz"[int(np.argmax(span))]
        centres = {"x": cx, "y": cy, "z": cz}[axis]
        a = int(np.argmax(centres))
        srt = train.sort_values(by=f"centroid_{axis}")      # the call _bias_by_axis makes
        inds = np.asarray(srt.index)
        q = np.zeros(n)                                     # P(row is allocated), in train order
        if self.BIAS == 0:
            q[:] = 0.5
        elif self.BIAS <= 0.5:
            q[inds] = np.linspace(0.5 - self.BIAS, 0.5 + self.BIAS, n)
        else:
            median = int(np.round(n / 2))
            lowhalf, uphalf = srt.iloc[:median], srt.iloc[median:]
            fix = 2 * self.BIAS - 1
            cut = int(np.round(len(uphalf) * (1 - fix)))
            q[np.asarray(uphalf.iloc[cut:].index)] = 1.0
            up_iter = uphalf.iloc[:cut]
            q[np.asarray(up_iter.index)] = np.linspace(0.5, 1, len(up_iter))
            low_iter = lowhalf.iloc[-1:] if fix == 1 else lowhalf.iloc[-int(np.round(len(lowhalf) * (1 - fix))):]
            q[np.asarray(lowhalf.index)] = 0.0
            q[np.asarray(low_iter.index)] = np.linspace(0, 0.5, len(low_iter))
        e_tr = q if a == 1 else 1.0 - q
        if evaluation is None:
            return e_tr, None
        c_sorted = srt[f"centroid_{axis}"].to_numpy(dtype=float)
        c_eval = evaluation[f"centroid_{axis}"].to_numpy(dtype=float)
        pos = np.clip(np.searchsorted(c_sorted, c_eval, side="left"), 0, n - 1)
        return e_tr, e_tr[inds[pos]]

    def simulate(self, train, roi_centroids) -> Tuple[np.ndarray, np.ndarray]:
        """W, Y for the train slice, mutating a copy (port of simulate_trial)."""
        train = train.reset_index(drop=True).copy()
        if self.BIASTYPE == "unobserved":
            train["group"] = 0
            train.loc[self._bias_agnostic(train), "group"] = 1
        else:
            cx, cy, cz = roi_centroids
            span = [abs(cx[0] - cx[1]), abs(cy[0] - cy[1]), abs(cz[0] - cz[1])]
            axis = "xyz"[int(np.argmax(span))]
            centres = {"x": cx, "y": cy, "z": cz}[axis]
            alloc = self._bias_by_axis(train, axis)
            train["group"] = 1 - int(np.argmax(centres))
            train.loc[alloc, "group"] = int(np.argmax(centres))

        susceptible = train.loc[(train["group"] == train["y_true"]) | (train["y_true"] == 0.5)]
        np.random.seed(self.seed); self.seed += 1
        respond = np.random.choice(susceptible.index,
                                   int(np.round(len(susceptible) * self.TE)), replace=False)
        train["respond"] = 0
        train.loc[respond, "respond"] = 1
        if self.RE != 0:
            np.random.seed(self.seed); self.seed += 1
            spont = np.random.choice(train.index, int(round(len(train) * self.RE)), replace=False)
            train.loc[spont, "respond"] = 1
        return np.array(train["group"]), np.array(train["respond"])


# --------------------------------------------------------------------------- #
# The PEHE scale (port of estimate_PEHE / process_results)
# --------------------------------------------------------------------------- #
def pehe(pred_ITE: np.ndarray, true_ITE: np.ndarray) -> float:
    return float((((pred_ITE - true_ITE) ** 2).sum() / len(true_ITE)) ** 0.5)


def score_predictions(p1: np.ndarray, p0: np.ndarray, true_ITE: np.ndarray) -> Dict[str, float]:
    """PEHE and prescriptive balanced accuracy for one representation.

    Three PEHE variants are reported; ``pehe_paper`` is the headline.

    - ``pehe_paper`` (headline; the paper's Methods definition): tau_hat is the
      RAW probability difference p1 - p0 in [-1, 1], scored against
      tau in {-1, 0, +1} (both-susceptible = 0) over ALL participants, i.e.
      sqrt(mean((tau_hat - tau)^2)). This is the convention that places the
      six published anchors in reachable neighbourhoods and is the one the
      leaderboard and every selection decision use.
    - ``pehe`` (released-code convention, diagnostic): sigmoid(p1 - p0) against
      y_true in {0, 0.5, 1}; the sigmoid imposes a floor of ~0.27, so it is
      kept for comparison with the released scripts, not for ranking.
    - ``pehe_xor`` (diagnostic): the released-code scale restricted to the
      decidable cases (y_true != 0.5). It excludes the tau = 0 participants
      that the paper explicitly keeps, so it is NOT the published headline;
      it survives from an early calibration pass and is retained only as a
      diagnostic. Balanced accuracy is, as in the paper, decidable-only."""
    pred_ITE = 1.0 / (1.0 + np.exp(-(p1 - p0)))
    out = {"pehe": pehe(pred_ITE, true_ITE)}
    # The paper's own convention (Methods, "Observed PEHE" + Problem setup):
    # tau_hat = P(Y=1|A,x) - P(Y=1|B,x), the RAW probability difference in
    # [-1, 1], against tau in {-1, 0, +1} (both-susceptible = 0), over ALL
    # participants. The released code applies a sigmoid and a {0, 0.5, 1}
    # encoding instead; the published numbers live on this scale, so both are
    # reported.
    out["pehe_paper"] = pehe(p1 - p0, 2.0 * true_ITE - 1.0)
    xor = true_ITE != 0.5
    if xor.sum() > 0:
        # (true_ITE > 0.5) is true_ITE.astype(int) for the Giles labels 0 and 1, and the
        # sign of a graded effect (trial_rules: y_true = (tau + 1) / 2) otherwise
        t, p = (true_ITE[xor] > 0.5).astype(int), (pred_ITE[xor] > 0.5).astype(int)
        tp = int(((t == 1) & (p == 1)).sum()); tn = int(((t == 0) & (p == 0)).sum())
        fp = int(((t == 0) & (p == 1)).sum()); fn = int(((t == 1) & (p == 0)).sum())
        sens = tp / (tp + fn) if (tp + fn) else np.nan
        spec = tn / (tn + fp) if (tn + fp) else np.nan
        out["prescriptive_balacc"] = 0.5 * (sens + spec)
        out["pehe_xor"] = pehe(pred_ITE[xor], true_ITE[xor])
    else:
        out["prescriptive_balacc"] = np.nan
        out["pehe_xor"] = np.nan
    return out


VOLUME_STRATA = 4


def volume_strata(vols_all, vols) -> np.ndarray:
    """Cohort-level lesion-volume quartile (0 = smallest .. 3 = largest) of
    each entry of ``vols``. The cut points come from the WHOLE cohort so every
    fold and deficit shares the same strata (the equity gate of E11a uses the
    same convention on the proxy scale)."""
    edges = np.quantile(np.asarray(vols_all, dtype=float), [0.25, 0.5, 0.75])
    return np.searchsorted(edges, np.asarray(vols, dtype=float), side="right")


def stratified_pehe_paper(p1: np.ndarray, p0: np.ndarray, true_ITE: np.ndarray,
                          strata: np.ndarray, n_strata: int = VOLUME_STRATA) -> Dict[str, float]:
    """``pehe_paper`` inside each stratum (nan when the stratum is empty in
    this test slice) plus the member counts. Same estimand as the headline,
    restricted to the participants of one stratum, so a ratio between strata
    is an equity statement on the paper scale rather than on the proxy."""
    tau_hat = np.asarray(p1, dtype=float) - np.asarray(p0, dtype=float)
    tau = 2.0 * np.asarray(true_ITE, dtype=float) - 1.0
    strata = np.asarray(strata)
    out: Dict[str, float] = {}
    for s in range(n_strata):
        m = strata == s
        out[f"pehe_paper_vq{s}"] = pehe(tau_hat[m], tau[m]) if m.any() else float("nan")
        out[f"n_vq{s}"] = int(m.sum())
    return out


def effect_decomposition(p1: np.ndarray, p0: np.ndarray, true_ITE: np.ndarray) -> Dict[str, float]:
    """Where ``pehe_paper`` comes from in one test slice (audit H5: does an
    estimator rank the participants well but predict effects that are too
    small?). tau_hat = p1 - p0 against tau = 2 * true_ITE - 1 in {-1, 0, +1}.

    - ``tau_hat_pos`` / ``tau_hat_zero`` / ``tau_hat_neg``: mean tau_hat among
      the participants with tau = +1, 0 and -1 (``n_pos`` / ``n_zero`` /
      ``n_neg`` of them; nan when a group is empty). A perfect estimator gives
      +1, 0 and -1.
    - ``tau_slope``: least-squares slope of tau_hat on tau (1 = the full
      effect, 0 = no effect predicted); nan when tau is constant in the slice.
    - ``mse_between`` + ``mse_within`` = ``pehe_paper`` ** 2: the error of the
      group means (magnitude and offset) and the spread of tau_hat inside each
      group (ranking noise).
    - ``pehe_paper_rescaled``: ``pehe_paper`` after the single factor
      ``rescale_factor`` that best maps tau_hat onto tau in this slice. The
      factor is fitted on the test labels, so this is a bound on what fixing
      the magnitude alone could reach, not a score.

    Aggregates of the slice only; no participant-level values."""
    tau_hat = np.asarray(p1, dtype=float) - np.asarray(p0, dtype=float)
    tau = 2.0 * np.asarray(true_ITE, dtype=float) - 1.0
    n = len(tau)
    out: Dict[str, float] = {}
    between = within = 0.0
    for key, g in (("pos", 1.0), ("zero", 0.0), ("neg", -1.0)):
        m = np.isclose(tau, g)
        out[f"n_{key}"] = int(m.sum())
        if m.any():
            mu = float(tau_hat[m].mean())
            out[f"tau_hat_{key}"] = mu
            between += m.sum() * (mu - g) ** 2
            within += float(((tau_hat[m] - mu) ** 2).sum())
        else:
            out[f"tau_hat_{key}"] = float("nan")
    out["mse_between"], out["mse_within"] = float(between / n), float(within / n)
    dt = tau - tau.mean()
    var = float((dt ** 2).sum())
    out["tau_slope"] = float((dt * (tau_hat - tau_hat.mean())).sum() / var) if var > 0 else float("nan")
    ss = float((tau_hat ** 2).sum())
    b = float((tau_hat * tau).sum() / ss) if ss > 0 else 0.0
    out["rescale_factor"] = b
    out["pehe_paper_rescaled"] = pehe(b * tau_hat, tau)
    out["pehe_paper_isotonic"] = isotonic_pehe(tau_hat, tau)
    return out


def isotonic_pehe(tau_hat: np.ndarray, tau: np.ndarray, n_folds: int = 5, seed: int = 0) -> float:
    """``pehe_paper`` after the best monotone (isotonic) mapping of tau_hat
    onto tau, cross-fitted over ``n_folds`` random folds of the slice so the
    mapping is never fitted on the patients it is applied to. The monotone
    mapping keeps the estimator's ordering of patients and lets zeros stay at
    zero while large effects stretch, so this is the PEHE the ranking alone
    could reach; the gap between it and ``pehe_paper_rescaled`` is what a
    non-linear reshaping of the effects could recover, and the gap between it
    and a competitor's is ranking. nan when the slice is too small."""
    from sklearn.isotonic import IsotonicRegression

    tau_hat, tau = np.asarray(tau_hat, dtype=float), np.asarray(tau, dtype=float)
    n = len(tau)
    if n < 2 * n_folds or tau.std() == 0:
        return float("nan")
    perm = np.random.default_rng(seed).permutation(n)
    out = np.empty(n)
    for k in range(n_folds):
        te = perm[k::n_folds]
        tr = np.setdiff1d(perm, te)
        iso = IsotonicRegression(out_of_bounds="clip").fit(tau_hat[tr], tau[tr])
        out[te] = iso.predict(tau_hat[te])
    return pehe(out, tau)


# --------------------------------------------------------------------------- #
# Estimators (one-model / two-model, as in prescription.py)
# --------------------------------------------------------------------------- #
BUILTIN_CLASSIFIERS = ("logistic_regression", "extra_trees")

# Extra classifiers (the tabular foundation-model panel of 19 Oct: TabPFN,
# TabICL in ``neurocausalpfn.pfn.panel``): name -> factory returning an
# sklearn-style classifier (fit / predict_proba / classes_). They take the
# one-model and two-model learners exactly like the built-in logistic
# regression and extra trees and compete in the same headline cell selection,
# unlike the in-context ESTIMATORS below, which read the whole slice at once.
CLASSIFIERS: Dict[str, Callable] = {}


def register_classifier(name: str, factory: Callable) -> None:
    if name in BUILTIN_CLASSIFIERS:
        raise ValueError(f"{name!r} is a built-in classifier")
    CLASSIFIERS[name] = factory


def _classifier(name: str):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    if name == "logistic_regression":
        return LogisticRegression(max_iter=1000)
    if name == "extra_trees":
        return ExtraTreesClassifier()
    if name in CLASSIFIERS:
        return CLASSIFIERS[name]()
    raise ValueError(f"unknown classifier {name!r}")


def _fit_predict_two_model(Xtr, W, Y, Xte, name):
    p = []
    for w in (1, 0):
        Xw, Yw = Xtr[W == w], Y[W == w]
        if len(set(Yw)) <= 1:
            p.append(np.full(len(Xte), float(Yw[0]) if len(Yw) else 0.0))
        else:
            m = _classifier(name)
            m.fit(Xw, Yw)
            p.append(m.predict_proba(Xte)[:, 1])
    return p[0], p[1]


def _fit_predict_one_model(Xtr, W, Y, Xte, name):
    Xtr_w = np.hstack([Xtr, W.reshape(-1, 1)])
    if len(set(Y)) <= 1:
        return (np.full(len(Xte), float(Y[0])),) * 2
    m = _classifier(name)
    m.fit(Xtr_w, Y)
    p1 = m.predict_proba(np.hstack([Xte, np.ones((len(Xte), 1))]))[:, 1]
    p0 = m.predict_proba(np.hstack([Xte, np.zeros((len(Xte), 1))]))[:, 1]
    return p1, p0


MIN_N = 15   # prescription_processor.min_n: slices smaller than this are skipped


# --------------------------------------------------------------------------- #
# Doubly robust learner (secondary estimator, approved 11 Dec 2026)
# --------------------------------------------------------------------------- #
# The DR-learner of Kennedy (2023, Electron. J. Stat. 17:3008) is scored as an
# extra learner, "dr", next to the one-model (S) and two-model (T) learners of
# the same model family. It is SECONDARY: ``headline_aggregate`` and
# ``headline_row`` never select it, and the S-learner stays the primary
# estimator in every trial (no per-trial choice between them).
#
# Steps, inside one trial's training slice (the evaluation slice is never
# touched until the last prediction):
#   1. split the training slice into ``k_folds`` folds (KFold, shuffled, seeded);
#   2. on each fold's complement fit mu0 on arm 0 and mu1 on arm 1 with the
#      family's CLASSIFIER (the same one the S-learner uses; decision of 11 Dec),
#      and take its probability of Y = 1 on the held-out fold as mu_w(x);
#   3. pseudo-outcome, propensity KNOWN = 0.5 (randomised trial, not fitted):
#        phi = mu1(x) - mu0(x) + (W - 0.5) / (0.5 * 0.5) * (Y - mu_W(x));
#      each patient's phi uses only nuisance models that never saw that patient;
#   4. final stage: ONE regressor of the out-of-fold phi on x, fitted on the whole
#      training slice, predicts tau_hat on the evaluation slice. (Kennedy's
#      cross-fitted variant instead fits one final model per fold and averages;
#      the single final fit on out-of-fold phi keeps the final stage's sample
#      equal to the S-learner's, so the two are compared at the same n, and
#      costs one fit instead of k. The nuisance-independence the DR error bound
#      needs holds because phi_i never depends on a model fitted on patient i.)
# Cost per (trial, fold): 2 * k_folds classifier fits + 1 regressor fit (11 at
# k = 5) against one classifier fit for the S-learner.
#
# PEHE: tau_hat enters ``score_predictions`` as p1 = tau_hat, p0 = 0. Every
# score there uses only p1 - p0 (pehe_paper = RMSE(tau_hat, 2 y_true - 1)), so
# the DR-learner is scored exactly like the S-learner.
#
# Regressors: name -> factory returning an sklearn-style regressor (fit /
# predict), used for the FINAL stage only. The DR-learner of classifier
# ``name`` uses that classifier for mu0 / mu1 and the regressor registered
# under the same name for the final stage (``pfn.panel`` registers TabPFN's);
# classifiers without one get no DR rows.
REGRESSORS: Dict[str, Callable] = {}
# Secondary learners never enter the headline selection: the DR-learner and,
# since 28 Dec 2026 (Paper B), the X-learner below.
SECONDARY_LEARNERS = ("dr", "x")
DR_PROPENSITY = 0.5


def register_regressor(name: str, factory: Callable) -> None:
    REGRESSORS[name] = factory


# Regressor twins of the two built-in classifiers (Paper B, 28 Dec 2026), for
# the X-learner's second stage, the DR-learner's final stage and the
# representation term. Registered only on request (``register_builtin_regressors``),
# so a run that asks for none of those is unchanged.
#   logistic_regression -> Ridge(alpha=1): the Gaussian twin of sklearn's default
#       logistic regression (L2 penalty, C = 1; with squared loss the same penalty
#       is alpha = 1 / C = 1);
#   extra_trees -> ExtraTreesRegressor() with sklearn's defaults, like the
#       classifier (no seed: it draws from numpy's global state, which every
#       virtual trial reseeds, exactly as the built-in classifier does).
BUILTIN_REGRESSORS = ("logistic_regression", "extra_trees")


def _builtin_regressor(name: str):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    if name == "logistic_regression":
        return Ridge(alpha=1.0)
    if name == "extra_trees":
        return ExtraTreesRegressor()
    raise ValueError(f"{name!r} has no built-in regressor twin; choose from {BUILTIN_REGRESSORS}")


def register_builtin_regressors(names: Sequence[str] = BUILTIN_REGRESSORS) -> None:
    """Register the regressor twin of each named built-in classifier."""
    for name in names:
        if name not in BUILTIN_REGRESSORS:
            raise ValueError(f"{name!r} has no built-in regressor twin; choose from {BUILTIN_REGRESSORS}")
        register_regressor(name, lambda name=name: _builtin_regressor(name))


def _regressor(name: str):
    if name not in REGRESSORS:
        raise ValueError(f"no regressor registered for {name!r}")
    return REGRESSORS[name]()


def _fit_predict_regressor(X, y, Xte, name, fallback: float) -> np.ndarray:
    """Predictions of one regressor; a constant when y is constant, and
    ``fallback`` when there is nothing to fit on."""
    y = np.asarray(y, dtype=float)
    if len(y) == 0:
        return np.full(len(Xte), float(fallback))
    if np.all(y == y[0]):
        return np.full(len(Xte), float(y[0]))
    m = _regressor(name)
    m.fit(X, y)
    return np.asarray(m.predict(Xte), dtype=float).ravel()


def _fit_predict_arm(X, y, Xte, name, fallback: float) -> np.ndarray:
    """mu_w(x) = P(Y = 1 | x, arm w) from the family's classifier (the
    S-learner's); a constant when the arm has one outcome class, and
    ``fallback`` when the arm is empty."""
    y = np.asarray(y)
    if len(y) == 0:
        return np.full(len(Xte), float(fallback))
    if len(set(y.tolist())) <= 1:
        return np.full(len(Xte), float(y[0]))
    m = _classifier(name)
    m.fit(X, y)
    return np.asarray(m.predict_proba(Xte)[:, 1], dtype=float)


def dr_pseudo_outcome(W, Y, mu0, mu1, e=DR_PROPENSITY) -> np.ndarray:
    """phi = mu1 - mu0 + (W - e) / (e (1 - e)) * (Y - mu_W); e the propensity, known (0.5) or one value per
    patient (an array)."""
    W, Y = np.asarray(W, dtype=float), np.asarray(Y, dtype=float)
    mu_w = np.where(W == 1, mu1, mu0)
    return mu1 - mu0 + (W - e) / (e * (1.0 - e)) * (Y - mu_w)


def _fit_predict_dr(Xtr, W, Y, Xte, name, k_folds: int = 5, seed: int = 0,
                    return_phi: bool = False, e=DR_PROPENSITY):
    """DR-learner effect on ``Xte``: returns (tau_hat, zeros) so that p1 - p0 =
    tau_hat (and the out-of-fold phi when ``return_phi``). ``e``: the
    propensity, 0.5 or one value per training row (Paper B, 31 Dec 2026)."""
    from sklearn.model_selection import KFold

    W, Y = np.asarray(W).astype(int), np.asarray(Y, dtype=float)
    n = len(Y)
    k = int(min(k_folds, n))
    if k < 2:
        raise ValueError(f"DR-learner needs at least 2 folds, got {k}")
    phi = np.empty(n)
    for fit_idx, held in KFold(n_splits=k, shuffle=True, random_state=seed).split(np.arange(n)):
        Xf, Wf, Yf = Xtr[fit_idx], W[fit_idx], Y[fit_idx]
        fallback = float(Yf.mean())
        mu1 = _fit_predict_arm(Xf[Wf == 1], Yf[Wf == 1].astype(int), Xtr[held], name, fallback)
        mu0 = _fit_predict_arm(Xf[Wf == 0], Yf[Wf == 0].astype(int), Xtr[held], name, fallback)
        phi[held] = dr_pseudo_outcome(W[held], Y[held], mu0, mu1,
                                      e if np.ndim(e) == 0 else np.asarray(e, dtype=float)[held])
    tau_hat = _fit_predict_regressor(Xtr, phi, Xte, name, 0.0)
    out = (tau_hat, np.zeros(len(Xte)))
    return out + (phi,) if return_phi else out


# --------------------------------------------------------------------------- #
# X-learner (secondary estimator, Paper B, 28 Dec 2026)
# --------------------------------------------------------------------------- #
# The X-learner of Kunzel, Sekhon, Bickel and Yu (2019, PNAS 116:4156), scored as
# an extra learner, "x", next to the S-, T- and DR-learners of the same model
# family. Secondary like the DR-learner: never selected for a headline.
#
# Steps, inside one trial's training slice:
#   1. outcome models, one per arm, with the family's CLASSIFIER (the T-learner's):
#      mu1 fitted on the treated, mu0 on the controls (probability of Y = 1);
#   2. imputed effects, each from the OTHER arm's model, so no patient's imputed
#      effect uses a model fitted on that patient:
#        treated  D1 = Y - mu0(x),     controls  D0 = mu1(x) - Y;
#   3. effect models, one per arm, with the family's REGRESSOR (its twin):
#      tau1 fitted on (x, D1) of the treated, tau0 on (x, D0) of the controls;
#   4. tau_hat(x) = g tau0(x) + (1 - g) tau1(x) with g = the propensity, KNOWN = 0.5
#      in the randomised trial (Kunzel's recommended weight), i.e. the average.
# An arm without patients leaves the effect unidentified: tau_hat = 0 (the
# T-learner gives a constant in that case too). Cost per (trial, fold): 2
# classifier fits + 2 regressor fits. Scored like the DR-learner: p1 = tau_hat,
# p0 = 0.
def _fit_predict_x(Xtr, W, Y, Xte, name, e=DR_PROPENSITY):
    """X-learner effect on ``Xte``: returns (tau_hat, zeros) so that p1 - p0 = tau_hat. ``e``: g(x), the
    propensity at the evaluation rows, 0.5 or one value per row of ``Xte`` (Paper B, 31 Dec 2026)."""
    W, Y = np.asarray(W).astype(int), np.asarray(Y).astype(int)
    t, c = W == 1, W == 0
    if not t.any() or not c.any():
        return np.zeros(len(Xte)), np.zeros(len(Xte))
    fallback = float(Y.mean())
    mu1_on_c = _fit_predict_arm(Xtr[t], Y[t], Xtr[c], name, fallback)
    mu0_on_t = _fit_predict_arm(Xtr[c], Y[c], Xtr[t], name, fallback)
    d1 = Y[t] - mu0_on_t
    d0 = mu1_on_c - Y[c]
    tau1 = _fit_predict_regressor(Xtr[t], d1, Xte, name, 0.0)
    tau0 = _fit_predict_regressor(Xtr[c], d0, Xte, name, 0.0)
    return e * tau0 + (1.0 - e) * tau1, np.zeros(len(Xte))


# --------------------------------------------------------------------------- #
# The representation term (Paper B, 28 Dec 2026): Phase 1's rung e, M-e
# --------------------------------------------------------------------------- #
# Per virtual trial, a regressor (TabPFN's, in Paper B) is fitted to the TRUE
# effect tau = 2 y_true - 1 of the trial's training-side images on their
# latents (no outcomes, no allocation) and predicts the evaluation images. It
# estimates E[tau | Z] with its own fitting error, so its squared error is an
# UPPER BOUND on what the representation loses: E[(tau - E[tau|Z])^2] <= MSE(M-e).
# Rows: classifier = the regressor's name, learner "oracle", analysis "bound";
# never selected for a headline. Same training images as the learners (the
# enrolled subset under a redraw), same evaluation images.
# --------------------------------------------------------------------------- #
# Propensity for trials whose allocation depends on lesion location (Paper B, 31 Dec 2026)
# --------------------------------------------------------------------------- #
# Under location bias the DR- and X-learners need the propensity e(x) = P(W = 1 | x) instead of 0.5. Two
# versions, chosen by ``evaluate_representation(propensity=...)``:
#   "estimated": from the latents, per trial: a logistic regression (sklearn's defaults: L2, C = 1, lbfgs,
#       max_iter 1000, as the built-in classifier) of W on the training rows' latents, cross-fitted over
#       PROPENSITY_FOLDS stratified folds (seed PROPENSITY_SEED): each training row's e comes from a model that
#       never saw it (the DR pseudo-outcome); the evaluation rows' e (the X-learner's g(x)) from one fit on
#       every training row;
#   "simulator": the simulator's own, true propensity (``GilesTrial.propensity``), the reference. (Named
#       "simulator", not "true", so that a results file never reads it back as a boolean.)
# Both are clipped to [PROPENSITY_CLIP_LOW, PROPENSITY_CLIP_HIGH] = [0.05, 0.95] before they enter a
# learner (fixed here before any run: the true propensity is exactly 0 or 1 for part of every trial at
# BIAS > 0.5, and 1 / (e (1 - e)) is then capped at 1 / 0.0475, about 21). Each trial also reports how well
# the latents predict the allocation: ``alloc_auc``, the AUC of the cross-fitted (unclipped) estimate against
# W, and ``alloc_auc_true``, the same AUC for the true propensity (what the location itself allows); nan when
# one arm is empty or the propensity is constant. Aggregates only.
PROPENSITY_VERSIONS = ("fixed", "estimated", "simulator")
PROPENSITY_FOLDS = 5
PROPENSITY_SEED = 0
PROPENSITY_CLIP_LOW, PROPENSITY_CLIP_HIGH = 0.05, 0.95


def _auc(score, W) -> float:
    W = np.asarray(W).astype(int)
    score = np.asarray(score, dtype=float)
    if W.min() == W.max() or np.allclose(score, score[0]):
        return float("nan")
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(W, score))


def estimate_propensity(Xtr, W, Xte, n_folds: int = PROPENSITY_FOLDS, seed: int = PROPENSITY_SEED):
    """(cross-fitted e of the training rows, e of the evaluation rows, both UNCLIPPED) from a logistic
    regression of W on the latents; the arm share when an arm has fewer rows than folds."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    W = np.asarray(W).astype(int)
    n1 = int(W.sum())
    if min(n1, len(W) - n1) < n_folds:
        share = float(W.mean()) if len(W) else 0.5
        return np.full(len(W), share), np.full(len(Xte), share)
    e_tr = np.empty(len(W))
    for fit_idx, held in StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(Xtr, W):
        m = LogisticRegression(max_iter=1000).fit(Xtr[fit_idx], W[fit_idx])
        e_tr[held] = m.predict_proba(Xtr[held])[:, 1]
    e_te = LogisticRegression(max_iter=1000).fit(Xtr, W).predict_proba(Xte)[:, 1]
    return e_tr, e_te


def clip_propensity(e) -> np.ndarray:
    return np.clip(np.asarray(e, dtype=float), PROPENSITY_CLIP_LOW, PROPENSITY_CLIP_HIGH)


ORACLE_LEARNER = "oracle"
NON_HEADLINE_LEARNERS = SECONDARY_LEARNERS + (ORACLE_LEARNER,)


def _fit_predict_oracle(Xtr, y_true_tr, Xte, name):
    """M-e on ``Xte``: the regressor ``name`` fitted to the true effects of the
    training images; returns (tau_hat, zeros)."""
    tau_tr = 2.0 * np.asarray(y_true_tr, dtype=float) - 1.0
    return _fit_predict_regressor(Xtr, tau_tr, Xte, name, 0.0), np.zeros(len(Xte))


# --------------------------------------------------------------------------- #
# In-context estimators (Phase 2): scored inside the same replica
# --------------------------------------------------------------------------- #
# name -> fn(Xtr, W, Y, Xte) -> (p1, p0). An in-context estimator takes the
# whole train slice as its context and predicts both potential outcomes of the
# test slice in one call, so it has no one-/two-model learner variant: it is
# scored once per (deficit, fold) with learner "in_context" and competes with
# the classifiers in the headline. Register with ``register_estimator``; the
# PFN wrapper lives in ``neurocausalpfn.pfn.estimator``.
ESTIMATORS: Dict[str, Callable] = {}


def register_estimator(name: str, fn: Callable) -> None:
    if name in BUILTIN_CLASSIFIERS or name in CLASSIFIERS:
        raise ValueError(f"{name!r} is a classifier")
    ESTIMATORS[name] = fn


# --------------------------------------------------------------------------- #
# Evaluation driver
# --------------------------------------------------------------------------- #
def image_folds(n: int, n_folds: int = 10, seed: int = 0):
    """The default folds: KFold over images, shuffled, fixed seed."""
    from sklearn.model_selection import KFold

    return [(tr, te) for tr, te in
            KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(np.arange(n))]


def load_group_table(path: str) -> Dict[str, Tuple[str, int]]:
    """``filename -> (group, rank)`` from a CSV with columns filename, group,
    rank (rank 0 = the group's earliest acquisition)."""
    import csv

    table: Dict[str, Tuple[str, int]] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            table[os.path.basename(r["filename"])] = (str(r["group"]), int(r["rank"]))
    return table


def group_folds(files: Sequence[str], groups: Dict[str, Tuple[str, int]],
                n_folds: int = 10, seed: int = 0, mode: str = "giles",
                allow_missing: bool = False):
    """Group-aware folds over a file listing.

    Only the rank-0 image of each group (its earliest acquisition) is ever
    tested: the rank-0 images are split with the same KFold as image_folds and
    the later acquisitions are added to the training side. Two placements:

    - ``giles``: every later acquisition trains in EVERY fold (the paper's
      protocol; a group may then sit in train through a repeat while its
      earliest image is in test).
    - ``strict``: a later acquisition trains only in the folds where its
      group's earliest image trains, so no group ever straddles the split.

    A group with no rank-0 image is train-only in every fold (both modes).
    Files absent from the table are treated as single-image groups when
    ``allow_missing`` is set, else raise.
    """
    from sklearn.model_selection import KFold

    names = [os.path.basename(f) for f in files]
    missing = [nm for nm in names if nm not in groups]
    if missing and not allow_missing:
        raise KeyError(f"{len(missing)} files missing from the group table, e.g. {missing[:3]}")
    primary, extras_by_group = [], {}
    for i, nm in enumerate(names):
        g, rank = groups.get(nm, (f"__solo__{nm}", 0))
        if rank == 0:
            primary.append((i, g))
        else:
            extras_by_group.setdefault(g, []).append(i)
    seen = {}
    for i, g in primary:
        if g in seen:
            raise ValueError(f"group {g} has two rank-0 images ({names[seen[g]]}, {names[i]})")
        seen[g] = i
    # a group with no rank-0 image is never tested: all its images train in
    # every fold (this is how a table can mark whole groups as train-only,
    # e.g. the paper's multi-acquisition subjects)
    train_only = [i for g, lst in extras_by_group.items() if g not in seen for i in lst]
    prim_idx = np.array([i for i, _ in primary])
    prim_grp = [g for _, g in primary]
    all_extras = [i for lst in extras_by_group.values() for i in lst]
    folds = []
    for tr_p, te_p in KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(prim_idx):
        te = prim_idx[te_p]
        if mode == "giles":
            tr = list(prim_idx[tr_p]) + all_extras
        elif mode == "strict":
            tr = list(prim_idx[tr_p]) + train_only
            for k in tr_p:
                tr += extras_by_group.get(prim_grp[k], [])
        else:
            raise ValueError("mode must be 'giles' or 'strict'")
        folds.append((np.array(sorted(tr)), np.array(sorted(te))))
    return folds


def load_fold_table(path: str) -> Dict[str, Tuple[str, int, int]]:
    """``filename -> (group, rank, fold)`` from the fold table (columns
    filename, group, rank, fold). ``fold`` is the stored test fold of the image
    (0 .. n_folds-1) or -1 for an image that is never tested (it trains in
    every fold). Duplicated file names are an error."""
    import csv

    table: Dict[str, Tuple[str, int, int]] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        need = {"filename", "group", "rank", "fold"}
        if not need <= set(reader.fieldnames or ()):
            raise ValueError(f"{path}: fold table needs columns {sorted(need)}, "
                             f"found {reader.fieldnames}")
        for r in reader:
            name = os.path.basename(r["filename"])
            if name in table:
                raise ValueError(f"{path}: file {name} listed twice")
            table[name] = (str(r["group"]), int(r["rank"]), int(r["fold"]))
    return table


def table_folds(files: Sequence[str], table: Dict[str, Tuple[str, int, int]],
                n_folds: int = 10):
    """Folds read from the fold table, not recomputed.

    Fold K's test side is every listed image whose table ``fold`` equals K.
    Its training side is every other listed image (``fold == -1`` included),
    except images whose group has an image in fold K's test side: a patient
    never straddles the split. Every listed file must be in the table, every
    ``fold`` value must lie in -1 .. n_folds-1, and every fold must test at
    least one image. Indices are sorted, as in :func:`group_folds`, so the
    output plugs into the same callers. Images of the table that are absent
    from the listing are ignored (a listing may be a subset of the table).
    """
    names = [os.path.basename(f) for f in files]
    missing = [nm for nm in names if nm not in table]
    if missing:
        raise KeyError(f"{len(missing)} files missing from the fold table, e.g. {missing[:3]}")
    fold_of = np.array([table[nm][2] for nm in names], dtype=int)
    bad = sorted({int(k) for k in fold_of if k < -1 or k >= n_folds})
    if bad:
        raise ValueError(f"fold table holds fold values {bad} outside -1..{n_folds - 1}")
    grp = [table[nm][0] for nm in names]
    folds = []
    for k in range(n_folds):
        te = np.flatnonzero(fold_of == k)
        if len(te) == 0:
            raise ValueError(f"fold {k} tests no image of the listing")
        te_groups = {grp[i] for i in te}
        tr = np.array([i for i in range(len(names))
                       if fold_of[i] != k and grp[i] not in te_groups], dtype=int)
        folds.append((tr, te))
    return folds


def straddling_groups(files: Sequence[str], groups: Dict[str, Tuple[str, int]], folds) -> int:
    """Number of (fold, group) pairs where a tested image's group also has an
    image on the training side of that fold. Zero under ``strict``; under
    ``giles`` it counts the groups whose earliest image is tested while a
    repeat trains (28 Oct review: the logs now state it). Counts only."""
    names = [os.path.basename(f) for f in files]
    grp = [groups.get(nm, (f"__solo__{nm}", 0))[0] for nm in names]
    n = 0
    for tr, te in folds:
        train_groups = {grp[i] for i in tr}
        n += sum(grp[i] in train_groups for i in te)
    return n


def evaluate_representation(Z: np.ndarray, labels_df, pairs: Dict[int, RoiPair],
                            scenario: Dict, n_folds: int = 10,
                            deficits: Optional[Sequence[int]] = None,
                            classifiers: Sequence[str] = ("logistic_regression", "extra_trees"),
                            learners: Sequence[str] = ("one", "two"),
                            collect_sims: Optional[list] = None,
                            folds: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
                            dr_folds: int = 5, dr_seed: int = 0,
                            collect_preds: Optional[list] = None,
                            redraw: int = 0, redraw_subset: float = 1.0,
                            dr_classifiers: Optional[Sequence[str]] = None,
                            x_classifiers: Optional[Sequence[str]] = None,
                            oracle: Sequence[str] = (),
                            rule: Optional[str] = None, rule_split: str = "",
                            rule_half_cut: float = ROI_THRESH, propensity: str = "fixed"):
    """Score a representation on the Giles scale.

    Z is [n, d], row-aligned with labels_df (one row per lesion file). For
    each deficit (default all 16), each fold and the given scenario, fits the
    classifiers on the train slice and scores PEHE on the test slice. Returns
    a DataFrame of per-(deficit, fold, classifier, learner) results; the
    headline aggregate is the mean over deficits of the best
    classifier x learner cell, as in the paper's Figure 6.

    Z may instead be a callable ``(tr_idx, te_idx) -> (Z_tr, Z_te)`` that is
    invoked once per fold with the file-level indices. This is how the paper
    fits its reductions (NMF/PCA on the train side of each fold only), and it
    is the honest anchor when comparing against published numbers: a fixed Z
    computed from the full cohort leaks the test lesions' anatomy into the
    embedding, which flatters PEHE.

    When ``collect_sims`` is a list, every simulated train slice is appended
    to it as records (filename, deficit, fold, y_true, W, Y, scenario) so the
    raw simulations with outcomes can be exported.

    When ``collect_preds`` is a list, every scored image of every deficit,
    fold, classifier and learner is appended to it as a record (filename,
    deficit, fold, classifier, learner, analysis, y_true, p1, p0, tau_hat =
    p1 - p0), so that any metric of ``score_predictions`` can be recomputed
    later on a subset of the scored images, paired with the full set, without
    refitting. The records change nothing in the returned results.

    ``folds`` overrides the default image-level KFold with an explicit list of
    (train_idx, test_idx) pairs, e.g. from :func:`group_folds`.

    ``learners`` may include ``"dr"``: the secondary DR-learner (see
    ``_fit_predict_dr``: the classifier's probabilities as outcome models, a
    regressor as final stage) for every classifier with a registered regressor,
    cross-fitted over ``dr_folds`` folds seeded with ``dr_seed``. Its rows have
    ``analysis = "secondary"`` and never enter the headline selection. It
    assumes the randomised allocation (propensity 0.5), so it is refused for a
    scenario with allocation bias.

    ``redraw`` and ``redraw_subset`` give the Monte Carlo redraws of the
    design: redraw r > 0 draws every trial's allocation (and, outside the
    scored scenario, its outcomes) from its own seed stream, and
    ``redraw_subset`` < 1 enrols only that fraction of each trial's training
    slice (``redraw_rows``: without replacement, the same patients for every
    representation). Which trials are scored is still decided on the full
    slice, so a redraw scores the same set of trials as the original. The test
    side is never subsampled. Rows then carry ``redraw`` and ``redraw_subset``;
    with the defaults (0 and 1) nothing changes, column for column.

    Paper B (28 Dec 2026), all off by default (then nothing changes, column for
    column):

    - ``learners`` may include ``"x"``: the secondary X-learner (``_fit_predict_x``)
      for every classifier of ``x_classifiers`` (default: every classifier that is
      not an in-context estimator), each needing a registered regressor twin.
    - ``dr_classifiers``: the classifiers that get the DR-learner. None keeps the
      rule above (every classifier with a registered regressor); a list makes it
      explicit, so registering twins for the X-learner never adds DR rows.
    - ``oracle``: regressor names; per trial each is fitted to the true effects
      of the training images and predicts the evaluation images (the
      representation term M-e, ``_fit_predict_oracle``): rows with learner
      ``"oracle"`` and analysis ``"bound"``, never in a headline.

    Paper A's other trial rules (28 Dec 2026), off by default (then nothing
    changes, column for column): ``rule`` names a rule of ``trial_rules``
    (``RULES``). Each network's trial keeps its enrolment, but the enrolled
    lesions' true effect comes from the rule and the training slice's W and Y
    from the rule's common random numbers, indexed by the image's row in
    ``labels_df`` (``trial_rules.RuleTrials``; ``rule_split`` names the split
    in their seed, ``redraw`` selects the stream). ``rule_half_cut`` is the
    cut of the graded coverage rules. Randomised allocation only: TE 1, RE 0,
    BIAS 0. Rows then carry ``rule`` (and ``rule_half_cut``).

    ``propensity`` (Paper B, 31 Dec 2026; default "fixed", then nothing changes, column for column): "estimated"
    or "simulator" gives the DR- and X-learners each trial's propensity instead of 0.5, estimated from the latents
    (cross-fitted) or the simulator's own (see ``estimate_propensity`` and ``GilesTrial.propensity``), clipped
    to [0.05, 0.95]; they are then allowed under allocation bias. Rows carry ``propensity``, ``alloc_auc``,
    ``alloc_auc_true`` and ``share_clipped`` (the share of training rows whose propensity was clipped).
    """
    import pandas as pd

    deficits = list(deficits) if deficits is not None else list(range(1, 17))
    if int(redraw) < 0 or not 0.0 < float(redraw_subset) <= 1.0:
        raise ValueError(f"redraw must be >= 0 and redraw_subset in (0, 1]; "
                         f"got {redraw}, {redraw_subset}")
    redrawn = int(redraw) != 0 or float(redraw_subset) != 1.0
    redraw_cols = ({"redraw": int(redraw), "redraw_subset": float(redraw_subset)}
                   if redrawn else {})
    if propensity not in PROPENSITY_VERSIONS:
        raise ValueError(f"propensity must be one of {PROPENSITY_VERSIONS}, got {propensity!r}")
    if "dr" in learners and float(scenario.get("BIAS", 0.0)) != 0.0 and propensity == "fixed":
        raise ValueError("the DR-learner uses the known propensity 0.5 of a randomised trial; "
                         f"scenario has BIAS = {scenario.get('BIAS')} (use propensity='estimated' or 'simulator')")
    if "x" in learners and float(scenario.get("BIAS", 0.0)) != 0.0 and propensity == "fixed":
        raise ValueError("the X-learner weighs its two effect models by the known propensity 0.5 of a "
                         f"randomised trial; scenario has BIAS = {scenario.get('BIAS')} "
                         "(use propensity='estimated' or 'simulator')")
    x_run = set()
    if "x" in learners:
        x_run = {c for c in (classifiers if x_classifiers is None else x_classifiers)
                 if c not in ESTIMATORS}
        missing = sorted(c for c in x_run if c not in REGRESSORS)
        if missing:
            raise ValueError(f"the X-learner needs a regressor twin for {missing}")
    if dr_classifiers is not None:
        missing = sorted(c for c in dr_classifiers if c not in REGRESSORS)
        if missing:
            raise ValueError(f"the DR-learner needs a regressor twin for {missing}")
    oracle = list(oracle)
    missing = sorted(r for r in oracle if r not in REGRESSORS)
    if missing:
        raise ValueError(f"the representation term needs a registered regressor for {missing}")
    rule_trials, rule_cols = None, {}
    if rule is not None:
        from . import trial_rules as tr_rules
        if (float(scenario.get("TE", 1.0)), float(scenario.get("RE", 0.0)),
                float(scenario.get("BIAS", 0.0))) != (1.0, 0.0, 0.0):
            raise ValueError(f"trial rule {rule!r} draws its own outcomes with randomised allocation; "
                             f"it needs TE 1, RE 0, BIAS 0, got {scenario}")
        rule_trials = tr_rules.RuleTrials(rule, labels_df, rule_split, rule_half_cut, redraw)
        rule_cols = tr_rules.record(rule, rule_half_cut)
    results = []
    n = len(labels_df)
    if folds is None:
        folds = image_folds(n, n_folds)
    # equity on the paper scale: cohort-level volume quartile of every image
    strata_all = (volume_strata(labels_df["vol"], labels_df["vol"])
                  if "vol" in labels_df.columns else None)
    # in-context estimators are the slow part of a scoring job (one forward
    # pass per deficit, fold and arm): report each finished fold so that a
    # job killed at its time limit shows how far it got
    progress = any(c in ESTIMATORS or c in CLASSIFIERS for c in classifiers)
    t_start = time.time()
    for k, (tr_idx, te_idx) in enumerate(folds):
        if progress and k:
            print(f"  fold {k}/{len(folds)} done, {time.time() - t_start:.0f} s elapsed", flush=True)
        df_tr, df_te = labels_df.iloc[tr_idx], labels_df.iloc[te_idx]
        if callable(Z):
            Z_tr_all, Z_te_all = Z(tr_idx, te_idx)
        else:
            Z_tr_all, Z_te_all = Z[tr_idx], Z[te_idx]
        for d in deficits:
            sl_tr = deficit_slice(df_tr.reset_index(drop=True), d)
            sl_te = deficit_slice(df_te.reset_index(drop=True), d)
            if sl_tr is None or sl_te is None or len(sl_tr) < MIN_N or not len(sl_te):
                continue
            keep = None
            if float(redraw_subset) != 1.0:
                keep = redraw_rows(len(sl_tr), redraw_subset, k, d, redraw)
                sl_tr = sl_tr.iloc[keep].reset_index(drop=True)
            # row-align the latents with the slices via the membership masks
            name = DEFICIT_NAMES[d - 1]
            mask_tr = ((df_tr[f"{name}_W0"] == 1) | (df_tr[f"{name}_W1"] == 1)).to_numpy()
            mask_te = ((df_te[f"{name}_W0"] == 1) | (df_te[f"{name}_W1"] == 1)).to_numpy()
            trial = None
            if rule_trials is None:
                trial = GilesTrial(scenario["TE"], scenario["RE"], scenario["BIAS"],
                                   scenario["BIASTYPE"], k, redraw=redraw)
                W, Y = trial.simulate(sl_tr, pairs[d].centroids)
            else:
                rows_tr = np.asarray(tr_idx)[mask_tr]
                rows_te = np.asarray(te_idx)[mask_te]
                if keep is not None:
                    rows_tr = rows_tr[keep]
                y_tr, W, Y, y_te = rule_trials.slices(name, rows_tr, rows_te)
                sl_tr["y_true"], sl_te["y_true"] = y_tr, y_te
            true_ITE = sl_te["y_true"].to_numpy()
            Xtr, Xte = Z_tr_all[mask_tr], Z_te_all[mask_te]
            if keep is not None:
                Xtr = Xtr[keep]
            if collect_sims is not None:
                for fn, yt, w, y in zip(sl_tr["filename"], sl_tr["y_true"], W, Y):
                    collect_sims.append({"filename": fn, "deficit": name, "fold": k,
                                         "y_true": yt, "W": int(w), "Y": int(y), **scenario,
                                         **redraw_cols, **rule_cols})
            strata_te = strata_all[te_idx][mask_te] if strata_all is not None else None
            e_tr, e_te, prop_cols = DR_PROPENSITY, DR_PROPENSITY, {}
            if propensity != "fixed":
                # Paper B (31 Dec 2026): the trial's propensity, estimated from the latents and true
                est_tr, est_te = estimate_propensity(Xtr, W, Xte)
                if trial is not None:
                    true_tr, true_te = trial.propensity(sl_tr, pairs[d].centroids, sl_te)
                else:                                   # a trial rule: randomised 1:1
                    true_tr, true_te = np.full(len(Xtr), 0.5), np.full(len(Xte), 0.5)
                use_tr, use_te = (est_tr, est_te) if propensity == "estimated" else (true_tr, true_te)
                e_tr, e_te = clip_propensity(use_tr), clip_propensity(use_te)
                prop_cols = {"propensity": propensity, "alloc_auc": _auc(est_tr, W),
                             "alloc_auc_true": _auc(true_tr, W),
                             "share_clipped": float(np.mean((use_tr < PROPENSITY_CLIP_LOW)
                                                            | (use_tr > PROPENSITY_CLIP_HIGH)))}

            def _record(cname, learner, p1, p0, analysis):
                row = {"deficit": name, "fold": k, "classifier": cname,
                       "learner": learner, "n_train": len(Xtr), "n_test": len(Xte),
                       "analysis": analysis,
                       **scenario, **redraw_cols, **rule_cols, **prop_cols, **score_predictions(p1, p0, true_ITE),
                       **effect_decomposition(p1, p0, true_ITE)}
                if strata_te is not None:
                    row.update(stratified_pehe_paper(p1, p0, true_ITE, strata_te))
                results.append(row)
                if collect_preds is not None:
                    p1a, p0a = np.asarray(p1, float).ravel(), np.asarray(p0, float).ravel()
                    for fn, yt, a1, a0 in zip(sl_te["filename"], true_ITE, p1a, p0a):
                        collect_preds.append({"filename": fn, "deficit": name, "fold": k,
                                              "classifier": cname, "learner": learner,
                                              "analysis": row["analysis"],
                                              "y_true": float(yt), "p1": float(a1),
                                              "p0": float(a0), "tau_hat": float(a1 - a0)})

            for cname in classifiers:
                in_context = cname in ESTIMATORS
                for learner in (("in_context",) if in_context else learners):
                    if learner == "dr" and (cname not in REGRESSORS if dr_classifiers is None
                                            else cname not in dr_classifiers):
                        continue                    # no final-stage regressor of this family
                    if learner == "x" and cname not in x_run:
                        continue
                    if in_context:
                        p1, p0 = ESTIMATORS[cname](Xtr, W, Y, Xte)
                        p1, p0 = np.asarray(p1, float).ravel(), np.asarray(p0, float).ravel()
                    elif learner == "dr":
                        p1, p0 = (_fit_predict_dr(Xtr, W, Y, Xte, cname, dr_folds, dr_seed) if not prop_cols
                                  else _fit_predict_dr(Xtr, W, Y, Xte, cname, dr_folds, dr_seed, e=e_tr))
                    elif learner == "x":
                        p1, p0 = (_fit_predict_x(Xtr, W, Y, Xte, cname) if not prop_cols
                                  else _fit_predict_x(Xtr, W, Y, Xte, cname, e=e_te))
                    else:
                        fit = _fit_predict_one_model if learner == "one" else _fit_predict_two_model
                        p1, p0 = fit(Xtr, W, Y, Xte, cname)
                    _record(cname, learner, p1, p0,
                            "secondary" if learner in SECONDARY_LEARNERS else "primary")
            for rname in oracle:
                p1, p0 = _fit_predict_oracle(Xtr, sl_tr["y_true"].to_numpy(), Xte, rname)
                _record(rname, ORACLE_LEARNER, p1, p0, "bound")
    return pd.DataFrame(results)


def _deficit_ci(best) -> Dict[str, float]:
    mean = float(best.mean())
    if len(best) > 1:
        se = float(best.std(ddof=1) / np.sqrt(len(best)))
        ci = (mean - 1.96 * se, mean + 1.96 * se)
    else:
        ci = (float("nan"), float("nan"))
    return {"pehe_mean": mean, "ci_low": ci[0], "ci_high": ci[1],
            "n_deficits": int(len(best))}


def primary_rows(results):
    """The rows that may be selected for a headline: every learner except the
    secondary ones and the representation term (results written before the
    DR-learner have none)."""
    if len(results) and "learner" in results.columns:
        return results[~results["learner"].isin(NON_HEADLINE_LEARNERS)]
    return results


def headline_aggregate(results) -> Dict[str, float]:
    """The paper's aggregation (its supplementary tables report one global
    configuration, e.g. "VAE 50 / logistic regression / two-model"): pick the
    single classifier x learner with the lowest PEHE averaged over deficits,
    then report that configuration's mean and 95% CI over deficits.

    Also returns ``pehe_per_deficit_best`` — letting each deficit pick its own
    best cell — as a diagnostic; it is optimistic by selection and must not be
    compared against the published numbers.

    Secondary learners (the DR-learner) are left out: they never compete for
    the headline cell."""
    results = primary_rows(results)
    if len(results) == 0:
        # no deficit reached MIN_N susceptible lesions (small cohorts / smokes)
        return {"pehe_mean": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "n_deficits": 0,
                "classifier": "", "learner": "",
                "pehe_per_deficit_best": float("nan")}
    per = (results.groupby(["deficit", "classifier", "learner"])["pehe"]
           .mean().reset_index())
    overall = per.groupby(["classifier", "learner"])["pehe"].mean()
    cbest, lbest = overall.idxmin()
    fixed = per[(per["classifier"] == cbest) & (per["learner"] == lbest)]
    out = _deficit_ci(fixed.set_index("deficit")["pehe"])
    out["classifier"], out["learner"] = cbest, lbest
    out["pehe_per_deficit_best"] = float(per.groupby("deficit")["pehe"].min().mean())
    return out


def headline_row(results) -> Dict[str, float]:
    """One complete headline entry for a representation: the paper-style
    aggregate plus, for the SAME classifier x learner the PEHE headline picked,
    the companion metrics — balanced accuracy (the paper's other calibration
    anchor), the code-convention pehe-xor, and the Methods-convention
    pehe-paper, which is the externally comparable number."""
    results = primary_rows(results)
    agg = headline_aggregate(results)
    if agg["classifier"]:
        cfg = results[(results["classifier"] == agg["classifier"]) &
                      (results["learner"] == agg["learner"])]
        for col, key in (("prescriptive_balacc", "balacc_mean"),
                         ("pehe_xor", "pehe_xor_mean"),
                         ("pehe_paper", "pehe_paper_mean")):
            if col in cfg.columns:
                agg[key] = float(cfg.groupby("deficit")[col].mean().mean())
        if "pehe_paper" in cfg.columns:
            # 95% CI over deficits of the paper-scale PEHE of the selected cell
            # (Giles's own interval), and the cell the paper scale itself would
            # select: both are reported so that the selection scale is explicit
            ci = _deficit_ci(cfg.groupby("deficit")["pehe_paper"].mean())
            agg["pehe_paper_ci_low"], agg["pehe_paper_ci_high"] = ci["ci_low"], ci["ci_high"]
            per_p = results.groupby(["deficit", "classifier", "learner"])["pehe_paper"].mean().reset_index()
            cb, lb = per_p.groupby(["classifier", "learner"])["pehe_paper"].mean().idxmin()
            sel = per_p[(per_p["classifier"] == cb) & (per_p["learner"] == lb)].set_index("deficit")["pehe_paper"]
            ci2 = _deficit_ci(sel)
            agg["pehe_paper_selected"] = ci2["pehe_mean"]
            agg["pehe_paper_selected_ci_low"], agg["pehe_paper_selected_ci_high"] = ci2["ci_low"], ci2["ci_high"]
            agg["classifier_paper"], agg["learner_paper"] = cb, lb
        # equity by lesion-volume quartile on the paper scale (same estimand,
        # same configuration; folds where a quartile is empty are skipped by
        # the nan-aware means). volume_ratio = worst / best quartile.
        vq_cols = sorted(c for c in cfg.columns if c.startswith("pehe_paper_vq"))
        if vq_cols:
            means = [float(cfg.groupby("deficit")[c].mean().mean()) for c in vq_cols]
            for c, m in zip(vq_cols, means):
                agg[f"{c}_mean"] = m
            finite = [m for m in means if np.isfinite(m)]
            agg["volume_ratio"] = (float(max(finite) / min(finite))
                                   if finite and min(finite) > 0 else float("nan"))
    return agg
