"""Clinical baseline (secondary analysis of 11 Dec, keep rule amended 12 Dec):
which patients are kept, counts, the three fits on the same patients, the
rule chosen from counts alone, and the table loader.

TabPFN is not needed offline: the fits use ``sk_test``, a small sklearn
random forest registered under the classifier interface. TEST-ONLY: it
stands in for TabPFN here and is never used by the real scoring."""
import numpy as np
import pandas as pd
import pytest

from neurocausalpfn.prior import clinical_baseline as cb
from neurocausalpfn.prior import giles_replica as gr
from tests.test_giles_replica import _fake_pair, _labels

SCEN = dict(gr.HEADLINE_SCENARIOS["ideal"])


@pytest.fixture
def sk_test(monkeypatch):
    """TEST-ONLY stand-in for TabPFN through the replica's classifier interface."""
    from sklearn.ensemble import RandomForestClassifier
    monkeypatch.setattr(gr, "CLASSIFIERS", {})
    gr.register_classifier("sk_test", lambda: RandomForestClassifier(
        n_estimators=60, min_samples_leaf=3, random_state=0))
    return "sk_test"


def _cohort(n=240, seed=0):
    labels = _labels(n, seed)
    sl = gr.deficit_slice(labels, 1)
    # y_true per image (every image of _labels is in the hearing slice)
    by_name = dict(zip(sl["filename"], sl["y_true"]))
    sl_y = labels["filename"].map(by_name).to_numpy(dtype=float)
    rng = np.random.default_rng(seed + 1)
    nihss = 20.0 * sl_y + rng.normal(0, 1, n)          # NIHSS carries the true effect
    age = rng.uniform(40, 90, n)
    sex = rng.integers(0, 2, n).astype(float)
    C = np.stack([nihss, age, sex], axis=1)
    # missing values: 1 in 6 images lack one of the three
    miss = rng.random(n) < 1 / 6
    C[miss, rng.integers(0, 3, int(miss.sum()))] = np.nan
    Z = rng.normal(size=(n, 3))                         # latents carry nothing
    return labels, Z, C, miss


def test_complete_case_counts(sk_test):
    labels, Z, C, miss = _cohort()
    folds = gr.image_folds(len(labels), 5)
    res = cb.evaluate_clinical_baseline(Z, C, labels, {1: _fake_pair()}, SCEN, folds,
                                        deficits=[1], classifier=sk_test, require=cb.CLINICAL_COLUMNS)
    done = res[res["skipped"] == ""]
    assert set(done["features"]) == set(cb.FEATURE_SETS)
    firsts = res.drop_duplicates("fold")
    # evaluation side: every image once over the folds; dropped = the missing ones
    assert firsts["n_enrolled_eval"].sum() == len(labels)
    assert firsts["n_dropped_eval"].sum() == int(miss.sum())
    assert firsts["n_eval"].sum() == len(labels) - int(miss.sum())
    for (tr, te), r in zip(folds, firsts.itertuples()):
        assert r.n_dropped_train == int(miss[tr].sum())
        assert r.n_arm1_train + r.n_arm0_train == r.n_train
        assert r.n_arm1_train_enrolled + r.n_arm0_train_enrolled == r.n_enrolled_train
    t = cb.per_trial(res, "receptor")
    assert t.loc[0, "n_enrolled"] == len(labels) and t.loc[0, "n_dropped"] == int(miss.sum())
    assert t.loc[0, "n_kept_missing_age"] == 0 and t.loc[0, "n_kept_missing_sex"] == 0


def test_three_fits_use_the_same_patients_and_the_primary_trial(sk_test):
    labels, Z, C, miss = _cohort()
    folds = gr.image_folds(len(labels), 5)
    res = cb.evaluate_clinical_baseline(Z, C, labels, {1: _fake_pair()}, SCEN, folds,
                                        deficits=[1], classifier=sk_test, require=cb.CLINICAL_COLUMNS)
    done = res[res["skipped"] == ""]
    per_fold = done.groupby("fold").agg(md5=("subset_md5", "nunique"), n_tr=("n_train", "nunique"),
                                        n_te=("n_eval", "nunique"), k=("features", "size"))
    assert (per_fold["md5"] == 1).all() and (per_fold["n_tr"] == 1).all()
    assert (per_fold["n_te"] == 1).all() and (per_fold["k"] == 3).all()
    assert set(done["d_in"]) == {3, 6}          # latents 3, clinical 3, both 6
    # allocation is the primary scoring's: same per-arm counts on the full slice
    sims = []
    gr.evaluate_representation(Z, labels, {1: _fake_pair()}, SCEN, folds=folds, deficits=[1],
                               classifiers=["logistic_regression"], learners=("one",), collect_sims=sims)
    sims = pd.DataFrame(sims)
    arm1 = sims.groupby("fold")["W"].sum()
    firsts = res.drop_duplicates("fold").set_index("fold")
    assert (firsts["n_arm1_train_enrolled"] == arm1).all()


def test_clinical_carrying_the_effect_beats_noise_latents(sk_test):
    labels, Z, C, _ = _cohort(n=300)
    folds = gr.image_folds(len(labels), 5)
    res = cb.evaluate_clinical_baseline(Z, C, labels, {1: _fake_pair()}, SCEN, folds,
                                        deficits=[1], classifier=sk_test, require=cb.CLINICAL_COLUMNS)
    t = cb.per_trial(res, "receptor")
    assert t.loc[0, "pehe_paper_clinical"] < t.loc[0, "pehe_paper_latents"] - 0.1
    # two splits -> paired comparisons over trials and over split means
    t2 = pd.concat([t, t.assign(split="genetics", pehe_paper_clinical=t["pehe_paper_clinical"] + 0.01)])
    t3 = pd.concat([t2, t2.assign(deficit="language")])
    cmp_ = cb.paired_comparisons(t3)
    assert set(cmp_["over"]) == {"trials", "split_mean"}
    row = cmp_[(cmp_["over"] == "trials") & (cmp_["label_a"] == "latents") & (cmp_["label_b"] == "clinical")].iloc[0]
    assert row["n_deficits"] == 4 and row["diff_mean"] > 0


def test_load_clinical_table_by_filename_and_by_id(tmp_path):
    files = ["lesion0001_60_M.nii.gz", "lesion0002_NA_F.nii.gz", "lesion0003_70_F.nii.gz"]
    p = tmp_path / "clin.csv"
    p.write_text("Filename,NIHSS,Age,Sex\nlesion0001_60_M.nii.gz,4,60,M\n"
                 "lesion0002_NA_F.nii.gz,NA,55,female\n")
    C = cb.load_clinical_table(str(p), files)
    assert C[0].tolist() == [4.0, 60.0, 1.0]
    assert np.isnan(C[1, 0]) and C[1, 2] == 0.0 and np.isnan(C[2]).all()
    assert cb.complete_mask(C).tolist() == [True, False, False]
    q = tmp_path / "clin_id.csv"
    q.write_text("id,nihss,age,sex\n0003,12,70,0\n")
    C2 = cb.load_clinical_table(str(q), files)
    assert C2[2].tolist() == [12.0, 70.0, 0.0] and np.isnan(C2[0]).all()
    with pytest.raises(ValueError):
        bad = tmp_path / "bad.csv"; bad.write_text("id,nihss,age\n1,2,3\n")
        cb.load_clinical_table(str(bad), files)
    with pytest.raises(NotImplementedError):
        cb.CLINICAL_SOURCES["soop"]("x", files)


def test_default_keeps_every_patient_with_nihss_and_passes_missing_as_missing(sk_test):
    labels, Z, C, miss = _cohort()
    folds = gr.image_folds(len(labels), 5)
    no_nihss = ~np.isfinite(C[:, 0])
    # the TEST-ONLY forest takes nan (scikit-learn >= 1.4), as TabPFN-3.5 does
    res = cb.evaluate_clinical_baseline(Z, C, labels, {1: _fake_pair()}, SCEN, folds,
                                        deficits=[1], classifier=sk_test, allow_missing=True)
    t = cb.per_trial(res, "receptor")
    assert t.loc[0, "n_dropped"] == int(no_nihss.sum())
    assert t.loc[0, "n_kept"] == len(labels) - int(no_nihss.sum())
    assert t.loc[0, "n_kept_missing_age"] == int((~np.isfinite(C[:, 1]) & ~no_nihss).sum())
    assert t.loc[0, "n_kept_missing_sex"] == int((~np.isfinite(C[:, 2]) & ~no_nihss).sum())
    done = res[res["skipped"] == ""]
    assert set(done["require"]) == {"nihss"} and set(done["d_in"]) == {3, 6}
    assert (done.groupby("fold")["subset_md5"].nunique() == 1).all()   # latents on the same patients


def test_missing_values_refused_for_an_estimator_that_does_not_take_them(sk_test):
    labels, Z, C, _ = _cohort()
    folds = gr.image_folds(len(labels), 5)
    with pytest.raises(ValueError, match="missing values"):
        cb.evaluate_clinical_baseline(Z, C, labels, {1: _fake_pair()}, SCEN, folds,
                                      deficits=[1], classifier=sk_test)
    with pytest.raises(ValueError, match="NIHSS is required"):
        cb.evaluate_clinical_baseline(Z, C, labels, {1: _fake_pair()}, SCEN, folds,
                                      deficits=[1], classifier=sk_test, require=("age",))
    # the fallback: age required, sex dropped -> latents 3, clinical 2, both 5; no nan reaches the fit
    res = cb.evaluate_clinical_baseline(Z, C, labels, {1: _fake_pair()}, SCEN, folds, deficits=[1],
                                        classifier=sk_test, require=("nihss", "age"), drop=("sex",))
    done = res[res["skipped"] == ""]
    assert set(done["d_in"]) == {3, 2, 5} and set(done["dropped_vars"]) == {"sex"}
    assert cb.NAN_NATIVE == {"tabpfn"}


def test_option_counts_and_rule_from_counts_alone():
    C = np.array([[1, 50, 1], [2, np.nan, 0], [3, 60, np.nan], [np.nan, 70, 1], [4, 80, 0]], float)
    assert cb.option_counts(C) == {"nihss": 4, "nihss+age": 3, "nihss+sex": 3, "nihss+age+sex": 2}
    assert cb.option_counts(C, rows=[0, 1])["nihss+age"] == 1
    assert cb.choose_rule(cb.option_counts(C), nan_native=True)[:2] == (("nihss",), ())
    # 100 with NIHSS; age loses 10 % (kept, <= 20 %); sex then loses 4 % (kept, <= 5 %)
    c = {"nihss": 100, "nihss+age": 90, "nihss+sex": 96, "nihss+age+sex": 86}
    assert cb.choose_rule(c, nan_native=False)[:2] == (("nihss", "age", "sex"), ())
    # sex loses 6 % -> dropped
    c = {"nihss": 100, "nihss+age": 90, "nihss+sex": 94, "nihss+age+sex": 84}
    assert cb.choose_rule(c, nan_native=False)[:2] == (("nihss", "age"), ("sex",))
    # age loses 25 % -> dropped; sex judged without age: 100 -> 97, kept
    c = {"nihss": 100, "nihss+age": 75, "nihss+sex": 97, "nihss+age+sex": 70}
    assert cb.choose_rule(c, nan_native=False)[:2] == (("nihss", "sex"), ("age",))
    # exactly at the limits: kept
    c = {"nihss": 100, "nihss+age": 80, "nihss+sex": 95, "nihss+age+sex": 75}
    assert cb.choose_rule(c, nan_native=False)[:2] == (("nihss", "age", "sex"), ())
