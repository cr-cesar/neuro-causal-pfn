"""V6 (P1): labels required and read from the file, training only on the maps
that have NIHSS, train-side standardisation, best-validation checkpoint with
provenance, every exported layer trained (CPU, synthetic files)."""
import json
import os

import numpy as np
import pytest
import torch

pytest.importorskip("nibabel")

from neurocausalpfn.data.nifti_dataset import MissingLabelError
from neurocausalpfn.experiments.registry import get_experiment
from neurocausalpfn.experiments.runner import build_runs
from neurocausalpfn.phase1b.labels import Standardiser, labelled_ids, load_label_table
from neurocausalpfn.phase1b.train_predict import full_config, run_predict
from tests.phase1b_synth import CHANNELS, SHAPE, write_cohort


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    return write_cohort(str(tmp_path_factory.mktemp("v6")))


def _cfg(root, out, **kw):
    cfg = full_config()
    cfg.update({"out_dir": out, "label_csv": os.path.join(root, "labels.csv"), "device": "cpu",
                "amp": False, "num_workers": 0})
    cfg["data"].update({"disconnectome_root": os.path.join(root, "disconnectomes"),
                        "resolution": list(SHAPE), "val_frac": 0.25})
    cfg["model"].update({"channels": CHANNELS, "zdim": 6})
    cfg["train"].update({"batch_size": 4, "epochs": 3, "lr": 1e-3})
    cfg.update(kw)
    return cfg


def test_label_table_reads_named_columns_and_missing_cells(cohort):
    root, ids = cohort
    t = load_label_table(os.path.join(root, "labels.csv"), ["nihss", "age"])
    assert "nihss" not in t["0001"] and "age" in t["0001"]
    assert labelled_ids(ids, t, ["nihss"]) == [i for i in range(14) if i not in (1, 5)]
    assert labelled_ids(ids, t, ["nihss", "age"]) == [i for i in range(14) if i not in (1, 5)]
    with pytest.raises(MissingLabelError):
        load_label_table(os.path.join(root, "labels.csv"), ["mrs"])
    with pytest.raises(MissingLabelError):
        load_label_table(os.path.join(root, "nope.csv"), ["nihss"])
    with pytest.raises(MissingLabelError):
        load_label_table(None, ["nihss"])
    s = Standardiser.fit(np.array([[1.0], [3.0]]), ["nihss"])
    assert np.allclose(s.transform(np.array([[2.0]])), 0.0)


def test_v6_requires_the_label_file(cohort, tmp_path):
    root, _ = cohort
    with pytest.raises(MissingLabelError):
        run_predict(_cfg(root, str(tmp_path), label_csv=None))


def test_v6_trains_on_labelled_maps_and_keeps_the_best_checkpoint(cohort, tmp_path):
    root, _ = cohort
    out = str(tmp_path / "v6")
    model, hist = run_predict(_cfg(root, out))
    ckpt = torch.load(os.path.join(out, "predict.pt"), map_location="cpu", weights_only=False)
    assert ckpt["counts"] == {"n_maps": 14, "n_labelled": 12}
    vals = [h["val"]["total"] for h in hist]
    assert ckpt["epoch"] == int(np.argmin(vals)) and np.isclose(ckpt["val"], min(vals))
    prov = ckpt["provenance"]
    assert prov["epochs_planned"] == 3 and prov["epochs_completed"] == ckpt["epoch"] + 1
    assert "git_commit" in prov and prov["label_files"]["outcome_csv"]["md5"]
    st = ckpt["standardiser"]
    assert st["columns"] == ["nihss"] and st["sd"][0] > 0
    # every exported parameter trained; the head is not on the export path
    assert all(n in model.trained_parameter_names for n, _ in model.enc.named_parameters(prefix="enc"))
    logged = json.load(open(os.path.join(out, "history_predict.json")))
    assert [r["epoch"] for r in logged] == [1, 2, 3]
    assert all("mse_nihss" in r and "mse_nihss" in r["val"] for r in logged)
    z = model.encode_z(torch.zeros(2, 1, *SHAPE))
    assert z.shape == (2, 6)


def test_registry_entry_and_run_spec():
    exp = get_experiment("V6")
    assert exp.entry == "phase1b" and exp.params["kind"] == "predict"
    (spec,) = build_runs(exp, "full", {})
    assert spec.kind == "predict" and spec.meta["epochs"] == 32 and spec.meta["label_columns"] == ["nihss"]
