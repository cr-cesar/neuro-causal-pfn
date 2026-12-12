"""Phase 1b add-on runs (V2, V3, V3b, V4, V5, V5s3, V10, V11a/b): E1-bin plus
one element, on V1's code path (CPU, synthetic maps and labels)."""
import copy
import csv
import os

import numpy as np
import pytest
import torch

nib = pytest.importorskip("nibabel")

from neurocausalpfn.experiments.registry import get_experiment
from neurocausalpfn.phase1b.addons import OpenChoiceError, make_element
from neurocausalpfn.phase1b.train_addon import full_config, run_addon
from tests.phase1b_synth import CHANNELS, SHAPE, write_cohort

SETTINGS = {
    "coords": {},
    "head": {"head_input": "mu", "head_noise": "fixed"},
    "head_learned": {"head_input": "z", "head_noise": "learned"},
    "head_binary": {"head_input": "mu", "binary_above": 20},
    "dlm": {"label_dropout": 0.5, "hidden_label_input": "zero_and_flag", "latent_split": "none",
            "label_likelihood": "gaussian_exp_scale", "validation_label": "hidden"},
    "dlm_halves": {"label_dropout": 0.3, "hidden_label_input": "zero", "latent_split": "halves",
                   "label_likelihood": "squared_error", "validation_label": "visible"},
    "casn": {"nihss_above": 20, "surrogate": "probability", "xi_network": "head_on_features",
             "delta": 0.7, "constraint_form": "hinge", "constraint_weight": 0.1,
             "xi_kl_weight": 0.01, "xi_lr": 1e-5, "xi_steps_per_step": 1},
    "casn_own": {"nihss_above": 20, "surrogate": "logistic", "xi_network": "own_encoder",
                 "delta": 0.7, "constraint_form": "squared_hinge", "constraint_weight": 0.1,
                 "xi_kl_weight": 0.01, "xi_lr": 1e-5, "xi_steps_per_step": 2},
    "ivae": {"prior_hidden": [16, 16], "encoder_reads_u": "features",
             "site_definition": "acquisition_site"},
    "ivae_channels": {"prior_hidden": [8], "encoder_reads_u": "channels",
                      "site_definition": "acquisition_site"},
}


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    root, ids = write_cohort(str(tmp_path_factory.mktemp("addon")), n=14, missing_nihss=(1, 5))
    # site and age for every map (the iVAE needs u everywhere)
    rows = list(csv.DictReader(open(os.path.join(root, "labels.csv"))))
    with open(os.path.join(root, "labels_u.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "nihss", "age", "site"])
        for i, r in enumerate(rows):
            w.writerow([r["id"], r["nihss"], 40 + 3 * i, i % 2])
    # a cut inside the synthetic NIHSS range, so both classes occur
    cut = float(np.median([float(r["nihss"]) for r in rows if r["nihss"]]))
    for key in ("head_binary", "casn", "casn_own"):
        SETTINGS[key]["binary_above" if key == "head_binary" else "nihss_above"] = cut
    return root


def _cfg(root, tmp, kind, settings, label="labels.csv", epochs=2):
    cfg = full_config()
    cfg.update({"seed": 0, "out_dir": str(tmp), "run": f"test-{kind}", "device": "cpu", "amp": False,
                "num_workers": 0, "label_csv": os.path.join(root, label), "init_batches": 3})
    cfg["data"].update({"disconnectome_root": os.path.join(root, "disconnectomes"),
                        "resolution": list(SHAPE), "val_frac": 0.25})
    cfg["vae"].update({"channels": list(CHANNELS), "batch_size": 3, "epochs": epochs, "zdim": 6})
    cfg["element"] = {"kind": kind, "settings": copy.deepcopy(settings)}
    return cfg


def test_no_element_reproduces_v1_bit_for_bit(cohort, tmp_path):
    """The add-on trainer without an element is E1-bin as run_vae trains V1
    (V1 under the Phase 1b checkpoint rule, as the registry pins it)."""
    from neurocausalpfn.train.train_vae import full_config as vae_cfg, run_vae

    v = vae_cfg()
    v.update({"seed": 0, "out_dir": str(tmp_path / "v1"), "representation": "disconnectome",
              "export": False, "device": "cpu", "amp": False, "num_workers": 0,
              "checkpoint_rule": "inner_split"})
    v["data"].update({"root": os.path.join(cohort, "disconnectomes"), "n_synth": 0,
                      "resolution": list(SHAPE), "val_frac": 0.25})
    v["vae"].update({"zdim": 6, "channels": list(CHANNELS), "batch_size": 3, "epochs": 3,
                     "backbone": "resnet", "disco_contour": 1.0, "select_after_warmup": True})
    run_vae(v)
    cfg = _cfg(cohort, tmp_path / "addon", "none", {}, epochs=3)
    run_addon(cfg)
    a = torch.load(tmp_path / "v1" / "vae_disconnectome_last.pt", weights_only=False)["state_dict"]
    b = torch.load(tmp_path / "addon" / "addon_last.pt", weights_only=False)["state_dict"]
    assert set("vae." + k for k in a) == set(b)
    for k, t in a.items():
        assert torch.equal(t, b["vae." + k]), k
    # and the same checkpoint chosen by the same rule
    ra = torch.load(tmp_path / "v1" / "vae_disconnectome.pt", weights_only=False)["checkpoint_rule"]
    rb = torch.load(tmp_path / "addon" / "addon.pt", weights_only=False)["checkpoint_rule"]
    assert ra["inner_split"] == rb["inner_split"] and ra["best_epoch"] == rb["best_epoch"]
    assert ra["inner_losses"] == pytest.approx(rb["inner_losses"], rel=1e-6)


@pytest.mark.parametrize("kind,key,label", [
    ("coords", "coords", "labels.csv"), ("head", "head", "labels.csv"),
    ("head", "head_learned", "labels.csv"), ("head", "head_binary", "labels.csv"),
    ("dlm", "dlm", "labels.csv"), ("dlm", "dlm_halves", "labels.csv"),
    ("casn", "casn", "labels.csv"), ("casn", "casn_own", "labels.csv"),
    ("ivae", "ivae", "labels_u.csv"), ("ivae", "ivae_channels", "labels_u.csv"),
])
def test_each_element_trains_exports_and_records(cohort, tmp_path, kind, key, label):
    cfg = _cfg(cohort, tmp_path, kind, SETTINGS[key], label=label)
    cfg["held_out"] = {"amendment": "A5", "fold": 0, "n": 2, "files": ["a", "b"]}
    model, hist = run_addon(cfg)
    assert len(hist) == 2 and "val" in hist[0] and "rec" in hist[0]
    ck = torch.load(tmp_path / "addon.pt", weights_only=False)
    prov = ck["provenance"]
    assert prov["epochs_planned"] == 2 and "git_commit" in prov
    assert prov["held_out"]["n"] == 2                                        # amendment A5
    # the checkpoint rule: the lowest inner loss, the split recorded and checked
    rule = model.checkpoint_rule
    assert rule["best_epoch"] == int(np.argmin([h["inner_loss"] for h in hist])) + 1 == ck["epoch"] + 1
    assert prov["inner_split"]["held_out_checked"] is True and prov["inner_split"]["seed"] == 0
    el = model.element
    if el.has_term:
        tw = ck["term_weights"]                                              # the 1 : 1 rule
        assert tw["term_weight"] * tw["term_init"] == pytest.approx(tw["rec_init"], rel=1e-6)
        assert "term_weighted" in hist[0]
    else:
        assert ck["term_weights"] == {}
    x = torch.rand(2, 1, *SHAPE)
    enc = [torch.tensor([[1.0, 0.0, 0.3], [0.0, 1.0, -0.2]])] if kind == "ivae" else []
    z = model.encode_z(x, *enc)
    assert z.shape == (2, 6) and torch.isfinite(z).all()


def test_dlm_encodes_without_the_label(cohort, tmp_path):
    """Amendment A6: the exported code never depends on NIHSS."""
    model, _ = run_addon(_cfg(cohort, tmp_path, "dlm", SETTINGS["dlm"]))
    model.eval()
    x = torch.rand(3, 1, *SHAPE)
    a = model.element.export(model.vae, x, {"y": torch.tensor([3.0, -1.0, 0.5]), "m": torch.ones(3)})
    b = model.element.export(model.vae, x, {})
    assert torch.equal(a, b)
    ov = model.element.export_overlap(model.vae, x)
    assert ov.shape == (3,) and torch.isfinite(ov).all()


def test_coverage_head_targets_are_the_trials_counts(cohort, tmp_path):
    """V11: coverage counted on the map cut at > 0.5 over each half, as the
    trials count it; only the training networks' halves are targets."""
    from neurocausalpfn.phase1b.coverage import held_out_networks
    from neurocausalpfn.prior.giles_replica import load_atlas_pairs

    atlas = tmp_path / "atlas"
    rng = np.random.default_rng(0)
    for split in ("receptor", "genetics"):
        d = atlas / "2mm_parcellations" / split
        d.mkdir(parents=True)
        for k in range(1, 17):
            a = np.zeros(SHAPE, dtype=np.int16)
            c = [int(rng.integers(4, s - 8)) for s in SHAPE]
            a[c[0]:c[0] + 4, c[1]:c[1] + 6, c[2]:c[2] + 5] = 1
            a[c[0] + 4:c[0] + 7, c[1]:c[1] + 6, c[2]:c[2] + 5] = 2
            nib.save(nib.Nifti1Image(a, np.eye(4)), str(d / f"{k}_net{k}.nii.gz"))
    nets = {"receptor": [1, 2, 3], "genetics": [4]}
    settings = {"train_networks": nets, "atlas_dir": str(atlas)}
    model, hist = run_addon(_cfg(cohort, tmp_path / "run", "coverage", settings))
    el = model.element
    assert len(el.keys) == 8 and "coverage_head" in hist[0]
    assert held_out_networks(nets)["receptor"] == list(range(4, 17))
    f = sorted(os.listdir(os.path.join(cohort, "disconnectomes")))[3]
    raw = nib.load(os.path.join(cohort, "disconnectomes", f)).get_fdata()
    _, cov = el.targets(torch.from_numpy(raw.astype(np.float32))[None, None])
    pairs = load_atlas_pairs(str(atlas), "receptor")
    for r, key in enumerate(el.keys[:6]):
        split, n, half = key.split(":")
        i = pairs[int(n)].treatments.index(half[1])
        mask = pairs[int(n)].masks[i]
        expect = ((raw > 0.5) * mask).sum() / mask.sum()
        assert float(cov[0, r]) == pytest.approx(expect, abs=1e-6)


def test_open_choices_are_refused(tmp_path):
    """A setting the design leaves to César stops the run instead of being guessed.
    Since 11 Dec 2026 only V11's groups file is open (not drawn yet); any
    other setting set back to None is refused the same way."""
    from neurocausalpfn.vae.conv3d_vae import ConvVAE3D

    def _vae():
        return ConvVAE3D(1, zdim=4, in_shape=SHAPE, channels=tuple(CHANNELS), backbone="resnet")

    for eid in ("V11a", "V11b"):         # the groups are not drawn (no groups file): refused
        p = get_experiment(eid).params
        settings = dict(p["settings"], groups_file=str(tmp_path / "no_groups.json"))
        with pytest.raises(OpenChoiceError):
            make_element(p["element"], settings, eid).setup(_vae(), SHAPE, 4, tuple(CHANNELS), "resnet")
    for eid, key in (("V3", "head_input"), ("V4", "label_dropout"), ("V5", "surrogate"),
                     ("V10", "prior_hidden"), ("V10", "site_definition")):
        p = get_experiment(eid).params
        settings = dict(p["settings"], **{key: None})
        with pytest.raises(OpenChoiceError):
            make_element(p["element"], settings, eid).setup(_vae(), SHAPE, 4, tuple(CHANNELS), "resnet")
    p = get_experiment("V2").params                                          # V2 has none open
    make_element(p["element"], p["settings"], "V2").setup(
        ConvVAE3D(1, zdim=4, in_shape=SHAPE, channels=tuple(CHANNELS), backbone="resnet"),
        SHAPE, 4, tuple(CHANNELS), "resnet")


def test_ivae_needs_u_for_every_map(cohort, tmp_path):
    from neurocausalpfn.data.nifti_dataset import MissingLabelError

    with pytest.raises(MissingLabelError):                 # labels.csv has no site column
        run_addon(_cfg(cohort, tmp_path, "ivae", SETTINGS["ivae"], label="labels.csv"))
