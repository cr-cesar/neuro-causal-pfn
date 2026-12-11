"""The Phase 1b checkpoint rule (approved 11 Dec 2026): the epoch with the
lowest loss on a 10 % inner split of the encoder's own training maps, drawn
with a recorded seed before training, the validation images never used.

CPU only, synthetic tensors and synthetic NIfTI files; no patient data."""
import json
import os

import numpy as np
import pytest
import torch

from neurocausalpfn.utils.checkpoint_rule import (HeldOutInSplitError, InnerSelection, fixed_rng,
                                                  inner_split)

TOY_BEST_EPOCH = 5           # the epoch at which the toy model passes the inner optimum


def toy_run(out_dir, epochs=10, seed=3, noise=0.3):
    """A toy encoder whose inner loss bottoms out at epoch ``TOY_BEST_EPOCH``.

    50 synthetic maps (a scalar x each). The 90 % training part has targets
    1.0 * x, the 10 % inner part 0.5 * x: the training targets carry a bias,
    so a model that keeps fitting them overfits. The weight w starts at 0
    and moves exactly 0.1 per epoch (a sign-gradient step on the training
    loss), so it passes the inner optimum 0.5 at epoch 5 and the inner loss
    rises after it. The objective also draws at random (``noise`` times a
    standard normal draw per map, like a sampled code), so the inner loss is
    computed under ``fixed_rng``: every epoch sees the same draws."""
    names = [f"toy{i:03d}.nii.gz" for i in range(50)]
    g = torch.Generator().manual_seed(0)
    x = 0.5 + torch.rand(50, generator=g)
    tr, inner, rec = inner_split(names, seed)
    y = x.clone()
    y[torch.as_tensor(inner)] = 0.5 * x[torch.as_tensor(inner)]
    tr_t, in_t = torch.as_tensor(tr), torch.as_tensor(inner)
    w = torch.zeros(1, requires_grad=True)
    sel = InnerSelection(str(out_dir), "toy", rec)

    def objective(idx):
        eps = torch.randn(len(idx))                                   # the objective's own draw
        return torch.mean((w * x[idx] - y[idx]) ** 2 + noise * eps)

    for epoch in range(epochs):
        loss = objective(tr_t)
        loss.backward()
        with torch.no_grad():
            w -= 0.1 * torch.sign(w.grad)
            w.grad.zero_()
        with torch.no_grad(), fixed_rng(sel.rng_seed):
            sel.update(epoch, float(objective(in_t)))
    sel.write()
    return sel.record()


def test_toy_rule_picks_the_epoch_where_inner_loss_bottoms_out(tmp_path):
    rec = toy_run(tmp_path)
    losses = rec["inner_losses"]
    assert rec["best_epoch"] == TOY_BEST_EPOCH
    assert int(np.argmin(losses)) + 1 == TOY_BEST_EPOCH
    assert all(a > b for a, b in zip(losses[:4], losses[1:5]))           # falls to epoch 5
    assert all(a < b for a, b in zip(losses[4:-1], losses[5:]))          # then rises
    on_disk = json.load(open(tmp_path / "checkpoint_rule_toy.json"))
    assert on_disk["best_epoch"] == TOY_BEST_EPOCH and on_disk["inner_split"]["seed"] == 3
    assert on_disk["inner_split"]["n_train"] == 45 and on_disk["inner_split"]["n_inner"] == 5


def test_toy_rule_without_fixed_draws_would_compare_unequal_draws(tmp_path):
    """The reason for ``fixed_rng``: the same model scored twice without it
    gets different inner losses; with it, the same loss."""
    w = torch.tensor(0.3)

    def score():
        return float(torch.mean(w + 0.3 * torch.randn(5)))

    assert score() != score()
    with fixed_rng(11):
        a = score()
    with fixed_rng(11):
        b = score()
    assert a == b
    # training's own random stream is untouched by the inner evaluation
    torch.manual_seed(0)
    ref = torch.rand(3)
    torch.manual_seed(0)
    with fixed_rng(11):
        torch.rand(100)
    assert torch.equal(torch.rand(3), ref)


def test_validation_images_never_enter_the_inner_split():
    names = [f"m{i:03d}.nii.gz" for i in range(30)]
    held = {"amendment": "A5", "n": 3, "files": ["v000.nii.gz", "v001.nii.gz", "v002.nii.gz"]}
    tr, inner, rec = inner_split(names, 0, held_out=held)
    parts = {names[i] for i in tr} | {names[i] for i in inner}
    assert not parts & set(held["files"]) and rec["held_out_checked"] is True
    assert sorted(set(tr) | set(inner)) == list(range(30)) and not set(tr) & set(inner)
    # a held-out image among the encoder's maps stops the run (any extension)
    with pytest.raises(HeldOutInSplitError):
        inner_split(names + ["v001.nii.gz"], 0, held_out=held)
    with pytest.raises(HeldOutInSplitError):
        inner_split(names + ["v002.nii"], 0, held_out=held)


def test_the_recorded_seed_reproduces_the_split():
    names = [f"m{i:03d}.nii.gz" for i in range(57)]
    a = inner_split(names, 7)
    b = inner_split(list(names), 7)
    c = inner_split(names, 8)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]
    assert a[2]["inner_files_sha1"] != c[2]["inner_files_sha1"]
    assert a[2]["n_inner"] == 5 and a[2]["n_train"] == 52                 # 10 %, rounded down
    assert a[2]["seed"] == 7


# --------------------------------------------------------------------------- #
# The rule inside a real trainer (V6's, the fastest), on synthetic NIfTI files
# --------------------------------------------------------------------------- #
nib = pytest.importorskip("nibabel")


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    from tests.phase1b_synth import write_cohort

    return write_cohort(str(tmp_path_factory.mktemp("rule")), n=24)


def _predict_cfg(root, out, **kw):
    from neurocausalpfn.phase1b.train_predict import full_config
    from tests.phase1b_synth import CHANNELS, SHAPE

    cfg = full_config()
    cfg.update({"out_dir": out, "label_csv": os.path.join(root, "labels.csv"), "device": "cpu",
                "amp": False, "num_workers": 0, "seed": 0})
    cfg["data"].update({"disconnectome_root": os.path.join(root, "disconnectomes"),
                        "resolution": list(SHAPE)})
    cfg["model"].update({"channels": CHANNELS, "zdim": 6})
    cfg["train"].update({"batch_size": 4, "epochs": 4, "lr": 1e-3})
    cfg.update(kw)
    return cfg


def test_trainer_keeps_the_lowest_inner_epoch_and_records_the_rule(cohort, tmp_path):
    from neurocausalpfn.phase1b.train_predict import run_predict

    root, _ = cohort
    out = str(tmp_path / "a")
    held = {"amendment": "A5", "n": 2, "files": ["elsewhere1.nii.gz", "elsewhere2.nii.gz"]}
    model, hist = run_predict(_predict_cfg(root, out, held_out=held, keep_every_epoch=True))
    best = torch.load(os.path.join(out, "predict.pt"), weights_only=False)
    rule = json.load(open(os.path.join(out, "checkpoint_rule_predict.json")))   # the whole run
    assert rule == model.checkpoint_rule
    inner = [h["val"]["total"] for h in hist]
    assert rule["inner_losses"] == pytest.approx(inner)
    assert rule["best_epoch"] == int(np.argmin(inner)) + 1 == best["epoch"] + 1
    # the best checkpoint carries the record as it stood when it was saved
    assert best["checkpoint_rule"]["inner_losses"] == pytest.approx(inner[:best["epoch"] + 1])
    split = best["provenance"]["inner_split"]
    assert split == rule["inner_split"] and split["seed"] == 0 and split["held_out_checked"] is True
    assert split["n_maps"] == 22 and split["n_inner"] == 2 and split["n_train"] == 20  # 22 labelled maps
    listed = json.load(open(os.path.join(out, "inner_split_predict.json")))
    assert len(listed["inner"]) == 2 and not set(listed["inner"]) & set(listed["train"])
    for e in range(4):                                                      # every epoch kept
        assert os.path.exists(os.path.join(out, f"predict_epoch{e + 1:03d}.pt"))
    state = torch.load(os.path.join(out, f"predict_epoch{rule['best_epoch']:03d}.pt"),
                       weights_only=False)["state_dict"]
    for k, t in model.state_dict().items():                                 # the export is the best epoch
        assert torch.equal(t, state[k]), k
    # same seed, same split
    _, _ = run_predict(_predict_cfg(root, str(tmp_path / "b")))
    again = torch.load(os.path.join(str(tmp_path / "b"), "predict.pt"), weights_only=False)
    assert again["provenance"]["inner_split"]["inner_files_sha1"] == split["inner_files_sha1"]


def test_trainer_refuses_a_validation_image_among_its_maps(cohort, tmp_path):
    from neurocausalpfn.phase1b.train_predict import run_predict

    root, _ = cohort
    one = sorted(os.listdir(os.path.join(root, "disconnectomes")))[3]
    with pytest.raises(HeldOutInSplitError):
        run_predict(_predict_cfg(root, str(tmp_path), held_out={"n": 1, "files": [one]}))


# --------------------------------------------------------------------------- #
# No training batch of one image (batch normalisation), every map still scored
# --------------------------------------------------------------------------- #
def test_training_never_feeds_a_batch_of_one_and_inner_and_encoding_see_every_map(tmp_path):
    """12 maps, 10 % inner = 1 map, 11 training maps at batch 5: the last
    training batch would hold one image. Each Phase 1b trainer trains without
    error (that batch is dropped), the inner pass scores its single map in
    eval mode, and encoding in eval mode sees all 12 maps, batch of one included."""
    from neurocausalpfn.phase1b.train_addon import full_config as addon_cfg, run_addon
    from neurocausalpfn.phase1b.train_predict import run_predict
    from neurocausalpfn.train.train_vae import full_config as vae_cfg, run_vae
    from neurocausalpfn.utils.runtime import make_loader
    from tests.phase1b_synth import CHANNELS, SHAPE, write_cohort

    root, _ = write_cohort(str(tmp_path / "c"), n=12, missing_nihss=())
    dis = os.path.join(root, "disconnectomes")

    # the guard itself: dropped only in training, only when the remainder is 1
    ds = torch.utils.data.TensorDataset(torch.zeros(11, 1))
    assert [len(b[0]) for b in make_loader(ds, 5, True, "cpu", drop_single_last=True)] == [5, 5]
    assert [len(b[0]) for b in make_loader(ds, 5, False, "cpu")] == [5, 5, 1]
    assert len(list(make_loader(torch.utils.data.TensorDataset(torch.zeros(12, 1)), 5, True, "cpu",
                                drop_single_last=True))) == 3

    a = addon_cfg()
    a.update({"seed": 0, "out_dir": str(tmp_path / "addon"), "device": "cpu", "amp": False,
              "num_workers": 0, "run": "test-none"})
    a["data"].update({"disconnectome_root": dis, "resolution": list(SHAPE), "val_frac": 0.1})
    a["vae"].update({"channels": list(CHANNELS), "batch_size": 5, "epochs": 1, "zdim": 6})
    model, hist = run_addon(a)
    split = model.checkpoint_provenance["inner_split"]
    assert split["n_train"] == 11 and split["n_inner"] == 1
    assert np.isfinite(hist[0]["inner_loss"])

    v = vae_cfg()
    v.update({"seed": 0, "out_dir": str(tmp_path / "v1"), "representation": "disconnectome",
              "export": False, "device": "cpu", "amp": False, "num_workers": 0,
              "checkpoint_rule": "inner_split"})
    v["data"].update({"root": dis, "n_synth": 0, "resolution": list(SHAPE), "val_frac": 0.1})
    v["vae"].update({"zdim": 6, "channels": list(CHANNELS), "batch_size": 5, "epochs": 1,
                     "backbone": "resnet", "disco_contour": 1.0})
    vm, vh = run_vae(v)
    assert vm.checkpoint_rule["inner_split"]["n_inner"] == 1 and np.isfinite(vh[0]["inner_loss"])

    p = _predict_cfg(root, str(tmp_path / "v6"))
    p["data"]["val_frac"] = 0.1
    p["train"].update({"batch_size": 5, "epochs": 1})
    pm, _ = run_predict(p)
    assert pm.checkpoint_rule["inner_split"]["n_train"] == 11

    # encoding in eval mode: every map, the last batch of one included
    from neurocausalpfn.data.nifti_dataset import LesionMaskDataset
    full = LesionMaskDataset(root=dis, in_shape=tuple(SHAPE), n_synth=0, seed=0, binarize=False)
    model.eval()
    with torch.no_grad():
        codes = [model.encode_z(x) for x in torch.utils.data.DataLoader(full, batch_size=11)]
    assert [len(c) for c in codes] == [11, 1] and all(torch.isfinite(c).all() for c in codes)
