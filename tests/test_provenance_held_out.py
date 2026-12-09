"""Amendment A5: the held-out images reach every checkpoint's provenance."""
import os
import tempfile

import torch

from neurocausalpfn.train.train_vae import prototype_config, run_vae
from neurocausalpfn.utils.provenance import checkpoint_provenance, run_provenance


def test_run_provenance_keeps_held_out_next_to_commit_and_epochs():
    held = {"rule": "validation pseudo-fold 3", "fold": 3, "n": 2, "files": ["a.nii.gz", "b.nii.gz"]}
    prov = checkpoint_provenance(run_provenance({"seed": 0, "held_out": held}, 5), 4)
    assert prov["held_out"] == held and prov["epochs_completed"] == 4 and "git_commit" in prov
    assert "held_out" not in run_provenance({"seed": 0}, 5)


def test_a_trainer_checkpoint_carries_it():
    cfg = prototype_config()
    cfg["data"].update({"resolution": [24, 28, 24], "n_synth": 8, "val_frac": 0.25})
    cfg["vae"].update({"epochs": 1, "batch_size": 2, "channels": [8, 8, 8, 8], "zdim": 4})
    cfg["held_out"] = {"rule": "validation pseudo-fold 0", "fold": 0, "n": 1, "files": ["x.nii.gz"]}
    with tempfile.TemporaryDirectory() as out:
        cfg["out_dir"] = out
        run_vae(cfg)
        for name in ("vae_lesion.pt", "vae_lesion_last.pt"):
            ck = torch.load(os.path.join(out, name), map_location="cpu", weights_only=False)
            assert ck["provenance"]["held_out"]["files"] == ["x.nii.gz"]
