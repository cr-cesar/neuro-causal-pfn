"""The Phase 1b settings César approved on 11 Dec 2026 ("The 18 settings:
approved"): no add-on run is left with an open setting except V11's groups
file (drawn later) and V6b (its own pull request), and each of V3, V3b, V4,
V5, V5s3 and V10 builds its element from the registry and takes one training
step on tiny synthetic tensors (CPU)."""
import numpy as np
import pytest
import torch

from neurocausalpfn.experiments.registry import REGISTRY, get_experiment
from neurocausalpfn.phase1b.addons import make_element
from neurocausalpfn.phase1b.train_addon import AddonModel, _forward
from neurocausalpfn.vae.conv3d_vae import ConvVAE3D

SHAPE = (24, 28, 24)
CHANNELS = (8, 8, 8, 8, 8)
ZDIM = 6
STILL_OPEN = {("V11a", "groups_file"), ("V11b", "groups_file")}


def _none_settings(value, path=()):
    if value is None:
        yield path
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _none_settings(v, path + (k,))


def test_no_phase1b_setting_is_left_open():
    """Every Phase 1b entry's settings are filled, except V11's groups file
    path and V6b (not yet written)."""
    open_ = []
    for e in REGISTRY:
        if e.arm != "Phase1b" or e.eid.startswith("V6b"):
            continue
        for path in _none_settings(e.params.get("settings", {})):
            if (e.eid, path[0]) not in STILL_OPEN:
                open_.append((e.eid, ".".join(path)))
    assert open_ == []


def test_approved_values():
    """The registry holds the values of the approved list (settings 1 to 16)."""
    s = {eid: get_experiment(eid).params["settings"] for eid in ("V3", "V3b", "V4", "V5", "V5s3", "V10")}
    assert s["V3"] == {"head_input": "mu", "head_noise": "fixed"}                       # 1, 2
    assert s["V3b"] == {"head_input": "mu", "binary_above": 5}                          # 1
    assert s["V4"] == {"label_dropout": 0.5, "hidden_label_input": "zero_and_flag",     # 3-6
                       "latent_split": "none", "label_likelihood": "squared_error"}
    assert "validation_label" not in s["V4"]           # 7: superseded by the checkpoint rule
    for eid, cut in (("V5", 5), ("V5s3", 3)):                                           # 8-13
        assert s[eid] == {"nihss_above": cut, "surrogate": "logistic", "xi_network": "head_on_features",
                          "delta": 0.7, "constraint_form": "hinge", "constraint_weight": 0.1,
                          "xi_kl_weight": 0.01, "xi_lr": 1e-5, "xi_steps_per_step": 1}
    assert s["V10"] == {"prior_hidden": [64, 64, 64], "encoder_reads_u": "features",   # 14-16
                        "site_definition": "acquisition_site"}


def _table(n, rng):
    nihss = [float(v) for v in rng.integers(0, 16, n)]
    nihss[0], nihss[1] = 0.0, 12.0                     # both classes at either cut
    return {f"{i:04d}": {"nihss": nihss[i], "site": float(i % 2), "age": 50.0 + i} for i in range(n)}


@pytest.mark.parametrize("eid", ["V3", "V3b", "V4", "V5", "V5s3", "V10"])
def test_registry_settings_build_and_take_one_step(eid):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    p = get_experiment(eid).params
    el = make_element(p["element"], p["settings"], eid)
    model = AddonModel(ConvVAE3D(in_channels=1, zdim=ZDIM, in_shape=SHAPE, channels=CHANNELS,
                                 backbone="resnet"), el)
    el.setup(model.vae, SHAPE, ZDIM, CHANNELS, "resnet")
    n = 4
    ids = [f"{i:04d}" for i in range(n)]
    extras = el.extras(ids, _table(n, rng), list(range(n)), [])
    ex = {k: torch.as_tensor(np.asarray(extras[k])) for k in el.extra_keys}
    x = torch.rand(n, 1, *SHAPE)

    adv = set(id(q) for q in el.adversary_parameters()) if el.adversarial else set()
    opt = torch.optim.Adam([q for q in model.parameters() if id(q) not in adv], lr=1e-4)
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    model.train()
    total, rec, term, tparts, parts, z = _forward(model, x, ex, 1.0, 1.0, True)
    if term is not None:
        total = total + 1.0 * term
        assert torch.isfinite(term)
    assert torch.isfinite(total)
    opt.zero_grad()
    total.backward()
    opt.step()
    if el.adversarial:                                 # V5: one max step per min step (setting 11)
        assert el.xi_steps == 1
        opt_adv = torch.optim.Adam(el.adversary_parameters(), lr=el.xi_lr)
        aloss, _ = el.adversary_loss(model.vae, x, ex, z.detach())
        assert torch.isfinite(aloss)
        opt_adv.zero_grad()
        aloss.backward()
        opt_adv.step()
    changed = [k for k, v in model.named_parameters() if not torch.equal(v, before[k])]
    assert any(k.startswith("vae.enc") for k in changed)
    enc = [ex[k] for k in el.encode_keys]
    model.eval()
    zx = model.encode_z(x, *enc)
    assert zx.shape == (n, ZDIM) and torch.isfinite(zx).all()
    if eid == "V10":                                   # 14, 15, 16
        hidden = [m.out_features for m in el.prior_net if isinstance(m, torch.nn.Linear)][:-1]
        assert hidden == [64, 64, 64]
        assert model.vae.enc.fc_mu.in_features == model.vae.enc.flat + el.du
        assert el.state()["site_definition"] == "acquisition_site"
    if eid == "V4":                                    # 4, 6: label + "shown" channel; one decoder input
        assert el.hidden_input == "zero_and_flag" and el.zd == ZDIM
