"""E1-bin plus one element: the Phase 1b add-on runs V2, V3, V3b, V4, V5 (and
its arm at NIHSS above 3), V10 and V11 (design document of 8 Dec 2026,
Sections 5, 8.2, 8.3, 9.1; elements in ``phase1b.addons``).

The base is E1-bin exactly as ``train.train_vae.run_vae`` trains it for V1
(registry E13a): the same dataset class, split, loaders, model, optimiser,
beta warm-up, loss terms (squared error + BCE + soft Dice on the map cut at
0.5 + beta KL / N) and checkpoint rule, in the same order of random draws.
With no element the trainer reproduces V1's training bit for bit (a test
checks it), so a twin pair differs only in its element.

The checkpoint rule (approved 11 Dec 2026, ``utils.checkpoint_rule``): the
maps given are split 90 / 10 before training from the recorded seed
``data.inner_seed`` (default: the run's seed), and no image held out under
amendment A5 may be among them; the encoder trains on the 90 %. After every
epoch the run's full objective (base terms at the final beta, plus the added
term with its frozen weight) is computed on the 10 % in eval mode, with the
random draws fixed for the run so every epoch is scored on the same draws;
the element's own training draws are kept (V4 hides the label at random at
its training rate, as its objective does). The exported checkpoint is the
epoch with the lowest inner loss; every epoch is eligible. The split's seed,
sizes and file-list sha1, the per-epoch inner losses and the best epoch go
into every checkpoint and into ``checkpoint_rule_addon.json``;
``keep_every_epoch`` also saves each epoch's state.

The added term's weight follows the 1 : 1 rule of Section 8.2: with
``term_weight = "init"`` it is set, before any update, so that the term's
mean equals the mean of the base's reconstruction terms over the first
``init_batches`` training batches; it is then frozen, logged and stored. A
number freezes it to the value computed in the pilot (the design computes
the weights in the pilot and keeps them for the other folds).

Labels come from a required file (``label_csv``: id plus the element's
columns), never drawn at random; maps without a label get no label term.
Every checkpoint (best and last) carries the commit, the epochs, the label
file's md5, the held-out images (amendment A5, when the caller sets
``held_out``), the element's label state, the term weights and the
checkpoint rule's record; every loss term is logged per epoch, train and
inner split (the history's ``val`` entry is the inner split's).
"""
import os
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, Subset

from ..data.nifti_dataset import LesionMaskDataset
from ..utils.checkpoint_rule import (InnerSelection, dataset_names, fixed_rng, inner_split,
                                     write_inner_files)
from ..utils.logging_utils import get_logger
from ..utils.provenance import checkpoint_provenance, run_provenance
from ..utils.runtime import (autocast_ctx, log_runtime, make_grad_scaler, make_loader,
                             optim_step, resolve_device, use_amp)
from ..utils.seed import set_seed
from ..utils.trained_check import (ParamChangeTracker, assert_export_trained,
                                   check_export_reached)
from ..vae.conv3d_vae import ConvVAE3D
from ..vae.losses import contour_loss, kl_voxel_scale, mse_recon_loss
from .addons import make_element
from .common import write_history
from .labels import image_id, load_label_table

log = get_logger()


def full_config() -> Dict:
    return {
        "seed": 0,
        "out_dir": "outputs/phase1b_addon",
        "run": "E1-bin",
        "label_csv": None,
        "data": {"disconnectome_root": None, "resolution": [96, 112, 96], "val_frac": 0.1},
        # E1-bin as V1 runs it (registry E13a under the 32-epoch budget)
        "vae": {"zdim": 50, "channels": [16, 32, 64, 128, 256], "batch_size": 8, "epochs": 32,
                "lr": 1e-4, "backbone": "resnet", "beta_max": 1.0, "warmup_frac": 0.2,
                "disco_contour": 1.0, "select_after_warmup": True},
        "element": {"kind": "none", "settings": {}},
        "term_weight": "init",
        "init_batches": 10,
        "keep_every_epoch": False,
        "device": "auto",
        "amp": True,
        "num_workers": 4,
    }


class ExtrasView(Dataset):
    """The disconnectome dataset with the element's per-image tensors
    appended; with no extras, the bare map (as E1-bin's loader gives it)."""

    def __init__(self, base, extras: Dict[str, np.ndarray], keys):
        self.base, self.keys = base, tuple(keys)
        self.extras = {k: torch.as_tensor(np.asarray(extras[k])) for k in self.keys}

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x = self.base[i]
        if not self.keys:
            return x
        return (x, *[self.extras[k][i] for k in self.keys])


class AddonModel(nn.Module):
    def __init__(self, vae: ConvVAE3D, element):
        super().__init__()
        self.vae = vae
        self.element = element

    def export_latent(self, x, *enc):
        return self.element.export(self.vae, x, dict(zip(self.element.encode_keys, enc)))

    @torch.no_grad()
    def encode_z(self, x, *enc):
        return self.export_latent(x, *enc)


def _batch(items, keys, device):
    items = list(items) if isinstance(items, (list, tuple)) else [items]
    x = items[0].to(device)
    return x, {k: t.to(device) for k, t in zip(keys, items[1:])}


def _forward(model, x, ex, beta, w_contour, train):
    """Base terms exactly as ``vae.losses.vae_loss_mse_contour``, through
    the element's posterior, decoder and prior."""
    el, vae = model.element, model.vae
    mu, logvar = el.posterior(vae, x, ex, train)
    z = vae.reparameterize(mu, logvar)
    logits = el.decode(vae, z)
    mse = mse_recon_loss(logits, x)
    con = contour_loss(logits, x)
    rec = mse + w_contour * con
    kl = el.kl(mu, logvar, ex)
    total = rec + beta * kl_voxel_scale(x) * kl
    parts = {"mse": float(mse.detach()), "contour": float(con.detach()), "rec": float(rec.detach()),
             "kl": float(kl.detach()), "beta": float(beta)}
    term, tparts = (el.term(vae, x, ex, mu, logvar, z, logits) if el.has_term else (None, {}))
    return total, rec, term, tparts, parts, z


@torch.no_grad()
def initial_term_weight(model, loader, keys, cfg, device) -> Dict:
    """The 1 : 1 rule: the weight that makes the added term's mean equal the
    mean of the base's reconstruction terms at initialisation, over the
    first ``init_batches`` training batches (no update is made; the batch
    statistics and the random state are restored)."""
    was = model.training
    buffers = {k: v.detach().clone() for k, v in model.named_buffers()}
    model.train()
    recs, terms = [], []
    w_contour = float(cfg["vae"].get("disco_contour", 1.0))
    with torch.random.fork_rng(devices=[]):
        for b, items in enumerate(loader):
            if b >= int(cfg["init_batches"]):
                break
            x, ex = _batch(items, keys, device)
            _, rec, term, tparts, _, _ = _forward(model, x, ex, 1.0, w_contour, True)
            n = float(tparts.get("n_term", x.shape[0]))
            recs.append((float(rec), x.shape[0]))
            if n > 0:
                terms.append((float(term), n))
    for k, v in model.named_buffers():
        v.copy_(buffers[k])
    model.train(was)
    if not terms:
        raise RuntimeError("the added term covers no image in the first training batches")
    r = sum(v * n for v, n in recs) / sum(n for _, n in recs)
    t = sum(v * n for v, n in terms) / sum(n for _, n in terms)
    if not np.isfinite(t) or t <= 0:
        raise RuntimeError(f"the added term is {t} at initialisation; the 1 : 1 weight is undefined")
    return {"term_weight": r / t, "rec_init": r, "term_init": t, "batches": len(recs)}


def run_addon(cfg: Dict):
    set_seed(cfg["seed"])
    device = resolve_device(cfg)
    amp = use_amp(cfg, device)
    scaler = make_grad_scaler(amp)
    in_shape = tuple(cfg["data"]["resolution"])
    v = cfg["vae"]
    run = cfg.get("run", "E1-bin")
    workers = int(cfg.get("num_workers", 0))

    base = LesionMaskDataset(root=cfg["data"]["disconnectome_root"], in_shape=in_shape,
                             n_synth=0, seed=cfg["seed"], binarize=False)
    if base.synthetic:
        raise FileNotFoundError(f"no disconnectome maps under {cfg['data']['disconnectome_root']!r}")
    names = dataset_names(base)
    train_idx, val_idx, split_rec = inner_split(names, cfg["data"].get("inner_seed", cfg["seed"]),
                                                cfg["data"].get("val_frac", 0.1), cfg.get("held_out"))

    model = AddonModel(ConvVAE3D(in_channels=1, zdim=v["zdim"], in_shape=in_shape,
                                 channels=tuple(v["channels"]), backbone=v["backbone"]),
                       make_element(cfg["element"]["kind"], cfg["element"].get("settings", {}), run))
    el = model.element
    el.setup(model.vae, in_shape, v["zdim"], tuple(v["channels"]), v["backbone"])
    ids = [image_id(p) for p in base.paths]
    table = load_label_table(cfg.get("label_csv"), list(el.label_columns)) if el.label_columns else {}
    extras = el.extras(ids, table, list(train_idx), base.paths)
    model = model.to(device)
    dataset = ExtrasView(base, extras, el.extra_keys)
    keys = el.extra_keys
    train_loader = make_loader(Subset(dataset, train_idx), v["batch_size"], True, device, workers,
                               drop_single_last=True)      # never a batch of one in training
    val_loader = make_loader(Subset(dataset, val_idx), v["batch_size"], False, device, workers)
    log.info("%s (E1-bin + %s): %d maps, %d train / %d inner (checkpoint rule), resolution %s",
             run, el.name, len(base), len(train_idx), len(val_idx), in_shape)
    log_runtime(f"{run} add-on", device, amp)

    weights: Dict = {}
    if el.has_term:
        tw = cfg.get("term_weight", "init")
        if tw == "init":
            weights = initial_term_weight(model, train_loader, keys, cfg, device)
            log.info("1:1 rule at initialisation over %d batches: reconstruction %.4f, %s %.4f -> w = %.4g (frozen)",
                     weights["batches"], weights["rec_init"], el.name, weights["term_init"], weights["term_weight"])
        else:
            weights = {"term_weight": float(tw), "source": "given (frozen from the pilot)"}
    w = float(weights.get("term_weight", 0.0))

    adv = set(id(p) for p in el.adversary_parameters()) if el.adversarial else set()
    opt = torch.optim.Adam([p for p in model.parameters() if id(p) not in adv], lr=v["lr"])
    opt_adv = torch.optim.Adam(el.adversary_parameters(), lr=el.xi_lr) if el.adversarial else None
    scaler_adv = make_grad_scaler(amp) if el.adversarial else None

    epochs = int(v["epochs"])
    prov = run_provenance(dict(cfg, outcome_csv=cfg.get("label_csv")), epochs)
    prov["element"] = {"kind": el.name, "settings": dict(el.settings), "labels": el.state()}
    prov["term_weights"] = weights
    prov["inner_split"] = split_rec
    tracker = ParamChangeTracker(model)
    enc_keys = el.encode_keys

    def example():
        rows = [int(i) for i in list(val_idx)[:2]]
        items = [dataset[i] for i in rows]
        x = torch.stack([it[0] if isinstance(it, tuple) else it for it in items]).to(device)
        enc = [torch.stack([dataset.extras[k][i] for i in rows]).to(device) for k in enc_keys]
        return (x, *enc)

    ex_inputs = example()
    what = f"the {run} latent (posterior mean)"
    warmup_epochs = max(1, int(v["warmup_frac"] * epochs))
    w_contour = float(v.get("disco_contour", 1.0))
    os.makedirs(cfg["out_dir"], exist_ok=True)
    best_path = os.path.join(cfg["out_dir"], "addon.pt")
    last_path = os.path.join(cfg["out_dir"], "addon_last.pt")
    best_val, best_epoch, history = float("inf"), None, []
    write_inner_files(cfg["out_dir"], "addon", names, val_idx, train_idx)
    selection = InnerSelection(cfg["out_dir"], "addon", split_rec, bool(cfg.get("keep_every_epoch", False)))

    def run_epoch(loader, train, beta, draws=None):
        """``draws``: the element's training-time random draws (V4's hidden
        label); the inner loss keeps them, as they are part of the objective."""
        draws = train if draws is None else draws
        model.train(train)
        sums, n_total, term_sum, term_n = {}, 0, {}, 0.0
        torch.set_grad_enabled(train)
        for items in loader:
            x, ex = _batch(items, keys, device)
            with autocast_ctx(device, amp):
                total, rec, term, tparts, parts, z = _forward(model, x, ex, beta, w_contour, draws)
                if term is not None:
                    total = total + w * term
            if train:
                optim_step(total, opt, scaler)
                if opt_adv is not None:
                    for _ in range(el.xi_steps):
                        with autocast_ctx(device, amp):
                            aloss, aparts = el.adversary_loss(model.vae, x, ex, z.detach())
                        optim_step(aloss, opt_adv, scaler_adv)
                    tparts = dict(tparts, **aparts)
            n = int(x.shape[0])
            parts["total"] = float(total.detach())
            if term is not None:
                parts["term_weighted"] = float((w * term).detach())
            for k, val in parts.items():
                sums[k] = sums.get(k, 0.0) + float(val) * n
            nt = float(tparts.get("n_term", n))
            for k, val in tparts.items():
                if k != "n_term":
                    term_sum[k] = term_sum.get(k, 0.0) + float(val) * nt
            term_n += nt
            n_total += n
        torch.set_grad_enabled(True)
        out = {k: s / max(n_total, 1) for k, s in sums.items()}
        out.update({k: s / term_n for k, s in term_sum.items()} if term_n > 0 else {})
        return out

    for epoch in range(epochs):
        beta = min(1.0, (epoch + 1) / warmup_epochs) * v["beta_max"]
        tr = run_epoch(train_loader, True, beta)
        if epoch == 0:
            check_export_reached(model, ex_inputs, what)
        # the inner loss: the full objective at the final beta, eval mode, the
        # same random draws every epoch, training's random state untouched
        with fixed_rng(selection.rng_seed, device):
            va = run_epoch(val_loader, False, v["beta_max"], draws=True)
        history.append(dict(tr, epoch=epoch + 1, val=va, inner_loss=va["total"], term_weight=w))
        write_history(cfg["out_dir"], "addon", history)
        log.info("epoch %d/%d  beta=%.2f  rec=%.4f  kl=%.3f  train=%.4f  inner=%.4f%s", epoch + 1, epochs,
                 beta, tr["rec"], tr["kl"], tr["total"], va["total"],
                 f"  term={tr.get('term_weighted', 0):.4f}" if el.has_term else "")
        is_best = selection.update(epoch, va["total"])
        ckpt = {"epoch": epoch, "state_dict": model.state_dict(), "cfg": cfg, "best_val": best_val,
                "element": prov["element"], "term_weights": weights,
                "provenance": checkpoint_provenance(prov, epoch + 1),
                "checkpoint_rule": selection.record(),
                "trained_params": sorted(tracker.trained(model))}
        torch.save(ckpt, last_path)
        if selection.keep_every_epoch:
            torch.save(ckpt, selection.epoch_path(epoch))
        if is_best:
            best_val, best_epoch = va["total"], epoch
            ckpt["best_val"] = best_val
            torch.save(ckpt, best_path)
        selection.write()

    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    model.trained_parameter_names = frozenset(ck["trained_params"])
    model.checkpoint_provenance = ck["provenance"]
    model.checkpoint_rule = selection.record()
    log.info("checkpoint rule: best epoch %d of %d (inner loss %.4f on %d maps) at %s",
             best_epoch + 1, epochs, best_val, len(val_idx), best_path)
    assert_export_trained(model, ex_inputs, model.trained_parameter_names, what)
    model.label_table = table
    return model, history
