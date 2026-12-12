"""V7 and V8: y-aware contrastive learning on NIHSS and age (design Sections
5.2 and 8.3).

V7. Each patient gives two views: its lesion mask, read by a lesion encoder,
and its disconnectome map, read by a disconnectome encoder (Tsai et al.,
2024, for the pairing). Both encoders are E1-bin's (``FlatEncoder``: residual
body, last feature map flattened, so position is kept, 50 outputs). A shared
projection head h (two layers, as in SimCLR, Chen et al., 2020) maps each
50-d code to the contrastive space, where the y-aware loss of
``phase1b.yaware`` (Dufumier et al., 2021) pulls together the views of
patients with similar standardised (NIHSS, age). The views are the maps
themselves: no flip, shift, intensity change or cut-out, so no coverage is
changed (``views = "none"``, the only setting).

V8 = V7 plus a rebuild of the disconnectome from the disconnectome code by
E1-bin's decoder, scored with E1-bin's reconstruction terms (squared error on
the graded map plus BCE and soft Dice on the map cut at 0.5, as
``vae.losses.vae_loss_mse_contour`` without the KL):

  L = L_yaware + w * (MSE + contour)

w follows the 1 : 1 rule of Section 8.2: ``rebuild_weight = "init"`` sets it,
before any update, to (mean y-aware loss) / (mean rebuild loss) over the first
``init_batches`` training batches, so both terms start equal; it is then
frozen, logged and stored. A number freezes it to a value computed in the
pilot (the design computes w in the pilot and keeps it for the other folds).

Both runs: labels from a required file (columns id, nihss, age), training only
on the maps that have both, standardised with the training split; 32 epochs;
the checkpoint chosen by the Phase 1b rule (``utils.checkpoint_rule``): the
epoch with the lowest objective (y-aware term, plus V8's weighted rebuild) on
a 10 % inner split of the maps it trains on, drawn before training from the
recorded seed, scored in eval mode on fixed batches; the exported code
is the disconnectome encoder's 50 outputs (``export_latent``), checked to be
trained; every term logged per epoch.

V6b (amendment A2, approved 11 Dec 2026) is V7's twin with only the objective
changed: the same two encoders (lesion and disconnectome), inputs, labels,
epochs, batch size, optimiser, data path, checkpoint rule and exported code,
but the y-aware loss is replaced by a squared-error regression head g on the
standardised (NIHSS, age) (``loss.objective = "regression"``). g has V7's
projection-head shape (zdim -> zdim, ReLU, then one output per label in place
of V7's projection size) and is shared by both encoders as V7's head is, so
each patient's two codes are scored against its labels (decided 11 Dec 2026):

  L = (1 / 2Bk) sum_i sum_{v in {lesion, disconnectome}} || y_i - g(f_v(x_i^v)) ||^2

The checkpoint kept is the epoch with the lowest L on the inner split.
"""
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Subset

from ..data.nifti_dataset import MissingLabelError
from ..utils.checkpoint_rule import InnerSelection, fixed_rng, inner_split, write_inner_files
from ..utils.logging_utils import get_logger
from ..utils.provenance import run_provenance
from ..utils.runtime import (autocast_ctx, log_runtime, make_grad_scaler, optim_step,
                             resolve_device, use_amp)
from ..utils.seed import set_seed
from ..utils.trained_check import (ParamChangeTracker, assert_export_trained,
                                   check_export_reached)
from ..vae.conv3d_vae import Decoder3D
from ..vae.losses import contour_loss, mse_recon_loss
from .common import (E1BIN_BACKBONE, E1BIN_CHANNELS, BestCheckpoint, FlatEncoder,
                     mean_parts, write_history)
from .data import Phase1bMaps, list_maps, loader, map_names
from .labels import Standardiser, image_id, labelled_ids, load_label_table
from .yaware import yaware_loss

log = get_logger()


def full_config() -> Dict:
    return {
        "seed": 0,
        "out_dir": "outputs/v7_yaware",
        "label_csv": None,                    # required: id,nihss,age
        "label_columns": ["nihss", "age"],
        "data": {"lesion_root": None, "disconnectome_root": None,
                 "resolution": [96, 112, 96], "val_frac": 0.1},
        "model": {"zdim": 50, "channels": list(E1BIN_CHANNELS), "backbone": E1BIN_BACKBONE,
                  "proj_dim": 128, "rebuild": False},
        "loss": {"objective": "yaware",      # "regression" = V6b (amendment A2)
                 "tau": 0.1, "sigma": 1.0, "views": "none",
                 "rebuild_weight": "init", "init_batches": 10},
        "train": {"batch_size": 16, "epochs": 32, "lr": 1e-4},
        "device": "auto",
        "amp": True,
        "num_workers": 4,
    }


OBJECTIVES = ("yaware", "regression")


def objective_of(cfg) -> str:
    obj = cfg["loss"].get("objective", "yaware")
    if obj not in OBJECTIVES:
        raise ValueError(f"loss.objective must be one of {OBJECTIVES}, not {obj!r}")
    return obj


class YAwareModel(nn.Module):
    """V7's network. With ``objective = "regression"`` (V6b) the head keeps
    V7's shape but its last layer has ``n_labels`` outputs (a regression head);
    the encoders are built first and identically, so for one seed V6b and V7
    start from the same encoder weights."""

    def __init__(self, in_shape, zdim=50, channels=E1BIN_CHANNELS, backbone=E1BIN_BACKBONE,
                 proj_dim=128, rebuild=False, objective="yaware", n_labels=2):
        super().__init__()
        self.objective = objective
        self.enc_lesion = FlatEncoder(1, channels, zdim, in_shape, backbone)
        self.enc_disco = FlatEncoder(1, channels, zdim, in_shape, backbone)
        out_dim = n_labels if objective == "regression" else proj_dim
        self.head = nn.Sequential(nn.Linear(zdim, zdim), nn.ReLU(inplace=True), nn.Linear(zdim, out_dim))
        self.dec = Decoder3D(1, channels, zdim, self.enc_disco.feat_shape, in_shape) if rebuild else None

    def forward(self, disco, lesion):
        z_d, z_l = self.enc_disco(disco), self.enc_lesion(lesion)
        logits = self.dec(z_d) if self.dec is not None else None
        return self.head(z_l), self.head(z_d), logits

    def export_latent(self, disco):
        return self.enc_disco(disco)

    @torch.no_grad()
    def encode_z(self, disco):
        return self.enc_disco(disco)


def _labelled(cfg):
    cols = list(cfg["label_columns"])
    table = load_label_table(cfg.get("label_csv"), cols)
    ids = [image_id(p) for p in list_maps(cfg["data"]["disconnectome_root"])]
    keep = labelled_ids(ids, table, cols)
    log.info("y-aware: %d of %d training maps have %s; the other %d are not used",
             len(keep), len(ids), "+".join(cols), len(ids) - len(keep))
    if len(keep) < 4:
        raise MissingLabelError(f"only {len(keep)} training maps have {cols}; cannot train")
    kept = [ids[i] for i in keep]
    raw = np.array([[table[k][c] for c in cols] for k in kept], dtype=np.float64)
    return kept, raw, {"n_maps": len(ids), "n_labelled": len(keep)}


def _terms(model, disco, lesion, y, cfg):
    p_l, p_d, logits = model(disco, lesion)
    if model.objective == "regression":         # V6b: squared error on the standardised labels
        con = torch.mean((torch.cat([p_l, p_d]).float() - torch.cat([y, y]).float()) ** 2)
    else:
        con = yaware_loss(torch.cat([p_l, p_d]), torch.cat([y, y]),
                          sigma=cfg["loss"]["sigma"], tau=cfg["loss"]["tau"])
    if logits is None:
        return con, None, None
    return con, mse_recon_loss(logits.float(), disco), contour_loss(logits.float(), disco)


@torch.no_grad()
def initial_rebuild_weight(model, train_loader, cfg, device) -> Dict:
    """The 1 : 1 rule: the weight that makes the rebuild term equal the y-aware
    term at initialisation, from the mean of each over the first
    ``init_batches`` training batches (no update is made)."""
    was = model.training
    buffers = {k: v.detach().clone() for k, v in model.named_buffers()}   # batch-norm statistics
    model.train()
    with torch.random.fork_rng(devices=[]):
        cons, recs = [], []
        for b, (disco, lesion, y) in enumerate(train_loader):
            if b >= int(cfg["loss"]["init_batches"]):
                break
            disco, lesion, y = disco.to(device), lesion.to(device), y.to(device)
            con, mse, ctr = _terms(model, disco, lesion, y, cfg)
            cons.append(float(con))
            recs.append(float(mse + ctr))
    for k, v in model.named_buffers():
        v.copy_(buffers[k])
    model.train(was)
    c, r = float(np.mean(cons)), float(np.mean(recs))
    return {"rebuild_weight": c / r, "yaware_init": c, "rebuild_init": r, "batches": len(cons)}


def run_yaware(cfg: Dict):
    if cfg["loss"].get("views", "none") != "none":
        raise ValueError("V7/V8 use the maps themselves as views (views = 'none'): every "
                         "Phase 1 augmentation moves the coverages")
    objective = objective_of(cfg)
    if objective == "regression" and bool(cfg["model"].get("rebuild", False)):
        raise ValueError("V6b (objective = 'regression') has no rebuild term: amendment A2 "
                         "twins V7 only")
    set_seed(cfg["seed"])
    device = resolve_device(cfg)
    amp = use_amp(cfg, device)
    scaler = make_grad_scaler(amp)
    in_shape = tuple(cfg["data"]["resolution"])
    ids, raw, counts = _labelled(cfg)
    # the checkpoint rule's inner split, over the maps this encoder trains on
    names = map_names(cfg["data"]["disconnectome_root"], ids)
    tr_idx, va_idx, split_rec = inner_split(names, cfg["data"].get("inner_seed", cfg["seed"]),
                                            cfg["data"].get("val_frac", 0.1), cfg.get("held_out"))
    std = Standardiser.fit(raw[tr_idx], cfg["label_columns"])
    dataset = Phase1bMaps(cfg["data"]["disconnectome_root"], in_shape,
                          lesion_root=cfg["data"]["lesion_root"], ids=ids, labels=std.transform(raw))
    workers = int(cfg.get("num_workers", 0))
    bs = cfg["train"]["batch_size"]
    train_loader = loader(Subset(dataset, tr_idx), bs, True, device, workers)
    val_loader = loader(Subset(dataset, va_idx), bs, False, device, workers)
    m = cfg["model"]
    rebuild = bool(m.get("rebuild", False))
    if objective == "regression":
        name, term, what = "regression", "mse_labels", "V6b regression on NIHSS and age"
    else:
        name, term = ("yaware_rebuild" if rebuild else "yaware"), "yaware"
        what = "V8 y-aware + rebuild" if rebuild else "V7 y-aware"
    log_runtime(what, device, amp)
    model = YAwareModel(in_shape, m["zdim"], m["channels"], m["backbone"], m["proj_dim"], rebuild,
                        objective, len(cfg["label_columns"])).to(device)

    weights = {}
    if rebuild:
        rw = cfg["loss"]["rebuild_weight"]
        if rw == "init":
            weights = initial_rebuild_weight(model, train_loader, cfg, device)
            log.info("1:1 rule at initialisation over %d batches: y-aware %.4f, rebuild %.4f -> w = %.4f (frozen)",
                     weights["batches"], weights["yaware_init"], weights["rebuild_init"], weights["rebuild_weight"])
        else:
            weights = {"rebuild_weight": float(rw), "source": "given (frozen from the pilot)"}
        cfg = dict(cfg, loss=dict(cfg["loss"], rebuild_weight_frozen=weights["rebuild_weight"]))
    w = float(weights.get("rebuild_weight", 0.0))

    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    epochs = int(cfg["train"]["epochs"])
    prov = run_provenance(dict(cfg, outcome_csv=cfg.get("label_csv")), epochs)
    prov["labels"] = dict(counts, standardiser=std.to_dict())
    prov["term_weights"] = weights
    tracker = ParamChangeTracker(model)
    example = (torch.stack([dataset[int(i)][0] for i in va_idx[:2]]).to(device),)
    prov["inner_split"] = split_rec
    write_inner_files(cfg["out_dir"], name, names, va_idx, tr_idx)
    selection = InnerSelection(cfg["out_dir"], name, split_rec, bool(cfg.get("keep_every_epoch", False)))
    keeper = BestCheckpoint(cfg["out_dir"], name, prov, selection)
    history = []

    def run_epoch(loader_, train):
        model.train(train)
        parts, ns = [], []
        with torch.set_grad_enabled(train):
            for disco, lesion, y in loader_:
                disco, lesion, y = disco.to(device), lesion.to(device), y.to(device)
                with autocast_ctx(device, amp):
                    con, mse, ctr = _terms(model, disco, lesion, y, cfg)
                    total = con if mse is None else con + w * (mse + ctr)
                if train:
                    optim_step(total, opt, scaler)
                p = {term: float(con.detach()), "total": float(total.detach())}
                if mse is not None:
                    p.update({"mse": float(mse.detach()), "contour": float(ctr.detach()),
                              "rebuild_weighted": float((w * (mse + ctr)).detach())})
                parts.append(p)
                ns.append(len(disco))
        return mean_parts(parts, ns)

    for epoch in range(epochs):
        tr = run_epoch(train_loader, True)
        if epoch == 0:
            check_export_reached(model, example, f"the {name} disconnectome code")
        with fixed_rng(selection.rng_seed, device):      # the inner loss, same draws every epoch
            va = run_epoch(val_loader, False)
        history.append(dict(tr, epoch=epoch + 1, val=va, rebuild_weight=w))
        write_history(cfg["out_dir"], name, history)
        log.info("epoch %d/%d  train=%.4f (%s %.4f)  val=%.4f", epoch + 1, epochs,
                 tr["total"], term, tr[term], va["total"])
        keeper.update(epoch, va["total"], {"state_dict": model.state_dict(), "cfg": cfg,
                                           "standardiser": std.to_dict(), "counts": counts,
                                           "term_weights": weights}, tracker.trained(model))
    best = keeper.load_best(model, device)
    log.info("best checkpoint: epoch %d (val %.4f) at %s", best["epoch"] + 1, best["val"], keeper.best_path)
    assert_export_trained(model, example, model.trained_parameter_names, f"the {name} disconnectome code")
    return model, history
