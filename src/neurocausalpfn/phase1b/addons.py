"""The elements the Phase 1b add-on runs add to E1-bin (design document of
8 Dec 2026, Sections 5.1, 5.4, 5.5, 8.2, 8.3, 9.1; amendments A1, A3, A6).

Each run is E1-bin (``vae.conv3d_vae.ConvVAE3D``, its residual backbone, 50
latents, MSE + BCE + soft Dice on the map cut at 0.5, beta * KL) plus one
element. ``phase1b.train_addon`` trains them all on one code path, so twins
differ only in their element:

- ``coords`` (V2): three coordinate channels concatenated to the input map
  (Pombo et al., 2023, Section 3.1; their reference code adds them to the
  input only, as a 3D CoordConv: each channel is the voxel index divided by
  the axis length minus one). No added term.
- ``head`` (V3, P2; V3b, amendment A1): a linear head on the latents that
  predicts the standardised NIHSS (squared error, Section 5.5) or, for V3b,
  NIHSS above 5 (logistic).
- ``dlm`` (V4): the lesion-deficit model of Pombo et al. (2023, Eqs. 7 to 9)
  with NIHSS as the deficit: the encoder reads the label as an extra input
  channel (their reference code), a second decoder gives the substrate maps,
  and NIHSS is modelled from the overlap of the map with them. Amendment A6:
  the label is hidden at random during training, and every image is encoded
  with the label hidden.
- ``casn`` (V5, and the sensitivity arm at NIHSS above 3): the PNS risk of
  CaSN (Yang et al., 2023, Eqs. 4, 5 and 8) on NIHSS above a cut: a linear
  classifier w on the code c, an intervened code c-bar from its own Gaussian
  encoder (parameters xi), the monotonicity and sufficiency terms minimised
  over the encoder and w, and maximised over xi under ||c - c-bar|| > delta.
- ``ivae`` (V10): the iVAE of Khemakhem et al. (2020): a prior p(z | u) whose
  mean and variance come from a network of u (site, one-hot, and the
  standardised age), and an encoder q(z | x, u) that reads u.
- ``coverage`` (V11, amendment A3): a linear head from the latent means to
  the logit of the coverage of the trial halves of a set of networks,
  coverage counted on the map cut exactly as the trials cut it (> 0.5),
  logit clipped at 0.001 and 0.999 (the drafted head).

Every setting the design left open was answered by César on 11 Dec 2026
(the registry holds the approved values); a setting still ``None`` stops
the run: ``need`` refuses to guess (``OpenChoiceError``).
The added term's weight is not set here: ``train_addon`` fixes it by the
1 : 1 rule of Section 8.2.
"""
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.nifti_dataset import MissingLabelError
from ..vae.conv3d_vae import Decoder3D, Encoder3D
from ..vae.losses import kl_diag_gaussian


class OpenChoiceError(ValueError):
    """A setting the design leaves to César has not been set."""


def need(settings: Dict, key: str, run: str):
    value = settings.get(key)
    if value is None:
        raise OpenChoiceError(
            f"{run}: {key!r} is not settled by the design document; it is one of the open "
            f"questions for César in the pull request. Set it in the registry once he answers.")
    return value


def coord_channels(shape, device, dtype=torch.float32) -> torch.Tensor:
    """[3, D, H, W]: each voxel's index along the three axes divided by the
    axis length minus one (Pombo et al.'s ``add_coords``)."""
    axes = [torch.arange(s, device=device, dtype=dtype) / max(int(s) - 1, 1) for s in shape]
    grids = torch.meshgrid(*axes, indexing="ij")
    return torch.stack(list(reversed(grids)))          # x (last axis) first, as theirs


class Element(nn.Module):
    """No element: E1-bin itself. Subclasses override what they change."""

    name = "none"
    label_columns: Tuple[str, ...] = ()
    extra_keys: Tuple[str, ...] = ()          # per-image tensors the training batches carry
    encode_keys: Tuple[str, ...] = ()         # per-image tensors the encoding pass needs
    has_term = False
    adversarial = False

    def __init__(self, settings: Optional[Dict] = None, run: str = "E1-bin"):
        super().__init__()
        self.settings = dict(settings or {})
        self.run = run

    # construction -------------------------------------------------------- #
    def setup(self, vae, in_shape, zdim: int, channels, backbone: str) -> None:
        """Change or extend the model before training (after it is built)."""

    def extras(self, ids: Sequence[str], table: Dict, train_rows: Sequence[int], paths) -> Dict[str, np.ndarray]:
        """Per-image arrays for ``extra_keys``, aligned with ``ids``. Labels
        are fitted (standardised, categorised) on ``train_rows`` only."""
        return {}

    def encoding_extras(self, ids: Sequence[str], table: Dict) -> Dict[str, np.ndarray]:
        return {}

    def state(self) -> Dict:
        """What the checkpoint keeps to rebuild ``extras`` (standardisers...)."""
        return {}

    # the objective --------------------------------------------------------- #
    def posterior(self, vae, x, ex: Dict, train: bool):
        return vae.enc(x)

    def decode(self, vae, z):
        return vae.dec(z)

    def kl(self, mu, logvar, ex: Dict):
        return kl_diag_gaussian(mu, logvar, None)

    def term(self, vae, x, ex: Dict, mu, logvar, z, logits) -> Tuple[Optional[torch.Tensor], Dict]:
        return None, {}

    # the exported code ----------------------------------------------------- #
    def export(self, vae, x, ex: Dict):
        mu, _ = self.posterior(vae, x, ex, False)
        return mu


# --------------------------------------------------------------------------- #
# label helpers
# --------------------------------------------------------------------------- #
def _column(ids, table, col) -> Tuple[np.ndarray, np.ndarray]:
    vals = np.array([table.get(k, {}).get(col, np.nan) for k in ids], dtype=np.float64)
    return vals, np.isfinite(vals)


def _standardise(vals, has, train_rows, what) -> Tuple[np.ndarray, Dict]:
    rows = [i for i in train_rows if has[i]]
    if len(rows) < 2:
        raise MissingLabelError(f"{what}: {len(rows)} training maps have the label; cannot train")
    mean, sd = float(vals[rows].mean()), float(vals[rows].std(ddof=1))
    if sd <= 0:
        raise MissingLabelError(f"{what}: the label has no spread on the training side")
    out = np.where(has, (vals - mean) / sd, 0.0).astype(np.float32)
    return out, {"mean": mean, "sd": sd, "n_labelled_train": len(rows)}


# --------------------------------------------------------------------------- #
# V2: coordinate channels
# --------------------------------------------------------------------------- #
class CoordChannels(Element):
    name = "coords"

    def setup(self, vae, in_shape, zdim, channels, backbone):
        # the same encoder, reading 1 + 3 channels; the decoder still rebuilds
        # the map alone
        vae.enc = Encoder3D(4, channels, zdim, in_shape, backbone=backbone)
        self.register_buffer("coords", coord_channels(in_shape, "cpu"), persistent=False)

    def _input(self, x):
        c = self.coords.to(device=x.device, dtype=x.dtype).unsqueeze(0).expand(x.shape[0], -1, -1, -1, -1)
        return torch.cat([x, c], dim=1)

    def posterior(self, vae, x, ex, train):
        return vae.enc(self._input(x))


# --------------------------------------------------------------------------- #
# V3 (P2) and V3b: a head on the latents
# --------------------------------------------------------------------------- #
class NIHSSHead(Element):
    """V3: (1/|S|) sum_S (y_i - g(f(x_i)))^2 on the standardised NIHSS, over
    the batch's maps that have one (Section 5.5). V3b (``binary_above``):
    the logistic loss of g on 1[NIHSS > cut]."""

    name = "head"
    label_columns = ("nihss",)
    extra_keys = ("y", "m")
    has_term = True

    def setup(self, vae, in_shape, zdim, channels, backbone):
        self.head_input = need(self.settings, "head_input", self.run)          # "mu" or "z"
        if self.head_input not in ("mu", "z"):
            raise ValueError(f"head_input must be 'mu' or 'z', got {self.head_input!r}")
        self.cut = self.settings.get("binary_above")
        if self.cut is None:
            self.noise = need(self.settings, "head_noise", self.run)           # "fixed" or "learned"
            if self.noise not in ("fixed", "learned"):
                raise ValueError(f"head_noise must be 'fixed' or 'learned', got {self.noise!r}")
        else:
            self.noise = None
        self.g = nn.Linear(zdim, 1)
        if self.noise == "learned":
            self.log_sigma = nn.Parameter(torch.zeros(1))
        self._state = {}

    def extras(self, ids, table, train_rows, paths):
        vals, has = _column(ids, table, "nihss")
        if self.cut is None:
            y, std = _standardise(vals, has, train_rows, self.run)
            self._state = {"standardiser": std}
        else:
            y = np.where(has, (vals > float(self.cut)).astype(np.float32), 0.0).astype(np.float32)
            pos = int(sum(1 for i in train_rows if has[i] and vals[i] > float(self.cut)))
            self._state = {"cut": float(self.cut), "positives_train": pos,
                           "n_labelled_train": int(sum(1 for i in train_rows if has[i]))}
            if pos == 0 or pos == self._state["n_labelled_train"]:
                raise MissingLabelError(f"{self.run}: only one class of NIHSS > {self.cut} on the training side")
        return {"y": y, "m": has.astype(np.float32)}

    def state(self):
        return dict(self._state)

    def term(self, vae, x, ex, mu, logvar, z, logits):
        m = ex["m"].float()
        n = m.sum()
        h = (mu if self.head_input == "mu" else z).float()
        pred = self.g(h).squeeze(1)
        y = ex["y"].float()
        if self.cut is not None:
            per = F.binary_cross_entropy_with_logits(pred, y, reduction="none")
        elif self.noise == "learned":
            per = 0.5 * (pred - y) ** 2 * torch.exp(-2 * self.log_sigma) + self.log_sigma
        else:
            per = (pred - y) ** 2
        t = (per * m).sum() / n.clamp(min=1.0)
        return t, {"head": float(t.detach()), "n_term": float(n)}


# --------------------------------------------------------------------------- #
# V4: the deep lesion-deficit model (Pombo et al., 2023), amendment A6
# --------------------------------------------------------------------------- #
class LesionDeficit(Element):
    name = "dlm"
    label_columns = ("nihss",)
    extra_keys = ("y", "m")
    has_term = True

    def setup(self, vae, in_shape, zdim, channels, backbone):
        s, r = self.settings, self.run
        self.p_hide = float(need(s, "label_dropout", r))
        self.hidden_input = need(s, "hidden_label_input", r)       # "zero" or "zero_and_flag"
        self.split = need(s, "latent_split", r)                    # "none" or "halves"
        self.likelihood = need(s, "label_likelihood", r)           # "gaussian_exp_scale" or "squared_error"
        # "validation_label" no longer chooses V4's checkpoint: under the rule of
        # 11 Dec 2026 its inner loss is its training objective, the label hidden
        # at random at rate label_dropout (train_addon passes the training draws
        # to posterior()). The setting is accepted for old configs; it only sets
        # the label of a non-training forward pass, which no selection uses.
        self.val_label = s.get("validation_label") or "hidden"
        if self.hidden_input not in ("zero", "zero_and_flag"):
            raise ValueError(f"hidden_label_input: 'zero' or 'zero_and_flag', got {self.hidden_input!r}")
        if self.split not in ("none", "halves"):
            raise ValueError(f"latent_split: 'none' or 'halves', got {self.split!r}")
        if self.likelihood not in ("gaussian_exp_scale", "squared_error"):
            raise ValueError(f"label_likelihood: 'gaussian_exp_scale' or 'squared_error', got {self.likelihood!r}")
        if self.val_label not in ("visible", "hidden"):
            raise ValueError(f"validation_label: 'visible' or 'hidden', got {self.val_label!r}")
        n_in = 1 + (1 if self.hidden_input == "zero" else 2)
        vae.enc = Encoder3D(n_in, channels, zdim, in_shape, backbone=backbone)
        zd = zdim // 2 if self.split == "halves" else zdim
        if self.split == "halves":
            vae.dec = Decoder3D(1, channels, zdim - zd, vae.enc.feat_shape, in_shape)
        # gamma: the substrate decoder, two channels (mean and scale maps), as theirs
        self.gamma = Decoder3D(2, channels, zd, vae.enc.feat_shape, in_shape)
        self.zd = zd
        self._state = {}

    def extras(self, ids, table, train_rows, paths):
        vals, has = _column(ids, table, "nihss")
        y, std = _standardise(vals, has, train_rows, self.run)
        self._state = {"standardiser": std}
        return {"y": y, "m": has.astype(np.float32)}

    def state(self):
        return dict(self._state)

    def _label_input(self, x, y, shown):
        b = x.shape[0]
        shape = (b, 1) + tuple(x.shape[2:])
        val = (y * shown).view(b, 1, 1, 1, 1).to(x.dtype).expand(shape)
        parts = [x, val]
        if self.hidden_input == "zero_and_flag":
            parts.append(shown.view(b, 1, 1, 1, 1).to(x.dtype).expand(shape))
        return torch.cat(parts, dim=1)

    def _shown(self, ex, train, x):
        m = ex.get("m")
        if m is None:
            return torch.zeros(x.shape[0], device=x.device)
        m = m.float().to(x.device)
        if train:
            keep = (torch.rand(m.shape, device=x.device) >= self.p_hide).float()
            return m * keep
        return m if self.val_label == "visible" else torch.zeros_like(m)

    def posterior(self, vae, x, ex, train):
        shown = self._shown(ex, train, x)
        y = ex.get("y", torch.zeros(x.shape[0], device=x.device)).float().to(x.device)
        return vae.enc(self._label_input(x, y, shown))

    def _parts(self, z):
        if self.split == "halves":
            return z[:, :self.zd], z[:, self.zd:]
        return z, z

    def decode(self, vae, z):
        return vae.dec(self._parts(z)[1])

    def overlap(self, x, z):
        g = self.gamma(self._parts(z)[0])
        # the overlap is a mean over about a million voxels: float32, outside
        # mixed precision. Mean, not sum, as their reference code (the same
        # model as the paper's x^T gamma(z), gamma rescaled by the voxel count)
        with torch.autocast(device_type=x.device.type, enabled=False):
            g, x = g.float(), x.float()
            mean = (x * g[:, 0:1]).flatten(1).mean(1)
            log_scale = (x * g[:, 1:2]).flatten(1).mean(1)
        return mean, log_scale

    def term(self, vae, x, ex, mu, logvar, z, logits):
        m = ex["m"].float()
        n = m.sum()
        mean, log_scale = self.overlap(x.float(), z.float())
        y = ex["y"].float()
        if self.likelihood == "squared_error":
            per = (mean - y) ** 2
        else:
            per = 0.5 * ((y - mean) * torch.exp(-log_scale)) ** 2 + log_scale + 0.5 * math.log(2 * math.pi)
        t = (per * m).sum() / n.clamp(min=1.0)
        return t, {"label_nll": float(t.detach()), "n_term": float(n)}

    def export(self, vae, x, ex):
        # amendment A6: every image is encoded with its label hidden
        zero = torch.zeros(x.shape[0], device=x.device)
        mu, _ = vae.enc(self._label_input(x, zero, zero))
        return mu

    @torch.no_grad()
    def export_overlap(self, vae, x):
        z = self.export(vae, x, {})
        return self.overlap(x.float(), z.float())[0]


# --------------------------------------------------------------------------- #
# V5: the PNS risk of CaSN (Yang et al., 2023)
# --------------------------------------------------------------------------- #
class CaSNRisk(Element):
    """Labels y in {-1, +1} = 1[NIHSS > cut]. With s = w^T c (c ~ q(z | x),
    E1-bin's posterior) and s-bar = w^T c-bar (c-bar ~ N(mu-bar(x), sigma-bar(x)),
    parameters xi):

      SF = E 1[sign(s) != y]          (sufficiency)
      M  = E 1[sign(s) == sign(s-bar)] (monotonicity)

    min over the encoder and w of M + SF (the added term, weighted by the
    1 : 1 rule); max over xi of M + lambda * KL(c-bar) minus a penalty that
    keeps ||c - c-bar|| above delta (Eq. 8). The paper keeps hard indicators;
    the smooth version used for gradients is an open choice (``surrogate``)."""

    name = "casn"
    label_columns = ("nihss",)
    extra_keys = ("y", "m")
    has_term = True
    adversarial = True

    def setup(self, vae, in_shape, zdim, channels, backbone):
        s, r = self.settings, self.run
        self.cut = float(need(s, "nihss_above", r))
        self.surrogate = need(s, "surrogate", r)               # "probability" or "logistic"
        self.xi_net = need(s, "xi_network", r)                 # "own_encoder" or "head_on_features"
        self.delta = float(need(s, "delta", r))
        self.constraint = need(s, "constraint_form", r)        # "hinge" or "squared_hinge"
        self.rho = float(need(s, "constraint_weight", r))
        self.xi_kl = float(need(s, "xi_kl_weight", r))
        self.xi_lr = float(need(s, "xi_lr", r))
        self.xi_steps = int(need(s, "xi_steps_per_step", r))
        if self.surrogate not in ("probability", "logistic"):
            raise ValueError(f"surrogate: 'probability' or 'logistic', got {self.surrogate!r}")
        if self.xi_net not in ("own_encoder", "head_on_features"):
            raise ValueError(f"xi_network: 'own_encoder' or 'head_on_features', got {self.xi_net!r}")
        if self.constraint not in ("hinge", "squared_hinge"):
            raise ValueError(f"constraint_form: 'hinge' or 'squared_hinge', got {self.constraint!r}")
        self.w = nn.Linear(zdim, 1)
        if self.xi_net == "own_encoder":
            self.xi = Encoder3D(1, channels, zdim, in_shape, backbone=backbone)
        else:
            flat = vae.enc.flat
            self.xi_mu, self.xi_logvar = nn.Linear(flat, zdim), nn.Linear(flat, zdim)
        self._state = {}

    def adversary_parameters(self) -> List[nn.Parameter]:
        if self.xi_net == "own_encoder":
            return list(self.xi.parameters())
        return list(self.xi_mu.parameters()) + list(self.xi_logvar.parameters())

    def extras(self, ids, table, train_rows, paths):
        vals, has = _column(ids, table, "nihss")
        pos = int(sum(1 for i in train_rows if has[i] and vals[i] > self.cut))
        n = int(sum(1 for i in train_rows if has[i]))
        if pos == 0 or pos == n:
            raise MissingLabelError(f"{self.run}: only one class of NIHSS > {self.cut:g} on the training side")
        self._state = {"cut": self.cut, "positives_train": pos, "n_labelled_train": n}
        y = np.where(has, np.where(vals > self.cut, 1.0, -1.0), 0.0).astype(np.float32)
        return {"y": y, "m": has.astype(np.float32)}

    def state(self):
        return dict(self._state)

    def _cbar(self, vae, x):
        if self.xi_net == "own_encoder":
            mu, logvar = self.xi(x)
        else:
            h = vae.enc.body(x).flatten(1).detach()
            mu, logvar = self.xi_mu(h), self.xi_logvar(h).clamp(-10.0, 10.0)
        cbar = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return cbar, mu, logvar

    def _risk(self, s, sbar, y, m):
        """Smooth stand-ins for the two indicators of Eq. 8 (``surrogate``):
        ``probability``: each indicator replaced by its probability when
        sign(s) is drawn with P(+) = sigmoid(s); ``logistic``: each replaced
        by the logistic loss of its margin (y s for sufficiency, -s s-bar for
        monotonicity), an upper bound of the 0-1 loss."""
        n = m.sum().clamp(min=1.0)
        if self.surrogate == "probability":
            p, pbar = torch.sigmoid(s), torch.sigmoid(sbar)
            wrong = torch.where(y > 0, 1 - p, p)                       # P(sign(s) != y)
            same = p * pbar + (1 - p) * (1 - pbar)                     # P(sign(s) == sign(s-bar))
        else:
            wrong = F.softplus(-y * s)
            same = F.softplus(s * sbar)
        return (wrong * m).sum() / n, (same * m).sum() / n

    def term(self, vae, x, ex, mu, logvar, z, logits):
        m, y = ex["m"].float(), ex["y"].float()
        with torch.no_grad():
            cbar, _, _ = self._cbar(vae, x)
        s = self.w(z.float()).squeeze(1)
        sbar = self.w(cbar.float()).squeeze(1)
        sf, mono = self._risk(s, sbar, y, m)
        t = mono + sf
        return t, {"pns_sf": float(sf.detach()), "pns_m": float(mono.detach()), "n_term": float(m.sum())}

    def adversary_loss(self, vae, x, ex, z):
        """What xi minimises: -(M + lambda KL(c-bar)) + rho * constraint."""
        m, y = ex["m"].float(), ex["y"].float()
        cbar, mu_b, logvar_b = self._cbar(vae, x)
        s = self.w(z.detach().float()).squeeze(1)
        sbar = self.w(cbar.float()).squeeze(1)
        _, mono = self._risk(s.detach(), sbar, y, m)
        kl = kl_diag_gaussian(mu_b.float(), logvar_b.float(), None)
        gap = self.delta - (z.detach().float() - cbar.float()).norm(dim=1)
        pen = F.relu(gap) if self.constraint == "hinge" else F.relu(gap) ** 2
        loss = -(mono + self.xi_kl * kl) + self.rho * pen.mean()
        return loss, {"xi_m": float(mono.detach()), "xi_kl": float(kl.detach()),
                      "xi_gap_violation": float((gap > 0).float().mean())}


# --------------------------------------------------------------------------- #
# V10: the iVAE (Khemakhem et al., 2020)
# --------------------------------------------------------------------------- #
class IVAEPrior(Element):
    name = "ivae"
    label_columns = ("site", "age")
    extra_keys = ("u",)
    encode_keys = ("u",)

    def setup(self, vae, in_shape, zdim, channels, backbone):
        s, r = self.settings, self.run
        self.hidden = [int(h) for h in need(s, "prior_hidden", r)]
        self.enc_u = need(s, "encoder_reads_u", r)              # "features" or "channels"
        if self.enc_u not in ("features", "channels"):
            raise ValueError(f"encoder_reads_u: 'features' or 'channels', got {self.enc_u!r}")
        # what the label file's site column means (setting 16, 11 Dec 2026): the
        # site where the map was acquired. The code reads the column as given;
        # the setting is checked and recorded so the label file is built to it.
        self.site_definition = need(s, "site_definition", r)
        if self.site_definition != "acquisition_site":
            raise ValueError(f"site_definition: 'acquisition_site', got {self.site_definition!r}")
        self.zdim, self.channels, self.backbone, self.in_shape = zdim, channels, backbone, in_shape
        self._vae = [vae]                                       # built in ``build_u`` once u's size is known
        self._state = {}

    def build_u(self, du: int) -> None:
        vae = self._vae[0]
        layers, d = [], du
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.LeakyReLU(0.2)]
            d = h
        layers.append(nn.Linear(d, 2 * self.zdim))
        self.prior_net = nn.Sequential(*layers)
        if self.enc_u == "channels":
            vae.enc = Encoder3D(1 + du, self.channels, self.zdim, self.in_shape, backbone=self.backbone)
        else:
            flat = vae.enc.flat
            vae.enc.fc_mu = nn.Linear(flat + du, self.zdim)
            vae.enc.fc_logvar = nn.Linear(flat + du, self.zdim)
        self.du = du

    def _u(self, ids, table, fit_rows=None):
        site, has_s = _column(ids, table, "site")
        age, has_a = _column(ids, table, "age")
        bad = [k for k, a, b in zip(ids, has_s, has_a) if not (a and b)]
        if bad:
            raise MissingLabelError(f"{self.run}: {len(bad)} maps have no site or no age; the iVAE "
                                    f"needs u for every map, e.g. {bad[:3]}")
        if fit_rows is not None:
            cats = sorted({float(v) for v in site[list(fit_rows)]})
            a = age[list(fit_rows)]
            self._state = {"site_definition": self.site_definition,
                           "site_categories": cats, "age_mean": float(a.mean()),
                           "age_sd": float(a.std(ddof=1)) or 1.0}
        st = self._state
        unknown = sorted({float(v) for v in site} - set(st["site_categories"]))
        if unknown:
            raise MissingLabelError(f"{self.run}: site codes {unknown} were not on the training side")
        onehot = np.array([[1.0 if float(v) == c else 0.0 for c in st["site_categories"]] for v in site])
        agez = (age - st["age_mean"]) / st["age_sd"]
        return np.column_stack([onehot, agez]).astype(np.float32)

    def extras(self, ids, table, train_rows, paths):
        u = self._u(ids, table, fit_rows=train_rows)
        if not hasattr(self, "prior_net"):
            self.build_u(u.shape[1])
        return {"u": u}

    def encoding_extras(self, ids, table):
        return {"u": self._u(ids, table)}

    def state(self):
        return dict(self._state)

    def posterior(self, vae, x, ex, train):
        u = ex["u"].to(x.dtype)
        if self.enc_u == "channels":
            b = x.shape[0]
            uc = u.view(b, -1, 1, 1, 1).expand((b, u.shape[1]) + tuple(x.shape[2:]))
            return vae.enc(torch.cat([x, uc], dim=1))
        h = torch.cat([vae.enc.body(x).flatten(1), u], dim=1)
        return vae.enc.fc_mu(h), vae.enc.fc_logvar(h).clamp(min=-10.0, max=10.0)

    def prior(self, u):
        out = self.prior_net(u.float())
        return out[:, :self.zdim], out[:, self.zdim:].clamp(min=-10.0, max=10.0)

    def kl(self, mu, logvar, ex):
        pm, plv = self.prior(ex["u"])
        mu, logvar = mu.float(), logvar.float()
        per = 0.5 * (plv - logvar + (logvar.exp() + (mu - pm) ** 2) / plv.exp() - 1.0)
        return per.sum(1).mean()


# --------------------------------------------------------------------------- #
# V11: the coverage head on held-out networks (amendment A3)
# --------------------------------------------------------------------------- #
class CoverageHead(Element):
    """L_E1-bin + w (1/(M R)) sum_i sum_r (h(mu_i)_r - logit(cov_ir))^2 over the
    R halves of the training networks; cov_ir is the share of half r's
    voxels where map i is above 0.5, the trials' own count."""

    name = "coverage"
    has_term = True

    def setup(self, vae, in_shape, zdim, channels, backbone):
        from .coverage import half_masks

        nets = need(self.settings, "train_networks", self.run)
        self.groups_record = None
        if nets == "groups_file":
            nets = self._from_groups_file()
        atlas_dir = self.settings.get("atlas_dir")
        if not atlas_dir:
            raise MissingLabelError(f"{self.run}: needs the trial atlas folder (--atlas-dir)")
        masks, keys = half_masks(atlas_dir, nets, in_shape)
        self.keys = keys
        self.register_buffer("masks", torch.from_numpy(masks), persistent=False)     # [R, N] float
        self.register_buffer("vols", torch.from_numpy(masks.sum(1)), persistent=False)
        self.h = nn.Linear(zdim, len(keys))
        self.eps = 1e-3

    def _from_groups_file(self):
        """The training networks from the drawn groups (``phase1b.v11_groups``);
        refuses while the overlap check and the draw have not been run."""
        from .v11_groups import GroupsError, load_groups, md5_file, resolve_groups_file

        path = need(self.settings, "groups_file", self.run)
        run_key = need(self.settings, "groups_run", self.run)
        path = resolve_groups_file(path)
        if not os.path.isfile(path):
            raise OpenChoiceError(
                f"{self.run}: no groups file at {path}. The groups are drawn after the overlap "
                f"table and the seed are posted: run scripts/phase1b/v11_overlap_check.py, then "
                f"scripts/phase1b/v11_draw_groups.py.")
        groups = load_groups(path)
        if run_key not in groups["train_networks"]:
            raise GroupsError(f"{self.run}: {path} has no groups for {run_key}")
        self.groups_record = {"file": os.path.basename(path), "md5": md5_file(path),
                              "seed": groups["seed"], "table_md5": groups.get("table_md5"),
                              "run": run_key, "train_networks": groups["train_networks"][run_key],
                              "excluded": groups.get("excluded", {}).get(run_key)}
        return groups["train_networks"][run_key]

    def state(self):
        out = {"halves": list(self.keys), "logit_clip": self.eps}
        if getattr(self, "groups_record", None):
            out["groups"] = self.groups_record
        return out

    def targets(self, x):
        # counts in float32 outside mixed precision (a half can hold more
        # voxels than float16 counts exactly)
        with torch.autocast(device_type=x.device.type, enabled=False):
            hit = (x.float() > 0.5).flatten(1).float()
            cov = hit @ self.masks.t() / self.vols
        c = cov.clamp(self.eps, 1 - self.eps)
        return torch.log(c / (1 - c)), cov

    def term(self, vae, x, ex, mu, logvar, z, logits):
        tgt, cov = self.targets(x)
        t = ((self.h(mu.float()) - tgt) ** 2).mean()
        return t, {"coverage_head": float(t.detach()), "mean_coverage": float(cov.mean()), "n_term": float(x.shape[0])}


ELEMENTS = {"none": Element, "coords": CoordChannels, "head": NIHSSHead, "dlm": LesionDeficit,
            "casn": CaSNRisk, "ivae": IVAEPrior, "coverage": CoverageHead}


def make_element(kind: str, settings: Dict, run: str) -> Element:
    if kind not in ELEMENTS:
        raise ValueError(f"unknown add-on element {kind!r} (known: {sorted(ELEMENTS)})")
    return ELEMENTS[kind](settings, run)
