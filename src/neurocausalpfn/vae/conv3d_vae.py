"""Stage 1 3D convolutional variational autoencoder.

The encoder is a stack of stride-2 convolutions; the decoder mirrors it with
transposed convolutions. To ensure that the output has exactly the shape of the
input at any resolution (the padded MNI grid in full mode, or a reduced grid in
prototype mode) the decoder ends with a trilinear interpolation to the target
shape before the logits layer.
"""
from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import build_encoder_backbone
from .daft import DAFT


def _deconv_block(c_in: int, c_out: int, last: bool = False) -> nn.Sequential:
    layers = [nn.ConvTranspose3d(c_in, c_out, kernel_size=4, stride=2, padding=1)]
    if not last:
        layers += [nn.BatchNorm3d(c_out), nn.SiLU()]
    return nn.Sequential(*layers)


class Encoder3D(nn.Module):
    def __init__(self, in_channels: int = 1,
                 channels: Sequence[int] = (16, 32, 64, 128, 256),
                 zdim: int = 50, in_shape: Tuple[int, int, int] = (96, 112, 96),
                 use_daft: bool = False, n_clinical: int = 0, backbone: str = "cnn"):
        super().__init__()
        self.body = build_encoder_backbone(backbone, in_channels, channels)
        # shape probe in eval mode so the dummy pass does not pollute the
        # batch-norm running statistics
        self.body.eval()
        with torch.no_grad():
            feat = self.body(torch.zeros(1, in_channels, *in_shape))
        self.body.train()
        self.feat_shape = tuple(int(s) for s in feat.shape[1:])  # (C, d, h, w)
        flat = 1
        for s in self.feat_shape:
            flat *= s
        self.flat = flat
        self.use_daft = use_daft
        # Clinical conditioning (E8): modulate the final feature map with the
        # clinical vector before pooling to the latent. Optional and off by default.
        self.daft = DAFT(self.feat_shape[0], n_clinical) if use_daft else None
        self.fc_mu = nn.Linear(flat, zdim)
        self.fc_logvar = nn.Linear(flat, zdim)

    def forward(self, x: torch.Tensor, clinical: torch.Tensor = None):
        f = self.body(x)
        if self.use_daft and clinical is not None:
            f = self.daft(f, clinical)
        h = f.flatten(1)
        # The clamp is inert for healthy posteriors (their logvar stays well
        # inside [-10, 10]) but stops the divergence loop seen on the deep
        # backbones: unbounded logvar -> exp overflow (fp16 first) -> KL ~1e17
        # -> NaN loss. exp(10) ~ 2e4 still allows an essentially flat posterior.
        return self.fc_mu(h), self.fc_logvar(h).clamp(min=-10.0, max=10.0)


class Decoder3D(nn.Module):
    def __init__(self, out_channels: int = 1,
                 channels: Sequence[int] = (16, 32, 64, 128, 256),
                 zdim: int = 50, feat_shape: Tuple[int, int, int, int] = (256, 3, 4, 3),
                 out_shape: Tuple[int, int, int] = (96, 112, 96)):
        super().__init__()
        self.feat_shape = tuple(feat_shape)
        self.out_shape = tuple(out_shape)
        flat = 1
        for s in self.feat_shape:
            flat *= s
        self.fc = nn.Linear(zdim, flat)
        rev = tuple(reversed(channels))            # e.g. (256, 128, 64, 32, 16)
        targets = rev[1:] + (out_channels,)        # (128, 64, 32, 16, out_channels)
        blocks = []
        c_prev = self.feat_shape[0]
        for i, c_out in enumerate(targets):
            blocks.append(_deconv_block(c_prev, c_out, last=(i == len(targets) - 1)))
            c_prev = c_out
        self.body = nn.Sequential(*blocks)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(-1, *self.feat_shape)
        h = self.body(h)
        h = F.interpolate(h, size=self.out_shape, mode="trilinear", align_corners=False)
        return h  # per-voxel logits


class ConvVAE3D(nn.Module):
    def __init__(self, in_channels: int = 1,
                 channels: Sequence[int] = (16, 32, 64, 128, 256),
                 zdim: int = 50, in_shape: Tuple[int, int, int] = (96, 112, 96),
                 use_daft: bool = False, n_clinical: int = 0, use_ard: bool = False,
                 backbone: str = "cnn"):
        super().__init__()
        self.enc = Encoder3D(in_channels, channels, zdim, in_shape,
                             use_daft=use_daft, n_clinical=n_clinical, backbone=backbone)
        self.dec = Decoder3D(in_channels, channels, zdim, self.enc.feat_shape, in_shape)
        self.zdim = zdim
        self.use_daft = use_daft
        self.use_ard = use_ard
        self.backbone = backbone
        # ARD (E5): per-dimension prior variance, updated in closed form from the
        # encoded second moments during training. A non-buffer when ARD is off.
        if use_ard:
            self.register_buffer("ard_prior_var", torch.ones(zdim))

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, x: torch.Tensor, clinical: torch.Tensor = None):
        mu, logvar = self.enc(x, clinical)
        z = self.reparameterize(mu, logvar)
        logits = self.dec(z)
        return logits, mu, logvar, z

    def export_latent(self, x: torch.Tensor, clinical: torch.Tensor = None) -> torch.Tensor:
        """The exported code with gradients kept, so the export path can be
        checked (utils.trained_check). ``encode_mean`` is the no-grad export."""
        mu, _ = self.enc(x, clinical)
        return mu

    @torch.no_grad()
    def encode_mean(self, x: torch.Tensor, clinical: torch.Tensor = None) -> torch.Tensor:
        """Deterministic code (the posterior mean), used when exporting. The
        clinical vector is only used when the encoder was built with DAFT."""
        return self.export_latent(x, clinical)
