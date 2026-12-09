"""V9's readout: principal components of the patch codes, fitted per fold.

The masked autoencoder's encoder gives one code per patch (252 patches of
16^3 voxels at 96x112x96, 384 numbers each). Laying them side by side keeps
where each patch is (96,768 numbers per map); a principal-component analysis
fitted on the fold's training side only reduces them to ``n_components``
numbers, applied unchanged to every map (design Section 5.3). The fitted
mean and components are saved next to the fold's encoder, and the
96,768-number codes are not written anywhere.
"""
from typing import Dict

import numpy as np


class PatchPCA:
    def __init__(self, n_components: int = 50, seed: int = 0):
        self.n_components = int(n_components)
        self.seed = int(seed)
        self.mean_ = None
        self.components_ = None
        self.explained_variance_ratio_ = None

    def fit(self, Z_train: np.ndarray) -> "PatchPCA":
        from sklearn.decomposition import PCA

        Z_train = np.asarray(Z_train, dtype=np.float32)
        k = min(self.n_components, Z_train.shape[0] - 1, Z_train.shape[1])
        if k < self.n_components:
            raise ValueError(f"cannot fit {self.n_components} components on {Z_train.shape[0]} "
                             f"training maps of {Z_train.shape[1]} numbers")
        pca = PCA(n_components=self.n_components, svd_solver="randomized", random_state=self.seed)
        pca.fit(Z_train)
        self.mean_ = pca.mean_.astype(np.float32)
        self.components_ = pca.components_.astype(np.float32)
        self.explained_variance_ratio_ = pca.explained_variance_ratio_.astype(np.float32)
        return self

    def transform(self, Z: np.ndarray) -> np.ndarray:
        if self.components_ is None:
            raise RuntimeError("PatchPCA is not fitted")
        return ((np.asarray(Z, dtype=np.float32) - self.mean_) @ self.components_.T).astype(np.float32)

    def save(self, path: str, extra: Dict = None) -> None:
        np.savez(path, mean=self.mean_, components=self.components_,
                 explained_variance_ratio=self.explained_variance_ratio_,
                 n_components=self.n_components, seed=self.seed, **(extra or {}))

    @classmethod
    def load(cls, path: str) -> "PatchPCA":
        with np.load(path) as z:
            out = cls(int(z["n_components"]), int(z["seed"]))
            out.mean_, out.components_ = z["mean"], z["components"]
            out.explained_variance_ratio_ = z["explained_variance_ratio"]
        return out
