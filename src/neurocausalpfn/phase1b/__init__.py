"""Phase 1b runs that replace E1-bin's objective (design document, 8 Dec 2026,
Sections 5 and 8): V6 (P1, prediction of NIHSS), V7 and V8 (y-aware
contrastive, V8 with a rebuild of the disconnectome). V9 (masked autoencoder)
lives in ``train.train_mae``; V1 is the registry's E13a.

Rules shared by every run here (design Section 8.2):
- E1-bin's backbone (the residual encoder of ``vae.backbones``, last feature
  map flattened, so position is kept) and the disconnectome as input;
- labels read from a real file, required, never drawn at random;
- the best-validation checkpoint, chosen on the run's own objective;
- every parameter the exported latent depends on must have been trained
  (``utils.trained_check``), and every checkpoint records its commit and
  epochs (``utils.provenance``);
- every loss term logged per epoch, for training and validation.
"""
