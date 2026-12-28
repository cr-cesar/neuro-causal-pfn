"""Toy-prior controls (18 Dec 2026): train the final model's recipe on the toy
prior with an exact answer (prior/toy_exact.py). No patient data, no atlas, no
cache: every covariate is simulated, so this runs on any machine.

The recipe is the final model's (scripts/audit_20261028/g4c_launch.sh with
OBJECTIVE=new, as final1m_launch.sh passes it at 69250c3): linear 256 x 6,
256 bins on [-0.05, 1.05], both arms plus 0.5 x the squared error of the
effect, batch 4, contexts 256 to 3,000, 64 queries, AdamW 2e-4 constant,
250,000 updates (one million simulated trials). Precision is float32 with TF32
off, as job J ran (cross-card rule of 29 Nov).

  python scripts/toy_prior/train_toy.py --out OUT --d 50 --curriculum loguniform --seed 0
  python scripts/toy_prior/train_toy.py --out OUT --d 5  --curriculum context    --seed 0
  ... --iters 1000 --timing      (a timing run: no checkpoint is kept for scoring)
  ... --precision amp            (28 Dec, Paper B: the final model's mixed precision, the precision
                                  of the retraining on E13a; default fp32, as job J and the controls)

--d 50 --curriculum context is job J itself (seeds 0 to 2 ran on 2 Dec).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from neurocausalpfn.train.train_pfn import reduced_config, run_pfn  # noqa: E402


def toy_config(d: int, curriculum: str, seed: int, iters: int, out: str, attn: str = "masked",
               precision: str = "fp32") -> dict:
    cfg = reduced_config()
    cfg["seed"], cfg["out_dir"] = int(seed), out
    cfg["prior"] = {"kind": "toy_exact", "d": int(d), "augment": False}
    cfg["pfn"].update(d_x=int(d), arch="linear", d_model=256, n_layers=6, n_bins=256, batch_size=4,
                      lr=2e-4, lr_schedule="constant", weight_decay=0.01, grad_clip=1.0,
                      context_min=256, context_max=3000, n_query=64, iters=int(iters),
                      curriculum=curriculum, both_arms=True, cate_weight=0.5, head_lo=-0.05, head_hi=1.05)
    if attn != "masked":
        cfg["pfn"]["attn"] = attn           # sdpa: the same attention with memory linear in the context
    cfg["amp"] = precision == "amp"         # default float32, as job J; amp: the final model's recipe
    cfg["save_at"] = sorted({int(iters * f) for f in (0.125, 0.25, 0.5, 0.75)})
    return cfg


def card_info(precision: str = "fp32") -> dict:
    info = {"torch": torch.__version__, "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "precision": "float32" if precision == "fp32" else "mixed (amp)",
            "tf32": bool(torch.backends.cuda.matmul.allow_tf32)}
    if torch.cuda.is_available():
        info["card"] = torch.cuda.get_device_name(0)
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=20)
            info["nvidia_smi"] = q.stdout.strip()
        except Exception as e:                                     # recorded, never fatal
            info["nvidia_smi"] = f"unavailable: {e}"
    return info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--d", type=int, default=50)
    ap.add_argument("--curriculum", default="context", choices=["context", "loguniform"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=250000)
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--attn", default=os.environ.get("TOY_ATTN", "masked"), choices=["masked", "sdpa"])
    ap.add_argument("--precision", default="fp32", choices=["fp32", "amp"])
    a = ap.parse_args(argv)
    if a.precision == "fp32":
        # float32 with TF32 off, as job J (cross-card rule of 29 Nov); amp keeps
        # torch's defaults, as the final model's trainer does
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    cfg = toy_config(a.d, a.curriculum, a.seed, a.iters, a.out, a.attn, a.precision)
    if a.timing:
        cfg["save_at"] = []
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    model, history = run_pfn(cfg)
    secs = time.time() - t0
    n_params = sum(t.numel() for t in model.parameters())
    info = dict(card_info(a.precision), attn=a.attn, peak_memory_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None, d=a.d, curriculum=a.curriculum, seed=a.seed, iters=a.iters, timing=bool(a.timing),
                seconds=round(secs, 1), gpu_hours=round(secs / 3600, 3), n_params=n_params,
                seconds_per_1000_updates=round(1000 * secs / max(1, a.iters), 1),
                last_loss=history[-1]["loss"], mean_loss_last_1000=sum(h["loss"] for h in history[-1000:]) / len(history[-1000:]))
    json.dump(info, open(os.path.join(a.out, "run_info.json"), "w"), indent=1)
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
