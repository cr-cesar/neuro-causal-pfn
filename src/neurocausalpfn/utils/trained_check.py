"""Refuse to export a latent through a layer that training never reached
(Phase 1b, F6).

In Phase 1, E9c exported ``to_latent(mean of tokens)``, but ``to_latent`` is
not called by the masked-autoencoder's training forward, so it kept its random
initial weights. Nothing noticed. Every encoder trainer now runs two checks on
the parameters the exported latent depends on (the "export path"):

1. after the first training epoch, every export-path parameter must have a
   gradient from the training loss (fails fast, before the GPU hours are spent);
2. before the latents are exported or the model is returned, every
   export-path parameter must differ from its initial value (it was updated).

The export path is found, not listed by hand: the model's ``export_latent`` is
run on two example images with gradients on, and the parameters that receive a
gradient are the path. The checks run in eval mode inside ``fork_rng``, so they
change neither batch-norm statistics nor the random streams of training.
"""
from typing import Iterable, List, Sequence, Set, Tuple

import torch


class UntrainedExportError(RuntimeError):
    """The exported latent depends on parameters that training did not update."""


def _cuda_devices() -> List[int]:
    return [torch.cuda.current_device()] if torch.cuda.is_available() else []


def example_inputs(dataset, indices: Iterable[int], positions: Sequence[int] = (0,),
                   n: int = 2, device="cpu") -> Tuple[torch.Tensor, ...]:
    """A small batch for tracing the export path: the items at ``positions`` of
    the first ``n`` dataset entries in ``indices`` (a bare-tensor item is
    position 0)."""
    idx = [int(i) for i in list(indices)[:n]] or list(range(min(n, len(dataset))))
    if not idx:
        raise ValueError("cannot check the export path of an empty dataset")
    items = [dataset[i] for i in idx]
    out = []
    for pos in positions:
        parts = []
        for it in items:
            if torch.is_tensor(it):
                if pos != 0:
                    raise IndexError(f"dataset items are single tensors; no position {pos}")
                parts.append(it)
            else:
                parts.append(it[pos])
        out.append(torch.stack(parts).to(device))
    return tuple(out)


def export_path_parameters(model: torch.nn.Module, inputs: Sequence[torch.Tensor]) -> List[str]:
    """Names of the parameters the exported latent ``model.export_latent(*inputs)``
    depends on. Gradients already held by the parameters are restored."""
    if not hasattr(model, "export_latent"):
        raise TypeError(f"{type(model).__name__} has no export_latent(); cannot trace its export path")
    params = dict(model.named_parameters())
    saved = {n: p.grad for n, p in params.items()}
    was_training = model.training
    model.eval()
    try:
        with torch.random.fork_rng(devices=_cuda_devices()), torch.enable_grad():
            for p in params.values():
                p.grad = None
            out = model.export_latent(*inputs)
            if out.requires_grad:
                out.float().sum().backward()
            names = [n for n, p in params.items() if p.grad is not None]
    finally:
        for n, p in params.items():
            p.grad = saved[n]
        model.train(was_training)
    return names


def params_with_grad(model: torch.nn.Module) -> Set[str]:
    """Parameters that hold a gradient (after a training step: those the
    training loss reached)."""
    return {n for n, p in model.named_parameters() if p.grad is not None}


class ParamChangeTracker:
    """Snapshot of the initial parameter values (kept on CPU). ``trained``
    returns the parameters whose value has changed since, plus any carried
    over from a resumed checkpoint."""

    def __init__(self, model: torch.nn.Module, already_trained: Iterable[str] = ()):
        self.initial = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters()}
        self.already = set(already_trained)

    def trained(self, model: torch.nn.Module) -> Set[str]:
        changed = {n for n, p in model.named_parameters()
                   if n in self.initial and not torch.equal(p.detach().cpu(), self.initial[n])}
        return changed | self.already


def _fmt(names: Sequence[str], limit: int = 12) -> str:
    names = sorted(names)
    more = f" ... and {len(names) - limit} more" if len(names) > limit else ""
    return ", ".join(names[:limit]) + more


def check_export_reached(model: torch.nn.Module, inputs: Sequence[torch.Tensor],
                         what: str = "the exported latent") -> List[str]:
    """After a training step: every export-path parameter must hold a gradient
    from the training loss. Run it before anything else touches the gradients."""
    reached = params_with_grad(model)
    path = export_path_parameters(model, inputs)
    missing = [n for n in path if n not in reached]
    if missing:
        raise UntrainedExportError(
            f"{what} goes through parameters the training loss never reaches, so they "
            f"would stay at their random initial values: {_fmt(missing)}. Export a "
            f"representation that training updates (for the masked autoencoder: "
            f"model.latent_projection = False).")
    return path


def assert_export_trained(model: torch.nn.Module, inputs: Sequence[torch.Tensor],
                          trained: Iterable[str], what: str = "the exported latent") -> List[str]:
    """Before export: every export-path parameter must be in ``trained`` (its
    value changed during training). Returns the export path."""
    trained = set(trained)
    path = export_path_parameters(model, inputs)
    if not path:
        raise UntrainedExportError(f"{what} depends on no trainable parameter")
    untrained = [n for n in path if n not in trained]
    if untrained:
        raise UntrainedExportError(
            f"{what} goes through {len(untrained)} of {len(path)} parameter tensors that "
            f"training did not update (still at their initial values): {_fmt(untrained)}. "
            f"Refusing to export it.")
    return path
