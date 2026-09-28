"""
Exponential moving average of model weights (v2).

`ModelEMA` tracks an EMA of every parameter that receives gradients (frozen
modules such as the DINOv3 encoder are skipped, so the shadow copy is small)
and can temporarily swap the averaged weights into the live model for
validation / checkpointing.

Typical use inside the Engine:

    ema = ModelEMA(model, decay=0.999)
    ...
    optimizer.step(); ema.update(model)          # every optimizer step
    ...
    with ema.swapped_in(model):                  # validate / save with EMA weights
        validate()

`decay` is warmed up as min(decay, (1 + n) / (10 + n)) so early updates are not
dominated by the random initialisation.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterator, Optional

import torch
import torch.nn as nn


def _unwrap(model: nn.Module) -> nn.Module:
    m = getattr(model, "module", model)
    return getattr(m, "module", m)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999, warmup: bool = True):
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.updates = 0
        self.shadow: Dict[str, torch.Tensor] = {}
        base = _unwrap(model)
        for name, p in base.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.detach().clone()
        self._backup: Optional[Dict[str, torch.Tensor]] = None

    # ---------------------------------------------------------------- update
    def _effective_decay(self) -> float:
        if not self.warmup:
            return self.decay
        return min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self._effective_decay()
        base = _unwrap(model)
        for name, p in base.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(p.detach(), alpha=1.0 - d)

    # ------------------------------------------------------------------ swap
    @torch.no_grad()
    def swap_in(self, model: nn.Module) -> None:
        """Copy EMA weights into the model, backing up the live weights."""
        if self._backup is not None:
            return  # already swapped in
        base = _unwrap(model)
        self._backup = {}
        for name, p in base.named_parameters():
            if name in self.shadow:
                self._backup[name] = p.detach().clone()
                p.copy_(self.shadow[name])

    @torch.no_grad()
    def swap_out(self, model: nn.Module) -> None:
        """Restore the live weights backed up by `swap_in`."""
        if self._backup is None:
            return
        base = _unwrap(model)
        for name, p in base.named_parameters():
            if name in self._backup:
                p.copy_(self._backup[name])
        self._backup = None

    @contextmanager
    def swapped_in(self, model: nn.Module) -> Iterator[None]:
        self.swap_in(model)
        try:
            yield
        finally:
            self.swap_out(model)

    # ------------------------------------------------------------- (de)serialise
    def state_dict(self) -> Dict[str, object]:
        return {
            "decay": self.decay,
            "updates": self.updates,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.updates = int(state.get("updates", 0))
        shadow = state.get("shadow", {})
        for k, v in shadow.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(self.shadow[k].device))

    def __len__(self) -> int:
        return len(self.shadow)
