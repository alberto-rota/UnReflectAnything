"""
Domain-balanced sampling across concatenated datasets (v2).

`ConcatDataset` + shuffle (v1) draws every frame with equal probability, so the
epoch mix is dictated by dataset size: a 40k-frame video dataset swamps a
2k-frame one. `DomainBalancedSampler` draws each epoch from a per-dataset
weight table instead, so the domain mix is a config decision.

Config:
    DATASET_SAMPLING:
      MODE: balanced            # "concat" (v1) | "balanced"
      WEIGHTS:                  # relative per-dataset weights; missing -> 1.0
        SCANNET: 1.0
        CHOLEC80: 2.0
      SAMPLES_PER_EPOCH: 4000   # optional; default = len(ConcatDataset)
      REPLACEMENT: true         # draw with replacement (default true)

The sampler is DDP-aware: every rank draws the same permutation from a seed
derived from (SEED, epoch) and takes its own contiguous shard, exactly like
`DistributedSampler`. Call `set_epoch(e)` before each epoch.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Sequence

import torch
from torch.utils.data import ConcatDataset, Sampler


def _as_dict(val) -> Dict[str, Any]:
    if val is None:
        return {}
    if hasattr(val, "toDict"):
        return dict(val.toDict())
    if isinstance(val, dict):
        return dict(val)
    return {}


def dataset_name_of(ds) -> str:
    """Best-effort dataset name: explicit `.dataset_name`, else class name."""
    name = getattr(ds, "dataset_name", None)
    if name:
        return str(name)
    return ds.__class__.__name__.replace("_Dataset", "")


class DomainBalancedSampler(Sampler[int]):
    """
    Weighted sampler over the members of a `ConcatDataset`.

    Each member dataset d with n_d frames and weight w_d receives a total
    probability mass proportional to w_d (NOT w_d * n_d), spread uniformly over
    its frames. With all weights equal every dataset contributes the same number
    of samples per epoch regardless of size.
    """

    def __init__(
        self,
        dataset: ConcatDataset,
        weights: Optional[Dict[str, float]] = None,
        samples_per_epoch: Optional[int] = None,
        replacement: bool = True,
        seed: int = 0,
        num_replicas: int = 1,
        rank: int = 0,
    ):
        if not isinstance(dataset, ConcatDataset):
            # Wrap a single dataset so the same code path works.
            dataset = ConcatDataset([dataset])
        self.dataset = dataset
        self.replacement = bool(replacement)
        self.seed = int(seed)
        self.epoch = 0
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)

        weights = weights or {}
        sizes = [len(d) for d in dataset.datasets]
        names = [dataset_name_of(d) for d in dataset.datasets]
        per_frame: List[torch.Tensor] = []
        self.summary: List[Dict[str, Any]] = []
        for d_name, n in zip(names, sizes):
            w = float(weights.get(d_name, 1.0))
            if n <= 0 or w <= 0:
                per_frame.append(torch.zeros(n, dtype=torch.double))
            else:
                per_frame.append(torch.full((n,), w / n, dtype=torch.double))
            self.summary.append({"dataset": d_name, "frames": n, "weight": w})
        self.frame_weights = (
            torch.cat(per_frame) if per_frame else torch.zeros(0, dtype=torch.double)
        )
        total = int(self.frame_weights.numel())
        if self.frame_weights.sum() <= 0:
            raise ValueError("DomainBalancedSampler: all dataset weights are zero.")
        self.total_samples = int(samples_per_epoch or total)
        # Even split across ranks (drop remainder like DistributedSampler(drop_last=True)).
        self.num_samples = self.total_samples // self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def skip_next(self, n: int) -> None:
        """Drop the first n indices of the next iteration (mid-epoch resume:
        the epoch's order is fixed by seed + epoch, so the rest is unchanged)."""
        self._skip = int(n)

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        idx = torch.multinomial(
            self.frame_weights,
            self.total_samples,
            replacement=self.replacement or self.total_samples > self.frame_weights.numel(),
            generator=g,
        )
        shard = idx[self.rank : self.num_samples * self.num_replicas : self.num_replicas]
        skip, self._skip = getattr(self, "_skip", 0), 0
        if getattr(self, "emit_seeds", False):
            # (index, seed) pairs for SeededSampleDataset: each sample's
            # augmentation draw depends only on (seed, epoch, position), not on
            # which worker serves it, so a mid-epoch resume replays it exactly.
            base = (self.seed * 1_000_003 + self.epoch) * 10_000_019
            return iter(
                (int(i), (base + pos * self.num_replicas + self.rank) % (2**63))
                for pos, i in enumerate(shard.tolist())
                if pos >= skip
            )
        return iter(shard[skip:].tolist())

    def __len__(self) -> int:
        return self.num_samples

    def expected_mix(self) -> Dict[str, float]:
        """Expected fraction of an epoch drawn from each dataset."""
        tot = sum(s["weight"] for s in self.summary if s["frames"] > 0)
        return {s["dataset"]: (s["weight"] / tot if s["frames"] > 0 else 0.0) for s in self.summary}


def build_training_sampler(
    dataset,
    config,
    num_replicas: int = 1,
    rank: int = 0,
) -> Optional[DomainBalancedSampler]:
    """
    Build the v2 balanced sampler from `config.DATASET_SAMPLING`, or return None
    when MODE is "concat"/missing (v1 behaviour: plain shuffle / DistributedSampler).
    """
    cfg = _as_dict(config.get("DATASET_SAMPLING", None) if hasattr(config, "get") else None)
    mode = str(cfg.get("MODE", "concat")).lower()
    if mode != "balanced" or dataset is None:
        return None
    return DomainBalancedSampler(
        dataset,
        weights=_as_dict(cfg.get("WEIGHTS")),
        samples_per_epoch=cfg.get("SAMPLES_PER_EPOCH", None),
        replacement=bool(cfg.get("REPLACEMENT", True)),
        seed=int(config.get("SEED", 0) or 0),
        num_replicas=num_replicas,
        rank=rank,
    )


class SeededSampleDataset(torch.utils.data.Dataset):
    """Dataset view indexed by (index, seed): seeds python / numpy / torch
    RNGs (of the loading worker) before each sample, so its random
    augmentation is a function of the seed alone."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, key):
        import random

        import numpy as np

        index, seed = key
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        return self.dataset[index]
