"""Seamless training resume: full-state checkpoints, their selection, RNG.

A checkpoint records where in the schedule it was written:

- ``epoch``: 0-based index of the epoch it belongs to.
- ``next_batch``: training batches of that epoch already done, or None when
  the epoch is complete (training and validation). A mid-epoch checkpoint
  (``models/last.pt``, every CHECKPOINT_EVERY_MINUTES, at the end of the
  training phase and on SIGTERM/SIGINT) resumes at that batch of the same
  epoch's sampler order; ``next_batch == len(dataloader)`` resumes straight
  into that epoch's validation.

Besides weights, optimizer and schedulers, a checkpoint carries the EMA, the
core-GAN discriminator and its optimizer, early-stopping and step counters,
the metric history, the partial epoch losses, every RNG and the W&B step, so
a resumed run continues the same curves and the same data order.
"""

from __future__ import annotations

import glob
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

RESUME_FORMAT = 2
LAST_CHECKPOINT = "last.pt"

# Config keys a resume may change without breaking continuity (bookkeeping
# only); any other difference from the checkpoint's config is refused unless
# --resume-allow-config-change is passed.
RESUMABLE_CONFIG_CHANGES = {
    "EPOCHS",
    "NOTES",
    "NUM_WORKERS",
    "CHECKPOINT_EVERY_MINUTES",
    "KEEP_EPOCH_CHECKPOINTS",
    "LOG_INTERVAL",
    "IMAGE_LOG_INTERVAL",
    "VAL_IMAGE_LOG_INTERVAL",
    "MEMORY_MONITORING",
    "name",
}


def rng_state() -> Dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        cuda = state["cuda"]
        if len(cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda])


def atomic_save(obj: Any, path: str) -> None:
    """torch.save to a temporary file, fsync, then rename over ``path``.

    A kill mid-write leaves the previous file intact (and a stray .tmp).
    """
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as handle:
        torch.save(obj, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(os.path.dirname(os.path.abspath(path)), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def progress(checkpoint: Dict[str, Any]) -> Tuple[int, float]:
    """(epoch, batch) position; a complete epoch sorts after all its batches."""
    batch = checkpoint.get("next_batch")
    return int(checkpoint["epoch"]), float("inf") if batch is None else float(batch)


def resume_position(checkpoint: Dict[str, Any]) -> Tuple[int, int]:
    """(epoch index to run next, training batches of it already done)."""
    epoch = int(checkpoint["epoch"])
    batch = checkpoint.get("next_batch")
    if batch is None:
        return epoch + 1, 0
    return epoch, int(batch)


def _peek(path: str) -> Optional[Dict[str, Any]]:
    """Memory-mapped load (no tensor reads): None if the file is unreadable."""
    try:
        data = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    except Exception:
        return None
    if not isinstance(data, dict) or not {"model_state_dict", "optimizer_state_dict", "epoch"} <= set(data):
        return None
    return data


def candidate_checkpoints(models_dir: str) -> List[str]:
    paths = glob.glob(os.path.join(models_dir, "checkpoint_epoch_*.pt"))
    last = os.path.join(models_dir, LAST_CHECKPOINT)
    if os.path.exists(last):
        paths.append(last)
    return paths


def select_checkpoint(models_dir: str, request: Optional[str] = None, log=print) -> Tuple[str, Dict[str, Any]]:
    """Pick the checkpoint to resume from and load it (memory-mapped).

    request: None / "latest" -> the most advanced readable checkpoint (an
    unreadable newest file, e.g. cut by a kill, falls back to the next one);
    "last" -> models/last.pt; "epoch:N" -> checkpoint_epoch_N.pt (end of
    1-based epoch N); anything else is a path.
    """
    if request and request not in ("latest",):
        if request == "last":
            path = os.path.join(models_dir, LAST_CHECKPOINT)
        elif re.fullmatch(r"epoch:\d+", request):
            path = os.path.join(models_dir, f"checkpoint_epoch_{int(request.split(':')[1])}.pt")
        else:
            path = os.path.expandvars(request)
        data = _peek(path)
        if data is None:
            raise FileNotFoundError(f"Cannot resume from {path}: missing or unreadable checkpoint")
        return path, data
    found = []
    for path in candidate_checkpoints(models_dir):
        data = _peek(path)
        if data is None:
            log(f"Skipping unreadable checkpoint {path}")
            continue
        found.append((progress(data), os.path.getmtime(path), path, data))
    if not found:
        raise FileNotFoundError(f"No readable checkpoint in {models_dir}")
    found.sort(key=lambda item: (item[0], item[1]))
    _, _, path, data = found[-1]
    return path, data


def _flatten(d: Any, prefix: str = "") -> Dict[str, Any]:
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}{k}."))
        return out
    return {prefix[:-1]: d}


def config_differences(saved: Dict[str, Any], current: Dict[str, Any]) -> List[str]:
    """Flattened keys whose values differ, minus the bookkeeping-only ones."""
    a, b = _flatten(dict(saved)), _flatten(dict(current))
    diffs = []
    for key in sorted(set(a) | set(b)):
        if key.split(".")[0] in RESUMABLE_CONFIG_CHANGES:
            continue
        va, vb = a.get(key, "<missing>"), b.get(key, "<missing>")
        if isinstance(va, tuple):
            va = list(va)
        if isinstance(vb, tuple):
            vb = list(vb)
        if va != vb:
            diffs.append(f"{key}: {va!r} -> {vb!r}")
    return diffs


def rewind_mlcp(run: Any, saved_at: float) -> int:
    """Drop MLCP rows (metrics, images) logged after the checkpoint was written.

    A resume from an older checkpoint replays those steps; without this the
    store would hold both the abandoned and the replayed values.
    """
    if run is None or not saved_at:
        return 0
    import sqlite3

    conn = sqlite3.connect(str(run._store.path), timeout=30.0)
    try:
        with conn:
            n = conn.execute("DELETE FROM metrics WHERE run_id=? AND ts>?", (run.id, saved_at)).rowcount
            has_images = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='images'"
            ).fetchone()
            if has_images:
                n += conn.execute("DELETE FROM images WHERE run_id=? AND ts>?", (run.id, saved_at)).rowcount
    finally:
        conn.close()
    return n
