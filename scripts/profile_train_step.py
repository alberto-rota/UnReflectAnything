"""Where does a training step spend its time? Wraps the main stages with CUDA-
synchronised timers and runs a normal (smoke) training config.

    URA_MAX_GPU_MEMORY_GB=16 .venv/bin/python scripts/profile_train_step.py <config.yaml>

Prints mean seconds per call for: highlight rendering (MoGe geometry + GGX),
MoGe geometry alone, model forward, backward/optimizer, and the remainder
(data loading, teacher tokens, losses, logging).
"""

import atexit
import collections
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine as engine_module  # noqa: E402
import highlight_render  # noqa: E402
import models  # noqa: E402

TIMES = collections.defaultdict(list)


def timed(name, fn):
    def wrapper(*args, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = fn(*args, **kwargs)
        torch.cuda.synchronize()
        TIMES[name].append(time.perf_counter() - start)
        return out

    return wrapper


HR = highlight_render.HighlightRender
HR.forward = timed("render (MoGe+GGX)", HR.forward)
HR.compute_geometry = timed("  MoGe geometry", HR.compute_geometry)
M = models.UnReflect_Model_TokenInpainter
M.forward = timed("model forward (+teacher tokens)", M.forward)
E = engine_module.Engine
E.backward_pass = timed("backward + optimizer", E.backward_pass)
from utilities import engine_helpers  # noqa: E402

engine_helpers.compute_eval_metrics = timed(
    "eval metrics", engine_helpers.compute_eval_metrics
)
import torch.utils.data.dataloader as _dl  # noqa: E402

_Iter = _dl._MultiProcessingDataLoaderIter
_Iter.__next__ = timed("data loader wait", _Iter.__next__)
_step_marks = []
_orig_loss_forward = engine_module.UnReflectLoss.forward


def _mark(*args, **kwargs):
    _step_marks.append(time.perf_counter())
    return timed("loss", _orig_loss_forward)(*args, **kwargs)


engine_module.UnReflectLoss.forward = _mark


@atexit.register
def report():
    steps = len(_step_marks)
    gaps = [b - a for a, b in zip(_step_marks[3:], _step_marks[4:])]
    print("\n=== step profile (first 3 steps skipped for the wall clock) ===")
    if gaps:
        print(f"wall clock per step: {sum(gaps) / len(gaps):.2f} s over {len(gaps)} steps")
    for name, values in TIMES.items():
        values = values[3:] or values
        print(f"{name:34s} {sum(values) / len(values):7.3f} s/call  ({len(values)} calls)")
    print(f"loss calls: {steps}")


if __name__ == "__main__":
    sys.argv = [sys.argv[0], sys.argv[1], "--single"]
    from main import run_pipeline

    run_pipeline(mode="train")
