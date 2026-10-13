"""Seamless resume helpers (utilities/train_state.py) and the sampler skip."""

import os
import random

import numpy as np
import torch
from torch.utils.data import ConcatDataset, TensorDataset

from dataset.sampling import DomainBalancedSampler
from utilities import train_state


def _ckpt(epoch, next_batch=None):
    return {"model_state_dict": {}, "optimizer_state_dict": {}, "epoch": epoch, "next_batch": next_batch}


def test_resume_position_and_progress_order():
    assert train_state.resume_position(_ckpt(2)) == (3, 0)  # epoch 3 complete -> next epoch
    assert train_state.resume_position(_ckpt(2, 40)) == (2, 40)  # mid-epoch
    legacy = {"model_state_dict": {}, "optimizer_state_dict": {}, "epoch": 4}
    assert train_state.resume_position(legacy) == (5, 0)
    order = sorted([_ckpt(2), _ckpt(3, 10), _ckpt(2, 599), _ckpt(3, 0)], key=train_state.progress)
    assert [(c["epoch"], c["next_batch"]) for c in order] == [(2, 599), (2, None), (3, 0), (3, 10)]


def test_select_checkpoint_skips_a_truncated_newest_file(tmp_path):
    d = str(tmp_path)
    train_state.atomic_save(_ckpt(0), os.path.join(d, "checkpoint_epoch_1.pt"))
    train_state.atomic_save(_ckpt(1, 30), os.path.join(d, "last.pt"))
    path, data = train_state.select_checkpoint(d)
    assert path.endswith("last.pt") and data["next_batch"] == 30
    # A kill mid-write of a newer epoch file must not block the resume.
    with open(os.path.join(d, "checkpoint_epoch_2.pt"), "wb") as f:
        f.write(b"PK\x03\x04 truncated")
    path, data = train_state.select_checkpoint(d, log=lambda *_: None)
    assert path.endswith("last.pt")
    # Explicit choices.
    assert train_state.select_checkpoint(d, "epoch:1")[1]["epoch"] == 0
    assert train_state.select_checkpoint(d, "last")[1]["next_batch"] == 30
    assert not any(n.endswith(".tmp") for n in os.listdir(d))


def test_epoch_checkpoint_beats_stale_mid_epoch_file(tmp_path):
    d = str(tmp_path)
    train_state.atomic_save(_ckpt(1, 300), os.path.join(d, "last.pt"))
    train_state.atomic_save(_ckpt(1), os.path.join(d, "checkpoint_epoch_2.pt"))
    path, _ = train_state.select_checkpoint(d)
    assert path.endswith("checkpoint_epoch_2.pt")


def test_rng_round_trip():
    state = train_state.rng_state()
    a = (random.random(), np.random.rand(), torch.rand(3))
    train_state.set_rng_state(state)
    b = (random.random(), np.random.rand(), torch.rand(3))
    assert a[0] == b[0] and a[1] == b[1] and torch.equal(a[2], b[2])


def test_config_differences_ignore_bookkeeping():
    saved = {"EPOCHS": 6, "NOTES": "a", "MODEL": {"LR": 1e-4, "SIZES": (1, 2)}}
    assert train_state.config_differences(saved, {"EPOCHS": 20, "NOTES": "b", "MODEL": {"LR": 1e-4, "SIZES": [1, 2]}}) == []
    diffs = train_state.config_differences(saved, {"EPOCHS": 6, "NOTES": "a", "MODEL": {"LR": 2e-4, "SIZES": [1, 2]}})
    assert diffs == ["MODEL.LR: 0.0001 -> 0.0002"]


def test_sampler_skip_continues_the_same_epoch_order():
    data = ConcatDataset([TensorDataset(torch.arange(50)), TensorDataset(torch.arange(30))])
    sampler = DomainBalancedSampler(data, samples_per_epoch=40, seed=3)
    sampler.set_epoch(5)
    full = list(sampler)
    sampler.skip_next(12)
    assert list(sampler) == full[12:]
    assert list(sampler) == full  # the skip applies once


def test_seeded_samples_replay_after_a_skip():
    import random as pyrandom

    from dataset.sampling import SeededSampleDataset

    class Aug(torch.utils.data.Dataset):
        def __len__(self):
            return 80

        def __getitem__(self, i):
            return i, pyrandom.random()  # a random augmentation draw

    data = ConcatDataset([Aug()])
    sampler = DomainBalancedSampler(data, samples_per_epoch=20, seed=7)
    sampler.emit_seeds = True
    sampler.set_epoch(2)
    view = SeededSampleDataset(data)
    full = [view[k] for k in sampler]
    sampler.skip_next(6)
    pyrandom.random()  # a different worker stream: must not matter
    assert [view[k] for k in sampler] == full[6:]
    sampler.set_epoch(3)
    assert [view[k] for k in sampler] != full


def test_wandb_replay_guard_skips_steps_logged_before_a_crash():
    from types import SimpleNamespace

    from engine import Engine

    eng = SimpleNamespace(
        wandb_replay_marks={"Step/batch": 100, "Step/valbatch": 40, "Step/epoch": 3},
        step={"Training_batch": 90, "Validation_batch": 41},
    )
    logged = lambda **kw: Engine._wandb_already_logged(eng, **kw)  # noqa: E731
    assert logged(payload={"Step/batch": 100, "Training/Loss": 1.0})
    assert not logged(payload={"Step/batch": 101})
    assert not logged(payload={"Step/valbatch": 41})
    assert logged(payload={"Step/epoch": 2}) and not logged(payload={"Step/epoch": 3})
    assert logged(phase="Training") and not logged(phase="Validation")
    eng.wandb_replay_marks = {}
    assert not logged(payload={"Step/batch": 1}) and not logged(phase="Training")


def test_validation_panels_gather_into_one_wandb_gallery_per_group():
    from engine import Engine

    eng = Engine.__new__(Engine)
    key = lambda k, phase="Validation", t=None: Engine._wandb_gallery_key(eng, k, phase, t)  # noqa: E731
    assert key("images/Surgical_synthetic/03") == "Validation/images/Surgical_synthetic"
    assert key("images/Comparison_panel/020", "Test", 2) == "Test/test_idx_2/images/Comparison_panel"
    assert key("images/Comparison_panel/020", "Training") is None
    assert key("images/Comparison_panel") is None and key("images/GT_Diffuse/01") is None
    eng._wandb_galleries = {
        "Validation/images/Surgical_real": [("01", "b"), ("00", "a")],
        "Test/test_idx_0/images/Core_zoom": [("000", "c")],
    }
    assert Engine._pop_wandb_galleries(eng, "Validation") == {"Validation/images/Surgical_real": ["a", "b"]}
    assert list(eng._wandb_galleries) == ["Test/test_idx_0/images/Core_zoom"]
