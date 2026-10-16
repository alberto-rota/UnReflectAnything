import torch

from utilities.teacher_labels import compact_teacher_labels


def _scene():
    """Gray 200x200 image: a bright 80x80 'window' and a bright 6x6 specular spot."""
    luma = torch.full((1, 1, 200, 200), 0.4)
    score = torch.zeros_like(luma)
    luma[..., 10:90, 10:90] = 0.95
    score[..., 10:90, 10:90] = 0.4
    luma[..., 150:156, 150:156] = 0.95
    score[..., 150:156, 150:156] = 0.5
    return score, luma


def test_spot_is_positive_window_is_large_clean():
    score, luma = _scene()
    lab = compact_teacher_labels(score, luma)
    assert lab["positive"][..., 150:156, 150:156].all()
    assert not lab["positive"][..., 10:90, 10:90].any()
    assert lab["large"][..., 20:80, 20:80].all()
    assert not lab["unsure"][..., 20:80, 20:80].any()


def test_masks_are_disjoint():
    score, luma = _scene()
    lab = compact_teacher_labels(score, luma)
    assert not (lab["positive"] & lab["unsure"]).any()
    assert not (lab["positive"] & lab["large"]).any()
    assert not (lab["unsure"] & lab["large"]).any()


def test_dim_low_contrast_is_not_positive():
    score, luma = _scene()
    luma[..., 150:156, 150:156] = 0.45  # barely above its surround
    lab = compact_teacher_labels(score, luma)
    assert not lab["positive"][..., 150:156, 150:156].any()
