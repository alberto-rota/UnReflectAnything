import sqlite3

import pytest
import torch

pytest.importorskip("mlcp")

from utilities.mlcp_tracking import MLCPTracker


def test_images_and_metrics_reach_the_mlcp_store(tmp_path):
    tracker = MLCPTracker(
        {"LR": 1e-4}, name="unit", project="unit", directory=str(tmp_path)
    )
    assert tracker.run is not None
    tracker.log({"Validation/epoch/PSNR/diffuse": 30.0}, step=0)
    panel = torch.rand(3, 448, 448 * 6)  # one comparison panel row of six tiles
    image_id = tracker.log_image(
        "Validation/images/Comparison_panel/000", panel, step=5, caption="c"
    )
    assert image_id
    db = tracker.run._store.path
    tracker.finish()

    with sqlite3.connect(db) as conn:
        rows = conn.execute("SELECT key, step, mime_type FROM images").fetchall()
        metric = conn.execute(
            "SELECT value FROM metrics WHERE key = 'Validation/epoch/PSNR/diffuse'"
        ).fetchall()
    assert rows == [("Validation/images/Comparison_panel/000", 5, "image/jpeg")]
    assert metric == [(30.0,)]
    files = list((db.parent / "images").glob(f"{image_id}.*"))
    assert len(files) == 1
    from PIL import Image

    assert Image.open(files[0]).size == (2688, 448)  # full 448 px tiles


def test_disabled_tracker_is_a_no_op():
    tracker = MLCPTracker({}, name="x", project="x", enabled=False)
    assert tracker.log_image("k", torch.rand(3, 8, 8)) is None
    tracker.log({"a": 1.0})
    tracker.finish()
