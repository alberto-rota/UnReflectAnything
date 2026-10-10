"""Optional MLCP integration for rank-zero training observability."""

from __future__ import annotations

import io
import sqlite3
import time
import uuid
from typing import Any, Optional

import torch
import torch.nn.functional as F
from PIL import Image


class MLCPTracker:
    """Defensive wrapper so a tracking failure cannot stop training."""

    def __init__(
        self,
        config: Any,
        *,
        name: str,
        project: str,
        notes: str = "",
        resume_id: Optional[str] = None,
        enabled: bool = True,
        directory: Optional[str] = None,
    ) -> None:
        self.run = None
        if not enabled:
            return
        try:
            import mlcp

            self.run = mlcp.init(
                project=project,
                name=name,
                config=config,
                notes=notes,
                id=resume_id,
                resume=bool(resume_id),
                dir=directory,
            )
        except Exception as exc:
            print(f"[mlcp] disabled: {exc}")

    @property
    def id(self) -> Optional[str]:
        return getattr(self.run, "id", None) if self.run is not None else None

    def log(self, metrics: dict[str, Any], step: Optional[int] = None) -> None:
        try:
            if self.run is not None:
                self.run.log(metrics, step=step)
        except Exception:
            pass

    def log_image(
        self,
        key: str,
        image: Any,
        step: Optional[int] = None,
        caption: str = "",
        max_side: int = 2688,
    ) -> Optional[str]:
        """Log a panel as a JPEG through MLCP's image store.

        The image is listed by MLCP's ``list_images`` / ``get_image`` tools.
        ``max_side`` 2688 keeps the six 448 px tiles of a comparison panel at
        full size. Returns the MLCP image id.
        """
        try:
            if self.run is None or image is None:
                return None
            step = int(self.run.step) if step is None else int(step)
            buffer = io.BytesIO()
            _write_jpeg(image, buffer, max_side=max_side)
            if hasattr(self.run, "log_image"):
                return self.run.log_image(
                    key, buffer.getvalue(), step=step, caption=caption
                )
            return _store_image(self.run, key, buffer.getvalue(), step, caption)
        except Exception as exc:
            print(f"[mlcp] image log failed: {exc}")
            return None

    def message(self, text: str, level: str = "info") -> None:
        try:
            if self.run is not None:
                self.run.message(text, level=level)
        except Exception:
            pass

    def control(self, key: str, default: Any = None) -> Any:
        try:
            return self.run.control(key, default) if self.run is not None else default
        except Exception:
            return default

    def should_stop(self) -> bool:
        try:
            return bool(self.run.should_stop()) if self.run is not None else False
        except Exception:
            return False

    def summary(self, values: dict[str, Any]) -> None:
        try:
            if self.run is not None:
                self.run.log_summary(values)
        except Exception:
            pass

    def finish(self, status: str = "finished") -> None:
        try:
            if self.run is not None:
                self.run.finish(status)
        except Exception:
            pass
        finally:
            self.run = None


# MLCP's image table (mlcp.store, image API). Clients without ``Run.log_image``
# (the pinned git release) write the same rows and files the MCP server reads.
_IMAGES_SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    key TEXT NOT NULL,
    step INTEGER NOT NULL,
    ts REAL NOT NULL,
    caption TEXT NOT NULL DEFAULT '',
    mime_type TEXT NOT NULL,
    extension TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_images_run ON images(run_id, ts DESC);
"""


def _store_image(run: Any, key: str, data: bytes, step: int, caption: str) -> str:
    """Save a JPEG next to the run's MLCP database and index it, as mlcp.images does."""
    db = run._store.path
    image_id = uuid.uuid4().hex
    folder = db.parent / "images"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{image_id}.jpg"
    with path.open("xb") as handle:
        handle.write(data)
    try:
        conn = sqlite3.connect(str(db), timeout=10.0)
        try:
            with conn:
                conn.executescript(_IMAGES_SCHEMA)
                conn.execute(
                    "INSERT INTO images (id, run_id, key, step, ts, caption, mime_type, extension) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (image_id, run.id, key, step, time.time(), caption, "image/jpeg", "jpg"),
                )
        finally:
            conn.close()
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return image_id


def _write_jpeg(image: Any, path: Any, max_side: int) -> None:
    """Write one RGB JPEG to a path or file object. Tensors stay batched until a single host transfer."""
    if isinstance(image, Image.Image):
        rgb = image.convert("RGB")
        longest = max(rgb.size)
        if longest > max_side:
            scale = max_side / longest
            rgb = rgb.resize((max(1, int(rgb.size[0] * scale)), max(1, int(rgb.size[1] * scale))))
        rgb.save(path, format="JPEG", quality=80)
        return
    if not isinstance(image, torch.Tensor):
        raise TypeError(f"unsupported image type {type(image).__name__}")
    x = image.detach()
    if x.ndim == 3:
        x = x.unsqueeze(0)  # [1,C,H,W] or [1,H,W,C]
    if x.ndim != 4:
        raise ValueError(f"expected image tensor with 3 or 4 dims, got {tuple(x.shape)}")
    if x.shape[-1] in (1, 3) and x.shape[1] not in (1, 3):
        x = x.permute(0, 3, 1, 2)  # [B,H,W,C] -> [B,C,H,W]
    x = x[:1]
    if x.shape[1] == 1:
        x = x.expand(-1, 3, -1, -1)
    elif x.shape[1] > 3:
        x = x[:, :3]
    x = x.float()
    if torch.isfinite(x).any() and float(torch.amax(x)) > 1.5:
        x = x / 255.0
    x = x.clamp(0, 1)
    _, _, height, width = x.shape
    longest = max(int(height), int(width))
    if longest > max_side:
        scale = max_side / longest
        x = F.interpolate(
            x,
            size=(max(1, int(height * scale)), max(1, int(width * scale))),
            mode="area",
        )  # [1,3,H',W']
    pixels = (x[0].permute(1, 2, 0) * 255.0).to(torch.uint8).cpu().numpy()  # [H,W,3]
    Image.fromarray(pixels).save(path, format="JPEG", quality=80)
