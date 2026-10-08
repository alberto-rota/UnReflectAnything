"""Optional MLCP integration for rank-zero training observability."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F
from PIL import Image

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_HISTORY = 8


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
        self.latest_images: dict[str, str] = {}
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
        max_side: int = 1280,
    ) -> Optional[str]:
        """Save a panel JPEG under the MLCP media directory and record its path.

        The path is written to the run log as ``image step=… key=… path=…`` so an
        MCP client can open the file. Only the last few frames per key are kept.
        """
        try:
            if self.run is None or image is None:
                return None
            if step is None:
                step = int(self.run.step)
            else:
                step = int(step)
            media = Path(self.run._store.path).parent / "media" / self.run.id
            media.mkdir(parents=True, exist_ok=True)
            filename = f"{step:08d}_{_safe_key(key)}.jpg"
            path = media / filename
            _write_jpeg(image, path, max_side=max_side)
            index_path = media / "index.json"
            index = _read_index(index_path)
            entry = index.setdefault(key, {"latest": None, "history": []})
            record = {"step": step, "path": str(path), "caption": caption}
            history = [item for item in entry.get("history", []) if item.get("path") != str(path)]
            history.append(record)
            stale = history[:-_HISTORY]
            entry["history"] = history[-_HISTORY:]
            entry["latest"] = record
            index[key] = entry
            _write_index(index_path, index)
            for item in stale:
                try:
                    Path(item["path"]).unlink(missing_ok=True)
                except OSError:
                    pass
            self.latest_images[key] = str(path)
            self.run.message(f"image step={step} key={key} path={path}")
            return str(path)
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


def _safe_key(key: str) -> str:
    return _UNSAFE.sub("_", key).strip("_")[:120] or "image"


def _read_index(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _write_index(path: Path, index: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(index))
    temporary.replace(path)


def _write_jpeg(image: Any, path: Path, max_side: int) -> None:
    """Write one RGB JPEG. Tensors stay batched until a single host transfer."""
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
