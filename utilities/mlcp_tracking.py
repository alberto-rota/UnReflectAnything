"""Optional MLCP integration for rank-zero training observability."""

from __future__ import annotations

from typing import Any, Optional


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
