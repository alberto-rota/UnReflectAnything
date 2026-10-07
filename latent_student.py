"""JEPA-style latent student on top of the frozen DINOv3 encoder.

The token losses already follow the JEPA recipe: a predictor completes the
highlighted image's tokens and is graded against a stop-gradient target, the
frozen DINOv3 tokens of the clean image. What JEPA adds is a *trainable context
encoder*. Without one, every token outside the hole is the highlighted image's
own DINO feature (contaminated by falloff, bloom and global attention) and no
loss can change it.

``LatentStudent`` is that context encoder: low-rank adapters (LoRA) on the
frozen DINOv3 linear layers, active only during the student pass. The target
stays the frozen base encoder, never an EMA of the student, because the frozen
DPT readout is only valid in DINOv3's token space. Zero-initialised up
projections make the student equal to DINOv3 at step 0, so warm starts from
frozen-encoder checkpoints are exact.

The adapters live in this module (``latent_student.*`` parameter names), not in
``dinov3.*``, so ``RGB_ENCODER_LR: 0`` still freezes the backbone and the
optimizer gives the adapters their own learning rate.
"""

from contextlib import contextmanager

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class LoRAAdapter(nn.Module):
    """Low-rank update ``scale * B(A(dropout(x)))`` with ``B`` zero-initialised."""

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.zeros_(self.up.weight)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.scale = float(alpha) / float(rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(self.dropout(x))) * self.scale


class LatentStudent(nn.Module):
    """LoRA-adapted pass of a frozen HF DINOv3 ViT returning the selected layers.

    Args:
        dinov3: ``models.DINOv3`` wrapper. Only its HF backbone (``.dinov3``) and
            ``config["return_selected_layers"]`` are used; the backbone is not
            registered as a submodule, so its weights are not duplicated.
        rank, alpha, dropout: LoRA hyper-parameters.
        targets: Linear layer names inside each ViT block to adapt.
        blocks: Block indices to adapt. ``None`` = every block up to the deepest
            selected layer (deeper blocks never reach a returned token).
        gradient_checkpointing: Recompute each block in backward.
    """

    def __init__(
        self,
        dinov3,
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.0,
        targets=("q_proj", "k_proj", "v_proj", "o_proj"),
        blocks=None,
        gradient_checkpointing: bool = True,
    ):
        super().__init__()
        backbone = dinov3.dinov3
        selected = dinov3.config.get("return_selected_layers")
        if not selected:
            raise ValueError("LatentStudent needs RETURN_SELECTED_LAYERS")
        self.selected_layers = [int(i) for i in selected]
        # hidden_states[0] is the embedding output, hidden_states[i] the output
        # of block i - 1: the deepest selected layer needs that many blocks.
        self.depth = max(self.selected_layers)
        if self.depth > len(backbone.layer):
            raise ValueError(
                f"Selected layer {self.depth} exceeds the {len(backbone.layer)} encoder blocks"
            )
        self.num_prefix_tokens = 1 + int(getattr(backbone.config, "num_register_tokens", 4))
        block_ids = list(range(self.depth)) if blocks is None else [int(b) for b in blocks]
        bad = [b for b in block_ids if not 0 <= b < self.depth]
        if bad:
            raise ValueError(f"LoRA blocks {bad} are outside the student depth {self.depth}")
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self._backbone = [backbone]  # plain list: not a submodule
        self._active = False

        self.adapters = nn.ModuleDict()
        self._hooks = []
        for b in block_ids:
            layer = backbone.layer[b]
            for target in targets:
                linear = layer.get_submodule(_target_path(layer, target))
                if not isinstance(linear, nn.Linear):
                    raise TypeError(f"Block {b} target {target} is not nn.Linear")
                key = f"{b}_{target}"
                self.adapters[key] = LoRAAdapter(
                    linear.in_features, linear.out_features, int(rank), float(alpha), float(dropout)
                )
                self._hooks.append(linear.register_forward_hook(self._make_hook(key)))

    def _make_hook(self, key):
        def hook(module, inputs, output):
            if not self._active:
                return None
            return output + self.adapters[key](inputs[0]).to(output.dtype)

        return hook

    @contextmanager
    def active(self):
        """Enable the adapters on the shared backbone for the enclosed calls."""
        previous = self._active
        self._active = True
        try:
            yield
        finally:
            self._active = previous

    def _run_block(self, index, hidden, position_embeddings):
        # Also called by checkpoint recomputation in backward, where the outer
        # ``active()`` context has already exited.
        with self.active():
            return self._backbone[0].layer[index](
                hidden, position_embeddings=position_embeddings
            )

    def forward(self, pixel_values: torch.Tensor) -> list[torch.Tensor]:
        """pixel_values: [B, 3, H, W], already ImageNet-normalised.

        Returns the selected layers' patch tokens, List[L] of [B, N, C], in the
        same layout as ``DINOv3(...)["selected_hidden_states"]``.
        """
        backbone = self._backbone[0]
        x = pixel_values.to(backbone.embeddings.patch_embeddings.weight.dtype)
        hidden = backbone.embeddings(x)  # [B, prefix + N, C]
        position_embeddings = backbone.rope_embeddings(x)
        states = [hidden]
        use_ckpt = self.gradient_checkpointing and torch.is_grad_enabled()
        for index in range(self.depth):
            if use_ckpt:
                hidden = checkpoint(
                    self._run_block, index, hidden, position_embeddings, use_reentrant=False
                )
            else:
                hidden = self._run_block(index, hidden, position_embeddings)
            states.append(hidden)
        if self.depth == len(backbone.layer):
            # HF reports the final hidden state after the output LayerNorm.
            states[-1] = backbone.norm(states[-1])
        return [states[i][:, self.num_prefix_tokens :] for i in self.selected_layers]


def _target_path(layer: nn.Module, target: str) -> str:
    """Resolve a short name (``q_proj``, ``up_proj``) to its path in a ViT block."""
    for name, _ in layer.named_modules():
        if name == target or name.endswith("." + target):
            return name
    raise KeyError(f"No module named {target!r} in encoder block")


def build_latent_student(dinov3, cfg: dict | None):
    """``None`` unless ``cfg["enabled"]``; maps the config dict to constructor kwargs."""
    cfg = dict(cfg or {})
    if not cfg.get("enabled", False):
        return None
    return LatentStudent(
        dinov3,
        rank=int(cfg.get("rank", 16)),
        alpha=float(cfg.get("alpha", cfg.get("rank", 16))),
        dropout=float(cfg.get("dropout", 0.0)),
        targets=tuple(cfg.get("targets", ("q_proj", "k_proj", "v_proj", "o_proj"))),
        blocks=cfg.get("blocks", None),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
    )


def latent_student_cfg_from_config(model_config) -> dict:
    """Read ``MODEL.LATENT_STUDENT`` (upper-case YAML keys) into builder kwargs."""
    section = dict(model_config.get("LATENT_STUDENT", {}) or {})
    return {
        "enabled": bool(section.get("ENABLED", False)),
        "rank": int(section.get("RANK", 16)),
        "alpha": float(section.get("ALPHA", section.get("RANK", 16))),
        "dropout": float(section.get("DROPOUT", 0.0)),
        "targets": list(section.get("TARGETS", ["q_proj", "k_proj", "v_proj", "o_proj"])),
        "blocks": section.get("BLOCKS", None),
        "gradient_checkpointing": bool(section.get("GRADIENT_CHECKPOINTING", True)),
    }
