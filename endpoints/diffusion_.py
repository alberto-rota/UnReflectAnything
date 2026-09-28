"""Lazy latent-diffusion inpainting backend used by ``mode="diffusion"``.

This module is never imported by normal feed-forward inference. The optional
``unreflectanything[diffusion]`` dependencies and the pretrained diffusion
checkpoint are therefore only needed when the user explicitly selects the
generative mode.
"""

from __future__ import annotations

from typing import Optional


DEFAULT_DIFFUSION_MODEL = "stable-diffusion-v1-5/stable-diffusion-inpainting"
DEFAULT_PROMPT = "a realistic photograph with natural texture"
DEFAULT_NEGATIVE_PROMPT = (
    "specular highlight, glare, reflection, watermark, text, blurry, deformed"
)


class LatentDiffusionInpainter:
    """Load a pretrained inpainting pipeline on first use and run it on masks."""

    def __init__(self, model_id: str, device, verbose: bool = False):
        self.model_id = model_id
        self.device = device
        self.verbose = verbose
        self._pipeline = None

    def _load(self):
        if self._pipeline is not None:
            return self._pipeline

        import torch

        try:
            from diffusers import AutoPipelineForInpainting
        except ImportError as exc:
            raise RuntimeError(
                "Diffusion mode requires optional dependencies. Install them with "
                "'pip install unreflectanything[diffusion]'."
            ) from exc

        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        if self.verbose:
            print(f"Loading latent-diffusion inpainter: {self.model_id}")
        pipeline = AutoPipelineForInpainting.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            use_safetensors=True,
        )
        pipeline.to(self.device)
        pipeline.set_progress_bar_config(disable=not self.verbose)
        self._pipeline = pipeline
        return pipeline

    def inpaint(
        self,
        images,
        mask,
        *,
        steps: int,
        guidance_scale: float,
        prompt: Optional[str],
        negative_prompt: Optional[str],
        seed: Optional[int],
    ):
        """Generate pixels inside white mask regions and preserve tensor geometry."""
        import torch
        import torch.nn.functional as F

        if steps < 1:
            raise ValueError("diffusion_steps must be at least 1")
        if guidance_scale < 0:
            raise ValueError("diffusion_guidance_scale must be non-negative")
        if images.shape[0] != mask.shape[0]:
            raise ValueError("images and mask must have the same batch size")

        pipeline = self._load()
        height, width = images.shape[-2:]
        padded_height = ((height + 7) // 8) * 8
        padded_width = ((width + 7) // 8) * 8
        padding = (0, padded_width - width, 0, padded_height - height)
        image_input = F.pad(images, padding, mode="replicate")
        mask_input = F.pad(mask.float(), padding, value=0.0).clamp(0.0, 1.0)

        batch_size = images.shape[0]
        generator = None
        if seed is not None:
            generator = [
                torch.Generator(device=self.device).manual_seed(int(seed) + index)
                for index in range(batch_size)
            ]
        result = pipeline(
            prompt=[prompt or DEFAULT_PROMPT] * batch_size,
            negative_prompt=[negative_prompt or DEFAULT_NEGATIVE_PROMPT] * batch_size,
            image=image_input,
            mask_image=mask_input,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
            generator=generator,
            output_type="pt",
        ).images
        if not isinstance(result, torch.Tensor):
            raise RuntimeError("The diffusion pipeline did not return tensor output.")
        return (
            result[..., :height, :width]
            .to(images.device, dtype=images.dtype)
            .clamp(0.0, 1.0)
        )
