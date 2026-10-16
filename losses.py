"""
Main loss module for UnReflectAnything model.

This module contains the composite UnReflectLoss class that combines multiple
loss terms for training the reflection removal and highlight inpainting model.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from utilities.texture_losses import TextureLoss
from loss_utils import (
    SSIMLoss,
    MaskedL1Loss,
    SeamLoss,
    HighlightRegressionLoss,
    TokenInpaintLoss,
    DiffuseHighlightPenaltyLoss,
    highlight_false_positive_hinge,
    reconstruct_image_from_components,
    _total_variation,
    dark_region_consistency_loss,
)


class UnReflectLoss(nn.Module):
    """
    Composite loss function for UnReflectAnything model.

    Combines multiple loss terms:
    - Component losses: specular, diffuse, highlight regression
    - Reconstruction loss: composite image matching
    - Context identity: preserve non-hole regions
    - Seam loss: boundary consistency for inpainting
    - TV loss: smoothness regularization in holes
    - Saturation ring loss: color consistency between holes and context
    - Token inpaint loss: feature-space distillation for masked patches

    Args:
        # Component loss weights
        weight_specular_loss: Weight for specular component loss (default: 1.0)
        weight_diffuse_loss: Weight for diffuse component loss (default: 1.0)
        weight_highlight_loss: Weight for highlight regression loss (default: 1.0)
        weight_image_reconstruction: Weight for image reconstruction loss (default: 0.5)
        weight_alpha_regularization: Weight for alpha channel regularization (default: 0.0, unused)

        # Highlight regression config
        hlreg_w_l1: Weight for L1/Charbonnier term in highlight regression (default: 1.0)
        hlreg_use_charb: Use Charbonnier loss instead of L1 for highlight regression (default: True)
        hlreg_w_dice: Weight for Dice loss in highlight regression (default: 0.2)
        hlreg_w_ssim: Weight for SSIM loss in highlight regression (default: 0.0)
        hlreg_w_grad: Weight for gradient loss in highlight regression (default: 0.0)
        hlreg_w_tv: Weight for TV loss in highlight regression (default: 0.0)
        hlreg_balance_mode: Class balancing mode for highlight regression: "none", "auto", "pos_weight" (default: "none")
        hlreg_pos_weight: Weight for positive class when balance_mode="pos_weight" (default: 1.0)
        hlreg_focal_gamma: Focal loss gamma for highlight regression (0 = disabled) (default: 0.0)

        # Highlight rendering
        highlight_color: RGB color for highlights (default: (1.0, 1.0, 1.0))
        clamp_reconstruction: Clamp reconstructed images to [0, 1] (default: True)

        # Context and seam loss parameters
        weight_seam: Weight for gradient matching on ring/seam (default: 0.5)
        ring_dilate_kernel: Kernel size for ring mask dilation (default: 7)

        # Token-space loss parameters
        weight_token_inpaint: Weight for token-space feature distillation loss (default: 1.0)
        token_feat_alpha: Mixing weight: alpha * L1 + (1-alpha) * (1-cosine) in feature space (default: 0.5)

        # Seam loss parameters
        seam_use_charb: Use Charbonnier loss in seam loss (default: True)
        seam_weight_grad: Weight for gradient term in seam loss (default: 0.2)

        # Diffuse highlight penalty parameters
        weight_diffuse_highlight_penalty: Weight for penalty loss on highlights in diffuse output (default: 0.0)
        diffuse_hl_threshold: Brightness/luminance threshold for detecting highlights in diffuse (default: 0.7)
        diffuse_hl_use_charb: Use Charbonnier loss for diffuse highlight penalty (default: True)
        diffuse_hl_penalty_mode: Penalty mode: "brightness" or "pixel" (default: "brightness")
        diffuse_hl_target_brightness: Target brightness/luminance for penalized pixels (default: threshold)
        diffuse_hl_use_luminance: If True, use perceptually-weighted luminance; if False, use mean brightness (default: False)
    """

    def __init__(
        self,
        # Loss weights for specular, diffuse and highlight reconstruction
        weight_specular_loss=1.0,
        weight_diffuse_loss=1.0,
        weight_highlight_loss=1.0,
        weight_image_reconstruction=0.5,
        weight_alpha_regularization=0.0,
        hlreg_w_l1=1.0,
        hlreg_use_charb=True,
        hlreg_w_dice=0.2,
        hlreg_w_ssim=0.0,
        hlreg_w_grad=0.0,
        hlreg_w_tv=0.0,
        hlreg_balance_mode: str = "none",
        hlreg_pos_weight: float = 1.0,
        hlreg_focal_gamma: float = 0.0,
        # Highlight rendering
        highlight_color=(1.0, 1.0, 1.0),
        clamp_reconstruction=True,
        weight_seam: float = 0.5,  # gradient match on ring
        ring_dilate_kernel: int = 7,  # for ring mask
        # Token-space loss parameters
        weight_token_inpaint: float = 1.0,  # λ for token-space loss
        token_feat_alpha: float = 0.5,  # mix L1 vs (1-cosine) in feature space
        seam_use_charb: bool = True,
        seam_weight_grad: float = 0.2,
        # Diffuse highlight penalty parameters
        weight_diffuse_highlight_penalty: float = 0.0,  # Weight for penalty on highlights in diffuse
        diffuse_hl_threshold: float = 0.7,  # Brightness/luminance threshold for highlight detection
        diffuse_hl_use_charb: bool = True,  # Use Charbonnier loss
        diffuse_hl_penalty_mode: str = "brightness",  # "brightness" or "pixel"
        diffuse_hl_target_brightness: float = None,  # Target brightness/luminance (None = use threshold)
        diffuse_hl_use_luminance: bool = False,  # Use perceptually-weighted luminance instead of mean brightness
        # Ring consistency loss parameters
        weight_ring_consistency: float = 0.0,  # Weight for statistical consistency between hole and ring
        ring_consistency_var_weight: float = 0.5,  # Weight for variance term
        ring_consistency_texture_weight: float = 1.0,  # Weight for texture term
        # v2: hole-focused pixel loss and per-layer token loss weights
        weight_diffuse_inhole: float = 0.0,  # L1+SSIM on synthetic hole ∩ supervised pixels
        weight_diffuse_grad_inhole: float = 0.0,  # RGB finite-difference loss inside clean holes
        token_layer_weights=None,  # per-layer weights for the token-inpaint loss (None = uniform)
        # Highlight scores above the inpaint threshold, outside the GT hole.
        weight_highlight_false_positive: float = 0.0,
        highlight_fp_threshold: float = 0.2,
        highlight_fp_dilation: int = 3,
        hlreg_use_logits_bce: bool = False,
        hlreg_mask_dataset_highlights: bool = False,
        # Unmix-then-inpaint recipe (all need the UNMIX ground-truth maps).
        weight_radiance: float = 0.0,  # L1 on predicted linear radiance
        weight_radiance_chroma: float = 0.0,  # Chromaticity L1 where radiance is visible
        radiance_chroma_min: float = 0.03,  # summed linear radiance that counts as visible
        weight_unmix: float = 0.0,  # L1 of srgb(lin(x) - r) vs clean
        weight_diffuse_region: float = 0.0,  # L1+SSIM of the composite on the repair region
        weight_diffuse_grad_region: float = 0.0,  # Gradient L1 on the repair region
        weight_dataset_hole_brightness: float = 0.0,  # Ring-relative bound in dataset holes
        weight_real_radiance: float = 0.0,  # Radiance floor on clipped real highlights
        real_radiance_floor: float = 0.1,
        weight_teacher_radiance: float = 0.0,  # Radiance floor on teacher-labelled real highlights
        # Texture of the inpainted core (utilities/texture_losses.py).
        weight_texture_perceptual: float = 0.0,  # VGG feature distance to the clean core
        weight_texture_gram: float = 0.0,  # Gram (texture statistics) vs the clean core
        weight_texture_continuation: float = 0.0,  # Gram of core vs its visible ring
        texture_cfg: Optional[dict] = None,  # TextureLoss kwargs
        weight_context_copy: float = 0.0,  # L1 of the attention copy head vs the clean core
        dataset_hole_margin: float = 0.05,
        dataset_hole_ring: int = 17,
        # JEPA latent student: token loss on clean-teacher tokens OUTSIDE the
        # hole (only trainable with a latent student), per-layer normalisation.
        weight_token_context: float = 0.0,
        token_normalize_layers: bool = False,
        **kwargs,
    ):
        super().__init__()

        # ====================================================================
        # Store loss weights
        # ====================================================================
        self.weight_specular_loss = weight_specular_loss
        self.weight_diffuse_loss = weight_diffuse_loss
        self.weight_highlight_loss = weight_highlight_loss
        self.weight_image_reconstruction = weight_image_reconstruction
        # Highlight rendering parameters
        self.highlight_color = torch.tensor(highlight_color, dtype=torch.float32)
        self.clamp_reconstruction = clamp_reconstruction

        # Context and seam loss weights
        self.weight_seam = weight_seam
        self.ring_dilate_kernel = ring_dilate_kernel

        # Ring consistency parameters
        self.weight_ring_consistency = weight_ring_consistency
        self.ring_consistency_var_weight = ring_consistency_var_weight
        self.ring_consistency_texture_weight = ring_consistency_texture_weight

        # Token-space loss parameters
        self.weight_token_inpaint = weight_token_inpaint
        self.token_feat_alpha = token_feat_alpha

        # Diffuse highlight penalty parameters
        self.weight_diffuse_highlight_penalty = weight_diffuse_highlight_penalty
        # v2 hole-focused diffuse loss
        self.weight_diffuse_inhole = float(weight_diffuse_inhole or 0.0)
        self.weight_diffuse_grad_inhole = float(weight_diffuse_grad_inhole or 0.0)
        self.weight_highlight_false_positive = float(
            weight_highlight_false_positive or 0.0
        )
        self.highlight_fp_threshold = float(highlight_fp_threshold)
        self.highlight_fp_dilation = int(highlight_fp_dilation)
        self.hlreg_use_logits_bce = bool(hlreg_use_logits_bce)
        self.hlreg_mask_dataset_highlights = bool(hlreg_mask_dataset_highlights)
        self.weight_radiance = float(weight_radiance or 0.0)
        self.weight_radiance_chroma = float(weight_radiance_chroma or 0.0)
        self.radiance_chroma_min = float(radiance_chroma_min)
        self.weight_unmix = float(weight_unmix or 0.0)
        self.weight_diffuse_region = float(weight_diffuse_region or 0.0)
        self.weight_diffuse_grad_region = float(weight_diffuse_grad_region or 0.0)
        self.weight_dataset_hole_brightness = float(
            weight_dataset_hole_brightness or 0.0
        )
        self.dataset_hole_margin = float(dataset_hole_margin)
        self.weight_real_radiance = float(weight_real_radiance or 0.0)
        self.real_radiance_floor = float(real_radiance_floor)
        self.weight_teacher_radiance = float(weight_teacher_radiance or 0.0)
        self.weight_texture_perceptual = float(weight_texture_perceptual or 0.0)
        self.weight_texture_gram = float(weight_texture_gram or 0.0)
        self.weight_texture_continuation = float(weight_texture_continuation or 0.0)
        self.weight_context_copy = float(weight_context_copy or 0.0)
        self.texture = None
        if (
            self.weight_texture_perceptual
            or self.weight_texture_gram
            or self.weight_texture_continuation
        ):
            self.texture = TextureLoss(**(texture_cfg or {}))
        self.dataset_hole_ring = int(dataset_hole_ring)

        # Component weights dictionary for easy access
        self.component_weights = {
            "specular": weight_specular_loss,
            "diffuse": weight_diffuse_loss,
            "highlight": weight_highlight_loss,
        }

        # ====================================================================
        # Initialize sub-loss modules
        # ====================================================================
        self.masked_ssim_loss = SSIMLoss()
        self.masked_l1_loss = MaskedL1Loss()

        self.highlight_regression_loss = HighlightRegressionLoss(
            w_l1=hlreg_w_l1,
            use_charbonnier=hlreg_use_charb,
            w_dice=hlreg_w_dice,
            w_ssim=hlreg_w_ssim,
            w_grad=hlreg_w_grad,
            w_tv=hlreg_w_tv,
            balance_mode=hlreg_balance_mode,
            pos_weight=hlreg_pos_weight,
            focal_gamma=hlreg_focal_gamma,
        )

        self.seam_loss_fn = SeamLoss(
            ring_kernel=self.ring_dilate_kernel,  # defines boundary ring thickness
            use_charbonnier=seam_use_charb,  # Charbonnier vs L1
            weight_l1=1.0,  # pixel diff along seam
            weight_grad=seam_weight_grad,  # gradient match along seam
            eps=1e-6,
            reduction="mean",
        )

        self.token_inpaint_loss = TokenInpaintLoss(
            token_feat_alpha=token_feat_alpha,
            layer_weights=token_layer_weights,
            normalize_layers=token_normalize_layers,
        )
        self.weight_token_context = float(weight_token_context)

        self.diffuse_highlight_penalty_loss = DiffuseHighlightPenaltyLoss(
            brightness_threshold=diffuse_hl_threshold,
            use_charbonnier=diffuse_hl_use_charb,
            penalty_mode=diffuse_hl_penalty_mode,
            target_brightness=diffuse_hl_target_brightness,
            use_luminance=diffuse_hl_use_luminance,
        )

        # ====================================================================
        # Initialize helper modules and buffers
        # ====================================================================
        # Max-pooling for ring mask dilation (cheap morphological dilation)
        self._ring_pool = nn.MaxPool2d(
            self.ring_dilate_kernel, stride=1, padding=self.ring_dilate_kernel // 2
        )

        # Small gradient kernels for texture consistency (applied per-channel)
        kx = torch.tensor([[-1.0, 1.0]], dtype=torch.float32).view(1, 1, 1, 2)
        ky = torch.tensor([[-1.0], [1.0]], dtype=torch.float32).view(1, 1, 2, 1)
        self.register_buffer("_ring_kx", kx)
        self.register_buffer("_ring_ky", ky)

    def forward(
        self,
        prediction,
        ground_truth,
        pixel_supervision_mask,
        pixel_inpaint_mask,
        patch_supervision_mask,
        patch_inpaint_mask,
    ):
        """
        Compute composite loss for UnReflectAnything model.

        Args:
            prediction: Dict with predicted components:
                       - 'diffuse': (B, C, H, W) where C ∈ {3, 4}
                       - 'specular': (B, C, H, W) where C ∈ {3, 4} (optional)
                       - 'highlight': (B, 1, H, W) (optional)
                       - 'tokens_completed': List[L] of (B, N, C) if token loss enabled
            ground_truth: Dict with ground truth components:
                          - 'diffuse': (B, C, H, W) (optional)
                          - 'specular': (B, C, H, W) (optional)
                          - 'highlight': (B, 1, H, W) (optional)
                          - 'rgb_highlighted': (B, 3, H, W) input image with highlights
                          - 'hole_mask': (B, 1, H, W) optional hole mask
                          - 'patch_mask_sup': (B, N) optional patch mask for token loss
                          - 'patch_size': int patch size for token loss (if patch_mask_sup not provided)
                          - 'tokens_teacher': List[L] of (B, N, C) if token loss enabled
            pixel_supervision_mask: (B, 1, H, W) pixels that contribute to the supervision loss (supervised region)
            pixel_inpaint_mask: (B, 1, H, W) pixels that need to be inpainted (inpainting region)
            patch_supervision_mask: (B, N) patches that contribute to the supervision loss (supervised region)
            patch_inpaint_mask: (B, N) patches that need to be inpainted (inpainting region)
        Returns:
            losses: Dict with individual loss terms and 'total' key
        """

        losses = {}

        # ====================================================================
        # Component supervision losses
        # ====================================================================
        # Supervise individual components (specular, diffuse, highlight) on pixel_supervision_mask
        available_components = [
            k for k in prediction.keys() if k in ground_truth and k != "rgb_highlighted"
        ]
        if not available_components:
            raise ValueError(
                "No matching components found between predictions and ground truth"
            )

        for comp_name in available_components:
            pred_comp = prediction[comp_name]
            gt_comp = ground_truth[comp_name]

            # Highlight prediciton is a custom loss. Also there is no masking here
            if comp_name.lower() == "highlight":
                pred_h = pred_comp.clamp(0, 1)
                gt_h = gt_comp.clamp(0, 1)
                valid_h = (
                    ground_truth.get("highlight_valid", pixel_supervision_mask).float()
                    if self.hlreg_mask_dataset_highlights
                    else torch.ones_like(gt_h)
                )
                if self.hlreg_use_logits_bce:
                    if "highlight_logits" not in prediction:
                        raise ValueError(
                            "HLREG_USE_LOGITS_BCE requires highlight_logits"
                        )
                    logits = prediction["highlight_logits"].float()
                    bce = F.binary_cross_entropy_with_logits(
                        logits, gt_h.float(), reduction="none"
                    )
                    hl_loss = (bce * valid_h).sum() / valid_h.sum().clamp_min(1)
                    if self.highlight_regression_loss.w_dice > 0:
                        hl_loss = hl_loss + self.highlight_regression_loss.w_dice * (
                            self.highlight_regression_loss.l_dice(
                                pred_h * valid_h, gt_h * valid_h
                            )
                        )
                else:
                    hl_loss = self.highlight_regression_loss(
                        pred_h * valid_h, gt_h * valid_h
                    )
                losses["HighlightRegression"] = hl_loss
                if self.weight_highlight_false_positive > 0:
                    # Protect the detection target, not only the clean-teacher
                    # hole. A real specular core has no teacher token, but
                    # inference must still be allowed to open it. A score above
                    # the cutoff anywhere else replaces a token the token loss
                    # never sees, and the frozen decoder paints that token gray.
                    allowed = gt_h > self.highlight_fp_threshold  # [B, 1, H, W]
                    losses["HighlightFalsePositive"] = highlight_false_positive_hinge(
                        pred_h,
                        allowed,
                        threshold=self.highlight_fp_threshold,
                        dilation=self.highlight_fp_dilation,
                    )
                else:
                    losses["HighlightFalsePositive"] = pred_h.new_zeros(())
                continue

            # Diffuse/specular: supervise RGB channels ONLY on pixel_supervision_mask
            pred_rgb = pred_comp[:, :3]
            gt_rgb = gt_comp[:, :3]
            rgb_l1 = self.masked_l1_loss(pred_rgb, gt_rgb, pixel_supervision_mask)
            rgb_ssim = self.masked_ssim_loss(pred_rgb, gt_rgb, pixel_supervision_mask)
            comp_loss = rgb_l1 + (1.0 - rgb_ssim)

            # Optional alpha channel supervision
            if pred_comp.shape[1] == 4 and gt_comp.shape[1] == 4:
                alpha_l1 = self.masked_l1_loss(
                    pred_comp[:, 3:4], gt_comp[:, 3:4], pixel_supervision_mask
                )
                comp_loss = comp_loss + alpha_l1

            losses[f"{comp_name.capitalize()}"] = comp_loss

        # ====================================================================
        # v2: Diffuse loss restricted to the synthetic hole
        # ====================================================================
        # The `Diffuse` loss above averages over every supervised pixel, and
        # 95%+ of those are an identity map. This term grades only the pixels
        # the model must actually hallucinate: inpaint region ∩ supervised
        # (real dataset highlights are excluded by the supervision mask).
        if (
            self.weight_diffuse_inhole > 0
            and "diffuse" in prediction
            and "diffuse" in ground_truth
        ):
            hole_sup = pixel_inpaint_mask.float() * pixel_supervision_mask.float()
            if hole_sup.sum() > 0:
                pred_rgb = prediction["diffuse"][:, :3]
                gt_rgb = ground_truth["diffuse"][:, :3]
                ih_l1 = self.masked_l1_loss(pred_rgb, gt_rgb, hole_sup)
                ih_ssim = self.masked_ssim_loss(pred_rgb, gt_rgb, hole_sup)
                losses["DiffuseInHole"] = ih_l1 + (1.0 - ih_ssim)
            else:
                losses["DiffuseInHole"] = torch.zeros(
                    (), device=pixel_inpaint_mask.device
                )
        else:
            losses["DiffuseInHole"] = torch.zeros(())

        if (
            self.weight_diffuse_grad_inhole > 0
            and "diffuse" in prediction
            and "diffuse" in ground_truth
        ):
            hole_sup = pixel_inpaint_mask.float() * pixel_supervision_mask.float()
            pred_rgb = prediction["diffuse"][:, :3]
            gt_rgb = ground_truth["diffuse"][:, :3]
            horizontal_mask = hole_sup[..., :, 1:] * hole_sup[..., :, :-1]
            vertical_mask = hole_sup[..., 1:, :] * hole_sup[..., :-1, :]
            horizontal = self.masked_l1_loss(
                pred_rgb[..., :, 1:] - pred_rgb[..., :, :-1],
                gt_rgb[..., :, 1:] - gt_rgb[..., :, :-1],
                horizontal_mask,
            )
            vertical = self.masked_l1_loss(
                pred_rgb[..., 1:, :] - pred_rgb[..., :-1, :],
                gt_rgb[..., 1:, :] - gt_rgb[..., :-1, :],
                vertical_mask,
            )
            losses["DiffuseGradInHole"] = horizontal + vertical
        else:
            losses["DiffuseGradInHole"] = torch.zeros(())

        self._unmix_losses(
            losses, prediction, ground_truth, pixel_supervision_mask
        )

        # ====================================================================
        # Image reconstruction loss
        # ====================================================================
        # Supervise reconstructed composite image on pixel_supervision_mask
        if "rgb_highlighted" in ground_truth and "diffuse" in prediction:
            pred_recon = reconstruct_image_from_components(
                prediction=prediction,
                mask=pixel_supervision_mask,
                clamp_reconstruction=self.clamp_reconstruction,
            )
            input_rgb = ground_truth["rgb_highlighted"]
            recon_l1 = self.masked_l1_loss(
                pred_recon, input_rgb, pixel_supervision_mask
            )
            recon_ssim = self.masked_ssim_loss(
                pred_recon, input_rgb, pixel_supervision_mask
            )
            losses["Reconstruction"] = recon_l1 + (1.0 - recon_ssim)
        else:
            losses["Reconstruction"] = None

        # ====================================================================
        # Context identity loss
        # ====================================================================
        # Preserve non-hole regions: diffuse should match GT outside holes
        if "diffuse" in prediction:
            diffuse_pred_rgb = prediction["diffuse"][:, :3]
            if "diffuse" in ground_truth:
                diffuse_gt_rgb = ground_truth["diffuse"][:, :3]
            else:
                # If diffuse GT not provided, identity w.r.t. input RGB (safe fallback)
                diffuse_gt_rgb = ground_truth["rgb_highlighted"]

            ctx_l1 = self.masked_l1_loss(
                diffuse_pred_rgb, diffuse_gt_rgb, pixel_supervision_mask
            )
            losses["ContextIdentity"] = ctx_l1
        else:
            losses["ContextIdentity"] = torch.tensor(0.0)

        # ====================================================================
        # Seam loss and TV in hole
        # ====================================================================
        # Boundary consistency: match gradients and pixels along seam
        if self.weight_seam > 0 and "diffuse" in prediction:
            D_hat = prediction["diffuse"][:, :3]
            # Prefer clean diffuse GT if present; otherwise fallback to input
            D_ref = ground_truth.get("diffuse")[:, :3]

            # m_hole is the *inpainting* region; SeamLoss computes a ring = dilate(m_hole) - m_hole
            # so pass m_hole here (NOT m_sup)
            seam_loss = self.seam_loss_fn(D_hat, D_ref, mask=pixel_inpaint_mask)
        else:
            seam_loss = torch.tensor(0.0)

        losses["Seam"] = seam_loss if seam_loss is not None else torch.tensor(0.0)

        # ====================================================================
        # Token-space inpainting loss
        # ====================================================================

        # Feature-space distillation on masked patches
        # FILL_MODE "lama" leaves the token lists empty: nothing to grade.
        if self.weight_token_inpaint > 0 and prediction.get("tokens_completed", None) != []:
            if "tokens_completed" not in prediction:
                raise KeyError(
                    "prediction must include 'tokens_completed' when weight_token_inpaint > 0"
                )
            if "tokens_teacher" not in ground_truth:
                raise KeyError(
                    "ground_truth must include 'tokens_teacher' when weight_token_inpaint > 0"
                )

            tokens_completed = prediction[
                "tokens_completed"
            ]  # Tokens predicted by inpainting model
            tokens_teacher = ground_truth[
                "tokens_teacher"
            ]  # Desired tokens from ground truth diffuse
            # The token inpainting loss should be computed on the inpainted tokens that are also supervised
            patch_inpaint_supervision_mask = patch_supervision_mask * patch_inpaint_mask

            l_token = self.token_inpaint_loss(
                tokens_completed, tokens_teacher, patch_inpaint_supervision_mask
            )
            # l_token = self.token_inpaint_loss(tokens_completed, tokens_teacher, patch_inpaint_mask)
            # l_token = self.token_inpaint_loss(tokens_completed, tokens_teacher, patch_inpaint_supervision_mask)
            losses["TokenInpaint"] = l_token
        else:
            losses["TokenInpaint"] = torch.zeros(())

        # JEPA context term: every token with a clean teacher outside the hole.
        if self.weight_token_context > 0:
            patch_context_mask = patch_supervision_mask.bool() & ~patch_inpaint_mask.bool()
            losses["TokenContext"] = self.token_inpaint_loss(
                prediction["tokens_completed"],
                ground_truth["tokens_teacher"],
                patch_context_mask,
            )
        else:
            losses["TokenContext"] = torch.zeros(())

        # ====================================================================
        # Diffuse highlight penalty loss
        # ====================================================================
        # Explicitly penalize highlights in diffuse decoder output
        if self.weight_diffuse_highlight_penalty > 0:
            if "diffuse" in prediction:
                diffuse_rgb = prediction["diffuse"][:, :3]  # (B, 3, H, W)
                # Optionally apply supervision mask to focus on supervised regions
                hl_penalty = self.diffuse_highlight_penalty_loss(
                    diffuse_rgb, mask=pixel_supervision_mask
                )
                losses["HPenalty"] = hl_penalty
            else:
                losses["HPenalty"] = torch.zeros(())
        else:
            losses["HPenalty"] = torch.zeros(())

        # ====================================================================
        # Ring Consistency Loss (Adaptive Dark Region Consistency)
        # ====================================================================
        # Enforce consistency only when surrounding ring is dark to prevent purple ghosts
        # without darkening bright regions.
        if self.weight_ring_consistency > 0 and "diffuse" in prediction:
            diffuse_rgb = prediction["diffuse"][:, :3]
            # Create ring mask using the same kernel as SeamLoss
            pad = self.ring_dilate_kernel // 2
            dilated = nn.functional.max_pool2d(
                pixel_inpaint_mask.float(),
                kernel_size=self.ring_dilate_kernel,
                stride=1,
                padding=pad,
            )
            ring_mask = (dilated - pixel_inpaint_mask.float()).clamp(0, 1)

            # If ring is empty (no holes), loss is zero
            if ring_mask.sum() > 0:
                # Use the new adaptive dark region consistency loss
                rc_loss = dark_region_consistency_loss(
                    diffuse_rgb,
                    pixel_inpaint_mask.float(),
                    ring_mask,
                    dark_threshold=0.2,  # Threshold for "dark" region
                )
                losses["RingConsistency"] = rc_loss
            else:
                losses["RingConsistency"] = torch.zeros(())
        else:
            losses["RingConsistency"] = torch.zeros(())

        # ====================================================================
        # Compute total loss
        # ====================================================================
        total = 0.0

        # Component losses
        if "Specular" in losses:
            total = total + self.component_weights["specular"] * losses["Specular"]
        if "Diffuse" in losses:
            total = total + self.component_weights["diffuse"] * losses["Diffuse"]
        if "HighlightRegression" in losses:
            total = (
                total
                + self.component_weights["highlight"] * losses["HighlightRegression"]
            )

        # Reconstruction loss
        if losses.get("Reconstruction") is not None:
            total = total + self.weight_image_reconstruction * losses["Reconstruction"]

        # Regularization and consistency losses
        total = total + self.weight_seam * losses["Seam"]
        total = total + self.weight_token_inpaint * losses["TokenInpaint"]
        total = total + self.weight_token_context * losses["TokenContext"]
        total = total + self.weight_diffuse_highlight_penalty * losses["HPenalty"]
        total = total + self.weight_ring_consistency * losses["RingConsistency"]
        total = total + self.weight_diffuse_inhole * losses["DiffuseInHole"]
        total = total + self.weight_diffuse_grad_inhole * losses["DiffuseGradInHole"]
        if self.weight_highlight_false_positive > 0:
            total = total + self.weight_highlight_false_positive * losses.get(
                "HighlightFalsePositive", 0.0
            )
        total = total + self.weight_radiance * losses["Radiance"]
        total = total + self.weight_radiance_chroma * losses["RadianceChroma"]
        total = total + self.weight_unmix * losses["Unmix"]
        total = total + self.weight_diffuse_region * losses["DiffuseRegion"]
        total = total + self.weight_diffuse_grad_region * losses["DiffuseGradRegion"]
        total = (
            total
            + self.weight_dataset_hole_brightness * losses["DatasetHoleBrightness"]
            + self.weight_real_radiance * losses["RealRadiance"]
            + self.weight_teacher_radiance * losses["TeacherRadiance"]
        )
        total = total + self.weight_texture_perceptual * losses["TexturePerceptual"]
        total = total + self.weight_texture_gram * losses["TextureGram"]
        total = total + self.weight_texture_continuation * losses["TextureContinuation"]
        total = total + self.weight_context_copy * losses["ContextCopy"]

        losses["total"] = total
        return losses

    def _masked_grad_l1(self, pred, gt, mask):
        """L1 between horizontal/vertical finite differences inside ``mask``."""
        horizontal = self.masked_l1_loss(
            pred[..., :, 1:] - pred[..., :, :-1],
            gt[..., :, 1:] - gt[..., :, :-1],
            mask[..., :, 1:] * mask[..., :, :-1],
        )
        vertical = self.masked_l1_loss(
            pred[..., 1:, :] - pred[..., :-1, :],
            gt[..., 1:, :] - gt[..., :-1, :],
            mask[..., 1:, :] * mask[..., :-1, :],
        )
        return horizontal + vertical

    def _unmix_losses(self, losses, prediction, ground_truth, pixel_supervision_mask):
        """Losses of the unmix-then-inpaint recipe; zeros when its maps are absent.

        Radiance/Unmix train the subtractive path on every supervised pixel.
        DiffuseRegion/DiffuseGradRegion grade the final composite on the whole
        region the highlight touched (falloff included), so a seam or a
        texture change anywhere in it costs loss. DatasetHoleBrightness bounds
        a repair of a real highlight, which has no clean target, by the
        brightness of its own surroundings.
        """
        zero = pixel_supervision_mask.new_zeros((), dtype=torch.float32)
        for key in (
            "Radiance",
            "RadianceChroma",
            "Unmix",
            "DiffuseRegion",
            "DiffuseGradRegion",
            "DatasetHoleBrightness",
            "DatasetHoleFrac",
            "RealRadiance",
            "TeacherRadiance",
            "TexturePerceptual",
            "TextureGram",
            "TextureContinuation",
            "ContextCopy",
        ):
            losses[key] = zero
        valid = pixel_supervision_mask.float()
        if "radiance" in prediction and "radiance_target" in ground_truth:
            losses["Radiance"] = self.masked_l1_loss(
                prediction["radiance"], ground_truth["radiance_target"], valid
            )
            # Plain L1 barely weighs the colour of a faint highlight, yet over a
            # dark coloured surface a tinted radiance leaves a coloured fringe
            # after subtraction. Grade its chromaticity, independent of strength.
            pred_r = prediction["radiance"].float()
            target_r = ground_truth["radiance_target"].float()
            target_sum = target_r.sum(1, keepdim=True)
            visible = valid * (target_sum > self.radiance_chroma_min).float()
            if visible.sum() > 0:
                chroma_error = (
                    pred_r / pred_r.sum(1, keepdim=True).clamp_min(1e-4)
                    - target_r / target_sum.clamp_min(1e-4)
                ).abs().sum(1, keepdim=True)
                losses["RadianceChroma"] = (chroma_error * visible).sum() / visible.sum()
        if "diffuse_unmixed" in prediction and "diffuse" in ground_truth:
            # Clipped pixels belong to the inpainting path.
            unclipped = valid * (1.0 - prediction["inpaint_weight"].detach())
            losses["Unmix"] = self.masked_l1_loss(
                prediction["diffuse_unmixed"], ground_truth["diffuse"][:, :3], unclipped
            )
        if "repair_region" in ground_truth and "diffuse" in prediction:
            region = ground_truth["repair_region"].float() * valid
            if region.sum() > 0:
                pred_rgb = prediction["diffuse"][:, :3]
                gt_rgb = ground_truth["diffuse"][:, :3]
                losses["DiffuseRegion"] = self.masked_l1_loss(
                    pred_rgb, gt_rgb, region
                ) + (1.0 - self.masked_ssim_loss(pred_rgb, gt_rgb, region))
                losses["DiffuseGradRegion"] = self._masked_grad_l1(
                    pred_rgb, gt_rgb, region
                )
        if (
            self.texture is not None
            and "inpaint_weight" in prediction
            and "diffuse" in prediction
        ):
            losses.update(
                self.texture(
                    prediction["diffuse"][:, :3],
                    prediction["inpaint_weight"],
                    ground_truth["diffuse"][:, :3] if "diffuse" in ground_truth else None,
                    valid,
                )
            )
        if "context_copy" in prediction and "diffuse" in ground_truth:
            # The attention's copy, decoded straight to RGB, against the clean
            # core: trains which visible positions it retrieves from.
            copied = prediction["context_copy_mask"] * valid
            if copied.sum() > 0:
                losses["ContextCopy"] = self.masked_l1_loss(
                    prediction["context_copy"], ground_truth["diffuse"][:, :3], copied
                )
        if "real_highlight" in ground_truth and "radiance" in prediction:
            # A clipped real highlight lost the surface under it: the radiance
            # there must reach the unmix's "lost" level so the core is filled.
            # Its size is unknown, so only a floor is taught.
            rgb_in = ground_truth["rgb_highlighted"]
            core = ground_truth["real_highlight"].float() * (
                rgb_in.amax(1, keepdim=True) >= 0.94
            ).float()
            radiance = prediction["radiance"].float()
            if core.shape[-2:] != radiance.shape[-2:]:
                core = F.interpolate(core, size=radiance.shape[-2:], mode="nearest")
            if core.sum() > 0:
                short = (self.real_radiance_floor - radiance.amax(1, keepdim=True)).relu()
                losses["RealRadiance"] = (short * core).sum() / core.sum()
        if "teacher_radiance_floor" in ground_truth and "radiance" in prediction:
            # Teacher-labelled real highlight: the linear light it adds is
            # only estimated, so the radiance is taught a lower bound (part of
            # the teacher's excess), never an exact value.
            floor = ground_truth["teacher_radiance_floor"].float()
            radiance = prediction["radiance"].float()
            if floor.shape[-2:] != radiance.shape[-2:]:
                floor = F.interpolate(floor, size=radiance.shape[-2:], mode="nearest")
            labelled = (floor > 0).float()
            if labelled.sum() > 0:
                short = (floor - radiance.amax(1, keepdim=True)).relu()
                losses["TeacherRadiance"] = (short * labelled).sum() / labelled.sum()
        if "dataset_hole" in ground_truth and "diffuse" in prediction:
            hole = ground_truth["dataset_hole"].float()
            losses["DatasetHoleFrac"] = hole.mean().detach()
            if hole.sum() > 0:
                losses["DatasetHoleBrightness"] = self._ring_brightness_hinge(
                    prediction["diffuse"][:, :3],
                    ground_truth["rgb_highlighted"],
                    hole,
                )
        return losses

    def _ring_brightness_hinge(self, pred, source, hole):
        """Penalize a repair brighter than the 90th-percentile luma of its ring.

        Args:
            pred: [B, 3, H, W] composite diffuse.
            source: [B, 3, H, W] network input, read only in the ring.
            hole: [B, 1, H, W] float dataset-highlight hole.

        Returns:
            Scalar mean hinge over hole pixels.
        """
        k = self.dataset_hole_ring | 1
        ring = (F.max_pool2d(hole, k, 1, k // 2) - hole).clamp(0, 1)  # [B, 1, H, W]
        weights = pred.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        pred_luma = (pred * weights).sum(1, keepdim=True)
        source_luma = (source * weights).sum(1, keepdim=True)
        terms = []
        for b in range(pred.shape[0]):
            inside = hole[b] > 0.5
            around = ring[b] > 0.5
            if not bool(inside.any()) or not bool(around.any()):
                continue
            bound = torch.quantile(source_luma[b][around].float(), 0.9).detach()
            excess = (pred_luma[b][inside] - bound - self.dataset_hole_margin).relu()
            terms.append(excess.mean())
        if not terms:
            return pred.new_zeros(())
        return torch.stack(terms).mean()

    def reconstruct_image(self, prediction, mask=None):
        """
        Reconstruct RGB image from predicted components.

        Args:
            prediction: Dict with keys like 'diffuse', 'specular', 'highlight'
                       - diffuse: (B, C, H, W) where C ∈ {3, 4}
                       - specular: (B, C, H, W) where C ∈ {3, 4} (optional)
                       - highlight: (B, 1, H, W) (optional)
            mask: (B, 1, H, W) optional mask to apply before composition

        Returns:
            reconstructed_rgb: (B, 3, H, W) reconstructed RGB image
        """
        return reconstruct_image_from_components(
            prediction=prediction,
            mask=mask,
            clamp_reconstruction=self.clamp_reconstruction,
        )
