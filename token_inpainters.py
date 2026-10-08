import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

####
### NAIVE LINEAR TOKEN INPAINTER
####


class _TinyMLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hid = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hid)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(hid, dim)

    def forward(self, x):
        return self.fc2(self.drop(self.act(self.fc1(x))))


class _TransformerBlk(nn.Module):
    def __init__(self, dim=768, heads=12, drop=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = _TinyMLP(dim, 4.0, drop)

    def forward(self, x, attn_bias=None):
        q = k = v = self.n1(x)
        if attn_bias is None:
            a, _ = self.attn(q, k, v, need_weights=False)
        else:
            # attn_bias: (B, N, N) added to logits; implement via attn_mask per batch
            # Fallback: no bias (PyTorch's MHA doesn't support per-batch logit bias directly)
            a, _ = self.attn(q, k, v, need_weights=False)
        x = x + a
        x = x + self.mlp(self.n2(x))
        return x


class TokenInpainter_Naive(nn.Module):
    """
    Completes masked patch tokens from context.
    Input:  T  = (B, N, C) tokens for a selected DINO layer
            pm = (B, N)    boolean mask at patch resolution (True = masked/hole)
    Output: X  = (B, N, C) refined tokens; we will take X at masked positions
    """

    def __init__(
        self,
        dim=768,
        depth=4,
        heads=16,
        drop=0.0,
        use_positional_encoding=True,
        use_final_norm=None,  # Not used in base TokenInpainter, but accepted for compatibility
        use_local_prior=None,  # Not used in base TokenInpainter, but accepted for compatibility
        seed_noise_std=None,  # Not used in base TokenInpainter, but accepted for compatibility
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [_TransformerBlk(dim, heads, drop) for _ in range(depth)]
        )
        self.out_proj = nn.Linear(dim, dim, bias=True)
        # Learnable mask token to seed missing positions (randomly initialized with truncated normal, std=0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        # Learnable indicator for masked positions (helps network identify holes)
        self.mask_indicator = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_indicator, std=0.02)
        # Enable fixed 2D sinusoidal positional encodings
        self.use_positional_encoding = use_positional_encoding

    def forward(self, T: torch.Tensor, patch_inpaint_mask: torch.Tensor):
        # T: [B, N, C], patch_inpaint_mask: [B, N] (True = hole)
        B, N, C = T.shape
        mask = patch_inpaint_mask.unsqueeze(-1)  # [B, N, 1]
        mask_tok = self.mask_token  # [1, 1, C]
        # Seed masked positions with learned token, keep context as-is
        T_seed = torch.where(mask, mask_tok.expand(B, N, C), T)

        # Add positional encodings (crucial for spatial reasoning in attention)
        if self.use_positional_encoding:
            hw = int(N**0.5)
            if hw * hw != N:
                hw = int(round(N**0.5))
            pos = self._build_2d_sincos_pos_embed(hw, hw, C, T_seed.device)  # [1,N,C]
            T_seed = T_seed + pos

        # Add explicit masked-position indicator
        T_seed = T_seed + torch.where(
            mask,
            self.mask_indicator.expand(B, N, C),
            torch.zeros_like(T_seed),
        )
        X = T_seed
        for blk in self.blocks:
            X = blk(X)
        # Expected shape after projection: [B, N, C]
        return self.out_proj(X)

    @staticmethod
    def _build_2d_sincos_pos_embed(
        h: int, w: int, dim: int, device: torch.device
    ) -> torch.Tensor:
        """
        Create 2D sinusoidal positional embeddings of shape [1, h*w, dim].
        """
        assert dim % 2 == 0, "positional dim must be even"
        half = dim // 2
        emb_h = TokenInpainter_Naive._build_1d_sincos_embed(
            half, h, device
        )  # [h, half]
        emb_w = TokenInpainter_Naive._build_1d_sincos_embed(
            half, w, device
        )  # [w, half]
        emb_h = emb_h[:, None, :].expand(h, w, half)
        emb_w = emb_w[None, :, :].expand(h, w, half)
        pos = torch.cat([emb_h, emb_w], dim=-1).reshape(1, h * w, dim)
        return pos

    @staticmethod
    def _build_1d_sincos_embed(
        dim: int, length: int, device: torch.device
    ) -> torch.Tensor:
        assert dim % 2 == 0, "1D pos dim must be even"
        positions = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(
            1
        )  # [L,1]
        div_term = torch.exp(
            torch.arange(0, dim, 2, device=device, dtype=torch.float32)
            * (-(torch.log(torch.tensor(10000.0, device=device))))
            / (dim // 2)
        )  # [dim/2]
        angles = positions * div_term  # [L, dim/2]
        emb = torch.empty((length, dim), device=device, dtype=torch.float32)
        emb[:, 0::2] = torch.sin(angles)
        emb[:, 1::2] = torch.cos(angles)
        return emb


####
### TOKEN INPAINTER WITH FIXED LOCAL MEAN PRIOR
####


class _PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x):
        return self.fn(self.norm(x))


class _MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hid = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hid)
        self.fc2 = nn.Linear(hid, dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class _SelfAttn(nn.Module):
    def __init__(self, dim, heads=8, drop=0.0, bias=True):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            dim, heads, dropout=drop, bias=bias, batch_first=True
        )

    def forward(self, x):
        # full self-attention over all tokens; no key padding/masking
        out, _ = self.attn(x, x, x, need_weights=False)
        return out


class _TransformerBlk(nn.Module):
    def __init__(self, dim, heads=8, drop=0.0, mlp_ratio=4.0):
        super().__init__()
        self.attn = _PreNorm(dim, _SelfAttn(dim, heads, drop))
        self.mlp = _PreNorm(dim, _MLP(dim, mlp_ratio, drop))

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x


# --------- positionals + fixed local mean prior (depthwise) ---------


def _build_1d_sincos_embed(dim: int, length: int, device: torch.device) -> torch.Tensor:
    assert dim % 2 == 0
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)  # [L,1]
    i = torch.arange(0, dim, 2, device=device, dtype=torch.float32)
    div = torch.exp(-(math.log(10000.0)) * i / (dim // 2))
    ang = pos * div
    emb = torch.empty((length, dim), device=device, dtype=torch.float32)
    emb[:, 0::2] = torch.sin(ang)
    emb[:, 1::2] = torch.cos(ang)
    return emb


def _build_2d_sincos_pos_embed(
    h: int, w: int, dim: int, device: torch.device
) -> torch.Tensor:
    assert dim % 2 == 0
    half = dim // 2
    eh = _build_1d_sincos_embed(half, h, device)[:, None, :].expand(h, w, half)
    ew = _build_1d_sincos_embed(half, w, device)[None, :, :].expand(h, w, half)
    return torch.cat([eh, ew], dim=-1).reshape(1, h * w, dim)


def _local_mean_prior(T, patch_inpaint_mask, H, W, k=3):
    """
    Depthwise box-filter local mean of *visible* neighbors for masked seeds.
    T: [B,N,C], patch_inpaint_mask: [B,N] (True=masked). Returns [B,N,C].
    """
    B, N, C = T.shape
    x = T.transpose(1, 2).reshape(B, C, H, W)  # B,C,H,W
    vis = (
        torch.logical_not(patch_inpaint_mask).float().reshape(B, 1, H, W)
    )  # B,1,H,W  (1 = visible)
    pad = k // 2
    kernel = torch.ones(1, 1, k, k, device=T.device, dtype=T.dtype)

    # per-channel numerator via depthwise conv
    num = F.conv2d(x * vis, kernel.expand(C, 1, k, k), padding=pad, groups=C)  # B,C,H,W
    den = F.conv2d(vis, kernel, padding=pad).clamp_min(1e-4)  # B,1,H,W
    den = den.repeat(1, C, 1, 1)  # B,C,H,W

    mean = (num / den).reshape(B, C, N).transpose(1, 2)  # B,N,C
    return mean


def _iterative_mean_prior(T, patch_inpaint_mask, H, W, k=5, iters=1):
    """
    Diffusion-style fill of masked seeds: iteratively propagate the box-mean of
    *known* neighbours into the hole, promoting freshly-filled positions to
    "known" between iterations so context flows from the boundary toward the
    interior.

    With iters == 1 this is identical to _local_mean_prior (masked positions get
    the mean of their visible neighbours, deep-interior positions get ~0). With
    iters > 1 the boundary context diffuses inward, so deep-interior masked
    tokens in *large* holes receive a meaningful, spatially-varying seed instead
    of collapsing to a constant ~0 vector — which is what the decoder otherwise
    renders as a flat gray patch with visible patch seams.

    T: [B,N,C], patch_inpaint_mask: [B,N] (True = masked/hole). Returns [B,N,C].
    """
    B, N, C = T.shape
    x = T.transpose(1, 2).reshape(B, C, H, W)  # B,C,H,W
    mask = patch_inpaint_mask.reshape(B, 1, H, W).bool()  # True = hole
    known = torch.logical_not(mask).to(T.dtype)  # 1 = visible/known
    val = x * known  # zero out the holes; visible positions keep their tokens
    pad = k // 2
    kernel = torch.ones(1, 1, k, k, device=T.device, dtype=T.dtype)
    eps = 1e-4
    for _ in range(max(1, int(iters))):
        # depthwise box-sum of currently-known values, normalized by known count
        num = F.conv2d(val * known, kernel.expand(C, 1, k, k), padding=pad, groups=C)
        den = F.conv2d(known, kernel, padding=pad)  # B,1,H,W
        mean = num / den.clamp_min(eps).repeat(1, C, 1, 1)
        reached = (den > eps) & mask  # holes that now touch ≥1 known neighbour
        reached_c = reached.repeat(1, C, 1, 1)
        val = torch.where(reached_c, mean, val)  # fill reachable holes
        known = torch.where(reached, torch.ones_like(known), known)
    return val.reshape(B, C, N).transpose(1, 2)  # B,N,C


class TokenInpainter_Prior(nn.Module):
    """
    Completes masked patch tokens from context.
    Input:  T  = (B, N, C) tokens for a selected DINO layer
            pm = (B, N)    boolean mask at patch resolution (True = masked/hole)
    Output: X  = (B, N, C) refined tokens; downstream will take masked positions.
    """

    def __init__(
        self,
        dim=768,
        depth=4,
        heads=16,
        drop=0.1,
        use_positional_encoding=True,
        use_final_norm=True,
        use_local_prior=True,
        local_prior_weight=0.5,
        seed_noise_std=0.01,
        local_prior_kernel=15,
        prior_fill_iters=1,
        num_layers=4,
        use_layer_embedding=False,
        predict_prior_residual=False,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [_TransformerBlk(dim, heads, drop) for _ in range(depth)]
        )
        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.predict_prior_residual = bool(predict_prior_residual)
        if self.predict_prior_residual:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.mask_indicator = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_indicator, std=0.02)
        self.use_positional_encoding = use_positional_encoding
        # v2: the same inpainter is applied to every selected DINO layer, but the
        # token statistics differ a lot between layer 3 and layer 12. A learned
        # per-layer embedding (added to every token) tells the network which
        # layer it is completing. Zero-initialised so a v1 checkpoint loaded with
        # strict=False behaves identically at step 0.
        self.layer_embed = (
            nn.Parameter(torch.zeros(int(num_layers), 1, 1, dim))
            if use_layer_embedding
            else None
        )

        # internal niceties (do NOT change mask semantics)
        self._final_norm = nn.LayerNorm(dim) if use_final_norm else None
        self._use_local_prior = use_local_prior  # only affects masked seeds
        self._seed_noise_std = seed_noise_std  # small train-time noise on masked seeds
        self._local_prior_weight = local_prior_weight
        self._prior_kernel = local_prior_kernel
        # Number of diffusion iterations used to propagate the local-mean prior
        # into the interior of large holes (1 == legacy single box-filter prior).
        self._prior_fill_iters = int(prior_fill_iters)

    def forward(
        self, T: torch.Tensor, patch_inpaint_mask: torch.Tensor, layer_idx=None
    ):
        # T: [B,N,C], patch_inpaint_mask: [B,N] (True = hole)
        # layer_idx: optional int index of the DINO layer being completed (v2
        #            layer embedding; ignored when use_layer_embedding=False).
        B, N, C = T.shape
        device = T.device

        # infer (H,W) like your original; require perfect square
        hw = int(round(N**0.5))
        assert hw * hw == N, (
            "Token count N must be a perfect square (pass flattened grid)."
        )
        H = W = hw

        mask = patch_inpaint_mask.unsqueeze(-1)  # [B,N,1]

        # Seed masked positions with learned token on the positions indicated by the mask
        T_seed = torch.where(mask, self.mask_token.expand(B, N, C), T)

        # Blend the local mean prior on the masked positions (does not alter visible tokens)
        if self._use_local_prior or self.predict_prior_residual:
            mean_prior = _iterative_mean_prior(
                T,
                patch_inpaint_mask,
                H,
                W,
                k=self._prior_kernel,
                iters=self._prior_fill_iters,
            )
        if self._use_local_prior:
            T_seed = torch.where(
                mask,
                (1.0 - self._local_prior_weight) * T_seed
                + self._local_prior_weight * mean_prior,
                T_seed,
            )

        # tiny stochasticity on masked seeds during training (robustness)
        if self.training and self._seed_noise_std > 0:
            noise = torch.randn_like(T_seed) * self._seed_noise_std
            T_seed = torch.where(mask, T_seed + noise, T_seed)

        # Add positionals to all tokens
        if self.use_positional_encoding:
            pos = _build_2d_sincos_pos_embed(H, W, C, device).expand(B, N, C)
            X = T_seed + pos
        else:
            X = T_seed

        # Addmask indicator only at masked sites
        X = X + torch.where(
            mask, self.mask_indicator.expand(B, N, C), torch.zeros_like(X)
        )

        # v2: per-layer embedding on all tokens
        if self.layer_embed is not None and layer_idx is not None:
            li = int(layer_idx) % self.layer_embed.shape[0]
            X = X + self.layer_embed[li]

        # full self-attention across all tokens (NO key padding/masking) — same as your behavior
        for blk in self.blocks:
            X = blk(X)

        # Apply final normalization if enabled
        if self._final_norm is not None:
            X = self._final_norm(X)

        # project ALL tokens
        prediction = self.out_proj(X)
        if self.predict_prior_residual:
            prediction = prediction + torch.where(mask, mean_prior, T)
        return prediction


import torch.nn as nn


class TokenInpainter_Blended(nn.Module):
    """
    Token inpainter with soft boundary blending to eliminate visible seams.

    Applies feathered blending at masked tokens near boundaries:
    - Interior masked tokens: 100% inpainted
    - Boundary masked tokens: smooth blend between inpainted and original
    - Visible tokens: returned as inpainted (downstream will replace with original)

    This maintains the same input/output contract as Naive and Prior versions.
    """

    def __init__(
        self,
        dim=768,
        depth=4,
        heads=16,
        drop=0.1,
        use_positional_encoding=True,
        use_final_norm=True,
        use_local_prior=True,
        seed_noise_std=0.01,
        blend_border_width=3,  # Width of blending zone in patches
        blend_kernel_size=5,  # Kernel size for distance approximation
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [_TransformerBlk(dim, heads, drop) for _ in range(depth)]
        )
        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.mask_indicator = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_indicator, std=0.02)
        self.use_positional_encoding = use_positional_encoding

        self._final_norm = nn.LayerNorm(dim) if use_final_norm else None
        self._use_local_prior = use_local_prior
        self._seed_noise_std = seed_noise_std

        # Boundary blending parameters
        self.blend_border_width = blend_border_width
        self.blend_kernel_size = blend_kernel_size

    def forward(self, T: torch.Tensor, pm_bool: torch.Tensor):
        """
        Args:
            T: [B, N, C] - input tokens
            pm_bool: [B, N] - boolean mask (True = masked/hole)

        Returns:
            [B, N, C] - refined tokens at all positions
        """
        B, N, C = T.shape
        device = T.device

        hw = int(round(N**0.5))
        assert hw * hw == N, "Token count N must be a perfect square"
        H = W = hw

        mask = pm_bool.unsqueeze(-1)  # [B, N, 1]

        # === STEP 1: Seed masked positions ===
        T_seed = torch.where(mask, self.mask_token.expand(B, N, C), T)

        if self._use_local_prior:
            mean_prior = _local_mean_prior(T, pm_bool, H, W, k=5)  # [B, N, C]
            T_seed = torch.where(mask, 0.5 * T_seed + 0.5 * mean_prior, T_seed)

        if self.training and self._seed_noise_std > 0:
            noise = torch.randn_like(T_seed) * self._seed_noise_std  # [B, N, C]
            T_seed = torch.where(mask, T_seed + noise, T_seed)

        # === STEP 2: Add positionals + mask indicator ===
        if self.use_positional_encoding:
            pos = _build_2d_sincos_pos_embed(H, W, C, device)  # [1, N, C]
            pos = pos.expand(B, N, C)
            X = T_seed + pos
        else:
            X = T_seed

        X = X + torch.where(
            mask, self.mask_indicator.expand(B, N, C), torch.zeros_like(X)
        )

        # === STEP 3: Transformer processing ===
        for blk in self.blocks:
            X = blk(X)

        if self._final_norm is not None:
            X = self._final_norm(X)

        X_inpainted = self.out_proj(X)  # [B, N, C]

        # === STEP 4: Soft boundary blending ===
        # Compute blend weights for masked tokens based on distance from boundary
        blend_weights = self._compute_blend_weights(pm_bool, H, W)  # [B, N, 1]

        # Apply blending only at masked positions
        # blend_weights: 0.0 = use original T, 1.0 = use inpainted X
        X_blended = blend_weights * X_inpainted + (1.0 - blend_weights) * T  # [B, N, C]

        # At masked positions: use blended result
        # At visible positions: use inpainted (downstream will replace with original T)
        X_final = torch.where(mask, X_blended, X_inpainted)  # [B, N, C]

        return X_final

    def _compute_blend_weights(
        self, pm_bool: torch.Tensor, H: int, W: int
    ) -> torch.Tensor:
        """
        Compute soft blending weights for masked tokens based on distance from boundary.

        Interior masked tokens → weight = 1.0 (use inpainted)
        Boundary masked tokens → weight < 1.0 (blend with original)
        Visible tokens → weight irrelevant (will use X_inpainted regardless)

        Args:
            pm_bool: [B, N] - boolean mask (True = masked)
            H, W: spatial dimensions

        Returns:
            [B, N, 1] - blend weights in [0, 1]
        """
        B, N = pm_bool.shape

        # Reshape to spatial: [B, 1, H, W]
        mask_spatial = pm_bool.float().reshape(B, 1, H, W)

        # Compute distance from each masked pixel to nearest boundary
        distance = self._distance_from_boundary(mask_spatial, H, W)  # [B, 1, H, W]

        # Convert distance to blend weight using smooth transition
        # distance = 0 (at boundary) → weight ≈ 0.0 (use original)
        # distance ≥ blend_border_width (interior) → weight = 1.0 (use inpainted)
        max_dist = float(self.blend_border_width)

        # Smooth sigmoid-like transition
        # weight = smoothstep(distance / max_dist)
        t = (distance / max_dist).clamp(0.0, 1.0)  # [B, 1, H, W]
        weights = t * t * (3.0 - 2.0 * t)  # Smoothstep interpolation

        # Reshape back: [B, N, 1]
        weights = weights.reshape(B, N, 1)

        return weights

    def _distance_from_boundary(
        self, mask: torch.Tensor, H: int, W: int
    ) -> torch.Tensor:
        """
        Approximate distance (in patches) from each masked pixel to mask boundary.
        Uses iterative erosion to compute distance transform.

        Args:
            mask: [B, 1, H, W] - float mask (1.0 = masked)

        Returns:
            [B, 1, H, W] - distance map (0 at boundary, max at interior)
        """
        mask.shape[0]
        device = mask.device

        # Initialize distance map
        distance = torch.zeros_like(mask)  # [B, 1, H, W]
        current_mask = mask.clone()

        k = self.blend_kernel_size
        pad = k // 2

        # Erosion kernel: all ones
        kernel = torch.ones(1, 1, k, k, device=device, dtype=mask.dtype)

        max_iter = self.blend_border_width + 1

        for d in range(max_iter):
            # Pixels in current_mask but not in eroded mask are at distance d
            if d > 0:
                # Erode: convolve and threshold (keep only fully surrounded pixels)
                neighbor_sum = F.conv2d(
                    current_mask, kernel, padding=pad
                )  # [B, 1, H, W]
                eroded = (
                    neighbor_sum >= k * k - 0.5
                ).float()  # All neighbors must be masked

                # Pixels lost in erosion are at distance d from boundary
                boundary_ring = (current_mask > 0.5) & (eroded < 0.5)  # [B, 1, H, W]
                distance = torch.where(
                    boundary_ring, torch.full_like(distance, float(d)), distance
                )

                current_mask = eroded

                # Early exit if mask fully eroded
                if current_mask.sum() == 0:
                    break

        # Remaining interior pixels get maximum distance
        interior = current_mask > 0.5
        distance = torch.where(
            interior, torch.full_like(distance, float(max_iter)), distance
        )

        return distance


####
### MAT TOKEN INPAINTER
### Mask-aware transformer (Li et al., CVPR 2022) on a square DINO token grid.
### Partial-conv stem, then five Swin stages [2, 3, 4, 3, 2] at H -> H/2 -> H/4 -> H/2 -> H.
### Known tokens are copied back. There is no context prior.
####


def _stage_depths(depth: int) -> list[int]:
    """Spread ``depth`` blocks over MAT's 5 stages. ``depth=14`` is ``[2, 3, 4, 3, 2]``."""
    if depth < 5:
        raise ValueError(f"TokenInpainter_MAT needs at least 5 blocks, got {depth}.")
    if depth == 14:
        return [2, 3, 4, 3, 2]
    counts = [1, 1, 1, 1, 1]
    order = (2, 1, 3, 0, 4)
    for i in range(depth - 5):
        counts[order[i % 5]] += 1
    return counts


class FullyConnectedLayer(nn.Module):
    """MAT ``FullyConnectedLayer``: fan-in scaled weight, optional leaky ReLU."""

    def __init__(self, in_features: int, out_features: int, activation: str = "linear"):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))  # [out, in]
        self.bias = nn.Parameter(torch.zeros(out_features))  # [out]
        self.activation = activation
        self.weight_gain = 1.0 / math.sqrt(in_features)
        self.act_gain = math.sqrt(2.0) if activation == "lrelu" else 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., in_features] -> [..., out_features]
        out = x.matmul(self.weight.t() * self.weight_gain) + self.bias
        if self.activation == "lrelu":
            out = F.leaky_relu(out, 0.2) * self.act_gain
        return out


class Conv2dLayer(nn.Module):
    """MAT ``Conv2dLayer`` without the StyleGAN resample kernels.

    ``up`` nearest-upsamples before a same-size conv. ``down`` is a strided conv.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        activation: str = "linear",
        up: int = 1,
        down: int = 1,
    ):
        super().__init__()
        self.up = int(up)
        self.down = int(down)
        self.activation = activation
        self.padding = kernel_size // 2
        self.weight_gain = 1.0 / math.sqrt(in_channels * kernel_size * kernel_size)
        self.act_gain = math.sqrt(2.0) if activation == "lrelu" else 1.0
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        )  # [O, I, K, K]
        self.bias = nn.Parameter(torch.zeros(out_channels))  # [O]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, I, H, W]
        weight = self.weight * self.weight_gain
        if self.up > 1:
            x = F.interpolate(x, scale_factor=self.up, mode="nearest")
        stride = self.down if self.down > 1 else 1
        x = F.conv2d(x, weight, None, stride=stride, padding=self.padding)
        x = x + self.bias.view(1, -1, 1, 1)
        if self.activation == "lrelu":
            x = F.leaky_relu(x, 0.2) * self.act_gain
        return x


class Conv2dLayerPartial(nn.Module):
    """Convolution renormalized by the count of valid inputs in the window.

    ``mask`` is 1 on valid positions. The returned mask is 1 wherever the window
    saw a valid input, which is how MAT grows the known region.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        activation: str = "lrelu",
        up: int = 1,
        down: int = 1,
    ):
        super().__init__()
        self.conv = Conv2dLayer(
            in_channels,
            out_channels,
            kernel_size,
            activation=activation,
            up=up,
            down=down,
        )
        self.register_buffer(
            "weight_maskUpdater",
            torch.ones(1, 1, kernel_size, kernel_size),
            persistent=False,
        )
        self.slide_winsize = float(kernel_size * kernel_size)
        self.stride = int(down)
        self.padding = kernel_size // 2

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # x: [B, C, H, W]. mask: [B, 1, H, W] or None.
        if mask is None:
            return self.conv(x), None
        with torch.no_grad():
            updater = self.weight_maskUpdater.to(dtype=x.dtype, device=x.device)
            if self.conv.up > 1:
                mask_for_count = F.interpolate(
                    mask, scale_factor=self.conv.up, mode="nearest"
                )
                stride = 1
            else:
                mask_for_count = mask
                stride = self.stride
            update_mask = F.conv2d(
                mask_for_count, updater, stride=stride, padding=self.padding
            )  # [B, 1, H', W']
            mask_ratio = self.slide_winsize / (update_mask + 1e-8)
            update_mask = update_mask.clamp(0, 1)
            mask_ratio = mask_ratio * update_mask
        return self.conv(x) * mask_ratio, update_mask


def token2feature(x: torch.Tensor, x_size: tuple[int, int]) -> torch.Tensor:
    """[B, N, C] -> [B, C, H, W]."""
    batch, _, channels = x.shape
    height, width = x_size
    return x.transpose(1, 2).reshape(batch, channels, height, width)


def feature2token(x: torch.Tensor) -> torch.Tensor:
    """[B, C, H, W] -> [B, H*W, C]."""
    batch, channels, height, width = x.shape
    return x.reshape(batch, channels, height * width).transpose(1, 2)


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """[B, H, W, C] -> [B * nH * nW, window, window, C]."""
    batch, height, width, channels = x.shape
    x = x.view(
        batch,
        height // window_size,
        window_size,
        width // window_size,
        window_size,
        channels,
    )
    return (
        x.permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(-1, window_size, window_size, channels)
    )


def window_reverse(
    windows: torch.Tensor, window_size: int, height: int, width: int
) -> torch.Tensor:
    """[B * nH * nW, window, window, C] -> [B, H, W, C]."""
    channels = windows.shape[-1]
    n_h, n_w = height // window_size, width // window_size
    batch = windows.shape[0] // (n_h * n_w)
    x = windows.view(batch, n_h, n_w, window_size, window_size, channels)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(batch, height, width, channels)


def _swin_attn_mask(
    height: int, width: int, window: int, shift: int, device: torch.device
) -> torch.Tensor | None:
    """-100 between tokens that share a rolled window but not a real window. [nW, N, N]."""
    if shift <= 0:
        return None
    img_mask = torch.zeros((1, height, width, 1), device=device)  # [1, H, W, 1]
    h_slices = (slice(0, -window), slice(-window, -shift), slice(-shift, None))
    w_slices = (slice(0, -window), slice(-window, -shift), slice(-shift, None))
    region = 0
    for h_slice in h_slices:
        for w_slice in w_slices:
            img_mask[:, h_slice, w_slice, :] = region
            region += 1
    regions = window_partition(img_mask, window).reshape(-1, window * window)  # [nW, N]
    attn_mask = regions.unsqueeze(1) - regions.unsqueeze(2)  # [nW, N, N]
    return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(
        attn_mask == 0, 0.0
    )


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = FullyConnectedLayer(in_features, hidden_features, activation="lrelu")
        self.fc2 = FullyConnectedLayer(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, C]
        return self.drop(self.fc2(self.drop(self.fc1(x))))


class WindowAttention(nn.Module):
    """MAT window attention. Invalid keys (mask 0) receive a -100 logit bias."""

    def __init__(
        self, dim: int, num_heads: int, attn_drop: float = 0.0, proj_drop: float = 0.0
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} must divide heads {num_heads}.")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.q = FullyConnectedLayer(dim, dim)
        self.k = FullyConnectedLayer(dim, dim)
        self.v = FullyConnectedLayer(dim, dim)
        self.proj = FullyConnectedLayer(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        x: torch.Tensor,
        mask_windows: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        x: [B*nW, N, C]. mask_windows: [B*nW, N, 1], 1 = valid key.
        attn_mask: [nW, N, N] shifted-window mask, or None.
        """
        batch_windows, length, channels = x.shape
        heads, head_dim = self.num_heads, self.head_dim
        norm_x = F.normalize(x, p=2.0, dim=-1)
        q = (
            self.q(norm_x)
            .reshape(batch_windows, length, heads, head_dim)
            .permute(0, 2, 1, 3)
        )
        k = (
            self.k(norm_x)
            .reshape(batch_windows, length, heads, head_dim)
            .permute(0, 2, 3, 1)
        )
        v = (
            self.v(x)
            .reshape(batch_windows, length, heads, head_dim)
            .permute(0, 2, 1, 3)
        )
        attn = (q @ k) * self.scale  # [B*nW, heads, N, N]

        if attn_mask is not None:
            n_windows = attn_mask.shape[0]
            attn = attn.view(
                -1, n_windows, heads, length, length
            ) + attn_mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, heads, length, length)

        if mask_windows is not None:
            key_bias = (
                mask_windows.squeeze(-1).unsqueeze(1).unsqueeze(1)
            )  # [B*nW, 1, 1, N]
            attn = attn + key_bias.masked_fill(key_bias == 0, -100.0).masked_fill(
                key_bias == 1, 0.0
            )
            with torch.no_grad():
                # A window with any valid token becomes valid everywhere. [B*nW, N, 1]
                mask_windows = (
                    mask_windows.sum(dim=1, keepdim=True)
                    .clamp(0, 1)
                    .repeat(1, length, 1)
                )

        attn = self.attn_drop(torch.softmax(attn, dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(batch_windows, length, channels)
        return self.proj_drop(self.proj(out)), mask_windows


class SwinTransformerBlock(nn.Module):
    """One MAT Swin block: shifted-window attention, channel fuse, then the MLP.

    ``shift_size > 0`` rolls the grid. The attention mask stops a rolled window
    from mixing tokens that were not neighbors. ``mask`` is 1 on valid tokens.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 7,
        shift_size: int = 0,
        mlp_ratio: float = 2.0,
        drop: float = 0.0,
    ):
        super().__init__()
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)
        self.attn = WindowAttention(dim, num_heads, attn_drop=drop, proj_drop=drop)
        self.fuse = FullyConnectedLayer(dim * 2, dim, activation="lrelu")
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop)

    def _window_and_shift(self, height: int, width: int) -> tuple[int, int]:
        if min(height, width) <= self.window_size:
            return min(height, width), 0
        if height % self.window_size or width % self.window_size:
            raise ValueError(
                f"Token grid {(height, width)} is not divisible by window {self.window_size}."
            )
        return self.window_size, min(self.shift_size, self.window_size // 2)

    def forward(
        self,
        x: torch.Tensor,
        x_size: tuple[int, int],
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # x: [B, H*W, C]. mask: [B, H*W, 1] or None.
        height, width = x_size
        batch, length, channels = x.shape
        if length != height * width:
            raise ValueError(f"Token length {length} != {height} * {width}.")
        window, shift = self._window_and_shift(height, width)
        shortcut = x
        x = x.view(batch, height, width, channels)
        if mask is not None:
            mask = mask.view(batch, height, width, 1)

        if shift > 0:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))
            if mask is not None:
                mask = torch.roll(mask, shifts=(-shift, -shift), dims=(1, 2))

        windows = window_partition(x, window).reshape(-1, window * window, channels)
        if mask is not None:
            mask_windows = window_partition(mask, window).reshape(
                -1, window * window, 1
            )
        else:
            mask_windows = None
        attn_mask = _swin_attn_mask(height, width, window, shift, x.device)
        windows, mask_windows = self.attn(windows, mask_windows, attn_mask)

        windows = windows.view(-1, window, window, channels)
        x = window_reverse(windows, window, height, width)
        if mask is not None:
            mask = window_reverse(
                mask_windows.view(-1, window, window, 1), window, height, width
            )

        if shift > 0:
            x = torch.roll(x, shifts=(shift, shift), dims=(1, 2))
            if mask is not None:
                mask = torch.roll(mask, shifts=(shift, shift), dims=(1, 2))

        x = x.reshape(batch, height * width, channels)
        x = self.mlp(self.fuse(torch.cat([shortcut, x], dim=-1)))
        if mask is not None:
            mask = mask.reshape(batch, height * width, 1)
        return x, mask


class PatchMerging(nn.Module):
    def __init__(self, dim: int, down: int = 2):
        super().__init__()
        self.conv = Conv2dLayerPartial(
            dim, dim, kernel_size=3, activation="lrelu", down=down
        )

    def forward(self, x, x_size, mask=None):
        # x: [B, H*W, C] -> [B, H'*W', C]
        x = token2feature(x, x_size)
        if mask is not None:
            mask = token2feature(mask, x_size)
        x, mask = self.conv(x, mask)
        x_size = (x.shape[-2], x.shape[-1])
        x = feature2token(x)
        if mask is not None:
            mask = feature2token(mask)
        return x, x_size, mask


class PatchUpsampling(nn.Module):
    def __init__(self, dim: int, up: int = 2):
        super().__init__()
        self.conv = Conv2dLayerPartial(
            dim, dim, kernel_size=3, activation="lrelu", up=up
        )

    def forward(self, x, x_size, mask=None):
        # x: [B, H*W, C] -> [B, H'*W', C]
        x = token2feature(x, x_size)
        if mask is not None:
            mask = token2feature(mask, x_size)
        x, mask = self.conv(x, mask)
        x_size = (x.shape[-2], x.shape[-1])
        x = feature2token(x)
        if mask is not None:
            mask = feature2token(mask)
        return x, x_size, mask


class BasicLayer(nn.Module):
    """One MAT stage: optional merge, Swin blocks, then a partial-conv residual."""

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int,
        downsample: nn.Module | None = None,
        mlp_ratio: float = 2.0,
        drop: float = 0.0,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.use_checkpoint = bool(use_checkpoint)
        self.downsample = downsample
        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (block_idx % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    drop=drop,
                )
                for block_idx in range(depth)
            ]
        )
        self.conv = Conv2dLayerPartial(dim, dim, kernel_size=3, activation="lrelu")

    def forward(self, x, x_size, mask=None):
        # x: [B, H*W, C]. mask: [B, H*W, 1] or None.
        if self.downsample is not None:
            x, x_size, mask = self.downsample(x, x_size, mask)
        identity = x
        for block in self.blocks:
            if self.use_checkpoint and self.training:
                x, mask = checkpoint(block, x, x_size, mask, use_reentrant=False)
            else:
                x, mask = block(x, x_size, mask)
        feat = token2feature(x, x_size)  # [B, C, H, W]
        if mask is not None:
            mask = token2feature(mask, x_size)
        feat, mask = self.conv(feat, mask)
        x = feature2token(feat) + identity  # [B, H*W, C]
        if mask is not None:
            mask = feature2token(mask)
        return x, x_size, mask


class TokenInpainter_MAT(nn.Module):
    """Complete a masked DINO token grid with MAT's first-stage transformer.

    Args:
        tokens: [B, N, C], N = H * H, H divisible by 4.
        hole: [B, N] bool, True = missing. MAT's mask is the complement
            (1 = valid). Hole tokens are zeroed before the stem.
    """

    def __init__(
        self,
        dim: int = 1024,
        depth: int = 14,
        heads: int = 16,
        drop: float = 0.0,
        hidden_dim: int = 256,
        window_sizes: list[int] | None = None,
        gradient_checkpointing: bool = False,
        num_layers: int = 4,
        use_layer_embedding: bool = False,
    ):
        super().__init__()
        self.depths = _stage_depths(depth)
        self.hidden_dim = int(hidden_dim)
        windows = list(window_sizes or [7, 14, 14, 14, 7])
        if len(windows) != 5:
            raise ValueError(f"window_sizes must have 5 entries, got {len(windows)}.")
        if self.hidden_dim % int(heads) != 0:
            raise ValueError(f"hidden_dim {self.hidden_dim} must divide heads {heads}.")
        # MAT concatenates the known-region mask as an extra channel.
        self.conv_first = Conv2dLayerPartial(
            in_channels=dim + 1,
            out_channels=self.hidden_dim,
            kernel_size=3,
            activation="lrelu",
        )
        # ratios [1, 1/2, 1/2, 2, 2]: full grid, down, down, up, up.
        ratios = (1.0, 0.5, 0.5, 2.0, 2.0)
        stages = []
        for index, n_blocks in enumerate(self.depths):
            ratio = ratios[index]
            if ratio < 1:
                merge = PatchMerging(self.hidden_dim, down=int(1 / ratio))
            elif ratio > 1:
                merge = PatchUpsampling(self.hidden_dim, up=int(ratio))
            else:
                merge = None
            stages.append(
                BasicLayer(
                    dim=self.hidden_dim,
                    depth=n_blocks,
                    num_heads=int(heads),
                    window_size=int(windows[index]),
                    downsample=merge,
                    drop=float(drop),
                    use_checkpoint=bool(gradient_checkpointing),
                )
            )
        self.tran = nn.ModuleList(stages)
        self.output_proj = FullyConnectedLayer(self.hidden_dim, dim)
        # One MAT completes every selected DINO layer. A per-layer embedding on
        # the stem output tells it which one. Zero-initialised: checkpoints
        # without it load with strict=False and behave identically at step 0.
        self.layer_embed = (
            nn.Parameter(torch.zeros(int(num_layers), 1, 1, self.hidden_dim))
            if use_layer_embedding
            else None
        )

    def _mat_valid_mask(self, hole: torch.Tensor) -> torch.Tensor:
        """Tokens treated as known by MAT's partial conv and attention.

        This mask controls the information the transformer can read, *not*
        which tokens the caller replaces. The default is standard MAT.
        """
        return ~hole.bool()

    def forward(
        self, tokens: torch.Tensor, hole: torch.Tensor, layer_idx: int | None = None
    ) -> torch.Tensor:
        """
        tokens: [B, N, C]. hole: [B, N] True = missing.
        Returns [B, N, C]. ``layer_idx`` is accepted so the shared caller can pass the DINO layer.
        """
        batch, count, channels = tokens.shape
        side = int(round(count**0.5))
        if side * side != count or side % 4 != 0:
            raise ValueError(f"Token count {count} must be a square divisible by 4.")
        grid = tokens.transpose(1, 2).reshape(
            batch, channels, side, side
        )  # [B, C, H, H]
        valid = (
            self._mat_valid_mask(hole)
            .reshape(batch, 1, side, side)
            .to(dtype=grid.dtype)
        )  # [B, 1, H, H]
        # MAT stem input: [mask - 0.5, features * mask].
        stem = torch.cat([valid - 0.5, grid * valid], dim=1)  # [B, C+1, H, H]
        feat, valid = self.conv_first(stem, valid)  # [B, hidden, H, H], [B, 1, H, H]
        x = feature2token(feat)  # [B, N, hidden]
        mask = feature2token(valid)  # [B, N, 1]
        if self.layer_embed is not None and layer_idx is not None:
            x = x + self.layer_embed[int(layer_idx) % self.layer_embed.shape[0]]
        x_size = (side, side)
        skips = []
        mid = len(self.tran) // 2
        for index, block in enumerate(self.tran):
            if index < mid:
                x, x_size, mask = block(x, x_size, mask)
                skips.append(x)
            elif index > mid:
                x, x_size, _ = block(x, x_size, None)
                x = x + skips[mid - index]  # [B, N, hidden]
            else:
                x, x_size, _ = block(x, x_size, None)
        pred = self.output_proj(x)  # [B, N, C]
        known = (~hole.bool()).unsqueeze(-1)  # [B, N, 1]
        return torch.where(known, tokens, pred)


class TokenInpainter_MATResidual(TokenInpainter_MAT):
    """MAT context network that learns a correction to a partially observed token.

    Highlights do not remove the entire pixel as conventional inpainting does:
    the corrupted DINO feature still carries colour and structure. MAT's
    mask-aware transformer sees only valid context and predicts the correction,
    while a direct skip retains useful information in the original hole token.
    A zero-initialized correction starts at identity rather than overwriting
    partially observed regions with untrained/orthogonal features.

    This intentionally has different checkpoint semantics from TokenInpainter_MAT;
    start a new run when switching classes.
    """

    def __init__(
        self,
        dim: int = 1024,
        depth: int = 14,
        heads: int = 16,
        drop: float = 0.0,
        hidden_dim: int = 256,
        window_sizes: list[int] | None = None,
        gradient_checkpointing: bool = False,
        num_layers: int = 4,
        use_layer_embedding: bool = False,
    ):
        super().__init__(
            dim=dim,
            depth=depth,
            heads=heads,
            drop=drop,
            hidden_dim=hidden_dim,
            window_sizes=window_sizes,
            gradient_checkpointing=gradient_checkpointing,
            num_layers=num_layers,
            use_layer_embedding=use_layer_embedding,
        )
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self, tokens: torch.Tensor, hole: torch.Tensor, layer_idx: int | None = None
    ) -> torch.Tensor:
        correction = super().forward(tokens, hole, layer_idx=layer_idx)
        return torch.where(hole.bool().unsqueeze(-1), tokens + correction, tokens)


class TokenInpainter_MATObserved(TokenInpainter_MATResidual):
    """TOP-like observed-hole denoising with MAT's five-stage transformer.

    There are two distinct masks: ``hole`` is the *edit* mask (True = replace),
    while MAT's internal valid mask is True on the *observed, highlighted hole*
    tokens. Context tokens are masked in the MAT stem. This matches the unusual
    information flow of TOP's Prior without inverting MAT's final copy-known
    rule: the latter must still copy tokens OUTSIDE the edit hole. A residual
    output makes the correction start at zero rather than repainting gray.

    This is an explicit experimental variant; it is not the conventional MAT
    missing-pixel setting and needs its own training/validation checkpoint.
    """

    def _mat_valid_mask(self, hole: torch.Tensor) -> torch.Tensor:
        return hole.bool()
