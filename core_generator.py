"""Generative fill for the fully lost core of a highlight.

Where the sensor clipped every channel nothing of the surface is left, and
pixel losses only teach the mean of the plausible fills: a smooth blob. The
core generator is LaMa's FFC ResNet (Suvorov et al., 2022, Apache-2.0),
initialised from the released big-lama weights and fine-tuned adversarially
on our cores (``utilities/core_gan.py``). It fills the core of the unmix
composite from the composite itself, so every partially visible pixel keeps
the subtraction's recovery.

``FFCResNetGenerator`` re-implements big-lama's generator module by module, so
the TorchScript release (``big-lama.pt``) loads into it by name.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierUnit(nn.Module):
    """1x1 conv over the real/imaginary parts of the 2D spectrum: image-wide receptive field."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv_layer = nn.Conv2d(in_channels * 2, out_channels * 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        spec = torch.fft.rfftn(x.float(), dim=(-2, -1), norm="ortho")
        spec = torch.stack((spec.real, spec.imag), dim=-1)  # [b, c, h, w/2+1, 2]
        spec = spec.permute(0, 1, 4, 2, 3).reshape(b, -1, *spec.shape[2:4])
        spec = self.relu(self.bn(self.conv_layer(spec)))
        spec = spec.view(b, -1, 2, *spec.shape[2:]).permute(0, 1, 3, 4, 2).contiguous()
        spec = torch.complex(spec[..., 0], spec[..., 1])
        return torch.fft.irfftn(spec, s=x.shape[-2:], dim=(-2, -1), norm="ortho")


class SpectralTransform(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.downsample = nn.AvgPool2d(2, 2) if stride == 2 else nn.Identity()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, 1, bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True),
        )
        self.fu = FourierUnit(out_channels // 2, out_channels // 2)
        self.conv2 = nn.Conv2d(out_channels // 2, out_channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(self.downsample(x))
        return self.conv2(x + self.fu(x))


class FFC(nn.Module):
    """Fast Fourier convolution: a local (conv) and a global (spectral) branch that exchange features."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        ratio_gin: float,
        ratio_gout: float,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
    ):
        super().__init__()
        in_cg = int(in_channels * ratio_gin)
        in_cl = in_channels - in_cg
        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg
        self.ratio_gout = ratio_gout

        def conv(cin, cout):
            if cin == 0 or cout == 0:
                return nn.Identity()
            return nn.Conv2d(
                cin, cout, kernel_size, stride, padding, dilation,
                bias=False, padding_mode="reflect",
            )

        self.convl2l = conv(in_cl, out_cl)
        self.convl2g = conv(in_cl, out_cg)
        self.convg2l = conv(in_cg, out_cl)
        self.convg2g = (
            SpectralTransform(in_cg, out_cg, stride)
            if in_cg > 0 and out_cg > 0
            else nn.Identity()
        )

    def forward(self, x):
        x_l, x_g = x if isinstance(x, tuple) else (x, 0)
        out_l, out_g = 0, 0
        if self.ratio_gout != 1:
            out_l = self.convl2l(x_l) + self.convg2l(x_g)
        if self.ratio_gout != 0:
            out_g = self.convl2g(x_l) + self.convg2g(x_g)
        return out_l, out_g


class FFC_BN_ACT(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        ratio_gin: float = 0.0,
        ratio_gout: float = 0.0,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
    ):
        super().__init__()
        self.ffc = FFC(
            in_channels, out_channels, kernel_size, ratio_gin, ratio_gout,
            stride, padding, dilation,
        )
        global_channels = int(out_channels * ratio_gout)
        self.bn_l = (
            nn.Identity() if ratio_gout == 1 else nn.BatchNorm2d(out_channels - global_channels)
        )
        self.bn_g = nn.Identity() if ratio_gout == 0 else nn.BatchNorm2d(global_channels)
        self.act_l = nn.Identity() if ratio_gout == 1 else nn.ReLU(inplace=True)
        self.act_g = nn.Identity() if ratio_gout == 0 else nn.ReLU(inplace=True)

    def forward(self, x):
        x_l, x_g = self.ffc(x)
        return self.act_l(self.bn_l(x_l)), self.act_g(self.bn_g(x_g))


class FFCResnetBlock(nn.Module):
    def __init__(self, dim: int, ratio: float = 0.75):
        super().__init__()
        self.conv1 = FFC_BN_ACT(dim, dim, 3, ratio, ratio, padding=1)
        self.conv2 = FFC_BN_ACT(dim, dim, 3, ratio, ratio, padding=1)

    def forward(self, x):
        x_l, x_g = x
        y_l, y_g = self.conv2(self.conv1((x_l, x_g)))
        return x_l + y_l, x_g + y_g


class ConcatTupleLayer(nn.Module):
    def forward(self, x):
        x_l, x_g = x
        if not torch.is_tensor(x_g):
            return x_l
        return torch.cat([x_l, x_g], dim=1)


class FFCResNetGenerator(nn.Module):
    """big-lama: [masked RGB, mask] -> RGB in [0, 1] (ngf 64, 3 downsamplings, 18 FFC blocks)."""

    def __init__(self, ngf: int = 64, n_downsampling: int = 3, n_blocks: int = 18, ratio: float = 0.75):
        super().__init__()
        layers: List[nn.Module] = [
            nn.ReflectionPad2d(3),
            FFC_BN_ACT(4, ngf, 7),
        ]
        for i in range(n_downsampling):
            mult = 2**i
            last = i == n_downsampling - 1
            layers.append(
                FFC_BN_ACT(
                    ngf * mult, ngf * mult * 2, 3,
                    ratio_gout=ratio if last else 0.0, stride=2, padding=1,
                )
            )
        dim = ngf * 2**n_downsampling
        layers += [FFCResnetBlock(dim, ratio) for _ in range(n_blocks)]
        layers.append(ConcatTupleLayer())
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            layers += [
                nn.ConvTranspose2d(ngf * mult, ngf * mult // 2, 3, 2, 1, output_padding=1),
                nn.BatchNorm2d(ngf * mult // 2),
                nn.ReLU(inplace=True),
            ]
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, 3, 7), nn.Sigmoid()]
        self.model = nn.Sequential(*layers)
        self.n_downsampling = n_downsampling
        self.bottleneck_split = (dim - int(dim * ratio), int(dim * ratio))  # (local, global)

    def bottleneck_size(self, h: int, w: int) -> Tuple[int, int]:
        for _ in range(self.n_downsampling):  # k3 s2 p1: ceil(n / 2)
            h, w = (h + 1) // 2, (w + 1) // 2
        return h, w

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``cond``: [B, local + global, h, w] added to the bottleneck before the FFC blocks."""
        if cond is None:
            return self.model(x)
        head = 2 + self.n_downsampling  # pad, stem, downsamplings
        x_l, x_g = self.model[:head](x)
        c_l, c_g = cond.split(self.bottleneck_split, dim=1)
        return self.model[head:]((x_l + c_l, x_g + c_g))


def load_big_lama(path: str) -> FFCResNetGenerator:
    """The generator of a big-lama TorchScript release (``generator.*`` keys)."""
    scripted = torch.jit.load(path, map_location="cpu")
    state = {
        k[len("generator."):]: v
        for k, v in scripted.state_dict().items()
        if k.startswith("generator.")
    }
    generator = FFCResNetGenerator()
    generator.load_state_dict(state, strict=True)
    return generator


class TokenCondition(nn.Module):
    """DINO tokens -> features added to the generator's bottleneck.

    Each selected layer is layer-normed; the concatenation, with the patch's
    hole weight, goes through a two-layer MLP whose output layer starts at
    zero, so the generator starts exactly as without the condition.
    """

    def __init__(self, token_dim: int, n_layers: int, out_dim: int, hidden: int = 512):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(token_dim) for _ in range(n_layers))
        self.mlp = nn.Sequential(
            nn.Linear(token_dim * n_layers + 1, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self, tokens: List[torch.Tensor], hole: torch.Tensor, grid: Tuple[int, int]
    ) -> torch.Tensor:
        """
        Args:
            tokens: per layer [B, N, C] patch tokens.
            hole: [B, N] patch hole weight (1 = the token was completed).
            grid: (gh, gw) with gh * gw = N.

        Returns:
            [B, out_dim, gh, gw] condition on the patch grid.
        """
        feats = [norm(t.float()) for norm, t in zip(self.norms, tokens)]
        feats = torch.cat(feats + [hole.float().unsqueeze(-1)], dim=-1)
        out = self.mlp(feats)  # [B, N, out_dim]
        return out.transpose(1, 2).reshape(out.shape[0], -1, *grid)


def _window_cond(
    cond: torch.Tensor,
    rows: List[int],
    windows: List[Tuple[int, int, int, int]],
    size: Tuple[int, int],
    out: Tuple[int, int],
) -> torch.Tensor:
    """Bilinear samples of the patch-grid ``cond`` at the bottleneck cells of each window.

    ``windows`` are (y0, x0, h, w) in pixels of a ``size`` image; the patch
    grid spans the same field of view. Returns [len(rows), C, *out].
    """
    H, W = size
    hb, wb = out
    grids = []
    for y0, x0, h, w in windows:
        ys = y0 + (torch.arange(hb, device=cond.device, dtype=torch.float32) + 0.5) * (h / hb)
        xs = x0 + (torch.arange(wb, device=cond.device, dtype=torch.float32) + 0.5) * (w / wb)
        gy, gx = torch.meshgrid(2 * ys / H - 1, 2 * xs / W - 1, indexing="ij")
        grids.append(torch.stack((gx, gy), dim=-1))
    return F.grid_sample(
        cond[rows], torch.stack(grids), mode="bilinear", padding_mode="border", align_corners=False
    )


class CoreGenerator(nn.Module):
    """Fills the core (inpaint weight >= ``threshold``) of a composite with an FFC generator.

    The hole handed to the generator is the core grown by ``grow`` px; the fill
    is blended back with a ramp that is 1 on the core and fades over the outer
    half of the growth, so the composite's own pixels take over at the rim.

    In training the generator runs on one ``crop`` x ``crop`` window per image,
    centred on a random core pixel (the composite elsewhere is unchanged); in
    eval on the whole image. Its BatchNorm statistics stay frozen.

    With ``token_cond`` ({"token_dim", "n_layers", "hidden"}) the image's DINO
    tokens condition the bottleneck (``TokenCondition``).
    """

    def __init__(
        self,
        weights: Optional[str] = None,
        threshold: float = 0.95,
        grow: int = 4,
        crop: int = 384,
        min_core: int = 64,
        token_cond: Optional[dict] = None,
    ):
        super().__init__()
        self.threshold = float(threshold)
        self.grow = int(grow)
        self.crop = int(crop)
        self.min_core = int(min_core)
        self.generator = load_big_lama(weights) if weights else FFCResNetGenerator()
        self.token_cond = None
        if token_cond:
            self.token_cond = TokenCondition(
                int(token_cond["token_dim"]),
                int(token_cond["n_layers"]),
                sum(self.generator.bottleneck_split),
                int(token_cond.get("hidden", 512)),
            )

    def train(self, mode: bool = True):
        super().train(mode)
        self.generator.eval()  # batch statistics of a few crops would drift
        return self

    def masks(self, weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Hole [B, 1, H, W] handed to the generator and blend ramp, from the inpaint weight."""
        core = (weight >= self.threshold).float()
        g = self.grow
        if g <= 0:
            return core, core
        hole = F.max_pool2d(core, 2 * g + 1, stride=1, padding=g)
        r = g // 2
        ramp = F.avg_pool2d(hole, 2 * r + 1, stride=1, padding=r, count_include_pad=False)
        return hole, torch.maximum(ramp * hole, core)

    def _generate(self, context: torch.Tensor, hole: torch.Tensor, cond=None) -> torch.Tensor:
        """``cond``: None or (patch-grid condition, rows, windows, image size)."""
        with torch.autocast(device_type=context.device.type, enabled=False):
            context, hole = context.float(), hole.float()
            inp = torch.cat([context * (1 - hole), hole], dim=1)
            if cond is None:
                out = self.generator(inp)
            else:
                grid, rows, windows, size = cond
                bottleneck = self.generator.bottleneck_size(*inp.shape[-2:])
                out = self.generator(inp, _window_cond(grid.float(), rows, windows, size, bottleneck))
        return hole * out + (1 - hole) * context

    def forward(self, context: torch.Tensor, weight: torch.Tensor, tokens=None) -> dict:
        """
        Args:
            context: [B, 3, H, W] composite in [0, 1] (the generator's input outside the hole).
            weight: [B, 1, H, W] inpaint weight; 1 where nothing of the surface is left.
            tokens: with ``token_cond``, (per-layer [B, N, C] tokens, [B, N]
                patch hole weight, (gh, gw) patch grid); ignored otherwise.

        Returns:
            ``diffuse`` (composite with the core filled), ``core_ramp`` (blend
            weight, 0 where the generator did not run), ``core_hole`` and, in
            training, ``core_crops``: [(row, y0, x0, size)] windows it ran on.
        """
        hole, ramp = self.masks(weight.detach())
        # A post-process with its own (adversarial) losses: nothing flows back
        # into the unmixing that produced the context.
        context = context.detach()
        b, _, h, w = context.shape
        grid = None
        if self.token_cond is not None:
            if tokens is None:
                raise ValueError("CoreGenerator with token_cond needs the tokens")
            layers, token_hole, patch_grid = tokens
            grid = self.token_cond([t.detach() for t in layers], token_hole.detach(), patch_grid)
        if not self.training or self.crop <= 0 or self.crop >= min(h, w):
            has_core = hole.flatten(1).sum(1) >= self.min_core
            if not bool(has_core.any()):
                return {"diffuse": context, "core_ramp": torch.zeros_like(ramp), "core_hole": hole}
            ramp = ramp * has_core.view(b, 1, 1, 1)
            cond = None
            if grid is not None:
                cond = (grid, list(range(b)), [(0, 0, h, w)] * b, (h, w))
            fill = self._generate(context, hole, cond)
            out = ramp * fill + (1 - ramp) * context
            return {"diffuse": out, "core_ramp": ramp, "core_hole": hole}

        s = self.crop
        crops = []
        for i in range(b):
            core = (weight[i, 0] >= self.threshold).nonzero()
            if core.shape[0] < self.min_core:
                continue
            cy, cx = core[torch.randint(core.shape[0], (1,)).item()].tolist()
            y0 = min(max(cy - s // 2, 0), h - s)
            x0 = min(max(cx - s // 2, 0), w - s)
            crops.append((i, y0, x0, s))
        used = torch.zeros_like(ramp)
        if not crops:
            return {"diffuse": context, "core_ramp": used, "core_hole": hole, "core_crops": crops}
        window = lambda t, i, y0, x0: t[i : i + 1, :, y0 : y0 + s, x0 : x0 + s]
        ctx = torch.cat([window(context, *c[:3]) for c in crops])
        hol = torch.cat([window(hole, *c[:3]) for c in crops])
        cond = None
        if grid is not None:
            cond = (grid, [c[0] for c in crops], [(c[1], c[2], s, s) for c in crops], (h, w))
        fill = self._generate(ctx, hol, cond)
        out = context.clone()
        for k, (i, y0, x0, _) in enumerate(crops):
            r = window(ramp, i, y0, x0)
            out[i : i + 1, :, y0 : y0 + s, x0 : x0 + s] = r * fill[k : k + 1] + (1 - r) * ctx[k : k + 1]
            used[i : i + 1, :, y0 : y0 + s, x0 : x0 + s] = r
        return {"diffuse": out, "core_ramp": used, "core_hole": hole, "core_crops": crops}
