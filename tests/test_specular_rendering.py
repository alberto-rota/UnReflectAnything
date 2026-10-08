import unittest
import os
from unittest.mock import Mock

import torch

from highlight_render import HighlightRender, _resolve_num_lights
from utilities.specular_rendering import srgb_to_linear, linear_to_srgb, render_specular


class SpecularRenderingTests(unittest.TestCase):
    def setUp(self):
        self.renderer = HighlightRender.__new__(HighlightRender)
        torch.nn.Module.__init__(self.renderer)
        self.renderer.n_rel, self.renderer.F0 = 1.5, 0.4
        self.rgb = torch.full((2, 3, 24, 32), 0.2)
        self.depth = torch.ones(2, 1, 24, 32)
        self.normal = torch.zeros_like(self.rgb)
        self.normal[:, 2] = -1
        self.k = torch.tensor(
            [[32.0, 0.0, 15.5], [0.0, 24.0, 11.5], [0.0, 0.0, 1.0]]
        ).repeat(2, 1, 1)
        self.pos = torch.zeros(2, 3)

    def forward(self, **kwargs):
        return self.renderer(
            self.rgb,
            geometry=(self.depth, self.normal, self.k),
            rendering_model="ggx",
            light_pos=self.pos,
            pbr_material_variation=0,
            pbr_roughness=0.3,
            pbr_light_radius=0.05,
            return_dataset_highlights=False,
            **kwargs,
        )

    def test_linear_sensor_composition_and_single_intensity_scaling(self):
        a = self.forward(intensity=0.1)
        b = self.forward(intensity=0.2)
        torch.testing.assert_close(b["specular_radiance"], 2 * a["specular_radiance"])
        expected = linear_to_srgb(srgb_to_linear(self.rgb) + a["specular_radiance"])
        torch.testing.assert_close(a["rgb_highlighted"], expected)
        torch.testing.assert_close(
            a["highlight"], (expected - self.rgb).abs().amax(1, keepdim=True)
        )
        self.assertTrue(torch.isfinite(expected).all())

    def test_backfaces_and_invalid_geometry_are_dark(self):
        self.normal[:, 2] = 1
        result = self.forward(intensity=3)
        torch.testing.assert_close(result["rgb_highlighted"], self.rgb, atol=0, rtol=0)
        self.normal[:, 2] = -1
        self.depth[:, :, :12] = float("nan")
        self.depth[:, :, 12:] = 0
        result = self.forward(intensity=3)
        self.assertTrue(torch.isfinite(result["specular_radiance"]).all())
        self.assertEqual(result["specular_radiance"].count_nonzero(), 0)

    def test_batch_independence_and_scale_invariance(self):
        a = self.forward(intensity=0.2)
        self.depth[1] *= 10
        b = self.forward(intensity=0.2)
        torch.testing.assert_close(a["specular_radiance"], b["specular_radiance"])
        self.pos[:, 2] = -2
        c = self.forward(intensity=0.2)
        self.assertLess(c["specular_radiance"].sum(), b["specular_radiance"].sum())

    def test_light_axes_match_documented_convention(self):
        pos = self.renderer.sample_light_source((1, 1), (0, 0), (0, 0), 2, "cpu")
        torch.testing.assert_close(
            pos, torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        )
        pos = self.renderer.sample_light_source((1, 1), (90, 90), (0, 0), 2, "cpu")
        torch.testing.assert_close(pos[:, 0], torch.ones(2))
        pos = self.renderer.sample_light_source((1, 1), (0, 0), (-90, -90), 2, "cpu")
        torch.testing.assert_close(pos[:, 1], -torch.ones(2))

    def test_normalized_moge_intrinsics_and_mask(self):
        self.renderer.width, self.renderer.height = 32, 24
        self.renderer.geometry_infer_kwargs = {}
        k_norm = torch.tensor(
            [[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]]
        ).repeat(2, 1, 1)
        mask = torch.ones_like(self.depth[:, 0], dtype=torch.bool)
        mask[:, 0, 0] = False
        self.renderer.geometry_model = Mock()
        self.renderer.geometry_model.infer.return_value = dict(
            depth=self.depth[:, 0],
            normal=self.normal.permute(0, 2, 3, 1),
            intrinsics=k_norm,
            mask=mask,
        )
        depth, normals, k = self.renderer.compute_geometry(self.rgb)
        torch.testing.assert_close(k, self.k)
        self.assertEqual(depth[..., 0, 0].count_nonzero(), 0)
        self.assertEqual(normals[..., 0, 0].count_nonzero(), 0)

    def test_summed_stokes_obey_polarization_bound(self):
        points = self.renderer.backproject_depth(self.depth, self.k)
        lights = [
            (self.pos, torch.ones(2), torch.ones(2, 3)),
            (self.pos + torch.tensor([0.4, 0.0, 0.0]), torch.ones(2), torch.ones(2, 3)),
        ]
        radiance, stokes, _, _ = render_specular(
            points,
            self.normal,
            self.depth,
            self.k,
            lights,
            material_variation=0,
            roughness=0.3,
            intensity=0.2,
        )
        self.assertTrue((stokes[:, 1:].norm(dim=1) <= stokes[:, 0] + 1e-6).all())
        torch.testing.assert_close(stokes[:, 0], radiance.mean(1))

    def test_screen_space_shadow_suppresses_visible_occluder(self):
        self.depth.fill_(2)
        self.depth[..., 12:] = 1
        points = self.renderer.backproject_depth(self.depth, self.k)
        lights = [
            (
                torch.tensor([[1.0, 0.0, 0.0]]).repeat(2, 1),
                torch.ones(2),
                torch.ones(2, 3),
            )
        ]
        opts = dict(material_variation=0, roughness=0.4, light_radius=0.05)
        a = render_specular(points, self.normal, self.depth, self.k, lights, **opts)[0]
        b = render_specular(
            points, self.normal, self.depth, self.k, lights, shadow_steps=8, **opts
        )[0]
        self.assertTrue((b <= a + 1e-6).all())
        self.assertLess(b.sum(), a.sum())

    def test_variable_light_count_uses_static_upper_bound(self):
        k, weights = _resolve_num_lights([1, 3], 2, torch.device("cpu"))
        self.assertEqual(k, 3)
        self.assertEqual(weights.shape, (2, 2))

    def test_geometry_only_constructor_and_zero_intensity_stokes(self):
        renderer = HighlightRender(height=24, width=32, load_geometry_model=False)
        renderer.train()
        pol = torch.rand_like(self.rgb)
        result = renderer(self.rgb, pol=pol, intensity=0)
        torch.testing.assert_close(result["stokes_highlighted"], pol)
        with self.assertRaisesRegex(RuntimeError, "Pass geometry"):
            renderer.compute_geometry(self.rgb)

    @unittest.skipUnless(
        torch.cuda.is_available() and os.getenv("URA_TEST_COMPILED_RENDER") == "1",
        "Opt-in CUDA compilation test",
    )
    def test_compiled_cuda_matches_eager_and_frozen_rng(self):
        eager = HighlightRender(height=24, width=32, load_geometry_model=False).cuda()
        compiled = HighlightRender(
            height=24, width=32, load_geometry_model=False, compile_specular=True
        ).cuda()
        rgb = self.rgb.cuda()
        kwargs = dict(
            geometry=(self.depth.cuda(), self.normal.cuda(), self.k.cuda()),
            light_pos=self.pos.cuda(),
            rendering_model="ggx",
            intensity=0.2,
            pbr_roughness=0.3,
            pbr_light_radius=0.05,
            pbr_material_variation=0.0,
            return_dataset_highlights=False,
        )
        a = eager(rgb, **kwargs)
        b = compiled(rgb, **kwargs)
        for key in (
            "specular_radiance",
            "rgb_highlighted",
            "stokes_highlight",
            "highlight",
        ):
            torch.testing.assert_close(a[key], b[key], rtol=2e-4, atol=2e-5)
        kwargs.update(pbr_material_variation=0.2)
        compiled(rgb, **kwargs)  # Warm the randomized specialization.
        snapshots = []
        for _ in range(2):
            torch.manual_seed(2026)
            snapshots.append(compiled(rgb, **kwargs)["rgb_highlighted"].clone())
        torch.testing.assert_close(*snapshots, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
