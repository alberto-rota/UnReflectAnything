import torch

from core_generator import CoreGenerator, FFCResNetGenerator, TokenCondition, _window_cond


def _conditioned(token_dim=6, n_layers=2, **kw):
    cg = CoreGenerator(**kw)
    cg.generator = FFCResNetGenerator(ngf=8, n_downsampling=3, n_blocks=1)
    cg.token_cond = TokenCondition(token_dim, n_layers, sum(cg.generator.bottleneck_split), hidden=8)
    return cg


def _inputs(b=2, h=64, w=64, grid=(4, 4), token_dim=6, n_layers=2):
    torch.manual_seed(0)
    context = torch.rand(b, 3, h, w)
    weight = torch.zeros(b, 1, h, w)
    weight[:, :, 20:40, 24:44] = 1.0
    n = grid[0] * grid[1]
    tokens = ([torch.randn(b, n, token_dim) for _ in range(n_layers)], torch.rand(b, n), grid)
    return context, weight, tokens


def test_window_cond_samples_the_patch_grid_at_bottleneck_cells():
    cond = torch.arange(16.0).view(1, 1, 4, 4)
    full = _window_cond(cond, [0], [(0, 0, 32, 32)], (32, 32), (4, 4))
    assert torch.allclose(full, cond)
    crop = _window_cond(cond, [0], [(8, 8, 16, 16)], (32, 32), (2, 2))
    assert torch.allclose(crop, cond[..., 1:3, 1:3])


def test_zero_initialised_condition_leaves_the_fill_unchanged():
    context, weight, tokens = _inputs()
    cg = _conditioned(crop=0, threshold=0.95, min_core=1).eval()
    plain = cg.generator(torch.cat([context * 0, weight], 1))
    cond = torch.zeros(2, sum(cg.generator.bottleneck_split), 8, 8)
    assert torch.allclose(cg.generator(torch.cat([context * 0, weight], 1), cond), plain)
    with_tokens = cg(context, weight, tokens)["diffuse"]
    token_cond, cg.token_cond = cg.token_cond, None
    assert torch.allclose(with_tokens, cg(context, weight)["diffuse"])
    cg.token_cond = token_cond


def test_condition_trains_and_changes_only_the_hole():
    context, weight, tokens = _inputs()
    cg = _conditioned(crop=32, threshold=0.95, min_core=1).train()
    out = cg(context, weight, tokens)
    assert out["core_crops"]
    out["diffuse"].mean().backward()
    assert cg.token_cond.mlp[-1].weight.grad.abs().sum() > 0
    with torch.no_grad():
        cg.token_cond.mlp[-1].weight.normal_()
    cg.eval()
    a = cg(context, weight, tokens)
    hole = a["core_hole"]
    plain_tokens = ([t.clone() for t in tokens[0]], torch.zeros_like(tokens[1]), tokens[2])
    b = cg(context, weight, plain_tokens)
    assert torch.equal(a["diffuse"] * (1 - hole), context * (1 - hole))
    assert not torch.allclose(a["diffuse"], b["diffuse"])


def test_token_condition_gets_its_own_lr():
    from dotmap import DotMap

    from utilities.engine_initializers import optimizers

    model = torch.nn.Module()
    model.core_generator = _conditioned()
    model.decoders = torch.nn.ModuleDict({"diffuse": torch.nn.Linear(2, 2)})
    config = DotMap(
        {
            "OPTIMIZER_BOOTSTRAP_NAME": "AdamW",
            "WEIGHT_DECAY": 0.0,
            "MODEL": {
                "RGB_ENCODER": {"RGB_ENCODER_LR": 0.0},
                "TOKEN_INPAINTER": {"TOKEN_INPAINTER_LR": 0.0},
                "UNMIX": {
                    "CORE_GENERATOR": {
                        "ENABLED": True, "LR": 1e-5, "TOKEN_COND": {"ENABLED": True, "LR": 3e-4},
                    }
                },
                "DECODERS": {"diffuse": {"DECODER_LR": 0.0}},
            },
        }
    )
    groups = optimizers(model, config)["optimizer"].param_groups
    assert sorted(g["lr"] for g in groups) == [1e-5, 3e-4]
    cond = {id(p) for p in model.core_generator.token_cond.parameters()}
    assert {id(p) for p in groups[[g["lr"] for g in groups].index(3e-4)]["params"]} == cond
