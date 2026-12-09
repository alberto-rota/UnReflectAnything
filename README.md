# UnReflectAnything

[![Project](https://img.shields.io/badge/Project-Webpage-ff611b?logo=googlehome&logoColor=ff611b)](https://alberto-rota.github.io/UnReflectAnything/)
[![PyPI](https://img.shields.io/pypi/v/unreflectanything?color=76b1f3&label=pip%20install&logo=python&logoColor=76b1f3)](https://pypi.org/project/unreflectanything/)
[![Paper](https://img.shields.io/badge/Paper-arXiv-B31B1B?logo=arxiv&logoColor=B31B1B)](https://arxiv.org/abs/2512.09583)
[![Demo](https://img.shields.io/badge/Demo-HF%20-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/spaces/AlbeRota/UnReflectAnything-Demo)
[![Modelcard](https://img.shields.io/badge/Model%20Card-HF%20-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/AlbeRota/UnReflectAnything)
[![Oral](https://img.shields.io/badge/Oral-Recording%20-ff0033?logo=youtube&logoColor=ff0033)](https://youtu.be/Uuy9arZwWaM?t=3655)
[![Wiki](https://img.shields.io/badge/API-Wiki-9187FF?logo=wikipedia&logoColor=9187FF)](https://github.com/alberto-rota/UnReflectAnything/wiki)
[![Colab](https://img.shields.io/badge/Examples-Colab-F9AB00?logo=googlecolab&logoColor=F9AB00)](https://colab.research.google.com/#fileId=https%3A//huggingface.co/AlbeRota/UnReflectAnything/blob/main/notebooks/UnReflectAnything.ipynb)
[![Licence](https://img.shields.io/badge/MIT-License-1E811F)](https://mit-license.org/)
### RGB-Only Highlight Removal by Rendering Synthetic Specular Supervision
UnReflectAnything inputs any RGB image and removes specular highlights, returning a clean diffuse-only output. We trained UnReflectAnything by synthetizing specularities and supervising in DINOv3 feature space.

UnReflectAnything works on both natural indoor and surgical/endoscopic domain data. 

---
![examples](https://raw.githubusercontent.com/alberto-rota/UnReflectAnything/refs/heads/main/assets/header.png)

> [!IMPORTANT]
> **v2 weights are out (2.0.0).** `pip install unreflectanything` then `ura download --weights` gets the v2 checkpoint (`unreflectanything_v2.pt`, 2.26 GB). v2 subtracts faint highlights in linear RGB and regenerates only the pixels the sensor clipped with a LaMa-style generator; defaults (threshold 0.2, dilation 5 px) are the training values. The v1 paper weights remain available with `pip install "unreflectanything<2"`. Details on the [model card](https://huggingface.co/AlbeRota/UnReflectAnything).

## What's new in v2
UnReflectAnything v2 keeps the v1 idea (synthetic specularities, supervision in DINOv3 feature space) and upgrades the supervision, the data pipeline and the optimisation. Every feature is config-gated with v1 defaults; `config/train_v2.yaml` is the full recipe and [CHANGELOG.md](CHANGELOG.md) documents every key.

- **Physically-based highlight synthesis**: tinted light sources, additive compositing with sensor clipping (saturated cores, colour fringes), multiple lights per image, bloom halos, and a difficulty curriculum.
- **Data**: train-time augmentation, domain-balanced sampling that puts in-the-wild photographs (COCO, Places365, ADE20K, DIV2K) and synthetic indoor renders (Hypersim) at the centre of every epoch, filtering of frames dominated by real highlights, and a generic `IMAGEFOLDER` dataset for your own frames.
- **Model & training**: per-layer embedding in the shared token inpainter, bf16 mixed precision, EMA weights, and a hole-focused diffuse loss.
- **Tooling**: `python preview_highlights.py --images <dir>` renders a v1-vs-v2 grid of the synthetic supervision before you spend GPU hours.

For the MoGe3/GGX renderer with linear-light sensor composition, use
`config/train_pbr.yaml`. See [highlight synthesis](docs/highlight_synthesis.md)
for the geometry-only fast path, configuration, verification, and runtime tradeoffs.

### MAT-style token inpainting experiment

The W&B run tagged **TOP** (`crisp-bee-609`) used `TokenInpainter_Prior`,
not MAT. Its observed highlighted tokens were available to the inpainter and
its frozen decoder rendered the full image. That trained system cannot be
recreated by changing only the inpainter class. The exact committed code is
available separately at `tmp/top-commit` (Git revision `cd78b2d`); the run's
original weights have not been identified locally.

`config/train_top_mat.yaml` inherits the v2 recipe and selects `TokenInpainter_MATResidual`
(`token_inpainters.py`). The five-stage 56→28→14→28→56 token pyramid uses
shifted-window attention over visible keys and propagates validity as holes are
filled. It returns DINOv3-shaped tokens to the existing pretrained DPT diffuse
decoder. Since specular pixels are partly observed, residual MAT keeps their
input tokens and learns a context-derived correction. The highlight head uses
logit-space BCE to avoid vanishing gradients after sigmoid saturation.
Run with `python train.py config/train_top_mat.yaml`. This recipe restores the
`TOP` run's single white Blinn–Phong light and alpha-over compositing, with
the broad lobe physically cropped before rendering (falloff 0.55) and
separate repair and supervision masks. Bright regions already present in
unpaired photographs have no clean removal target: they are excluded from
teacher and detector losses, but are not fabricated as training repair holes.
Mixed patches are excluded from the token loss. It retains
v2's data and 896px resolution, with activation checkpointing. MAT weights
from the original RGB-image generator are not compatible with this token model;
the new inpainter trains from scratch. `config/train_v2.yaml` retains the broader
v2 rendering distribution. See the [mask and supervision audit](MASK_AUDIT.md)
for the historical bugs, exact mask conventions, diagnostic runs and remaining limitations.

## Installation
```bash
pip install unreflectanything
```
Install UnReflectAnything as a Python Package. 

The minimum required Python version is 3.11, but development and all experiments have been based on **Python 3.12**.

For GPU support, make sure PyTorch comes with CUDA version for your system (see [PyTorch Get Started](https://pytorch.org/get-started/locally/)).


## Setting up
After pip-installing, you can use the `unreflectanything` CLI command, which is also aliased to `unreflect` and `ura`. The three commands are equivalent.

With the CLI you can already download the model weights with
```bash
unreflectanything download --weights
```
and some sample images with 
```bash
unreflectanything download --images
```

Weights are stored by default in `~/.cache/unreflectanything/weights` (or `$XDG_CACHE_HOME/unreflectanything/weights` if set ; `%LOCALAPPDATA%\unreflectanything` for Windows). Use `--output-dir` to choose another location. 

Both the weights and images are stored on the [HuggingFace Model Repo](https://huggingface.co/AlbeRota/UnReflectAnything).

## Enable shell completion
Shell completion is available for the `bash` and `zsh` shells. Run
```bash
unreflectanything completion bash
```
and execute the `echo ...` command that gets printed.


## Command Line Interface
Get an overview of the available CLI endpoints with 
```
unreflectanything --help   # alias 'unreflect --help' alias 'ura --help'
```
Refer to the [Wiki](https://github.com/alberto-rota/UnReflectAnything/wiki) to get detailed documentation about each endpoint. We report a summary of the available subcommands. Remember that `ura` is aliased to the `unreflectanything` command

| Subcommand | Description | Command |
|------------|-------------|-------------|
| `inference` | Run inference on image(s) to remove reflections | `ura inference /path/to/images -o /path/to/output` |
| `download` | Download checkpoint weights, sample images, notebooks, configs | `ura download --weights` |
| `cache` | Print cache directory or clear cached assets | `ura cache --dir` or `ura cache --clear` |
| `verify` | Verify weights installation and compatibility, or dataset directory structure | `ura verify --weights` or `ura verify --dataset --path /path/to/dataset` |
| `cite` | Print citation (BibTeX, APA, MLA, IEEE, plain) | `ura cite --bibtex` |
| `completion` | Print or install shell completion (bash/zsh) | `ura completion bash` |

Training, testing, and evaluation are available via the [Python API](https://github.com/alberto-rota/UnReflectAnything/wiki); see the [Wiki](https://github.com/alberto-rota/UnReflectAnything/wiki) for details.

## Live experiment tracking with MLCP

Research training runs integrate with [MLCP](https://github.com/alberto-rota/mlcp)
by default. MLCP stores local metrics in SQLite and exposes them to an MCP client
while training is running. W&B remains independent and continues to work as before.

Start the server in a separate terminal or configure it as an MCP server:

```bash
mlcp serve
```

The training process logs batch and epoch scalars on rank 0, and writes each
comparison panel as a JPEG under `~/.mlcp/media/<run_id>/`. The run log records
`image step=… key=… path=…` for that file. An MCP client can
request a graceful stop with the `request_stop` tool, or adjust supported live
controls such as `lr` and `lr/group_0`. To disable MLCP for a run, add
`--MLCP_ENABLED=False` to the training command. The database location can be
changed with `MLCP_DIR`.

## Python API

The same endpoints above are exposed as a Python API. Refer to the [Wiki](https://github.com/alberto-rota/UnReflectAnything/wiki) to get detailed documentation about each endpoint. A few examples are reported below

```python
import unreflectanything as unreflect
import torch

# Get the model class (e.g. for custom setup or training)
ModelClass = unreflect.model()

# Get a pretrained model (torch.nn.Module) and run on batched RGB
unreflectmodel = unreflect.model(pretrained=True)  # uses cached weights; run 'unreflect download --weights' first
images = torch.rand(2, 3, 896, 896, device="cuda")  # [B, 3, H, W], values in [0, 1]; v2 runs at 896 px
model_out = unreflectmodel(images)  # [B, 3, H, W] diffuse tensor

# File-based or tensor-based inference (one-shot, no model handle)
unreflect.inference("input.png", output="output.png")
unreflect.inference(images, output="output.png")
result = unreflect.inference(images)

# Cache directory (where weights, images, etc. are stored)
weights_dir = unreflect.cache("weights")
```

## Contributing & Development
If you want to contribute or develop UnReflectAnything:
1. Clone the repository:
   ```bash
   git clone https://github.com/alberto-rota/UnReflectAnything.git
   cd UnReflectAnything
   ```
2. Install dependencies (we recommend a virtual environment with Python 3.12):
   ```bash
   pip install -r requirements.txt
   ```

## Citation
If you include UnReflectAnything in your pipeline or research work, we encourage you cite our work. 
Get the citation entry with 
```bash
unreflectanything cite --bibtex
```
or copy it directly from below
```
@InProceedings{Rota_2026_CVPR,
    author    = {Rota, Alberto and Kiray, Mert and Karaoglu, Mert Asim and Ruhkamp, Patrick and De Momi, Elena and Navab, Nassir and Busam, Benjamin},
    title     = {UnReflectAnything: RGB-Only Highlight Removal by Rendering Synthetic Specular Supervision},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {241-250}
}
```
