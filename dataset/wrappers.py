"""
Dataset identity defaults live here so config/train.yaml stays minimal.

**Change defaults only in DATASET_DEFAULTS** (the dict below). Do not edit the
wrapper classes for default values—they forward DATASET_DEFAULTS automatically.
Add a new dataset by adding an entry to DATASET_DEFAULTS; a wrapper class is
optional and only needed if you set CLASS in config for custom behavior.
"""

from typing import Dict, Any
from dataset.unreflectdataset import UnReflectAnything_Dataset

# Key mapping: config uppercase -> base class kwargs (snake_case)
_IDENTITY_KEY_MAP = {
    "ROOT_DIR": "root_dir",
    "RGB_EXT": "rgb_ext",
    "POL_EXT": "pol_ext",
    "POLARIZATION_FORMAT": "polarization_format",
    "RGB_DIR_NAME": "rgb_dir_name",
    "POL_DIR_NAME": "pol_dir_name",
    "DIFFUSE_DIR_NAME": "diffuse_dir_name",
    "LOAD_HIGHLIGHT": "load_highlight",
    "PAIRED_GT": "paired_gt",
    "SURGICAL": "surgical",
}
_GENERIC = {
    "root_dir": "$DATASET_DIR/PLACEHOLDER/",
    "rgb_ext": ".png",
    "pol_ext": ".png",
    "polarization_format": "single_file_clock",
    "rgb_dir_name": "rgb",
    "pol_dir_name": "pol",
    "diffuse_dir_name": "diffuse",
    "load_highlight": False,
    "paired_gt": False,
    "surgical": False,
}


def _identity_kwargs_for(
    dataset_name: str, overrides: Dict[str, Any] = None
) -> Dict[str, Any]:
    """Build identity kwargs from DATASET_DEFAULTS (and optional overrides). Single source of truth is the dict."""
    out = dict(_GENERIC)
    out["root_dir"] = f"$DATASET_DIR/{dataset_name}/"
    defaults = DATASET_DEFAULTS.get(dataset_name, {})
    for cfg_key, kw_key in _IDENTITY_KEY_MAP.items():
        val = (overrides or {}).get(cfg_key) if overrides is not None else None
        if val is None:
            val = defaults.get(cfg_key, out[kw_key])
        out[kw_key] = val
    return out


# Edit this dict only. Wrapper classes below read from it.
DATASET_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "SCRREAM": {
        "ROOT_DIR": "$DATASET_DIR/SCRREAM/",
        "RGB_EXT": ".png",
        "POL_EXT": ".png",
        "POLARIZATION_FORMAT": "single_file_clock",
    },
    "HOUSECAT6D": {
        "ROOT_DIR": "$DATASET_DIR/HouseCat6D/",
        "RGB_EXT": ".png",
        "POL_EXT": ".png",
        "POLARIZATION_FORMAT": "single_file_clock",
    },
    "POLARGB": {
        "ROOT_DIR": "$DATASET_DIR/PolaRGB/",
        "RGB_EXT": ".png",
        "POL_EXT": ".png",
        "POLARIZATION_FORMAT": "separate_files",
    },
    "CROMO": {
        "ROOT_DIR": "$DATASET_DIR/CroMo/",
        "RGB_DIR_NAME": "rgb/left/data",
        "POL_DIR_NAME": "polarized/left/data/",
        "RGB_EXT": ".png",
        "POL_EXT": ".png",
        "POLARIZATION_FORMAT": "single_file_topdown",
    },
    # SURGICAL: endoscopic frames. The ggx_material renderer gives these rows
    # one headlight at the scope tip and wet-tissue materials
    # (utilities/surgical_highlights.py); exposed per sample as 'surgical'.
    "SCARED": {
        "ROOT_DIR": "$DATASET_DIR/SCARED/",
        "RGB_EXT": ".png",
        "POL_EXT": ".png",
        "SURGICAL": True,
    },
    "STEREOMIS_TRACKING": {
        "ROOT_DIR": "$DATASET_DIR/StereoMIS_Tracking/",
        "RGB_DIR_NAME": "video_frames",
        "RGB_EXT": ".png",
        "SURGICAL": True,
    },
    "CHOLEC80": {
        "ROOT_DIR": "$DATASET_DIR/CHOLEC80/videos/",
        "RGB_DIR_NAME": "frames",
        "RGB_EXT": ".png",
        "SURGICAL": True,
    },
    # Real paired highlight benchmarks: evaluation only, never training (the
    # dataset builder refuses them; utilities/real_paired_eval.py reads them).
    "PSD": {
        "ROOT_DIR": "$DATASET_DIR/EVAL_ONLY/PSD/",
        "EVAL_ONLY": True,
        "RGB_EXT": ".png",
        "RGB_DIR_NAME": "specular",
        "DIFFUSE_DIR_NAME": "diffuse",
    },
    "SUNRGBD": {
        "ROOT_DIR": "$DATASET_DIR/SUNRGBD/",
        "RGB_DIR_NAME": "frames",
        "RGB_EXT": ".jpg",
    },
    "SCANNET": {  # <split>/rgb/*.jpg, written by scripts/export_scannet_rgb.py
        "ROOT_DIR": "$DATASET_DIR/SCANNET/",
        "RGB_DIR_NAME": "rgb",
        "RGB_EXT": ".jpg",
    },
    "ENDOSYNTH": {
        "ROOT_DIR": "$DATASET_DIR/ENDOSYNTH/",
        "RGB_DIR_NAME": "rgb",
        "RGB_EXT": ".png",
        "SURGICAL": True,
    },
    "SHIQ": {
        "ROOT_DIR": "$DATASET_DIR/EVAL_ONLY/SHIQ/",
        "EVAL_ONLY": True,
        "RGB_DIR_NAME": "diffuse",
        "HIGHLIGHT_DIR_NAME": "highlight",
        "LOAD_HIGHLIGHT": True,
        "RGB_EXT": ".png",
    },
    # ---- v2 additions -------------------------------------------------------
    # General-domain "in the wild" photographs. UnReflectAnything is a generic
    # highlight remover, so these carry most of the v2 epoch mix (see
    # DATASET_SAMPLING in config/train_v2.yaml). Each expects the standard
    # download layout: <ROOT_DIR>/<split folder>/*.jpg, where the split folder is
    # the scene (RGB_DIR_NAME "." = images live directly in the scene folder).
    "COCO": {  # train2017/, val2017/
        "ROOT_DIR": "$DATASET_DIR/COCO/",
        "RGB_DIR_NAME": ".",
        "RGB_EXT": ".jpg",
    },
    "ADE20K": {  # images/training/, images/validation/ -> point ROOT_DIR at ADE20K/images/
        "ROOT_DIR": "$DATASET_DIR/ADE20K/images/",
        "RGB_DIR_NAME": ".",
        "RGB_EXT": ".jpg",
    },
    "PLACES365": {  # train/, val/ (flattened per split)
        "ROOT_DIR": "$DATASET_DIR/PLACES365/",
        "RGB_DIR_NAME": ".",
        "RGB_EXT": ".jpg",
    },
    "DIV2K": {  # DIV2K_train_HR/, DIV2K_valid_HR/ (high-resolution, clean photos)
        "ROOT_DIR": "$DATASET_DIR/DIV2K/",
        "RGB_DIR_NAME": ".",
        "RGB_EXT": ".png",
    },
    "FLICKR2K": {  # Flickr2K_HR/
        "ROOT_DIR": "$DATASET_DIR/FLICKR2K/",
        "RGB_DIR_NAME": ".",
        "RGB_EXT": ".png",
    },
    # Endoscopy (laparoscopic / colonoscopy) frames: one domain among many, kept
    # because specular highlights there are the largest and most frequent.
    # Layouts written by scripts/download_surgical_datasets.py.
    "HAMLYN": {  # rectified<NN>/image01/*.jpg (in vivo laparoscopy)
        "ROOT_DIR": "$DATASET_DIR/HAMLYN/",
        "RGB_DIR_NAME": "image01",  # rectified left frames, one folder per sequence
        "RGB_EXT": ".jpg",
        "SURGICAL": True,
    },
    "CHOLECSEG8K": {  # video<NN>/rgb/*.png (Cholec80 videos 01-55, cholecystectomy)
        "ROOT_DIR": "$DATASET_DIR/CHOLECSEG8K/",
        "RGB_DIR_NAME": "rgb",
        "RGB_EXT": ".png",
        "SURGICAL": True,
    },
    "C3VD": {  # <segment>/color/*.png (colonoscope in silicone phantoms)
        "ROOT_DIR": "$DATASET_DIR/C3VD/",
        "RGB_DIR_NAME": "color",
        "RGB_EXT": ".png",
        "SURGICAL": True,
    },
    "ENDOVIS18": {  # {train,test}_seq_<N>/rgb/*.png (robotic porcine nephrectomy)
        "ROOT_DIR": "$DATASET_DIR/ENDOVIS18/",
        "RGB_DIR_NAME": "rgb",
        "RGB_EXT": ".png",
        "SURGICAL": True,
    },
    "HYPERKVASIR": {  # {train,valid,test}/rgb/<class>__*.jpg (upper/lower GI endoscopy)
        "ROOT_DIR": "$DATASET_DIR/HYPERKVASIR/",
        "RGB_DIR_NAME": "rgb",
        "RGB_EXT": ".jpg",
        "SURGICAL": True,
    },
    # Photorealistic synthetic indoor scenes with a real highlight-free pair.
    # scripts/export_hypersim_pairs.py writes <split>/rgb/*.png (full render)
    # and <split>/diffuse/*.png (reflectance * illumination, same tone map).
    # PAIRED_GT: the engine supervises rgb -> diffuse directly instead of
    # rendering synthetic highlights (see loss_utils.paired_specular_targets).
    "HYPERSIM": {
        "ROOT_DIR": "$DATASET_DIR/HYPERSIM/",
        "RGB_DIR_NAME": "rgb",
        "DIFFUSE_DIR_NAME": "diffuse",
        "RGB_EXT": ".png",
        "PAIRED_GT": True,
    },
    "KVASIRSEG": {
        "ROOT_DIR": "$DATASET_DIR/KVASIRSEG/",
        "RGB_DIR_NAME": ".",
        "RGB_EXT": ".jpg",
        "SURGICAL": True,
    },
    # Generic image folder: point ROOT_DIR at any directory. Scenes are its
    # sub-directories (images directly inside them, RGB_DIR_NAME "."), or the
    # directory itself when it holds images directly. Lets users train on their
    # own frames without touching this file.
    "IMAGEFOLDER": {
        "ROOT_DIR": "$DATASET_DIR/IMAGEFOLDER/",
        "RGB_DIR_NAME": ".",
        "RGB_EXT": ".jpg",
    },
}


# Wrapper classes (optional; only used when CLASS is set in config). They read from DATASET_DEFAULTS.
def _make_wrapper(dataset_key: str):
    """Factory: class that forwards DATASET_DEFAULTS[dataset_key] + kwargs to base."""

    class _Cls(UnReflectAnything_Dataset):
        def __init__(self, **kwargs) -> None:
            identity = _identity_kwargs_for(dataset_key)
            super().__init__(**{**identity, **kwargs})

    _Cls.__name__ = f"{dataset_key}_Dataset"
    return _Cls


SCRREAM_Dataset = _make_wrapper("SCRREAM")
HOUSECAT6D_Dataset = _make_wrapper("HOUSECAT6D")
POLARGB_Dataset = _make_wrapper("POLARGB")
CROMO_Dataset = _make_wrapper("CROMO")
SCARED_Dataset = _make_wrapper("SCARED")
STEREOMIS_TRACKING_Dataset = _make_wrapper("STEREOMIS_TRACKING")
CHOLEC80_Dataset = _make_wrapper("CHOLEC80")
PSD_Dataset = _make_wrapper("PSD")
SUNRGBD_Dataset = _make_wrapper("SUNRGBD")
SCANNET_Dataset = _make_wrapper("SCANNET")
ENDOSYNTH_Dataset = _make_wrapper("ENDOSYNTH")
SHIQ_Dataset = _make_wrapper("SHIQ")
COCO_Dataset = _make_wrapper("COCO")
ADE20K_Dataset = _make_wrapper("ADE20K")
PLACES365_Dataset = _make_wrapper("PLACES365")
DIV2K_Dataset = _make_wrapper("DIV2K")
FLICKR2K_Dataset = _make_wrapper("FLICKR2K")
HAMLYN_Dataset = _make_wrapper("HAMLYN")
CHOLECSEG8K_Dataset = _make_wrapper("CHOLECSEG8K")
C3VD_Dataset = _make_wrapper("C3VD")
ENDOVIS18_Dataset = _make_wrapper("ENDOVIS18")
HYPERKVASIR_Dataset = _make_wrapper("HYPERKVASIR")
HYPERSIM_Dataset = _make_wrapper("HYPERSIM")

KVASIRSEG_Dataset = _make_wrapper("KVASIRSEG")
IMAGEFOLDER_Dataset = _make_wrapper("IMAGEFOLDER")
