from pathlib import Path
from typing import Dict, Any, Optional, List
import torch
import yaml
from dotmap import DotMap
from torch.utils.data import ConcatDataset

from utilities.model import DataParallelWrapper
import ast
import os
import importlib
import time
from logger import get_logger
import json

logger = get_logger(__name__).set_context("CONFIG")

# Allowed values for DISTRIBUTE (training distribution mode)
DISTRIBUTE_SINGLEGPU = "singlegpu"
DISTRIBUTE_DP = "dp"
DISTRIBUTE_DDP = "ddp"

# Reserved key under DATASETS: dict of key-value overrides applied to every dataset; per-dataset keys take precedence
ALL_DATASETS_KEY = "ALL_DATASETS"


def _deep_merge_config(
    base: Dict[str, Any], overrides: Dict[str, Any]
) -> Dict[str, Any]:
    """Merge nested config mappings without mutating either input."""
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = _deep_merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_config_yaml(config_path: Path) -> Dict[str, Any]:
    """Load a config and optional local base config before flattening parameters."""
    with config_path.open("r") as f:
        config_yaml = yaml.safe_load(f)
    if not isinstance(config_yaml, dict) or not isinstance(
        config_yaml.get("parameters"), dict
    ):
        raise ValueError(f"Config must contain a 'parameters' mapping: {config_path}")

    base_name = config_yaml.get("BASE_CONFIG")
    if not base_name:
        return config_yaml
    base_path = (config_path.parent / str(base_name)).resolve()
    if base_path == config_path.resolve():
        raise ValueError(f"Config cannot inherit from itself: {config_path}")
    base_yaml = _load_config_yaml(base_path)
    replace = set(config_yaml.get("REPLACE_PARAMETERS", []))
    parameters = dict(base_yaml["parameters"])
    for key, value in config_yaml["parameters"].items():
        if key in replace:
            parameters[key] = value
        else:
            parameters[key] = _deep_merge_config(parameters.get(key, {}), value)
    return {"parameters": parameters}


def resolve_distribute(config: DotMap) -> None:
    """
    Resolve and normalize config.DISTRIBUTE from config.
    Mutates config so that config.get("DISTRIBUTE", "single") is always one of
    "single", "dp", "ddp".
    """
    distribute_entry = config.get("DISTRIBUTE", "singlegpu")
    if distribute_entry == "single" and torch.cuda.device_count() > 1:
        logger.warning(
            f"DISTRIBUTE is 'singlegpu' even though multiple GPUs are available"
        )

    if distribute_entry is not None:
        normalized = str(distribute_entry).strip().lower()
        if normalized not in (DISTRIBUTE_SINGLEGPU, DISTRIBUTE_DP, DISTRIBUTE_DDP):
            logger.warning(
                f"DISTRIBUTE must be one of 'singlegpu', 'DP', 'DDP'; got {distribute_entry!r}"
            )
            logger.warning(f"Setting DISTRIBUTE to safe {DISTRIBUTE_SINGLEGPU}")
            config["DISTRIBUTE"] = DISTRIBUTE_SINGLEGPU
        config["DISTRIBUTE"] = normalized

    return config


def _context_attention_cfg(cfg) -> Optional[dict]:
    """PIXEL_REFINER.CONTEXT_ATTENTION -> ContextCopyAttention kwargs, or None (off)."""
    if not cfg or not cfg.get("ENABLED", False):
        return None
    return {
        "heads": int(cfg.get("HEADS", 4)),
        "head_dim": int(cfg.get("HEAD_DIM", 32)),
        "pos_freqs": int(cfg.get("POS_FREQS", 8)),
        "max_keys": int(cfg.get("MAX_KEYS", 16384)),
        # RGB decoded from the copied values, graded by WEIGHT_CONTEXT_COPY.
        "copy_head": bool(cfg.get("COPY_HEAD", False)),
        # Copy from each hole position's TOP_K best matches only (0: all).
        "top_k": int(cfg.get("TOP_K", 0) or 0),
    }


def _repo_path(path: Optional[str]) -> Optional[str]:
    """Env vars expanded; a relative path is taken from the repository root."""
    if not path:
        return None
    path = os.path.expandvars(str(path))
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path)
    return path


def _core_generator_cfg(cfg) -> Optional[dict]:
    """UNMIX.CORE_GENERATOR -> CoreGenerator kwargs, or None (off)."""
    if not cfg or not cfg.get("ENABLED", False):
        return None
    return {
        # big-lama TorchScript release the generator starts from.
        "weights": _repo_path(cfg.get("WEIGHTS", None)),
        # Core = inpaint weight >= THRESHOLD, grown by GROW px for the hole.
        "threshold": float(cfg.get("THRESHOLD", 0.95)),
        "grow": int(cfg.get("GROW", 4)),
        # Training window (px) around a core; 0 = whole image.
        "crop": int(cfg.get("CROP", 384)),
        "min_core": int(cfg.get("MIN_CORE", 64)),
        "token_cond": _token_cond_cfg(cfg.get("TOKEN_COND", None)),
    }


def _token_cond_cfg(cfg) -> Optional[dict]:
    """CORE_GENERATOR.TOKEN_COND -> {"source", "hidden"}, or None (off).

    DINO tokens added to the generator's bottleneck (core_generator.TokenCondition).
    SOURCE "completed": the token inpainter's output; "input": the raw tokens.
    """
    if not cfg or not cfg.get("ENABLED", False):
        return None
    source = str(cfg.get("SOURCE", "completed"))
    if source not in ("completed", "input"):
        raise ValueError(f"TOKEN_COND.SOURCE must be 'completed' or 'input', got {source!r}")
    return {"source": source, "hidden": int(cfg.get("HIDDEN", 512))}


def _guided_radiance_cfg(cfg) -> Optional[dict]:
    """UNMIX.GUIDED_RADIANCE -> {"radius", "eps"}, or None (off)."""
    if not cfg or not cfg.get("ENABLED", False):
        return None
    return {"radius": int(cfg.get("RADIUS", 16)), "eps": float(cfg.get("EPS", 1e-4))}


def create_model_from_config(
    config: DotMap,
    device: torch.device,
    verbose: bool = True,
):
    """
    Create the model from configuration.
    
    This function initializes a model by extracting configuration
    parameters for different components (RGB encoder, POL encoder, cross-attention,
    and decoders) and creates the model with the specified architecture.

    Args:
        config (DotMap): Configuration dictionary containing model parameters including:
            - MODEL: Model architecture configuration
            - DATASETS: Dataset configurations for extracting target image size
            - USE_TORCH_COMPILE: If True, compile the model (ignored when DATAPARALLEL).
        device (torch.device): PyTorch device to place the model on (e.g., 'cuda' or 'cpu')
        verbose: If True, log progress information. Defaults to True.

    Returns:
        nn.Module: The initialized model ready for training or inference
        
    Note:
        The model expects input tensors of shape [B×3×H×W] for RGB images and 
        [B×3×H×W] for polarization images, where B is batch size, H and W are \
        height and width respectively.
    """
    # Device by DISTRIBUTE: DDP keeps per-rank device (set by main); DP uses cuda:0 when multi-GPU
    distribute = config.get("DISTRIBUTE", DISTRIBUTE_SINGLEGPU)
    if distribute == DISTRIBUTE_DDP:
        # main.py sets device to cuda:local_rank; do not override
        pass
    elif (
        distribute == DISTRIBUTE_DP
        and device.type == "cuda"
        and torch.cuda.device_count() > 1
    ):
        device = torch.device("cuda:0")
        if verbose:
            logger.info(
                "DataParallel mode: using primary device cuda:0 and skipping torch.compile",
                context="MODEL",
            )
    # singlegpu: use provided device as-is
    # Access model configuration from the nested structure
    model_config = config.get("MODEL", {})  # .get("value", {})

    # Get the models module name from config (default: "models")
    model_module_name = model_config.get("MODEL_MODULE", "models")
    # Dynamically import the models module
    models_module = importlib.import_module(model_module_name)

    # Get image dimensions from config (first dataset with TARGET_SIZE)v
    target_size = None
    datasets_cfg = config.get("DATASETS", {})
    if isinstance(datasets_cfg, dict):
        for dataset_config in datasets_cfg.values():
            if isinstance(dataset_config, dict) and "TARGET_SIZE" in dataset_config:
                target_size = dataset_config["TARGET_SIZE"]
                break
    if target_size is None:
        target_size = (224, 224)  # Default fallback

    if isinstance(target_size, list):
        target_size = tuple(target_size)

    # # RGB Encoder configuration
    rgb_encoder_config = model_config.get("RGB_ENCODER", {})
    encoder_name = rgb_encoder_config.get(
        "ENCODER", "facebook/dinov3-vits16-pretrain-lvd1689m"
    )
    is_convnext = "convnext" in encoder_name.lower()

    dinov3_cfg = {
        "model_name": encoder_name,
        "image_size": rgb_encoder_config.get("IMAGE_SIZE", min(target_size)),
        "freeze_backbone": rgb_encoder_config.get("FREEZE_BACKBONE", True),
        "return_selected_layers": rgb_encoder_config.get(
            "RETURN_SELECTED_LAYERS", [3, 6, 9, 12]
        ),
        "return_last_hidden_state": rgb_encoder_config.get(
            "RETURN_LAST_HIDDEN_STATE", False
        ),
        "return_as_feature_maps": is_convnext,  # ConvNeXt should return spatial maps
        "return_cls_token": False,
        # Learning rate for RGB encoder - if 0, encoder will be frozen; otherwise sets its learning rate
        "encoder_lr": rgb_encoder_config.get("RGB_ENCODER_LR", None),
    }

    # Decoder configuration - support both flexible and legacy formats
    decoders_config = model_config.get("DECODERS", None)

    if decoders_config is not None:
        # New flexible decoder format
        decoders = {}
        for decoder_name, decoder_params in decoders_config.items():
            # Build decoder config with defaults
            decoder_cfg = {
                "feature_dim": decoder_params.get("FEATURE_DIM", 384),
                "reassemble_out_channels": decoder_params.get(
                    "REASSEMBLE_OUT_CHANNELS", [12, 24, 48, 92]
                ),
                "reassemble_factors": decoder_params.get(
                    "REASSEMBLE_FACTORS", [4.0, 2.0, 1.0, 0.5]
                ),
                "readout_type": decoder_params.get("READOUT_TYPE", "ignore"),
                "use_bn": decoder_params.get("USE_BN", True),
                "dropout": decoder_params.get("DROPOUT", 0.0),
                "output_image_size": decoder_params.get(
                    "OUTPUT_IMAGE_SIZE", [min(target_size), min(target_size)]
                ),
                "output_channels": decoder_params.get("OUTPUT_CHANNELS", 3),
                # Controls whether a FiLM-conditioned decoder is instantiated
                "use_film": decoder_params.get("USE_FILM", False),
                # Path to pretrained weights - if set and not empty, decoder will be loaded and frozen
                "from_pretrained": decoder_params.get("FROM_PRETRAINED", ""),
                # Learning rate for this decoder - if 0, decoder will be frozen; otherwise sets its learning rate
                "decoder_lr": decoder_params.get("DECODER_LR", None),
                # Selective freezing (only used when decoder_lr != 0). These were
                # previously dropped here, so a nonzero DECODER_LR always trained
                # the whole decoder regardless of these settings.
                "num_fusion_blocks_trainable": decoder_params.get(
                    "NUM_FUSION_BLOCKS_TRAINABLE", None
                ),
                "train_rgb_head": decoder_params.get("TRAIN_RGB_HEAD", None),
            }
            decoders[decoder_name] = decoder_cfg
        decoder_kwargs = {"decoders": decoders}
    else:
        # Legacy decoder format - single DECODER config applied to all three decoders
        decoder_config = model_config.get("DECODER", {})
        decoder_cfg = {
            "feature_dim": decoder_config.get("FEATURE_DIM", 384),
            "reassemble_out_channels": decoder_config.get(
                "REASSEMBLE_OUT_CHANNELS", [12, 24, 48, 92]
            ),
            "reassemble_factors": decoder_config.get(
                "REASSEMBLE_FACTORS", [4.0, 2.0, 1.0, 0.5]
            ),
            "readout_type": decoder_config.get("READOUT_TYPE", "ignore"),
            "use_bn": decoder_config.get("USE_BN", True),
            "output_image_size": decoder_config.get(
                "OUTPUT_IMAGE_SIZE", [min(target_size), min(target_size)]
            ),
            "output_channels": decoder_config.get("OUTPUT_CHANNELS", 3),
        }

        decoder_kwargs = {
            "spec_decoder": decoder_cfg,
            "diffuse_decoder": decoder_cfg,
            "highlight_decoder": decoder_cfg,
        }

    # Use DINOv3_ConvNext if encoder name contains "convnext"
    if is_convnext:
        shared_dinov3 = models_module.DINOv3_ConvNext(dinov3_cfg).to(device)
    else:
        shared_dinov3 = models_module.DINOv3(dinov3_cfg).to(device)
    # Create the main model
    model_class_str = model_config.get("MODEL_CLASS", "UnReflect_Model_TokenInpainter")
    # Get the model class from the string name
    model_class = getattr(models_module, model_class_str)
    # Build model kwargs based on model type
    model_kwargs = {
        "dinov3": shared_dinov3,
        "verbose": verbose,
        **decoder_kwargs,
    }

    ### DEPRECATED: Not using polarization anymore
    # Add POL-specific configs only for RGBPOLDecomposer
    # if model_class_str == "RGBPOLDecomposer":
    #     model_kwargs.update(
    #         {
    #             "pol_encoder": pol_enc_cfg,
    #             "pol_cross_attn": cross_attn_cfg,
    #         }
    #     )

    # Add TokenInpainter config for UnReflect_Model_TokenInpainter
    if model_class_str == "UnReflect_Model_TokenInpainter":
        token_inpainter_config = model_config.get("TOKEN_INPAINTER", {})
        token_inpainter_cfg = {
            "token_inpainter_class": token_inpainter_config.get(
                "TOKEN_INPAINTER_CLASS", "TokenInpainter"
            ),
            "token_inpainter_module": token_inpainter_config.get(
                "TOKEN_INPAINTER_MODULE", "models"
            ),
            # Path to pretrained weights - if set and not empty, token inpainter will be loaded
            "from_pretrained": token_inpainter_config.get("FROM_PRETRAINED", ""),
            # TokenInpainter parameters (will be passed to the class constructor)
            "depth": token_inpainter_config.get("DEPTH", 4),
            "heads": token_inpainter_config.get("HEADS", 16),
            "drop": token_inpainter_config.get("DROP", 0.1),
            "use_positional_encoding": token_inpainter_config.get(
                "USE_POSITIONAL_ENCODING", True
            ),
            "use_final_norm": token_inpainter_config.get("USE_FINAL_NORM", True),
            "use_local_prior": token_inpainter_config.get("USE_LOCAL_PRIOR", True),
            "predict_prior_residual": bool(
                token_inpainter_config.get("PREDICT_PRIOR_RESIDUAL", False)
            ),
            "local_prior_weight": token_inpainter_config.get("LOCAL_PRIOR_WEIGHT", 0.5),
            "local_prior_kernel": token_inpainter_config.get("LOCAL_PRIOR_KERNEL", 5),
            "seed_noise_std": token_inpainter_config.get("SEED_NOISE_STD", 0.01),
            # Iterations of the diffusion local-prior fill (1 = legacy single
            # box-filter prior). >1 propagates context into large-hole interiors.
            # Sweepable via the top-level PRIOR_FILL_ITERS key.
            "prior_fill_iters": token_inpainter_config.get(
                "PRIOR_FILL_ITERS", config.get("PRIOR_FILL_ITERS", 1)
            ),
            # v2: learned per-DINO-layer embedding (off = v1 architecture).
            "use_layer_embedding": bool(
                token_inpainter_config.get("USE_LAYER_EMBEDDING", False)
            ),
            "num_layers": len(
                model_config.get("RGB_ENCODER", {}).get(
                    "RETURN_SELECTED_LAYERS", [3, 6, 9, 12]
                )
            ),
            "hidden_dim": token_inpainter_config.get("HIDDEN_DIM", 256),
            "window_sizes": token_inpainter_config.get(
                "WINDOW_SIZES", [7, 14, 14, 14, 7]
            ),
            "gradient_checkpointing": token_inpainter_config.get(
                "GRADIENT_CHECKPOINTING", True
            ),
        }
        model_kwargs["token_inpainter_cfg"] = token_inpainter_cfg
        model_kwargs["detach_inpainted_tokens_for_decoder"] = model_config.get(
            "DETACH_INPAINTED_TOKENS_FOR_DECODER", True
        )
        pixel_refiner_config = model_config.get("PIXEL_REFINER", {})
        model_kwargs["pixel_refiner_cfg"] = {
            "enabled": bool(pixel_refiner_config.get("ENABLED", False)),
            "architecture": pixel_refiner_config.get("ARCHITECTURE", "local"),
            "channels": pixel_refiner_config.get("CHANNELS", 48),
            "depth": pixel_refiner_config.get("DEPTH", 4),
            "residual_scale": pixel_refiner_config.get("RESIDUAL_SCALE", 0.25),
            # Contextual attention: hole features copy visible texture.
            "context_attention": _context_attention_cfg(
                pixel_refiner_config.get("CONTEXT_ATTENTION")
            ),
        }
        # Sky suppression (top-level SKY_SUPPRESSION; optional SKY_PARAMS dict of
        # detect_sky_mask kwargs). Default off → unchanged behaviour.
        model_kwargs["suppress_sky"] = config.get("SKY_SUPPRESSION", False)
        model_kwargs["sky_cfg"] = config.get("SKY_PARAMS", None)
        model_kwargs["inpaint_composite_feather"] = int(
            config.get("INPAINT_COMPOSITE_FEATHER", 0) or 0
        )
        # Unmix-then-inpaint composite. Default off → unchanged behaviour.
        unmix_config = model_config.get("UNMIX", {}) or {}
        model_kwargs["unmix_cfg"] = {
            "enabled": bool(unmix_config.get("ENABLED", False)),
            "clip_range": tuple(unmix_config.get("CLIP_RANGE", (0.94, 0.99))),
            "min_radiance": float(unmix_config.get("MIN_RADIANCE", 0.05)),
            "dominance_range": tuple(
                unmix_config.get("DOMINANCE_RANGE", (0.85, 0.97))
            ),
            "grow": int(unmix_config.get("GROW", 3)),
            "feather": int(unmix_config.get("FEATHER", 6)),
            # Inpaint every patch holding a lost (clipped) pixel, not only
            # the predicted/teacher hole.
            "cover_lost": bool(unmix_config.get("COVER_LOST", False)),
            # Soft ramp (px) at replaced-patch borders instead of a hard cut.
            "patch_feather": int(unmix_config.get("PATCH_FEATHER", 0)),
            # Feather without the step at the core edge (legacy has one).
            "smooth_feather": bool(unmix_config.get("SMOOTH_FEATHER", False)),
            # Input-guided filter on the radiance before the subtraction.
            "guided_radiance": _guided_radiance_cfg(
                unmix_config.get("GUIDED_RADIANCE")
            ),
            "core_generator": _core_generator_cfg(unmix_config.get("CORE_GENERATOR")),
        }
        # JEPA latent student (LoRA context encoder). Default off.
        from latent_student import latent_student_cfg_from_config

        model_kwargs["latent_student_cfg"] = latent_student_cfg_from_config(model_config)

    model = model_class(**model_kwargs).to(device)
    # UNMIX.CORE_GENERATOR.FILL_MODE "lama": the generator fills the whole lost
    # region (inpaint weight >= FILL_THRESHOLD); no token inpainter or diffuse
    # decoder, in training and inference alike (models.set_fill_mode).
    core_config = ((model_config.get("UNMIX", {}) or {}).get("CORE_GENERATOR", {}) or {})
    if core_config.get("ENABLED", False) and core_config.get("FILL_MODE", "tokens") != "tokens":
        model.set_fill_mode(
            core_config["FILL_MODE"], float(core_config.get("FILL_THRESHOLD", 0.5))
        )
    # torch.compile is incompatible with nn.DataParallel; skip when using DataParallel
    dp_or_ddp = distribute in (DISTRIBUTE_DP, DISTRIBUTE_DDP)
    should_compile = config.get("USE_TORCH_COMPILE", False) and not dp_or_ddp
    if should_compile:
        start_time = time.time()
        model = torch.compile(
            model,
            mode=config.get(
                "COMPILE_MODE", "default"
            ),  # "default", "reduce-overhead", "max-autotune"
            fullgraph=config.get("COMPILE_FULLGRAPH", False),
            dynamic=config.get("COMPILE_DYNAMIC", None),
        )
        end_time = time.time()
        if verbose:
            logger.info(
                f"Torch Compile time: {end_time - start_time:.2f} seconds",
                context="MODEL",
            )
    torch.cuda.empty_cache()
    if verbose:
        logger.info(
            f"Model with class {model.__class__.__name__} created with {sum(p.numel() for p in model.parameters()):,} parameters",
            context="MODEL",
        )

    return model


def wrap_model_for_parallelization(model: torch.nn.Module, config: DotMap):
    """
    When config.DISTRIBUTE == "dp" and CUDA is available: wrap model in DataParallelWrapper
    (so forward receives scatterable args) and nn.DataParallel when multiple GPUs.
    When DISTRIBUTE == "ddp", return model unchanged (main wraps with DDP).
    When DISTRIBUTE == "single", return model unchanged.
    """
    if config.get("DISTRIBUTE") == DISTRIBUTE_DDP:
        return torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[config.get("LOCAL_RANK")],
            find_unused_parameters=True,
        )
    if config.get("DISTRIBUTE") == DISTRIBUTE_DP:
        model = DataParallelWrapper(model)
        if torch.cuda.device_count() > 1:
            model = torch.nn.DataParallel(model)
        return model
    if (
        config.get("DISTRIBUTE") == DISTRIBUTE_SINGLEGPU
        or not torch.cuda.is_available()
    ):  # CPU Only or single gpu
        return model


def _resolve_dataset_class(config: DotMap, dataset_name: str, dataset_config: dict):
    """
    Resolve dataset class: use CLASS from config if set, else UnReflectAnything_Dataset.
    CLASS can be a dotted path (e.g. "dataset.wrappers.SCRREAM_Dataset") or a name
    in dataset.wrappers (e.g. "SCRREAM_Dataset").
    """
    from dataset.unreflectdataset import UnReflectAnything_Dataset

    class_spec = dataset_config.get("CLASS")
    if not class_spec or not isinstance(class_spec, str):
        return UnReflectAnything_Dataset
    if "." in class_spec:
        module_path, _, class_name = class_spec.rpartition(".")
        mod = importlib.import_module(module_path)
        return getattr(mod, class_name)
    # Name only: resolve in dataset.wrappers
    from dataset import wrappers

    return getattr(wrappers, class_spec, UnReflectAnything_Dataset)


def create_datasets_from_config(
    config: DotMap, dataset_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Create training and validation datasets from configuration.

    Reads from YAML config DATASETS section. Identity defaults (ROOT_DIR,
    RGB_EXT, POLARIZATION_FORMAT, etc.) are taken from dataset.wrappers.DATASET_DEFAULTS;
    YAML overrides only what varies (TARGET_SIZE, VAL_SCENES, RESIZE_MODE, etc.).
    If DATASETS contains a reserved key ALL_DATASETS (dict), its key-value pairs
    are applied as overrides to every dataset; per-dataset keys take precedence.

    Logic:
    - VAL_SCENES: defines which scenes to use for validation
    - TRAIN_SCENES: if provided and not None/[], overrides the default training scenes
    - If TRAIN_SCENES is None/[], training uses all scenes except those in VAL_SCENES

    Args:
        config (DotMap): Configuration with DATASETS section and optional WORKERS.
        dataset_names: Optional list of dataset names to load. If None, uses all
            datasets present in config.DATASETS.

    Returns:
        Dict with keys 'Training', 'Validation', 'Test' (ConcatDataset or None),
        and 'workers' (int).
    """
    from dataset.wrappers import DATASET_DEFAULTS
    from dataset.augment import TrainAugment

    # Keys that map from config/YAML (uppercase) to base class kwargs (snake_case)
    _IDENTITY_KEY_MAP = {
        "ROOT_DIR": "root_dir",
        "RGB_EXT": "rgb_ext",
        "POL_EXT": "pol_ext",
        "POLARIZATION_FORMAT": "polarization_format",
        "RGB_DIR_NAME": "rgb_dir_name",
        "POL_DIR_NAME": "pol_dir_name",
        "DIFFUSE_DIR_NAME": "diffuse_dir_name",
        "HIGHLIGHT_DIR_NAME": "highlight_dir_name",
        "PAIRED_GT": "paired_gt",
        "SURGICAL": "surgical",
    }
    _GENERIC_IDENTITY = {
        "root_dir": "$DATASET_DIR/PLACEHOLDER/",
        "rgb_ext": ".png",
        "pol_ext": ".png",
        "polarization_format": "single_file_clock",
        "rgb_dir_name": "rgb",
        "pol_dir_name": "pol",
        "diffuse_dir_name": "diffuse",
        "highlight_dir_name": "highlight",
        "paired_gt": False,
        "surgical": False,
    }

    try:
        global_config = config
        datasets_config = config.DATASETS
        all_overrides = {}
        if isinstance(datasets_config, dict) and datasets_config is not None:
            overrides = datasets_config.get("ALL_DATASETS")
            if isinstance(overrides, dict) or (
                hasattr(overrides, "toDict")
                and callable(getattr(overrides, "toDict", None))
            ):
                # Accept DotMap as well as dict for ALL_DATASETS
                all_overrides = (
                    dict(overrides)
                    if isinstance(overrides, dict)
                    else dict(overrides.toDict())
                )
                logger.info(
                    f"Overriding datasets settings with : {all_overrides}",
                    context="DATASETS",
                )
        if dataset_names is None:
            dataset_names = []
            if isinstance(datasets_config, dict) and datasets_config is not None:
                dataset_names = [
                    name
                    for name in datasets_config.keys()
                    if name != ALL_DATASETS_KEY
                    and isinstance(datasets_config[name], dict)
                ]

        if not dataset_names:
            raise ValueError(
                "No datasets found in configuration. Check DATASETS section in config file."
            )

        global_train_scenes = global_config.get("TRAIN_SCENES", {}).get("value")
        global_val_scenes = global_config.get("VAL_SCENES", {}).get("value")

        train_datasets = []
        val_datasets = []

        logger.info(f"Processing {len(dataset_names)} datasets: {dataset_names}")

        for dataset_name in dataset_names:
            datasets_value = global_config.DATASETS
            if datasets_value is None:
                raise ValueError("DATASETS is None in config")
            dataset_config = datasets_value.get(dataset_name)
            if not isinstance(dataset_config, dict):
                logger.warning(
                    f"Dataset '[orange1]{dataset_name}[/]' has no dict config. Skipping."
                )
                continue

            if DATASET_DEFAULTS.get(dataset_name, {}).get("EVAL_ONLY") or dataset_config.get("EVAL_ONLY"):
                raise ValueError(
                    f"{dataset_name} is evaluation-only: it must not enter training or the "
                    "validation loss. Evaluate it with REAL_PAIRED_EVAL instead of DATASETS."
                )

            # Fix: Actually apply per-dataset values as override to the ALL_DATASETS defaults (per-dataset takes precedence)
            dataset_config.update(all_overrides)  # then update with per-dataset

            def get_config_value(param_name, default_value):
                dataset_value = dataset_config.get(param_name)
                if dataset_value is not None:
                    return dataset_value
                global_param = global_config.get(param_name, {})
                if isinstance(global_param, dict) and "value" in global_param:
                    return global_param["value"]
                return default_value

            # Identity params: from wrappers.DATASET_DEFAULTS, then YAML overrides
            generic = dict(_GENERIC_IDENTITY)
            generic["root_dir"] = f"$DATASET_DIR/{dataset_name}/"
            wrapper_defaults = DATASET_DEFAULTS.get(dataset_name, {})
            identity = {}
            for cfg_key, kw_key in _IDENTITY_KEY_MAP.items():
                val = dataset_config.get(cfg_key)
                if val is not None:
                    identity[kw_key] = val
                elif cfg_key in wrapper_defaults:
                    identity[kw_key] = wrapper_defaults[cfg_key]
                else:
                    identity[kw_key] = generic[kw_key]

            dataset_params = {
                **identity,
                "rho_s": dataset_config.get("RHO_S", 0.6),
                "eps": dataset_config.get("EPS", 1e-8),
                "target_size": tuple(dataset_config.get("TARGET_SIZE", [224, 224])),
                "resize_mode": dataset_config.get("RESIZE_MODE", "crop"),
                "use_cache": dataset_config.get("USE_CACHE", True),
                "simplify_upsampling": dataset_config.get("SIMPLIFY_UPSAMPLING", True),
                "few_images": dataset_config.get("FEW_IMAGES", False),
                "sample_every_n": dataset_config.get("SAMPLE_EVERY_N", 1),
                "load_rgb_only": dataset_config.get("LOAD_RGB_ONLY", False),
                "load_highlight": dataset_config.get("LOAD_HIGHLIGHT", False),
                "highlight_enable": dataset_config.get("HIGHLIGHT_ENABLE", False),
                "highlight_brightness_threshold": dataset_config.get(
                    "HIGHLIGHT_BRIGHTNESS_THRESHOLD", 0.93
                ),
                "highlight_return_mask": dataset_config.get(
                    "HIGHLIGHT_RETURN_MASK", False
                ),
                "highlight_return_rect": dataset_config.get(
                    "HIGHLIGHT_RETURN_RECT", False
                ),
                "highlight_return_rect_as_rgb": dataset_config.get(
                    "HIGHLIGHT_RETURN_RECT_AS_RGB", False
                ),
                # v2: drop frames whose REAL highlight coverage exceeds this
                # fraction (they contribute almost no supervision). Per-dataset
                # key overrides the global one; 1.0 disables.
                "max_highlight_coverage": float(
                    dataset_config.get(
                        "MAX_HIGHLIGHT_COVERAGE",
                        global_config.get("MAX_HIGHLIGHT_COVERAGE", 1.0) or 1.0,
                    )
                ),
                "dataset_name": dataset_name,
            }
            # Teacher highlight maps (TEACHER_LABELS): every dataset gets the
            # key so mixed batches collate; frames without a map are invalid.
            teacher_cfg = global_config.get("TEACHER_LABELS", {}) or {}
            teacher_train = {}
            if teacher_cfg.get("ENABLED", False):
                dataset_params["teacher_maps_dir"] = teacher_cfg.get("MAPS_DIR")
                if dataset_name in (teacher_cfg.get("ONLY_MAPPED") or []):
                    teacher_train["teacher_maps_only"] = True

            # v2: train-only augmentation. Global AUGMENT block, per-dataset
            # AUGMENT override (a dict, or False to disable for this dataset).
            aug_cfg = dataset_config.get("AUGMENT", None)
            if aug_cfg is None:
                aug_cfg = global_config.get("AUGMENT", None)
            train_augment = (
                None if aug_cfg is False else TrainAugment.from_config(aug_cfg)
            )
            if train_augment is not None:
                logger.info(
                    f"  Augmentation for [orange1]{dataset_name}[/] (train only): {train_augment}"
                )

            rect_size_val = dataset_config.get("HIGHLIGHT_RECT_SIZE", None)
            if rect_size_val is not None:
                try:
                    dataset_params["highlight_rect_size"] = tuple(rect_size_val)
                except Exception:
                    dataset_params["highlight_rect_size"] = None

            dataset_train_scenes = dataset_config.get("TRAIN_SCENES", [])
            dataset_val_scenes = dataset_config.get("VAL_SCENES", [])

            val_scenes = (
                global_val_scenes
                if global_val_scenes is not None
                else dataset_val_scenes
            )

            if global_train_scenes is not None and len(global_train_scenes) > 0:
                train_scenes = global_train_scenes
                logger.info(
                    f"Using global TRAIN_SCENES for [orange1]{dataset_name}[/]: {train_scenes}"
                )
            elif dataset_train_scenes and len(dataset_train_scenes) > 0:
                train_scenes = dataset_train_scenes
                logger.info(
                    f"Using dataset-specific TRAIN_SCENES for [orange1]{dataset_name}[/]: {train_scenes}"
                )
            else:
                train_scenes = None
                logger.info(
                    f"Using all scenes except VAL_SCENES for [orange1]{dataset_name}[/] training"
                )

            dataset_class = _resolve_dataset_class(
                global_config, dataset_name, dataset_config
            )

            if train_scenes is not None and len(train_scenes) > 0:
                dataset_params = {
                    **dataset_params,
                    "highlight_enable": True,
                    "transform": train_augment,
                }
                train_dataset = dataset_class(include=train_scenes, **dataset_params, **teacher_train)
                if len(train_dataset) > 0:
                    train_datasets.append(train_dataset)
                    logger.info(
                        f"  ✓ Created training dataset for [orange1]{dataset_name}[/]: {len(train_dataset)} samples from specific scenes"
                    )
                else:
                    logger.warning(
                        f"  ✗ Training dataset for [orange1]{dataset_name}[/] is empty"
                    )
            else:
                exclude_scenes = (
                    val_scenes if val_scenes and len(val_scenes) > 0 else []
                )
                train_dataset = dataset_class(
                    exclude=exclude_scenes,
                    **{**dataset_params, "transform": train_augment, **teacher_train},
                )
                if len(train_dataset) > 0:
                    train_datasets.append(train_dataset)
                    excluded_text = (
                        f" (excluding {len(exclude_scenes)} val scenes)"
                        if exclude_scenes
                        else ""
                    )
                    logger.info(
                        f"  ✓ Created training dataset for [orange1]{dataset_name}[/]: {len(train_dataset)} samples{excluded_text}"
                    )
                else:
                    logger.warning(
                        f"  ✗ Training dataset for [orange1]{dataset_name}[/] is empty"
                    )

            if val_scenes and len(val_scenes) > 0:
                dataset_params = {
                    **dataset_params,
                    "highlight_enable": False,
                    "transform": None,  # never augment validation/test
                }
                val_dataset = dataset_class(include=val_scenes, **dataset_params)
                if len(val_dataset) > 0:
                    val_datasets.append(val_dataset)
                    logger.info(
                        f"  ✓ Created validation dataset for [orange1]{dataset_name}[/]: {len(val_dataset)} samples from {len(val_scenes)} scenes"
                    )
                else:
                    logger.warning(
                        f"  ✗ Validation dataset for [orange1]{dataset_name}[/] is empty"
                    )
            else:
                logger.warning(
                    f"  ! No validation scenes specified for [orange1]{dataset_name}[/]"
                )

        training = ConcatDataset(train_datasets) if train_datasets else None
        validation = ConcatDataset(val_datasets) if val_datasets else None

        logger.info("=== Dataset Creation Summary ===")
        logger.info(f"Training:   {len(training) if training else 0} total samples")
        logger.info(f"Validation: {len(validation) if validation else 0} total samples")
        logger.info(f"Test:       {len(validation) if validation else 0} total samples")

        return {
            "Training": training,
            "Validation": validation,
            "Test": validation,
            "workers": config.get("WORKERS", 4),
        }

    except Exception as e:
        logger.error(f"Failed to create datasets using new system: {e}")
        logger.warning("This may be due to:")
        logger.warning("1. Missing or incorrect DATASETS section in config file")
        logger.warning("2. Invalid dataset root directories")
        logger.warning("3. Missing dataset classes")
        logger.warning("Please check your config/train.yaml file structure")
        raise


def load_config_from_checkpoint(checkpoint: dict):
    """Extract and normalize configuration information from a checkpoint."""
    from dotmap import DotMap

    raw_config = checkpoint.get("config")
    if raw_config is None:
        return None
    if isinstance(raw_config, DotMap):
        cfg = raw_config
    elif isinstance(raw_config, dict):
        cfg = DotMap(raw_config)
    else:
        # Some checkpoints may store JSON strings.
        cfg = DotMap(json.loads(raw_config)) if isinstance(raw_config, str) else None
    if cfg is not None:
        cfg.USE_TORCH_COMPILE = False
    return cfg


def load_config_from_path_or_dict(config_path_or_dict):
    """Load DotMap config from a YAML path, a dict, or an existing DotMap."""
    from pathlib import Path
    from dotmap import DotMap
    from utilities.config import load_and_process_config

    if config_path_or_dict is None:
        return None
    if isinstance(config_path_or_dict, DotMap):
        config_path_or_dict.USE_TORCH_COMPILE = False
        return config_path_or_dict
    if isinstance(config_path_or_dict, dict):
        cfg = DotMap(config_path_or_dict)
        cfg.USE_TORCH_COMPILE = False
        return cfg
    path = Path(config_path_or_dict).expanduser().resolve()
    if not path.exists():
        return None
    return load_and_process_config(config_path=str(path))


def load_and_process_config(
    config_path: str,
    config: Optional[Dict[str, Any]] = None,
    unknown_args: Optional[List[str]] = None,
    boot_mode: bool = False,
) -> DotMap:
    """
    Load and process configuration from file or direct input.

    This function handles configuration loading with support for:
    - YAML file parsing with parameter extraction
    - Command-line argument override processing
    - Type-safe parameter conversion
    - Boot mode for quick testing with minimal parameters
    - Automatic dataset configuration updates

    Args:
        config_path (str): Absolute path to the YAML configuration file
        config (Optional[Dict[str, Any]]): Direct configuration dictionary that
                                          overrides file loading if provided
        unknown_args (Optional[List[str]]): List of unknown command-line arguments
                                           to process as parameter overrides
        boot_mode (bool): Whether to enable boot mode with minimal parameters:
                         - BATCH_SIZE=1, EPOCHS=1, NO_WANDB=True
                         - FEW_IMAGES=True for all datasets

    Returns:
        DotMap: Processed configuration object with dot-notation access to parameters

    Raises:
        FileNotFoundError: If config_path does not exist
        yaml.YAMLError: If YAML file parsing fails
        ValueError: If parameter type conversion fails

    Note:
        Command-line arguments should follow the format --PARAMETER=value.
        Boolean parameters accept: true/1/yes for True, false/0/no for False.
        List parameters should be valid Python literals (e.g., "[1,2,3]").
    """
    if config is None:
        # Load the configuration file
        config_yaml = _load_config_yaml(Path(config_path).expanduser().resolve())
        config_parameters = config_yaml["parameters"]
        config_dict = {
            k: v.get("value") for k, v in config_parameters.items() if v is not None
        }
    else:
        config_dict = config

    # Process the unknown command-line arguments (supports --KEY=value and --KEY value)
    if unknown_args:
        additional_args = {}
        i = 0
        while i < len(unknown_args):
            arg = unknown_args[i]
            if arg.startswith("--"):
                key_value = arg.lstrip("--").split("=", 1)
                if len(key_value) == 2:
                    key, value = key_value
                    additional_args[key.upper()] = value
                else:
                    key = key_value[0]
                    # Space-separated value: next arg is the value if it doesn't look like a flag
                    if i + 1 < len(unknown_args) and not unknown_args[i + 1].startswith(
                        "--"
                    ):
                        additional_args[key.upper()] = unknown_args[i + 1]
                        i += 1  # consume next
                    else:
                        additional_args[key.upper()] = None
            i += 1

        # Override parameters in the configuration with command-line arguments
        for key, value in additional_args.items():
            if key in config_dict:
                orig_value = config_dict[key]
                orig_type = type(orig_value)
                try:
                    if value is None:
                        new_value = "" if orig_type is str else value
                    elif orig_type is bool:
                        if value.lower() in ("true", "1", "yes"):
                            new_value = True
                        elif value.lower() in ("false", "0", "no"):
                            new_value = False
                        else:
                            raise ValueError(f"Cannot parse boolean value: {value}")
                    elif orig_type is list:
                        new_value = ast.literal_eval(value)
                    else:
                        new_value = orig_type(value)
                    config_dict[key] = new_value
                except Exception as e:
                    logger.warning(
                        f"Could not convert value for {key}: {value}, error: {e}"
                    )
            else:
                logger.warning(f"Warning: Unknown parameter {key}")

    # Convert the configuration dictionary to a DotMap for easy access
    config = DotMap(config_dict)

    # Override parameters if boot mode is enabled
    if boot_mode:
        config.BATCH_SIZE = 1
        config.EPOCHS = 1
        config.NO_WANDB = True
        config.USE_TORCH_COMPILE = False
        # Set FEW_IMAGES to True for all datasets in boot mode
        for dataset_name, dataset_config in config.DATASETS.items():
            if isinstance(dataset_config, dict):
                dataset_config["FEW_IMAGES"] = True
        logger.info("Boot mode enabled - using minimal parameters for quick testing")

    config = resolve_distribute(config)
    return config
