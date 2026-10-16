import gc
import os
import shutil
import re
import signal
import time
import glob
from contextlib import contextmanager, nullcontext
from typing import Optional, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import math

import optimization
import utilities.engine_initializers as initialize
import wandb
from logger import get_logger
from losses import UnReflectLoss
from loss_utils import paired_specular_targets, specular_inpaint_targets
from utilities.masking import (
    check_jepa_block_masks,
    inpaint_pixel_mask,
    jepa_block_mask,
    patch_masks,
)
from utilities.specular_rendering import srgb_to_linear
from utilities.teacher_labels import compact_teacher_labels
from utilities.real_highlights import (
    dim_highlight_band,
    real_highlight_labels,
    real_highlight_scores,
)
from highlight_render import HighlightRender
from utilities.ablation import Ablation
from utilities import engine_helpers
from utilities import engine_memory
from utilities import engine_visualization as engine_viz
from utilities.system_ops import get_slurm_time_left_minutes
from utilities.highlight_schedule import build_render_kwargs, curriculum_progress
from utilities.ema import ModelEMA
from dataset.sampling import build_training_sampler
from utilities.mlcp_tracking import MLCPTracker

ablation = Ablation(False)


class Engine:
    def __init__(
        self,
        model: Union[nn.Module, str, None],
        dataset: dict,
        config: dict,
        notes: str = "",
        no_wandb: bool = False,
        resume_run_id: str = None,
        mlcp_resume_id: str = None,
        resume_wandb_step: Optional[int] = None,
        resume_info: Optional[dict] = None,
        will_resume: bool = False,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        **kwargs,
    ):
        """
        Initializes the Engine object for polarization-based reflection removal training.

        Args:
            model (nn.Module): The model to be trained or model config.
            dataset (dict): Dictionary containing 'training', 'validation', and optionally 'test' datasets.
            config (dict): Dictionary containing config like BATCH_SIZE, LEARNING_RATE, etc.
            notes (str, optional): Additional notes for the training session. Defaults to "".
            no_wandb (bool): Whether to disable wandb logging.
            **kwargs: Additional keyword arguments.
        """
        # Set memory-efficient settings
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.autograd.set_detect_anomaly(False)  # Disable for performance

        # Store configuration
        self.config = config
        self.config["NOTES"] = notes
        self.no_wandb = no_wandb
        self.mlcp_resume_id = mlcp_resume_id
        # Bind ablation flag from config to both instance and module-level context
        try:
            enabled = bool(self.config.get("ABLATE", False))
        except Exception:
            enabled = False
        ablation.set(enabled)
        self.ablation = ablation
        # Mark if this Engine is expected to resume from an existing run
        # This must be set before any directory setup happens
        self._will_resume = bool(will_resume)
        # DDP: only set when config.DISTRIBUTE == "ddp"
        self._rank = rank
        self._world_size = world_size
        self._is_ddp = world_size is not None and world_size > 1
        self._distribute = config.get("DISTRIBUTE", "single")

        # Initialize device and directories
        device_dirs = initialize.device_and_directories(config)
        self.device = device_dirs["device"]
        self.RUNS_DIR = device_dirs["runs_dir"]

        # Function to set attributes from initialization functions
        def init(init_func, *args, **kwargs):
            result = init_func(*args, **kwargs)
            for key, value in result.items():
                setattr(self, key, value)
            return result

        # Initialize the models
        self.model = model
        # Initialize all components using engine_initializers
        init(initialize.dataloaders, dataset, config)
        # for i in range(len(dataset["Training"])):
        #     print(dataset["Training"][i]["raw"].shape)
        init(initialize.dimensions, self.training_dl, config)
        init(initialize.hyperparameters, config)
        init(initialize.optimizers, self.model, config)
        init(initialize.schedulers, self.optimizer, config, self.training_dl)
        init(initialize.transforms, self.height, self.width)
        # Wandb: initialized only on rank 0 when DDP (see utilities.engine_initializers.wandb)
        resume_wandb_run_id = resume_run_id
        init(
            initialize.wandb,
            config,
            self.model,
            notes,
            no_wandb,
            resume_wandb_run_id,
            resume_wandb_step,
        )
        init(initialize.tracking_metrics)

        # Skip directory setup during initialization if we're going to resume
        # The directories will be set up during resume_from_run()
        if not self._will_resume:
            if self._is_main_process() or not self._is_ddp:
                init(initialize.setup_run_directories, self.RUNS_DIR, self.wandb, False)
            if self._is_ddp:
                runname_list = [getattr(self, "runname", None)]
                dist.broadcast_object_list(runname_list, src=0)
                self.runname = runname_list[0]
                self.RUN_DIR = os.path.join(self.RUNS_DIR, self.runname)
                self.MODELS_DIR = os.path.join(self.RUN_DIR, "models")
                self.TEST_DIR = os.path.join(self.RUN_DIR, "tests")
                self.paths_file = os.path.join(self.RUN_DIR, "loadeddata.csv")
            init(
                initialize.earlystopping,
                self.earlystopping_patience,
                self.MODELS_DIR,
                self.runname,
            )
            self.config["name"] = self.runname
        else:
            # For resume mode, if resume_info is provided we bind the existing directories immediately
            if resume_info is not None:
                self.runname = os.path.basename(resume_info.get("run_dir"))
                self.RUN_DIR = resume_info.get("run_dir")
                self.MODELS_DIR = resume_info.get("models_dir")
                self.TEST_DIR = os.path.join(self.RUN_DIR, "tests")
                self.paths_file = os.path.join(self.RUN_DIR, "loadeddata.csv")
                self.config["name"] = self.runname
            else:
                # Temporary placeholder; will be updated upon resume
                self.config["name"] = "resuming"
        self.add_highlights = HighlightRender(
            height=self.height,
            width=self.width,
            geometry_model_name=self.config.get("MOGE_MODEL", "Ruicheng/moge-3-vitl"),
            geometry_resolution_level=int(self.config.get("MOGE_RESOLUTION_LEVEL", 4)),
            geometry_refine_steps=int(self.config.get("MOGE_REFINE_STEPS", 1)),
            geometry_use_fp16=bool(self.config.get("MOGE_USE_FP16", True)),
            compile_specular=bool(self.config.get("PBR_COMPILE", False)),
        ).to(self.device)

        # Save hyperparameters to json only when not resuming (rank 0 only when DDP)
        if not self._will_resume and self._is_main_process():
            initialize.save_hyperparameters_json(self.RUN_DIR, self.config)

        # Once the run name is set, we move all the log files to the run directory (rank 0 only when DDP)
        if not self._will_resume and self._is_main_process():
            TEMPORARY_LOG_DIR = os.path.join(self.RUNS_DIR, "temporary")
            if os.path.exists(TEMPORARY_LOG_DIR):
                for log_file in os.listdir(TEMPORARY_LOG_DIR):
                    if log_file.endswith(".log"):
                        shutil.move(
                            os.path.join(TEMPORARY_LOG_DIR, log_file),
                            os.path.join(self.RUN_DIR, log_file),
                        )

        # Initialize polarization-specific losses
        self.logger = get_logger(
            __name__,
            log_to_file=self._is_main_process(),
            relative_log_dir=self.RUN_DIR,
        )
        self.mlcp = MLCPTracker(
            self.config,
            name=self.runname,
            project=self.config.get("MLCP_PROJECT", "UnReflectAnything"),
            notes=notes,
            resume_id=self.mlcp_resume_id,
            enabled=bool(self.config.get("MLCP_ENABLED", True))
            and self._is_main_process(),
            directory=self.config.get("MLCP_DIR") or None,  # default ~/.mlcp
        )
        if self.mlcp.id and self._is_main_process():
            self.logger.info(f"MLCP run: {self.mlcp.id}", context="MLCP")
        diffuse_cfg = (
            self.config.get("MODEL", {}).get("DECODERS", {}).get("diffuse", {})
        )
        try:
            diffuse_decoder_frozen = (
                float(diffuse_cfg.get("DECODER_LR", 0.0) or 0.0) == 0.0
            )
        except (TypeError, ValueError):
            diffuse_decoder_frozen = False
        refiner = getattr(self._unwrap_model(), "pixel_refiner", None)
        refiner_trainable = refiner is not None and any(
            p.requires_grad for p in refiner.parameters()
        )
        # A frozen decoder still backpropagates to its input tokens. Only disable
        # RGB losses when *both* the decoder and the input-token path are frozen.
        tokens_detached = bool(
            getattr(self._unwrap_model(), "detach_inpainted_tokens_for_decoder", True)
        )
        rgb_repair_frozen = (
            diffuse_decoder_frozen and tokens_detached and not refiner_trainable
        )
        if rgb_repair_frozen and self._is_main_process():
            self.logger.info(
                "No trainable RGB repair path; disabling Seam, HPenalty, and DiffuseInHole losses.",
                context="LOSS",
            )
        check_jepa_block_masks(self.config, self._unwrap_model())
        texture_cfg = self.config.get("TEXTURE_LOSS", {}) or {}
        self.loss = UnReflectLoss(
            weight_specular_loss=self.config.SPECULAR_LOSS_WEIGHT,
            weight_diffuse_loss=self.config.DIFFUSE_LOSS_WEIGHT,
            weight_highlight_loss=self.config.HIGHLIGHT_LOSS_WEIGHT,
            weight_image_reconstruction=self.config.IMAGE_RECONSTRUCTION_LOSS_WEIGHT,
            # Highlight regression loss parameters
            hlreg_w_l1=float(self.config.get("HLREG_W_L1", 1.0)),
            hlreg_use_charb=bool(self.config.get("HLREG_USE_CHARB", True)),
            hlreg_w_dice=float(self.config.get("HLREG_W_DICE", 0.2)),
            hlreg_w_ssim=float(self.config.get("HLREG_W_SSIM", 0.0)),
            hlreg_w_grad=float(self.config.get("HLREG_W_GRAD", 0.0)),
            hlreg_w_tv=float(self.config.get("HLREG_W_TV", 0.0)),
            hlreg_balance_mode=self.config.get("HLREG_BALANCE_MODE", "none"),
            hlreg_pos_weight=float(self.config.get("HLREG_POS_WEIGHT", 1.0)),
            hlreg_focal_gamma=float(self.config.get("HLREG_FOCAL_GAMMA", 0.0)),
            hlreg_use_logits_bce=bool(self.config.get("HLREG_USE_LOGITS_BCE", False)),
            hlreg_mask_dataset_highlights=bool(
                self.config.get("HLREG_MASK_DATASET_HIGHLIGHTS", False)
            ),
            # Highlight rendering parameters
            highlight_color=tuple(self.config.get("HIGHLIGHT_COLOR", [1.0, 1.0, 1.0])),
            clamp_reconstruction=bool(self.config.get("CLAMP_RECONSTRUCTION", True)),
            # Context and regularization weights
            weight_seam=(
                0.0
                if rgb_repair_frozen
                else float(self.config.get("WEIGHT_SEAM", 0.5) or 0.0)
            ),
            ring_dilate_kernel=int(self.config.get("RING_DILATE_KERNEL", 7)),
            seam_use_charb=bool(self.config.get("SEAM_USE_CHARB", True)),
            seam_weight_grad=float(self.config.get("SEAM_WEIGHT_GRAD", 0.2)),
            # Token-space loss parameters
            weight_token_inpaint=float(
                self.config.get("TOKEN_INPAINT_LOSS_WEIGHT", 1.0)
            ),
            token_feat_alpha=float(self.config.get("TOKEN_FEAT_ALPHA", 0.5)),
            # Diffuse highlight penalty parameters
            weight_diffuse_highlight_penalty=(
                0.0
                if rgb_repair_frozen
                else float(
                    self.config.get("WEIGHT_DIFFUSE_HIGHLIGHT_PENALTY", 0.0) or 0.0
                )
            ),
            diffuse_hl_threshold=float(self.config.get("DIFFUSE_HL_THRESHOLD", 0.7)),
            diffuse_hl_use_charb=bool(self.config.get("DIFFUSE_HL_USE_CHARB", True)),
            diffuse_hl_penalty_mode=self.config.get(
                "DIFFUSE_HL_PENALTY_MODE", "brightness"
            ),
            diffuse_hl_target_brightness=self.config.get(
                "DIFFUSE_HL_TARGET_BRIGHTNESS", None
            ),
            diffuse_hl_use_luminance=bool(
                self.config.get("DIFFUSE_HL_USE_LUMINANCE", False)
            ),
            # v2 loss terms
            weight_diffuse_inhole=(
                0.0
                if rgb_repair_frozen
                else float(self.config.get("WEIGHT_DIFFUSE_INHOLE", 0.0) or 0.0)
            ),
            weight_diffuse_grad_inhole=(
                0.0
                if rgb_repair_frozen
                else float(self.config.get("WEIGHT_DIFFUSE_GRAD_INHOLE", 0.0) or 0.0)
            ),
            token_layer_weights=(
                list(self.config.TOKEN_LAYER_WEIGHTS)
                if isinstance(
                    self.config.get("TOKEN_LAYER_WEIGHTS", None), (list, tuple)
                )
                else None
            ),
            weight_highlight_false_positive=float(
                self.config.get("WEIGHT_HIGHLIGHT_FALSE_POSITIVE", 0.0) or 0.0
            ),
            highlight_fp_threshold=float(
                self.config.get("INPAINT_MASK_THRESHOLD", 0.2)
            ),
            highlight_fp_dilation=int(self.config.get("INPAINT_MASK_DILATION", 3)),
            weight_radiance=float(self.config.get("WEIGHT_RADIANCE", 0.0) or 0.0),
            weight_radiance_chroma=float(
                self.config.get("WEIGHT_RADIANCE_CHROMA", 0.0) or 0.0
            ),
            radiance_chroma_min=float(self.config.get("RADIANCE_CHROMA_MIN", 0.03)),
            weight_unmix=float(self.config.get("WEIGHT_UNMIX", 0.0) or 0.0),
            weight_diffuse_region=float(
                self.config.get("WEIGHT_DIFFUSE_REGION", 0.0) or 0.0
            ),
            weight_diffuse_grad_region=float(
                self.config.get("WEIGHT_DIFFUSE_GRAD_REGION", 0.0) or 0.0
            ),
            weight_token_context=float(
                self.config.get("WEIGHT_TOKEN_CONTEXT", 0.0) or 0.0
            ),
            token_normalize_layers=bool(
                self.config.get("TOKEN_NORMALIZE_LAYERS", False)
            ),
            weight_dataset_hole_brightness=float(
                self.config.get("WEIGHT_DATASET_HOLE_BRIGHTNESS", 0.0) or 0.0
            ),
            dataset_hole_margin=float(self.config.get("DATASET_HOLE_MARGIN", 0.05)),
            weight_real_radiance=float(
                (self.config.get("REAL_HIGHLIGHTS", {}) or {}).get("WEIGHT_RADIANCE", 0.0)
                if (self.config.get("REAL_HIGHLIGHTS", {}) or {}).get("ENABLED", False)
                else 0.0
            ),
            real_radiance_floor=float(
                (self.config.get("REAL_HIGHLIGHTS", {}) or {}).get("RADIANCE_FLOOR", 0.1)
            ),
            weight_teacher_radiance=float(
                (self.config.get("TEACHER_LABELS", {}) or {}).get("WEIGHT_RADIANCE", 0.0)
                if (self.config.get("TEACHER_LABELS", {}) or {}).get("ENABLED", False)
                else 0.0
            ),
            weight_texture_perceptual=float(
                self.config.get("WEIGHT_TEXTURE_PERCEPTUAL", 0.0) or 0.0
            ),
            weight_texture_gram=float(self.config.get("WEIGHT_TEXTURE_GRAM", 0.0) or 0.0),
            weight_texture_continuation=float(
                self.config.get("WEIGHT_TEXTURE_CONTINUATION", 0.0) or 0.0
            ),
            texture_cfg={
                "core_threshold": float(texture_cfg.get("CORE_THRESHOLD", 0.5)),
                "ring": int(texture_cfg.get("RING", 24)),
                "ring_gap": int(texture_cfg.get("RING_GAP", 6)),
                "min_core": int(texture_cfg.get("MIN_CORE", 64)),
                "max_side": int(texture_cfg.get("MAX_SIDE", 512)),
            },
            weight_context_copy=float(
                self.config.get("WEIGHT_CONTEXT_COPY", 0.0) or 0.0
            ),
        ).to(self.device)
        # Adversarial fine-tuning of UNMIX.CORE_GENERATOR (utilities/core_gan.py).
        # REPLACE_LOSS: the generator is graded by these terms only (the rest of
        # the network frozen), so no pixel loss pulls the core back to a blur.
        self.core_gan = None
        core_gan_cfg = self.config.get("CORE_GAN", {}) or {}
        if core_gan_cfg.get("ENABLED", False):
            if getattr(self._unwrap_model(), "core_generator", None) is None:
                raise ValueError("CORE_GAN needs MODEL.UNMIX.CORE_GENERATOR")
            from utilities.core_gan import CoreGAN

            self.core_gan = CoreGAN(
                weight_adv=float(core_gan_cfg.get("WEIGHT_ADV", 0.1)),
                weight_fm=float(core_gan_cfg.get("WEIGHT_FM", 1.0)),
                weight_perceptual=float(core_gan_cfg.get("WEIGHT_PERCEPTUAL", 1.0)),
                weight_gram=float(core_gan_cfg.get("WEIGHT_GRAM", 0.5)),
                weight_lowfreq=float(core_gan_cfg.get("WEIGHT_LOWFREQ", 1.0)),
                lowfreq_pool=int(core_gan_cfg.get("LOWFREQ_POOL", 8)),
                r1=float(core_gan_cfg.get("R1", 0.001)),
                lr=float(core_gan_cfg.get("D_LR", 1e-4)),
                mask_untrusted_real=bool(core_gan_cfg.get("MASK_UNTRUSTED_REAL", False)),
            ).to(self.device)
            self.core_gan_replace_loss = bool(core_gan_cfg.get("REPLACE_LOSS", True))
            # The discriminator starts from scratch: let it learn the
            # pretrained generator's fills before its gradient reaches it.
            self.core_gan_d_warmup = int(core_gan_cfg.get("D_WARMUP_STEPS", 0) or 0)

        # ---- v2 optimisation features -------------------------------------
        # bf16 autocast around the model forward (loss stays fp32). v1 built a
        # GradScaler but never used it; training was fp32.
        _dev_type = (
            torch.device(self.device).type
            if not isinstance(self.device, torch.device)
            else self.device.type
        )
        self.use_amp = bool(self.config.get("USE_AMP", False)) and _dev_type == "cuda"
        _amp_dtype = str(self.config.get("AMP_DTYPE", "bfloat16")).lower()
        self.amp_dtype = (
            torch.float16
            if _amp_dtype in ("fp16", "float16", "half")
            else torch.bfloat16
        )
        if self.use_amp and self._is_main_process():
            self.logger.info(
                f"Mixed precision enabled: autocast({self.amp_dtype})", context="AMP"
            )
        # EMA of the trainable weights; validation / checkpoints use the EMA.
        _ema_decay = float(self.config.get("EMA_DECAY", 0.0) or 0.0)
        self.ema = ModelEMA(self.model, decay=_ema_decay) if _ema_decay > 0.0 else None
        if self.ema is not None and self._is_main_process():
            self.logger.info(
                f"EMA enabled (decay={_ema_decay}) over {len(self.ema)} trainable tensors",
                context="EMA",
            )
        # Resume bookkeeping (utilities/train_state.py; set by resume_from_run).
        self._stop_signal = False
        self.interrupted = False
        self._last_checkpoint_time = time.time()
        # MAX_RUN_MINUTES: stop like SIGTERM (resume point, clean exit) after
        # this much training wall time, so a shared GPU gets short chunks.
        self._run_started = time.time()
        self._resume_batch, self._resume_epoch_losses = 0, []
        # Domain-balanced sampler (single-GPU / DP path; the DDP path builds it in
        # utilities.engine_initializers.dataloaders as `training_sampler`).
        self.balanced_sampler = None
        if not self._is_ddp:
            self.balanced_sampler = build_training_sampler(
                self.dataset["Training"], self.config
            )
        _bs = (
            self.balanced_sampler
            if self.balanced_sampler is not None
            else getattr(self, "training_sampler", None)
        )
        if _bs is not None and hasattr(_bs, "expected_mix") and self._is_main_process():
            mix = ", ".join(f"{k}: {v:.0%}" for k, v in _bs.expected_mix().items())
            self.logger.info(
                f"Domain-balanced sampling: {len(_bs)} samples/epoch, expected mix [{mix}]",
                context="DATASETS",
            )

        # Memory management settings for optimal GPU memory usage
        self.memory_cleanup_frequency = config.get(
            "MEMORY_CLEANUP_FREQUENCY", 5
        )  # Clean every N batches
        self.aggressive_cleanup = config.get(
            "AGGRESSIVE_MEMORY_CLEANUP", True
        )  # Use gpuClean utility
        self.memory_monitoring = config.get(
            "MEMORY_MONITORING", False
        )  # Log memory usage

        # training_sampler is set by init(dataloaders) when DDP; otherwise None
        self.training_sampler = getattr(self, "training_sampler", None)

    def _is_main_process(self) -> bool:
        """True if this process should log, save checkpoints, and run test."""
        return self._rank is None or self._rank == 0

    def _unwrap_model(self) -> nn.Module:
        """Return the underlying model (strip DDP or DataParallel wrapper)."""
        if self._distribute in ("dp", "ddp"):
            return self.model.module
        return self.model

    def _pseudo_dataset_highlights(self, clean_tokens, clean_rgb, cfg, paired_rows):
        """Label the photo's own highlights with the model's highlight detector.

        Args:
            clean_tokens: Teacher DINO tokens of ``clean_rgb``.
            clean_rgb: [B, 3, H, W] image before synthetic highlights.
            cfg: ``DATASET_HIGHLIGHT_PSEUDO`` dict.
            paired_rows: [B, 1, 1, 1] bool rows with a rendered diffuse target
                (their highlights are already supervised), or None.

        Returns:
            hole [B, 1, H, W] bool: compact, bright detections to repair.
            unsupervised [B, 1, H, W] bool: every detection, dilated; the photo
                is not a diffuse target there.
        """
        from models import detect_sky_mask

        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=self.amp_dtype)
            if self.use_amp
            else nullcontext()
        )
        detector = self._unwrap_model().decoders["highlight"]
        was_training = detector.training
        detector.eval()  # no dropout on the labels
        with torch.no_grad(), amp_ctx:
            score = detector(clean_tokens)
        detector.train(was_training)
        score = score.float()
        if score.shape[-2:] != clean_rgb.shape[-2:]:
            score = F.interpolate(
                score, size=clean_rgb.shape[-2:], mode="bilinear", align_corners=False
            )
        not_sky = detect_sky_mask(clean_rgb) <= 0.5
        detected = (score > float(cfg.get("LOW_THRESHOLD", 0.1))) & not_sky
        unsupervised = inpaint_pixel_mask(
            detected.float(), 0.5, int(cfg.get("EXCLUDE_DILATION", 25))
        )
        # The detector alone may answer for white albedo; a highlight to remove
        # must also be near the top of the sensor range in the photo.
        bright = clean_rgb.amax(1, keepdim=True) >= float(cfg.get("MIN_PEAK", 0.8))
        strong = (score > float(cfg.get("THRESHOLD", 0.3))) & bright & not_sky
        hole = inpaint_pixel_mask(
            strong.float(), 0.5, int(self.config.get("INPAINT_MASK_DILATION", 3))
        )
        # Large detections are bright objects or overexposure, not highlights:
        # keep them out of supervision but do not ask for a repair.
        area = hole.float().mean((1, 2, 3), keepdim=True)
        hole = hole & (area <= float(cfg.get("MAX_AREA", 0.08)))
        if paired_rows is not None:
            hole = hole & ~paired_rows
            unsupervised = unsupervised & ~paired_rows
        return hole, unsupervised

    def composite_specular_diffuse(
        self, specular: torch.Tensor, diffuse: torch.Tensor
    ) -> torch.Tensor:
        """
        Composite specular and diffuse components into a reconstructed image.

        Args:
            specular (torch.Tensor): Specular component [B, C, H, W]
            diffuse (torch.Tensor): Diffuse component [B, C, H, W]

        Returns:
            torch.Tensor: Reconstructed image [B, 3, H, W]
        """
        if self.memory_monitoring:
            engine_memory.log_memory_usage(
                self.logger, "Before compositing", self.memory_monitoring
            )
        return engine_helpers.composite_specular_diffuse(specular, diffuse)

    def _apply_mlcp_controls(self) -> bool:
        """Apply supported live controls and return whether training should stop."""
        if self.mlcp.run is None:
            return False
        global_lr = self.mlcp.control("lr", None)
        if global_lr is not None:
            try:
                global_lr = float(global_lr)
                if global_lr >= 0:
                    for group in self.optimizer.param_groups:
                        group["lr"] = global_lr
            except (TypeError, ValueError):
                pass
        for index, group in enumerate(self.optimizer.param_groups):
            value = self.mlcp.control(f"lr/group_{index}", None)
            if value is not None:
                try:
                    value = float(value)
                    if value >= 0:
                        group["lr"] = value
                except (TypeError, ValueError):
                    pass
        if self.mlcp.should_stop():
            self.logger.info("MLCP requested a graceful stop", context="MLCP")
            self.mlcp.message(
                "Graceful stop requested; saving a resume point at this batch", level="warning"
            )
            return True
        return False

    def trainloop(self):
        """
        The main training loop that runs through all epochs, trains the model,
        validates it, and handles early stopping and saving of the model.
        """
        # Determine starting epoch (for resume functionality)
        start_epoch = getattr(self, "start_epoch", 0)

        if start_epoch > 0 and self._is_main_process():
            self.logger.info(
                f"Starting training loop from epoch index {start_epoch} (display: epoch {start_epoch + 1}/{self.epochs})",
                context="TRAINING",
            )

        # SIGTERM / SIGINT: write a resume point at the next batch and stop.
        self._stop_signal = False
        self.interrupted = False
        self._last_checkpoint_time = time.time()
        # MAX_RUN_MINUTES: stop like SIGTERM (resume point, clean exit) after
        # this much training wall time, so a shared GPU gets short chunks.
        self._run_started = time.time()

        def _request_stop(signum, frame):
            self._stop_signal = True

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, _request_stop)
            except ValueError:  # not the main thread
                pass

        for e in range(start_epoch, self.epochs):
            ### TRAINING + VALIDATION FOR EACH EPOCH
            self._mlcp_stop_requested = False
            self.train()  # Train the model for one epoch
            if self._mlcp_stop_requested:
                # run_epoch already wrote models/last.pt at the stopping batch.
                self.interrupted = True
                if self._is_main_process():
                    self.logger.info(
                        "Stopped mid-epoch; resume with --resume-run "
                        f"{self.runname} to continue from models/last.pt",
                        context="TRAINING",
                    )
                break
            is_overfitting = self.validate()  # Train the model for one epoch

            if self._is_main_process():
                self.csv_log_metrics()  # Log the metrics to csv

            # Save checkpoint every few epochs (rank 0 only when DDP)
            if (e + 1) % self.config.get("SAVE_INTERVAL", 10) == 0:
                self.save_checkpoint(e)

            ### BREAK IF EARLYSTOP
            if is_overfitting == "EARLYSTOP":
                break  # Exit the training loop if early stopping condition is met

        # Log locations of important data at the end of training (rank 0 only when DDP)
        if self._is_main_process():
            self.logger.info("TRAINING COMPLETE", context="SAVE")
            self.logger.info(
                f"Run directory: {os.path.abspath(self.RUN_DIR)}", context="SAVE"
            )
            self.logger.info(
                f"Checkpoints  : {os.path.abspath(self.MODELS_DIR)}", context="SAVE"
            )
            self.logger.info("Metrics      :", context="SAVE")
            self.logger.info(
                f"Training     : {os.path.abspath(os.path.join(self.RUN_DIR, 'training_metrics.csv'))}",
                context="SAVE",
            )
            self.logger.info(
                f"Validation   : {os.path.abspath(os.path.join(self.RUN_DIR, 'validation_metrics.csv'))}",
                context="SAVE",
            )

            # Remove unused IMAGES_DIR if it exists and is empty
            images_dir = os.path.join(self.RUN_DIR, "images")
            if os.path.exists(images_dir) and not os.listdir(images_dir):
                try:
                    os.rmdir(images_dir)
                    self.logger.info(
                        f"Removed unused directory: {images_dir}", context="SAVE"
                    )
                except OSError:
                    pass

    def train(self):
        """Training phase for one epoch"""
        return self.run_epoch(phase="Training")

    def validate(self):
        """Validation phase for one epoch (runs with EMA weights when enabled)."""
        if self.ema is None:
            return self._validate_impl()
        with self.ema.swapped_in(self.model):
            return self._validate_impl()

    def _validate_impl(self):
        result = self.run_epoch(phase="Validation")

        # Early stopping logic
        if result is not None:
            self.step["epoch"] += 1  # Increasing epoch counter
            self.LRschedulerPlateau.step(float(result))
            if self._is_main_process():
                self.earlystopping(
                    float(result),
                    self.model,
                    self.step["epoch"] - 1,
                    self.optimizer,
                    self.config,
                    self.wandb,
                )
            if self._is_ddp:
                # Broadcast early_stop from rank 0 to all ranks
                early_stop_tensor = torch.tensor(
                    1
                    if (self._is_main_process() and self.earlystopping.early_stop)
                    else 0,
                    device=self.device,
                    dtype=torch.int64,
                )
                dist.broadcast(early_stop_tensor, src=0)
                if early_stop_tensor.item() != 0:
                    self.earlystopping.early_stop = True
            if self.earlystopping.early_stop:
                if self._is_main_process():
                    self.logger.info(
                        ">> [EARLYSTOPPING]: Patience Reached, Stopping Training",
                        context="TRAINING",
                    )
                return "EARLYSTOP"
            return "IMPROVED"
        return "CONTINUE"

    def test(self):
        """Test phase"""
        # Persistent test index: auto test after training is idx 0
        test_idx = self._load_and_increment_test_index()
        result = self.run_epoch(phase="Test", test_idx=test_idx)
        if self.wandb is not None:
            self.log_tests()
        if self._is_main_process():
            summary = {}
            if result is not None:
                summary["Test/Loss"] = result
            if not self.metrics["Test"].empty:
                for key, value in self.metrics["Test"].mean(numeric_only=True).items():
                    if isinstance(value, (int, float, np.integer, np.floating)):
                        summary[f"Test/{key}"] = value
            self.mlcp.summary(summary)
            self.mlcp.finish("finished")
        return result

    def log_tests(self):
        """
        Logs the test metrics to Weights and Biases.
        """
        self.logger.info(">> TEST REPORT", context="TEST")
        self.logger.info(self.metrics["Test"].describe(), context="TEST")
        self.metrics["Test"].to_csv(os.path.join(self.RUN_DIR, "test_metrics.csv"))
        if self.wandb:
            self.wandb.log(
                {"Test/Summary": wandb.Table(dataframe=self.metrics["Test"])}
            )

        # Log locations of important data
        self.logger.info(">> RUN DATA LOCATIONS", context="SAVE")
        self.logger.info(
            f"Run data directory: {os.path.abspath(self.RUN_DIR)}", context="SAVE"
        )
        self.logger.info(
            f"Models saved at: {os.path.abspath(self.MODELS_DIR)}", context="SAVE"
        )
        self.logger.info("Metrics CSV files:", context="SAVE")
        self.logger.info(
            f"  - Training: {os.path.abspath(os.path.join(self.RUN_DIR, 'training_metrics.csv'))}",
            context="SAVE",
        )
        self.logger.info(
            f"  - Validation: {os.path.abspath(os.path.join(self.RUN_DIR, 'validation_metrics.csv'))}",
            context="SAVE",
        )
        self.logger.info(
            f"  - Test: {os.path.abspath(os.path.join(self.RUN_DIR, 'test_metrics.csv'))}",
            context="SAVE",
        )

        # Log WandB URLs again for convenience
        if hasattr(self.wandb, "url") and self.wandb.url:
            self.logger.info(f"WandB run URL: {self.wandb.url}", context="WANDB")
            project_url = self.wandb.url.rsplit("/", 1)[0]
            self.logger.info(f"WandB project URL: {project_url}", context="WANDB")

    def csv_log_metrics(self):
        """Save metrics to CSV files"""
        if not self.metrics["Training"].empty:
            self.metrics["Training"].to_csv(
                os.path.join(self.RUN_DIR, "training_metrics.csv")
            )
        if not self.metrics["Validation"].empty:
            self.metrics["Validation"].to_csv(
                os.path.join(self.RUN_DIR, "validation_metrics.csv")
            )

    def console_log_metrics(
        self,
        stage,
        epoch=None,
        batch_idx=None,
        dataloader_len=None,
        extra_info=None,
    ):
        """
        Print metrics and status information for training, validation, or test.

        Parameters:
        -----------
        stage : str
            The current stage ('Training', 'Validation', or 'Test').
        epoch : int, optional
            Current epoch number.
        batch_idx : int, optional
            Current batch index.
        dataloader_len : int, optional
            Length of the dataloader being used.
        extra_info : str, optional
            Additional information to display in the phase indicator.
        """

        # Simple alignment function (since we don't have the original utilities)
        def align(text, width, direction="left"):
            if direction == "left":
                return f"{text:<{width}}"
            elif direction == "right":
                return f"{text:>{width}}"
            else:  # center
                return f"{text:^{width}}"

        epoch_batch_info = align(
            f"E {str(epoch + 1)}/{self.epochs} ", 10, "right"
        ) + align(f"B {str(batch_idx + 1)}/{dataloader_len} ", 10, "left")

        # Note: extra_info is used in console logging but phase_indicator was unused

        # Print header with run name and status information
        parts = self.runname.split("-")
        if "offline" in self.runname:
            printedrunname = "run"
        elif len(parts) == 3:  # W&B default "adjective-noun-N" -> "anN"
            printedrunname = f"{parts[0][0]}{parts[1][0]}{parts[2]}"
        else:  # e.g. sweep arms "unmix-<id>"
            printedrunname = self.runname[:12]

        metricstring = align(f"{printedrunname}:", 6, "right") + epoch_batch_info

        # Generate metrics string
        metrs = ""
        # Print metrics from the appropriate metrics dictionary
        if stage in self.metrics.keys():
            # First print the Loss column if it exists
            if (
                "Loss" in self.metrics[stage].columns
                and self.metrics[stage]["Loss"].iloc[-1] is not None
            ):
                metrs += (
                    "[yellow]Loss[/yellow]"
                    + "="
                    + align(
                        f"{self.metrics[stage]['Loss'].iloc[-1]:.4f}",
                        6,
                        "left",
                    )
                    + " "
                )

            # Then print other columns that don't have a "/" in their name
            for m in self.metrics[stage].columns:
                if (
                    m != "Loss"
                    and "/" not in m
                    and self.metrics[stage][m].iloc[-1] is not None
                    and not m.startswith("Step/")  # Skip step metrics
                    and not m.startswith(
                        "HyperParameters/"
                    )  # Skip hyperparameter metrics
                ):
                    # Use full metric name for better readability
                    display_name = m if len(m) <= 6 else m[:6]
                    metrs += (
                        f"[yellow]{display_name}[/yellow]"
                        + "="
                        + align(
                            f"{self.metrics[stage][m].iloc[-1]:.4f}",
                            6,
                            "left",
                        )
                        + " "
                    )
        self.logger.info(metricstring + metrs, context=stage.upper())

    def log_loaded_paths(self, paths, phase):
        """Log loaded file paths for debugging"""
        if hasattr(self, "paths_file"):
            with open(self.paths_file, mode="a") as file:
                file.write(f"{self.step[f'{phase}_batch']},{paths}\n")

    def backward_pass(
        self,
        loss_tensor,
        accumulate_gradients=False,
        phase="Training",
        submodules_to_monitor=None,
    ):
        """
        Performs the backward pass, including gradient calculation, clipping, and optimization steps.
        Optimized for memory efficiency with strategic cleanup.

        Args:
            loss_tensor (torch.Tensor): The loss tensor to backpropagate
            accumulate_gradients (bool): If True, will update weights after backpropagation
                                        assuming gradient accumulation is complete
            phase (str): Current phase ("Training", "Validation", "Test")
            submodules_to_monitor (dict, optional): Dictionary mapping submodule names to submodule objects
                                                   for separate gradient/weight norm monitoring

        Returns:
            dict: A dictionary containing gradient norms, weight norms, and error status
        """
        # Initialize return values
        grad_norm = np.nan
        weight_norm = np.nan
        submodule_norms = {}

        if phase != "Training":
            loss_tensor.detach()
            torch.cuda.empty_cache()
            return {
                "ERROR_IN_BACKWARD_PASS": False,
                "grad_norm": grad_norm,
                "weight_norm": weight_norm,
                "submodule_norms": submodule_norms,
            }

        # Log memory usage before backward pass if monitoring is enabled
        if self.memory_monitoring:
            self._log_memory_usage("Before backward pass")

        ERROR_IN_BACKWARD_PASS = False
        NON_FINITE_GRAD = False
        try:
            loss_tensor.backward()
        except RuntimeError as e:
            self.logger.error(
                f">> [ERROR]: {e} - Skipping batch {self.step['Training_batch']} in epoch {self.step['epoch']}"
            )
            ERROR_IN_BACKWARD_PASS = True

        # Gradient clipping with memory optimization
        if (
            self.config.GRADIENT_CLIPPING_MAX_NORM is not None
            and not ERROR_IN_BACKWARD_PASS
        ):
            try:
                # Calculate gradient and weight norms for the whole model
                grad_norm, weight_norm = optimization.get_norms(self.model.parameters())
                # Guard against NaN/Inf gradients: a single optimizer.step() with
                # non-finite grads silently poisons every weight (observed as
                # MODEL_GradNorm=NaN in unique-sponge-1115). clip_grad_norm_ does NOT
                # sanitize NaN, and the step below runs unconditionally otherwise.
                NON_FINITE_GRAD = not np.isfinite(grad_norm)

                # Calculate norms for specific submodules if requested
                if submodules_to_monitor is not None:
                    for submodule_name, submodule in submodules_to_monitor.items():
                        if submodule is None:
                            continue
                        try:
                            sub_grad_norm, sub_weight_norm = optimization.get_norms(
                                submodule.parameters()
                            )
                            submodule_norms[submodule_name] = {
                                "grad_norm": sub_grad_norm,
                                "weight_norm": sub_weight_norm,
                            }
                        except Exception as e:
                            self.logger.warning(
                                f"Failed to compute norms for submodule {submodule_name}: {e}"
                            )
                            submodule_norms[submodule_name] = {
                                "grad_norm": np.nan,
                                "weight_norm": np.nan,
                            }

                if self.config.GRADIENT_CLIPPING_MAX_NORM > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        max_norm=self.config.GRADIENT_CLIPPING_MAX_NORM,
                    )
            except Exception as e:
                self.logger.warning(f"Gradient clipping failed: {e}")

        # Step only if warmup phase is finished and we are backpropagating the accumulated gradients
        if accumulate_gradients:
            if not ERROR_IN_BACKWARD_PASS and not NON_FINITE_GRAD:
                self.optimizer.step()
                self.optimizer.zero_grad()
                if self.ema is not None:
                    self.ema.update(self.model)
            elif NON_FINITE_GRAD:
                # Discard this update and clear the poisoned grads so they don't
                # accumulate into the next step.
                self.logger.warning(
                    f">> [WARN]: Non-finite gradient norm ({grad_norm}) at batch "
                    f"{self.step['Training_batch']} in epoch {self.step['epoch']} - "
                    f"skipping optimizer step and clearing gradients."
                )
                self.optimizer.zero_grad()
            self.LRscheduler.step()

        # Aggressive memory cleanup after backward pass
        loss_tensor.detach()
        del loss_tensor

        # Clean up gradients and intermediate computations
        if self.aggressive_cleanup:
            # Only clear gradients if we actually performed an optimizer step; otherwise
            # leave them to accumulate for gradient accumulation.
            if accumulate_gradients:
                for param in self.model.parameters():
                    if param.grad is not None:
                        param.grad.detach_()
                        param.grad = None

            # Force garbage collection and cache clearing
            torch.cuda.empty_cache()
            gc.collect()

        return {
            "ERROR_IN_BACKWARD_PASS": ERROR_IN_BACKWARD_PASS,
            "grad_norm": grad_norm,
            "weight_norm": weight_norm,
            "submodule_norms": submodule_norms,
        }

    def switch_optimizer(self, current_epoch):
        """
        Switches the optimizer if the current epoch matches the switch epoch and
        the bootstrap and refining optimizers are different.

        Args:
            current_epoch (int): The current epoch number

        Returns:
            bool: True if the optimizer was switched, False otherwise
        """
        if (
            current_epoch == self.switch_optimizer_epoch
            and self.optimizer_bootstrap_name != self.optimizer_refining_name
        ):
            self.logger.info(
                f">> [OPTIMIZER]: "
                f"Switching from [{self.optimizer_bootstrap_name}] to [{self.optimizer_refining_name}]"
            )
            self.in_optswitch_phase = True
            self.optimizer = getattr(optimization, self.optimizer_refining_name)(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
            return True
        return False

    def run_epoch(self, phase: str, test_idx: Optional[int] = None) -> Optional[float]:
        """
        Run one epoch of training, validation, or test.
        Adapted for polarization-based reflection removal with memory optimizations.

        Args:
            phase: "Training", "Validation", or "Test"

        Returns:
            Average loss for the epoch (if applicable)
        """
        # Phase setup
        is_training = phase == "Training"

        if is_training:
            self.model.train()
        else:
            self.model.eval()

        # Get dataset from the initialized dataset structure
        dataset = self.dataset[phase]

        if dataset is None:
            self.logger.warning(
                f"No dataset available for {phase}", context=phase.upper()
            )
            return None

        # DDP: run Test phase only on rank 0
        if phase == "Test" and self._is_ddp and not self._is_main_process():
            return None

        # When DDP, use stored training_dl/validation_dl and set_epoch for training
        if self._is_ddp and phase in ("Training", "Validation"):
            if phase == "Training" and self.training_sampler is not None:
                self.training_sampler.set_epoch(self.step["epoch"])
            dataloader = self.training_dl if phase == "Training" else self.validation_dl
        else:
            cpu_affinity = os.sched_getaffinity(os.getpid())
            if self.config.get("NUM_WORKERS", "auto") == "auto":
                NUM_WORKERS = int(math.floor(0.9 * len(list(cpu_affinity))))
            else:
                NUM_WORKERS = self.config.NUM_WORKERS
            NUM_WORKERS = int(math.floor(0.9 * len(list(cpu_affinity))))
            _sampler = None
            if phase == "Training" and self.balanced_sampler is not None:
                from dataset.sampling import SeededSampleDataset

                self.balanced_sampler.set_epoch(self.step["epoch"])
                self.balanced_sampler.emit_seeds = True
                _sampler = self.balanced_sampler
                dataset = SeededSampleDataset(dataset)
            # Opt-in: evaluate a fixed, evenly strided subset of the concatenated
            # Validation/Test datasets instead of only their first N batches
            # (which, with an unshuffled ConcatDataset, come from one dataset).
            # MAX_VALIDATION_BATCHES / MAX_TEST_BATCHES bound the subset size.
            if not is_training and bool(self.config.get("EVAL_SUBSET_STRIDED", False)):
                limit_key = (
                    "MAX_VALIDATION_BATCHES" if phase == "Validation" else "MAX_TEST_BATCHES"
                )
                subset_batches = int(self.config.get(limit_key, 0) or 0)
                n_take = subset_batches * self.batch_size
                if subset_batches > 0 and n_take < len(dataset):
                    indices = (
                        torch.linspace(0, len(dataset) - 1, steps=n_take)
                        .round()
                        .long()
                        .unique()
                        .tolist()
                    )
                    dataset = torch.utils.data.Subset(dataset, indices)
                    self.logger.info(
                        f"Strided eval subset: {len(indices)} samples "
                        f"({subset_batches} batches) of {len(self.dataset[phase])}",
                        context=phase.upper(),
                    )
            dataloader = torch.utils.data.DataLoader(
                dataset,
                batch_size=self.batch_size,
                num_workers=NUM_WORKERS
                if self.config.NUM_WORKERS == "auto"
                else self.config.NUM_WORKERS,
                drop_last=True,
                pin_memory=self.config.PIN_MEMORY,
                prefetch_factor=self.config.PREFETCH_FACTOR,
                shuffle=bool(self.config.SHUFFLE) and is_training
                if _sampler is None
                else False,
                sampler=_sampler,
                # Worker seeds from (SEED, epoch), not the global RNG: a resumed
                # run continues the same random stream as an uninterrupted one.
                generator=torch.Generator().manual_seed(
                    int(self.config.get("SEED", 0) or 0) * 1000 + int(self.step["epoch"])
                )
                if is_training
                else None,
            )

        if len(dataloader) == 0:
            self.logger.warning(
                "Empty dataloader, skipping epoch.", context=phase.upper()
            )
            return None

        epoch_losses = []
        images_logged = False
        # Mid-epoch resume: continue this epoch's sampler order at the saved
        # batch, with the losses of the batches already done.
        first_batch = 0
        if is_training and getattr(self, "_resume_batch", 0):
            first_batch = int(self._resume_batch)
            epoch_losses = list(getattr(self, "_resume_epoch_losses", []) or [])
            self._resume_batch, self._resume_epoch_losses = 0, []
            if self.balanced_sampler is not None and not self._is_ddp:
                self.balanced_sampler.skip_next(first_batch * self.batch_size)
            else:
                self.logger.warning(
                    "Mid-epoch resume without the balanced sampler: the rest of the "
                    "epoch is a fresh draw, not the original order",
                    context="RESUME",
                )
            self.logger.info(
                f"Resuming epoch {self.step['epoch'] + 1} at training batch {first_batch}/{len(dataloader)}",
                context="RESUME",
            )
        if is_training:
            self._epoch_losses = epoch_losses

        # Switch optimizer if needed (for training)
        if is_training:
            self.switch_optimizer(self.step["epoch"])

        base_lr = self.optimizer.param_groups[0]["lr"]

        # Get image logging frequency from config
        image_log_interval = self.config.get("IMAGE_LOG_INTERVAL", 20)
        if not is_training:
            # Eval images are frozen (strided subset, seeded highlights), so a
            # denser interval shows the same images every epoch.
            image_log_interval = self.config.get(
                "VAL_IMAGE_LOG_INTERVAL", image_log_interval
            )
        validation_limit = (
            int(self.config.get("MAX_VALIDATION_BATCHES", 0) or 0)
            if phase == "Validation"
            else 0
        )

        with self.choose_if_grad(phase):
            for batch_idx, sample in enumerate(dataloader, start=first_batch):
                if validation_limit and batch_idx >= validation_limit:
                    break
                # Strategic memory cleanup at batch start
                if batch_idx == 0 or batch_idx % self.memory_cleanup_frequency == 0:
                    torch.cuda.empty_cache()
                    if self.aggressive_cleanup:
                        gc.collect()

                # Calculate step for warmup logic
                step = self.step["epoch"] * len(dataloader) + batch_idx
                self._log_step = step

                # Interval 1 means every batch. The old gate required interval > 1,
                # so a config of 1 logged nothing until the final batch of the epoch.
                log_images_this_batch = (
                    image_log_interval > 0 and batch_idx % image_log_interval == 0
                ) or (batch_idx == len(dataloader) - 1 and not images_logged)

                # Warmup logic
                if is_training and step < self.warmup_steps:
                    warmup_factor = step / self.warmup_steps
                    current_lr = base_lr * warmup_factor
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = current_lr

                ### Add fresh synthetic highlights on MoGe geometry.
                # All render kwargs (frozen-eval pinning, v2 knobs, curriculum)
                # are resolved by utilities.highlight_schedule.build_render_kwargs.
                # During Validation/Test with FREEZE_VAL_HIGHLIGHTS the highlight
                # distribution is pinned to VAL_* values and the RNG is seeded per
                # batch so the eval metric is comparable across runs and epochs.
                render_kwargs, freeze_val_hl, _val_seed = build_render_kwargs(
                    self.config, self.step["epoch"], is_training, batch_idx
                )
                if freeze_val_hl:
                    _cpu_rng_state = torch.get_rng_state()
                    _cuda_rng_state = (
                        torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else None
                    )
                    torch.manual_seed(_val_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(_val_seed)

                ### Datasets with a rendered diffuse pair (PAIRED_GT, Hypersim)
                # supervise rgb -> diffuse directly. Their rows still go through
                # the renderer so the batch stays uniform; every synthetic output
                # is replaced for them below.
                paired_rows = None
                if "paired_gt" in sample and bool(sample["paired_gt"].any()):
                    paired_cfg = self.config.get("PAIRED_TARGETS", {}) or {}
                    paired_rows = sample["paired_gt"].to(self.device).view(-1, 1, 1, 1)
                    paired_rgb = sample["raw"].to(self.device, non_blocking=True)
                    (
                        paired_clean,
                        paired_target,
                        paired_hole,
                        paired_valid,
                    ) = paired_specular_targets(
                        paired_rgb,
                        sample["diffuse"].to(self.device, non_blocking=True),
                        float(self.config.get("INPAINT_MASK_THRESHOLD", 0.2)),
                        int(self.config.get("INPAINT_MASK_DILATION", 3)),
                        min_diffuse_ratio=float(
                            paired_cfg.get("MIN_DIFFUSE_RATIO", 0.35)
                        ),
                        min_residual=float(paired_cfg.get("MIN_RESIDUAL", 0.05)),
                        non_diffuse_dilation=int(
                            paired_cfg.get("NON_DIFFUSE_DILATION", 5)
                        ),
                    )
                    # Clean image for every consumer below: renderer input,
                    # teacher tokens and the diffuse ground truth.
                    sample["diffuse"] = torch.where(
                        paired_rows,
                        paired_clean,
                        sample["diffuse"].to(self.device, non_blocking=True),
                    )

                random_light_pos = self.add_highlights.sample_light_source(
                    dist_to_camera=self.config.LIGHT_DISTANCE_RANGE,
                    left_right_angle=self.config.LIGHT_LEFT_RIGHT_ANGLE,
                    above_below_angle=self.config.LIGHT_ABOVE_BELOW_ANGLE,
                    batch_size=self.batch_size,
                    device=self.device,
                )
                highlight_result = self.add_highlights(
                    rgb=sample["diffuse"].to(self.device, non_blocking=True),
                    light_pos=random_light_pos,
                    # Endoscopic rows get the surgical scene model (ggx_material only).
                    surgical=sample.get("surgical"),
                    **render_kwargs,
                )
                # Restore RNG so frozen-eval seeding never perturbs the training stream.
                if freeze_val_hl:
                    torch.set_rng_state(_cpu_rng_state)
                    if _cuda_rng_state is not None:
                        torch.cuda.set_rng_state_all(_cuda_rng_state)

                dataset_highlights_soft_mask = highlight_result[
                    "dataset_highlights_soft_mask"
                ]

                ### SUPERVISION MASKS: Control which pixels and patches provide supervision
                # 1 if pixel provides supervision, 0 if not. This already excludes
                # the dilated dataset-highlight region, which has no clean teacher.
                pixel_supervision_mask = highlight_result["pixel_supervision_mask"]
                matte_negative_fraction = 0.0
                # A bright photo pixel may be a real highlight, so it has no
                # label. On a material that cannot shine (fabric, paper, sky,
                # stone...) it cannot be one: supervise it as clean, so lamps,
                # curtains and sky become negatives for detector and radiance.
                # Training only: eval masks stay comparable across recipes.
                matte_cfg = self.config.get("MATTE_BRIGHT_NEGATIVES", {}) or {}
                if (
                    is_training
                    and matte_cfg.get("ENABLED", False)
                    and "gloss_prior" in highlight_result
                ):
                    glossy = (
                        highlight_result["gloss_prior"]
                        >= float(matte_cfg.get("MAX_GLOSS", 0.1))
                    ).float()
                    k = int(matte_cfg.get("ERODE", 9)) | 1
                    # Keep a margin at material borders (soft segmentation).
                    matte = F.max_pool2d(glossy, k, 1, k // 2) == 0
                    readmitted = matte & ~pixel_supervision_mask.bool()
                    matte_negative_fraction = readmitted.float().mean()
                    pixel_supervision_mask = (
                        pixel_supervision_mask.bool() | matte
                    ).to(pixel_supervision_mask.dtype)

                ### HOLE MASKS: Control which pixels and patches are to be inpainted.
                # With unpaired RGB photos, the new recipe repairs known
                # synthetic corruption only. Existing brightness detections
                # remain excluded from teacher losses; legacy recipes can opt
                # into also opening holes there.
                clean_rgb = sample["diffuse"].to(self.device, non_blocking=True)
                # A real highlight dimmer than DATASET_HIGHLIGHT_THRESHOLD was
                # supervised as clean (most of them on everyday objects). Leave
                # bright spots on glossy materials unsupervised instead.
                # Training only, everyday rows only (utilities/real_highlights.py).
                unsure_cfg = self.config.get("DATASET_HIGHLIGHT_UNSURE", {}) or {}
                unsure_fraction = 0.0
                if (
                    is_training
                    and unsure_cfg.get("ENABLED", False)
                    and "gloss_prior" in highlight_result
                ):
                    band = dim_highlight_band(
                        clean_rgb, highlight_result["gloss_prior"], unsure_cfg
                    )
                    if "surgical" in sample:
                        band &= ~sample["surgical"].to(self.device).bool().view(-1, 1, 1, 1)
                    if paired_rows is not None:
                        band &= ~paired_rows.bool()
                    unsure_fraction = (band & pixel_supervision_mask.bool()).float().mean()
                    pixel_supervision_mask = (
                        pixel_supervision_mask.bool() & ~band
                    ).to(pixel_supervision_mask.dtype)
                highlighted_rgb = highlight_result["rgb_highlighted"]
                inpaint_threshold = float(
                    self.config.get("INPAINT_MASK_THRESHOLD", 0.2)
                )
                highlight_target, pixel_inpaint_mask = specular_inpaint_targets(
                    clean_rgb,
                    highlighted_rgb,
                    dataset_highlights_soft_mask,
                    pixel_supervision_mask,
                    inpaint_threshold,
                    synthetic_highlight=highlight_result["highlight"],
                    dilation=int(self.config.get("INPAINT_MASK_DILATION", 3)),
                    synthetic_score_mode=str(
                        self.config.get("SYNTHETIC_MASK_SCORE", "renderer")
                    ),
                    include_dataset_highlights=bool(
                        self.config.get("TRAIN_DATASET_HIGHLIGHTS_AS_HOLES", True)
                    ),
                )
                if paired_rows is not None:
                    highlighted_rgb = torch.where(
                        paired_rows, paired_rgb, highlighted_rgb
                    )
                    highlight_target = torch.where(
                        paired_rows, paired_target, highlight_target
                    )
                    pixel_inpaint_mask = torch.where(
                        paired_rows, paired_hole, pixel_inpaint_mask
                    )
                    pixel_supervision_mask = torch.where(
                        paired_rows,
                        paired_valid.to(pixel_supervision_mask.dtype),
                        pixel_supervision_mask,
                    )
                ### JEPA block masks (train only): extra patch-aligned holes on
                # clean context, graded by the token loss against the teacher.
                block_cfg = self.config.get("JEPA_BLOCK_MASKS", {}) or {}
                if is_training and block_cfg.get("ENABLED", False):
                    pixel_inpaint_mask = pixel_inpaint_mask.bool() | jepa_block_mask(
                        pixel_inpaint_mask.shape[0],
                        pixel_inpaint_mask.shape[-2],
                        pixel_inpaint_mask.shape[-1],
                        self._unwrap_model().patch_size,
                        prob=float(block_cfg.get("PROB", 0.5)),
                        num_blocks=block_cfg.get("NUM_BLOCKS", [1, 4]),
                        block_scale=block_cfg.get("BLOCK_SCALE", [0.02, 0.08]),
                        aspect=block_cfg.get("ASPECT", [0.5, 2.0]),
                        device=pixel_inpaint_mask.device,
                    )
                patch_inpaint_mask, patch_supervision_mask = patch_masks(
                    pixel_inpaint_mask,
                    pixel_supervision_mask,
                    patch_size=self._unwrap_model().patch_size,
                )

                # Token inpainter ground truth: run with unwrapped model under no_grad so that
                # only one forward per step goes through DDP and participates in loss. Otherwise
                # DDP sees a forward that does not use all parameters (just_extract_tokens=True
                # uses only the encoder) and raises "Expected to have finished reduction...".
                diffuse_img = sample["diffuse"].to(self.device, non_blocking=True)
                amp_ctx = (
                    torch.autocast(device_type="cuda", dtype=self.amp_dtype)
                    if self.use_amp
                    else nullcontext()
                )
                with torch.no_grad(), amp_ctx:
                    raw_model = self._unwrap_model()
                    diffuse_teacher_tokens = raw_model(
                        diffuse_img, just_extract_tokens=True
                    )
                diffuse_teacher_tokens = engine_helpers.cast_floating_outputs(
                    diffuse_teacher_tokens
                )

                ### DATASET HIGHLIGHTS: real highlights already in the photo.
                # The detector, trained on physically rendered synthetic lobes,
                # reads the CLEAN image (teacher tokens are already computed).
                # Where it fires, the photo's own pixels are not a diffuse
                # target: those pixels leave every supervised loss and, when
                # compact, become repair holes with only a ring-relative
                # brightness bound (the fill must not be brighter than its
                # surroundings, so "white" is never taught).
                dataset_hole = None
                ds_cfg = self.config.get("DATASET_HIGHLIGHT_PSEUDO", {}) or {}
                if ds_cfg.get("ENABLED", False):
                    dataset_hole, ds_unsupervised = self._pseudo_dataset_highlights(
                        diffuse_teacher_tokens, clean_rgb, ds_cfg, paired_rows
                    )
                    pixel_supervision_mask = pixel_supervision_mask * (
                        ~ds_unsupervised
                    ).to(pixel_supervision_mask.dtype)
                    pixel_inpaint_mask = pixel_inpaint_mask | dataset_hole
                    patch_inpaint_mask, patch_supervision_mask = patch_masks(
                        pixel_inpaint_mask,
                        pixel_supervision_mask,
                        patch_size=self._unwrap_model().patch_size,
                    )

                ### REAL HIGHLIGHTS: the photo's own speculars (utilities/
                # real_highlights.py) become detector positives and repair
                # holes graded without a target; bright pixels the labels are
                # unsure about leave every "keep the photo" loss.
                real_highlight = None
                rh_cfg = self.config.get("REAL_HIGHLIGHTS", {}) or {}
                if rh_cfg.get("ENABLED", False) and (is_training or rh_cfg.get("IN_VALIDATION", False)):
                    real_highlight, real_unsure = real_highlight_labels(
                        clean_rgb,
                        sample["surgical"].to(self.device).bool().view(-1)
                        if "surgical" in sample
                        else None,
                        rh_cfg,
                        gloss=highlight_result.get("gloss_prior"),
                    )
                    if paired_rows is not None:
                        real_highlight = real_highlight & ~paired_rows
                        real_unsure = real_unsure & ~paired_rows
                    # A rendered highlight on top keeps the pixel a positive.
                    highlight_target = torch.maximum(
                        highlight_target, real_highlight.to(highlight_target.dtype)
                    )
                    margin = int(rh_cfg.get("SUPERVISION_MARGIN", 6))
                    untrusted = real_unsure | (
                        F.max_pool2d(real_highlight.float(), 2 * margin + 1, 1, margin) > 0
                    )
                    pixel_supervision_mask = pixel_supervision_mask * (
                        ~untrusted
                    ).to(pixel_supervision_mask.dtype)
                    if rh_cfg.get("HOLES", True):
                        pixel_inpaint_mask = pixel_inpaint_mask | real_highlight
                        dataset_hole = (
                            real_highlight
                            if dataset_hole is None
                            else dataset_hole | real_highlight
                        )
                    patch_inpaint_mask, patch_supervision_mask = patch_masks(
                        pixel_inpaint_mask,
                        pixel_supervision_mask,
                        patch_size=self._unwrap_model().patch_size,
                    )

                ### TEACHER LABELS: everyday photos' own highlights from an
                # off-the-shelf intrinsic decomposition (Marigold residual,
                # precomputed: scripts/precompute_teacher_maps.py). Bright
                # pixels the teacher scores high become soft detector
                # positives; anything it scores at all leaves the "keep the
                # photo" losses (unsure), so dim real highlights are no longer
                # taught as clean. Training only; not surgical or paired rows.
                teacher_positive = None
                teacher_radiance_floor = None
                teacher_fractions = {}
                teacher_cfg = self.config.get("TEACHER_LABELS", {}) or {}
                if (
                    is_training
                    and teacher_cfg.get("ENABLED", False)
                    and "teacher_highlight" in sample
                ):
                    rows = sample["teacher_valid"].to(self.device).bool().view(-1, 1, 1, 1)
                    if "surgical" in sample:
                        rows = rows & ~sample["surgical"].to(self.device).bool().view(-1, 1, 1, 1)
                    if paired_rows is not None:
                        rows = rows & ~paired_rows.bool()
                    score = sample["teacher_highlight"].to(self.device, non_blocking=True)
                    luma = (
                        clean_rgb * clean_rgb.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
                    ).sum(1, keepdim=True)
                    teacher_large = None
                    if teacher_cfg.get("RULE", "threshold") == "compact":
                        # Compact, locally contrasted positives; large bright
                        # regions (windows, sky, tables) stay supervised clean
                        # (utilities/teacher_labels.py).
                        labels = compact_teacher_labels(
                            score,
                            luma,
                            pos_threshold=float(teacher_cfg.get("POS_THRESHOLD", 0.25)),
                            pos_min_luma=float(teacher_cfg.get("POS_MIN_LUMA", 0.6)),
                            min_contrast=float(teacher_cfg.get("MIN_CONTRAST", 0.12)),
                            context_frac=float(teacher_cfg.get("CONTEXT_FRAC", 0.12)),
                            max_width_frac=float(teacher_cfg.get("MAX_WIDTH_FRAC", 0.06)),
                            unsure_threshold=float(teacher_cfg.get("UNSURE_THRESHOLD", 0.15)),
                            unsure_grow=int(teacher_cfg.get("UNSURE_GROW", 4)),
                            large_threshold=float(teacher_cfg.get("LARGE_THRESHOLD", 0.1)),
                        )
                        teacher_positive = labels["positive"] & rows
                        teacher_unsure = labels["unsure"] & rows
                        teacher_large = labels["large"] & rows
                    else:
                        teacher_positive = (
                            (score >= float(teacher_cfg.get("POS_THRESHOLD", 0.1)))
                            & (luma >= float(teacher_cfg.get("POS_MIN_LUMA", 0.75)))
                            & rows
                        )
                        grow = int(teacher_cfg.get("UNSURE_GROW", 4))
                        teacher_unsure = (
                            F.max_pool2d(
                                (score >= float(teacher_cfg.get("UNSURE_THRESHOLD", 0.1))).float(),
                                2 * grow + 1, 1, grow,
                            ) > 0
                        ) & rows
                    # Radiance lower bound at positives: FLOOR_SCALE of the
                    # linear light the teacher's sRGB excess implies.
                    floor_scale = float(teacher_cfg.get("RADIANCE_FLOOR_SCALE", 0.5))
                    peak = clean_rgb.amax(1, keepdim=True)
                    excess = (
                        srgb_to_linear(peak) - srgb_to_linear((peak - score).clamp_min(0))
                    ).clamp_min(0)
                    teacher_radiance_floor = floor_scale * excess * teacher_positive.float()
                    # Soft target: a teacher positive is less certain than a
                    # rendered or paired one, still well above the threshold.
                    highlight_target = torch.maximum(
                        highlight_target,
                        teacher_positive.to(highlight_target.dtype)
                        * float(teacher_cfg.get("POS_TARGET", 0.7)),
                    )
                    margin = int(teacher_cfg.get("SUPERVISION_MARGIN", 6))
                    untrusted = teacher_unsure | (
                        F.max_pool2d(teacher_positive.float(), 2 * margin + 1, 1, margin) > 0
                    )
                    pixel_supervision_mask = pixel_supervision_mask * (
                        ~untrusted
                    ).to(pixel_supervision_mask.dtype)
                    if teacher_large is not None:
                        # Like MATTE_BRIGHT_NEGATIVES: the photo is the clean
                        # target on large bright regions, so the radiance head
                        # learns to leave windows / sky / tables alone.
                        teacher_large = teacher_large & ~untrusted
                        pixel_supervision_mask = (
                            pixel_supervision_mask.bool() | teacher_large
                        ).to(pixel_supervision_mask.dtype)
                    if teacher_cfg.get("HOLES", False):
                        pixel_inpaint_mask = pixel_inpaint_mask | teacher_positive
                        dataset_hole = (
                            teacher_positive
                            if dataset_hole is None
                            else dataset_hole | teacher_positive
                        )
                    patch_inpaint_mask, patch_supervision_mask = patch_masks(
                        pixel_inpaint_mask,
                        pixel_supervision_mask,
                        patch_size=self._unwrap_model().patch_size,
                    )
                    teacher_fractions = {
                        "Masks/teacher_positive_fraction": float(teacher_positive.float().mean()),
                        "Masks/teacher_unsure_fraction": float(teacher_unsure.float().mean()),
                        "Masks/teacher_rows": float(rows.float().mean()),
                    }
                    if teacher_large is not None:
                        teacher_fractions["Masks/teacher_large_fraction"] = float(
                            teacher_large.float().mean()
                        )

                ### UNMIX targets: the linear radiance the renderer added, and
                # the region where the clean image differs at all from the
                # input (the full falloff, not only the thresholded hole).
                radiance_target = None
                repair_region = None
                unmix_cfg = self.config.MODEL.get("UNMIX", {}) or {}
                if unmix_cfg.get("ENABLED", False):
                    radiance_target = (
                        srgb_to_linear(highlighted_rgb) - srgb_to_linear(clean_rgb)
                    ).clamp(0, 1)
                    change = (highlighted_rgb - clean_rgb).abs().amax(1, keepdim=True)
                    region = inpaint_pixel_mask(
                        change,
                        float(unmix_cfg.get("REGION_THRESHOLD", 0.01)),
                        int(unmix_cfg.get("REGION_DILATION", 9)),
                    )
                    repair_region = region | pixel_inpaint_mask

                ### Constructing ground truth dict
                rgb_highlighted = highlighted_rgb

                if "specular" in sample:
                    specular = sample["specular"].to(self.device, non_blocking=True)
                else:
                    specular = None

                # Ground truth diffuse: original RGB (contains real highlights)
                diffuse = sample["diffuse"].to(self.device, non_blocking=True)

                gt_decomposition = {
                    "diffuse": diffuse,  # Contains real highlights, but masked during loss
                    "rgb_highlighted": rgb_highlighted,
                    "specular": specular,
                    "highlight": highlight_target,
                    "tokens_teacher": diffuse_teacher_tokens,
                }
                if radiance_target is not None:
                    gt_decomposition["radiance_target"] = radiance_target
                    gt_decomposition["repair_region"] = repair_region
                if dataset_hole is not None:
                    gt_decomposition["dataset_hole"] = dataset_hole
                if real_highlight is not None:
                    gt_decomposition["real_highlight"] = real_highlight
                if teacher_radiance_floor is not None:
                    gt_decomposition["teacher_radiance_floor"] = teacher_radiance_floor
                # The detector learns real and teacher positives although no
                # pixel target exists for them.
                for positive in (real_highlight, teacher_positive):
                    if positive is not None:
                        gt_decomposition["highlight_valid"] = (
                            gt_decomposition.get(
                                "highlight_valid", pixel_supervision_mask.bool()
                            )
                            | positive
                        )
                surgical_rows = (
                    sample["surgical"].to(self.device).bool().view(-1)
                    if "surgical" in sample
                    else None
                )
                del sample  # Clean up. All necessary data is already on GPU.

                # Log memory usage before forward pass if monitoring
                if self.memory_monitoring and batch_idx % 10 == 0:
                    self._log_memory_usage(f"Before forward pass - batch {batch_idx}")

                if self.ablation:
                    print("This is an ablation block")

                ### Forward pass
                model_input = {
                    "rgb": gt_decomposition["rgb_highlighted"],
                    "inpaint_mask_threshold": self.config.INPAINT_MASK_THRESHOLD,
                    "inpaint_mask_dilation": self.config.INPAINT_MASK_DILATION,
                    "inpaint_feed_raw_mask": self.config.get(
                        "INPAINT_FEED_RAW_MASK", False
                    ),
                    "inpaint_soft_composite": bool(
                        self.config.get("INPAINT_SOFT_COMPOSITE", False)
                    ),
                    "inpaint_composite_feather": int(
                        self.config.get("INPAINT_COMPOSITE_FEATHER", 0) or 0
                    ),
                }
                if is_training and self.config.get(
                    "TRAIN_INPAINT_MASK_OVERRIDE", False
                ):
                    # Already thresholded/dilated. Preserve the full repair hole;
                    # loss masks independently exclude unknown dataset targets.
                    model_input["inpaint_mask_override"] = pixel_inpaint_mask
                # if self._distribute == "dp":
                #     pred_decomposition = self.model(
                #         model_input["rgb"],
                #         model_input["inpaint_mask_override"],
                #         model_input["inpaint_mask_threshold"],
                #         model_input["inpaint_mask_dilation"],
                #     )
                # else:
                with amp_ctx:
                    pred_decomposition = self.model(model_input)
                # Losses and metrics are always computed in fp32.
                pred_decomposition = engine_helpers.cast_floating_outputs(
                    pred_decomposition
                )
                # Training uses a GT override for the inpainter. Measure the
                # actual highlight-head prediction independently in all phases.
                predicted_hole = inpaint_pixel_mask(
                    pred_decomposition["highlight"].detach(),
                    float(self.config.INPAINT_MASK_THRESHOLD),
                    int(self.config.INPAINT_MASK_DILATION),
                )
                predicted_patch, _ = patch_masks(
                    predicted_hole,
                    pixel_supervision_mask,
                    patch_size=self._unwrap_model().patch_size,
                )

                ### COMPUTE LOSS FUNCTION
                if (
                    is_training
                    and self.core_gan is not None
                    and self.core_gan_replace_loss
                ):
                    # Only the core generator trains, graded by CORE_GAN below.
                    losses = {"total": torch.zeros((), device=self.device)}
                else:
                    # The unmixing's own losses grade its composite: the core
                    # generator's fill is graded by CORE_GAN (no pixel loss).
                    loss_prediction = pred_decomposition
                    # FILL_MODE "lama": pre-core is the raw unmix with the
                    # white core; the generator's fill is the result to grade
                    # in validation. Training with CORE_GAN (REPLACE_LOSS off,
                    # e.g. detector + generator) grades the fill by CORE_GAN
                    # only, so no pixel loss blurs it.
                    lama_fill = getattr(self._unwrap_model(), "fill_mode", "tokens") == "lama"
                    gan_graded = is_training and self.core_gan is not None
                    if "diffuse_pre_core" in pred_decomposition and (
                        not lama_fill or gan_graded
                    ):
                        loss_prediction = dict(
                            pred_decomposition,
                            diffuse=pred_decomposition["diffuse_pre_core"],
                        )
                    losses = self.loss(
                        prediction=loss_prediction,
                        ground_truth=gt_decomposition,
                        pixel_supervision_mask=pixel_supervision_mask,
                        pixel_inpaint_mask=pixel_inpaint_mask,
                        patch_supervision_mask=patch_supervision_mask,
                        patch_inpaint_mask=patch_inpaint_mask,
                    )
                loss_value = losses["total"]
                core_crops = None
                if self.core_gan is not None and is_training:
                    core_crops = self.core_gan.batch(
                        pred_decomposition, gt_decomposition, pixel_supervision_mask
                    )
                    d_warmup = self._log_step < self.core_gan_d_warmup
                    if core_crops is not None:
                        core_losses = self.core_gan.generator_losses(core_crops)
                        losses.update(core_losses)
                        if d_warmup:
                            loss_value = loss_value + core_losses["CoreTotal"] * 0.0
                        elif self.core_gan_replace_loss:
                            loss_value = core_losses["CoreTotal"]
                        else:
                            loss_value = loss_value + core_losses["CoreTotal"]
                    elif self.core_gan_replace_loss:
                        # No core in this batch: nothing to grade, a zero step.
                        loss_value = sum(
                            p.sum() * 0.0
                            for p in self._unwrap_model().core_generator.parameters()
                            if p.requires_grad
                        )

                # Compositing the reconstructed image - for visualization purposes
                if "diffuse" in pred_decomposition:
                    pred_decomposition["rgb_highlighted"] = self.loss.reconstruct_image(
                        pred_decomposition
                    )
                # Adding the loss mask to the gt_decomposition to log it on wandb
                if phase == "Training":
                    gt_decomposition["supervision_mask"] = pixel_supervision_mask
                    gt_decomposition["masked_diffuse"] = (
                        diffuse * pixel_supervision_mask
                    )
                ### Backward pass
                backward_output = None
                if is_training:
                    try:
                        # Check if we should accumulate gradients
                        accumulate_gradients = (
                            batch_idx + 1
                        ) % self.gradient_accumulation_steps == 0

                        # Use the backward_pass method
                        backward_output = self.backward_pass(
                            loss_value,
                            accumulate_gradients=accumulate_gradients,
                            phase=phase,
                            submodules_to_monitor={
                                "highlight_decoder": getattr(
                                    self._unwrap_model().decoders,
                                    "highlight",
                                    None,
                                ),
                                "diffuse_decoder": getattr(
                                    self._unwrap_model().decoders,
                                    "diffuse",
                                    None,
                                ),
                                "specular_decoder": getattr(
                                    self._unwrap_model().decoders,
                                    "specular",
                                    None,
                                ),
                                "dinov3": self._unwrap_model().dinov3,
                                "token_inpaint": getattr(
                                    self._unwrap_model(),
                                    "token_inpaint",
                                    None,
                                ),
                            },
                        )

                    except Exception as e:
                        self.logger.error(
                            f"Error in backward pass: {e}", context=phase.upper()
                        )
                        continue

                core_d_stats = {}
                if core_crops is not None:
                    core_d_stats = self.core_gan.discriminator_step(core_crops)
                    core_d_stats["CoreCrops"] = float(len(core_crops["fake"]))

                # Track metrics
                epoch_losses.append(loss_value.item())
                self.step[f"{phase}_batch"] += 1

                # Update metrics dataframe
                metrics = {
                    "Loss": loss_value.item(),
                    "Masks/inpaint_pixel_fraction": pixel_inpaint_mask.float()
                    .mean()
                    .item(),
                    "Masks/inpaint_patch_fraction": patch_inpaint_mask.float()
                    .mean()
                    .item(),
                    "Masks/predicted_pixel_fraction": (
                        predicted_hole.float().mean().item()
                        if predicted_hole is not None
                        else float("nan")
                    ),
                    "Masks/predicted_patch_fraction": (
                        predicted_patch.float().mean().item()
                        if predicted_patch is not None
                        else float("nan")
                    ),
                    "Masks/predicted_precision": (
                        (predicted_hole & pixel_inpaint_mask).float().sum()
                        / predicted_hole.float().sum().clamp_min(1)
                    ).item(),
                    "Masks/predicted_recall": (
                        (predicted_hole & pixel_inpaint_mask).float().sum()
                        / pixel_inpaint_mask.float().sum().clamp_min(1)
                    ).item(),
                    "Masks/valid_teacher_patch_fraction": (
                        patch_inpaint_mask & patch_supervision_mask
                    )
                    .float()
                    .mean()
                    .item(),
                    "Masks/valid_teacher_pixel_fraction": (
                        pixel_inpaint_mask.float() * pixel_supervision_mask.float()
                    )
                    .mean()
                    .item(),
                    # Bright photo pixels on matte materials supervised as clean.
                    "Masks/matte_negative_fraction": float(matte_negative_fraction),
                    "Masks/dim_unsure_fraction": float(unsure_fraction),
                    **teacher_fractions,
                    "HyperParameters/LR": self.optimizer.param_groups[0]["lr"],
                    "HyperParameters/HighlightCurriculum": curriculum_progress(
                        self.config, self.step["epoch"]
                    ),
                    f"Step/{'val' if phase == 'Validation' else ''}batch": self.step[
                        f"{phase}_batch"
                    ],
                    f"Step/{'idx' if phase == 'Test' else 'epoch'}": self.step["epoch"],
                }
                metrics.update(core_d_stats)
                if phase == "Test" and test_idx is not None:
                    metrics["Step/test_idx"] = test_idx
                    metrics["Index"] = float(test_idx)

                # Add individual loss components if available
                if isinstance(losses, dict):
                    for loss_name, loss_val in losses.items():
                        if isinstance(loss_val, torch.Tensor) and loss_name != "total":
                            # Use the loss name directly (without "Loss_" prefix) for better display
                            metrics[loss_name] = loss_val.item()

                # Add gradient information if available
                if (
                    backward_output is not None
                    and backward_output.get("grad_norm") is not None
                ):
                    metrics["Gradients/MODEL_GradNorm"] = backward_output["grad_norm"]
                    metrics["Gradients/MODEL_WeightNorm"] = backward_output[
                        "weight_norm"
                    ]

                    # Add submodule gradient norms if available
                    if "submodule_norms" in backward_output:
                        for submodule_name, norms in backward_output[
                            "submodule_norms"
                        ].items():
                            metrics[f"Gradients/{submodule_name}_GradNorm"] = norms[
                                "grad_norm"
                            ]
                            metrics[f"Gradients/{submodule_name}_WeightNorm"] = norms[
                                "weight_norm"
                            ]

                # Compute evaluation metrics (vectorized over batch)
                eval_metrics = engine_helpers.compute_eval_metrics(
                    pred_decomposition,
                    gt_decomposition,
                    phase,
                    pixel_supervision_mask,
                    pixel_inpaint_mask,
                )
                metrics.update(eval_metrics)
                # Endoscopic rows on their own (Surgical/*): the domain the
                # everyday metrics would hide.
                if (
                    not is_training
                    and surgical_rows is not None
                    and bool(surgical_rows.any())
                ):
                    rows = surgical_rows

                    def _rows(d):
                        return {
                            k: v[rows]
                            for k, v in d.items()
                            if isinstance(v, torch.Tensor)
                            and v.dim() > 0
                            and v.shape[0] == rows.shape[0]
                        }

                    surgical_metrics = engine_helpers.compute_eval_metrics(
                        _rows(pred_decomposition),
                        _rows(gt_decomposition),
                        phase,
                        pixel_supervision_mask[rows]
                        if pixel_supervision_mask is not None
                        else None,
                        pixel_inpaint_mask[rows] if pixel_inpaint_mask is not None else None,
                    )
                    metrics.update({f"Surgical/{k}": v for k, v in surgical_metrics.items()})
                    self._log_surgical_panels(
                        phase, rows, model_input, gt_decomposition, pred_decomposition
                    )
                # The deployment case: the photo's own highlights, no synthetic
                # ones (RealHL/*, labels from utilities/real_highlights.py).
                if not is_training and rh_cfg.get("EVAL", rh_cfg.get("ENABLED", False)):
                    every = int(rh_cfg.get("EVAL_EVERY", 2) or 1)
                    if batch_idx % every == 0:
                        metrics.update(
                            self._real_highlight_metrics(
                                phase,
                                model_input,
                                gt_decomposition,
                                surgical_rows,
                                paired_rows,
                                highlight_result.get("gloss_prior"),
                                rh_cfg,
                            )
                        )

                # Update the metrics dataframe
                self.metrics[phase] = pd.concat(
                    [self.metrics[phase], pd.DataFrame(metrics, index=[0])],
                    ignore_index=True,
                )
                if self._is_main_process():
                    self.mlcp.log(
                        {
                            f"{phase}/{key}": value
                            for key, value in metrics.items()
                            if isinstance(value, (int, float, np.integer, np.floating))
                        },
                        step=step,
                    )

                # Image logging to wandb and MLCP - with aggressive cleanup after
                track_images = self.wandb or (
                    self._is_main_process() and self.mlcp.run is not None
                )
                if log_images_this_batch and track_images:
                    gt_data = {
                        "rgb": gt_decomposition["rgb_highlighted"].cpu(),
                    }
                    if "highlight" in gt_decomposition:
                        gt_data["highlight"] = gt_decomposition["highlight"].cpu()
                    if "rgb_highlighted" in gt_decomposition:
                        gt_data["rgb_highlighted"] = gt_decomposition[
                            "rgb_highlighted"
                        ].cpu()

                    image_size = self.config.MODEL.RGB_ENCODER.IMAGE_SIZE
                    engine_viz.prepare_decomposition_dicts_for_logging(
                        gt_decomposition,
                        pred_decomposition,
                        diffuse_teacher_tokens,
                        patch_inpaint_mask,
                        patch_supervision_mask,
                        pixel_supervision_mask,
                        diffuse,
                        image_size,
                    )

                    images = self.create_visualization_images(
                        gt_decomposition,
                        pred_decomposition,
                        gt_data,
                        as_single_panel=True,
                        also_save_individual_images=False,
                        batch_idx=batch_idx,
                        phase=phase,
                        test_idx=test_idx if phase == "Test" else None,
                        mobile_friendly=True,
                    )
                    if images:
                        images_logged = True

                # Console logging (rank 0 only when DDP)
                if (
                    self._is_main_process()
                    and batch_idx % self.config.get("LOG_INTERVAL", 10) == 0
                ):
                    extra_info = (
                        "W" if is_training and step < self.warmup_steps else None
                    )
                    self.console_log_metrics(
                        stage=phase,
                        epoch=self.step["epoch"],
                        batch_idx=batch_idx,
                        dataloader_len=len(dataloader),
                        extra_info=extra_info,
                    )

                # WandB logging the batch metrics (rank 0 only when DDP)
                if (
                    self._is_main_process()
                    and self.wandb
                    and batch_idx % self.logfreq_wandb == 0
                ):
                    # Use the self._prepare_metrics_for_wandb function to format metrics properly
                    wandb_metrics = self._prepare_metrics_for_wandb(metrics, phase)
                    # Add the batch number
                    if phase == "Training":
                        batch_str = "batch"
                    elif phase == "Validation":
                        batch_str = "valbatch"
                    elif phase == "Test":
                        batch_str = f"test_idx_{test_idx}"
                    wandb_metrics[f"Step/{batch_str}"] = self.step[f"{phase}_batch"]
                    if phase == "Test" and test_idx is not None:
                        wandb_metrics["Step/test_idx"] = test_idx
                        # Rewrite all Test metric keys to include test index as prefix
                        prefixed_metrics = {}
                        for key, value in wandb_metrics.items():
                            if isinstance(key, str) and key.startswith("Test/"):
                                rest = key[len("Test/") :]
                                new_key = f"Test/test_idx_{test_idx}/{rest}"
                                prefixed_metrics[new_key] = value
                            else:
                                prefixed_metrics[key] = value
                        wandb_metrics = prefixed_metrics
                    if not self._wandb_already_logged(wandb_metrics):
                        self.wandb.log(wandb_metrics)

                # Strategic memory cleanup - more aggressive for larger batches
                self._strategic_memory_cleanup(
                    phase, batch_idx, exclude_vars=["self", "dataloader"]
                )

                # Clean up variables that are no longer needed
                del gt_decomposition, pred_decomposition, losses, loss_value
                if backward_output is not None:
                    del backward_output

                # Force cleanup every few batches for maximum memory efficiency
                if batch_idx % self.memory_cleanup_frequency == 0:
                    torch.cuda.empty_cache()
                    gc.collect()

                if is_training:
                    stop_requested = self._apply_mlcp_controls()
                    if self._is_ddp:
                        stop_tensor = torch.tensor(
                            int(stop_requested), device=self.device, dtype=torch.int64
                        )
                        dist.broadcast(stop_tensor, src=0)
                        lr_tensor = torch.tensor(
                            [group["lr"] for group in self.optimizer.param_groups],
                            device=self.device,
                            dtype=torch.float64,
                        )
                        dist.broadcast(lr_tensor, src=0)
                        for group, value in zip(
                            self.optimizer.param_groups, lr_tensor.tolist()
                        ):
                            group["lr"] = value
                        stop_requested = bool(stop_tensor.item())
                    self._mlcp_stop_requested = stop_requested
                if is_training and self._is_main_process():
                    # Resume points: on SIGTERM/SIGINT, an MLCP stop, and every
                    # CHECKPOINT_EVERY_MINUTES (a SIGKILL loses at most that).
                    every = float(self.config.get("CHECKPOINT_EVERY_MINUTES", 0) or 0)
                    budget = float(self.config.get("MAX_RUN_MINUTES", 0) or 0)
                    if (
                        budget > 0
                        and time.time() - self._run_started >= budget * 60
                        and (batch_idx + 1) % self.gradient_accumulation_steps == 0
                    ):
                        if not self._stop_signal:
                            self.logger.info(
                                f"MAX_RUN_MINUTES ({budget:g}) reached: saving a resume point and stopping",
                                context="SAVE",
                            )
                        self._stop_signal = True
                    stop = self._stop_signal or getattr(self, "_mlcp_stop_requested", False)
                    due = (
                        every > 0
                        and time.time() - self._last_checkpoint_time >= every * 60
                        and (batch_idx + 1) % self.gradient_accumulation_steps == 0
                    )
                    if stop or (due and batch_idx + 1 < len(dataloader)):
                        self._save_resume_point(batch_idx + 1)
                if self._stop_signal:
                    self._mlcp_stop_requested = True
                if getattr(self, "_mlcp_stop_requested", False):
                    break

                # Emergency save checkpoint if time left in job is less than 2 minutes
                if self._is_main_process():
                    time_left = get_slurm_time_left_minutes()
                    if (time_left is not None) and (time_left < 2):
                        save_filename = (
                            f"emergency_chkpt_E{self.step['epoch'] + 1}B{batch_idx}.pt"
                        )
                        emergency_cehckpoint_exists = glob.glob(
                            os.path.join(
                                self.earlystopping.checkpointpath, "emergency_chkpt*"
                            )
                        )
                        if not emergency_cehckpoint_exists:
                            self.logger.info(
                                f"Less than 2 minutes left in job execution time. Emergency saving checkpoint at {save_filename}",
                                context="SAVE",
                            )
                            self.earlystopping.save_checkpoint(
                                val_loss=0.0,
                                model=self.model,
                                epoch=self.step["epoch"],
                                config=self.config,
                                filename_override=save_filename,
                            )

        # Stopped mid-epoch (signal / MLCP): the resume point is written and
        # the epoch is unfinished, so no epoch summary is logged.
        if is_training and getattr(self, "_mlcp_stop_requested", False):
            return None

        # End of the training phase: a resume point before validation, so a
        # kill during validation does not cost the epoch.
        if (
            is_training
            and self._is_main_process()
            and not getattr(self, "_mlcp_stop_requested", False)
            and float(self.config.get("CHECKPOINT_EVERY_MINUTES", 0) or 0) > 0
        ):
            self._save_resume_point(len(dataloader))

        # Compute average loss for epoch
        avg_loss = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0.0
        if self._is_ddp and phase in ("Training", "Validation"):
            # All-reduce so all ranks have the same avg_loss for early stopping / scheduler
            loss_sum = torch.tensor(
                [sum(epoch_losses), len(epoch_losses)],
                dtype=torch.float64,
                device=self.device,
            )
            dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
            total_loss, total_count = loss_sum[0].item(), loss_sum[1].item()
            avg_loss = total_loss / total_count if total_count > 0 else 0.0
        if self._is_main_process():
            self.logger.info(
                f"Epoch {self.step['epoch'] + 1} - Average Loss: {avg_loss:.6f}",
                context=phase.upper(),
            )
            self.mlcp.message(
                f"{phase} epoch {self.step['epoch'] + 1}: average loss={avg_loss:.6f}"
            )

        # Real paired benchmarks (SHIQ / PSD, evaluation only): epoch metrics only.
        paired = self._real_paired_metrics() if phase == "Validation" else {}

        # Epoch means to wandb and MLCP (rank 0 only when DDP)
        if self._is_main_process() and (self.wandb or self.mlcp.run is not None):
            # For Test phase, filter using the stable column 'Step/test_idx'.
            # For Training/Validation, filter using 'Step/epoch' as before.
            if phase == "Test" and test_idx is not None:
                df = self.metrics[phase]
                if "Step/test_idx" in df.columns:
                    selector = df["Step/test_idx"] == test_idx
                    df_mean = df[selector].mean(numeric_only=True)
                else:
                    # Fallback: no explicit test_idx column found; average all rows
                    df_mean = df.mean(numeric_only=True)
                epoch_label = f"test_idx_{test_idx}"
            else:
                df_mean = self.metrics[phase][
                    self.metrics[phase]["Step/epoch"] == self.step["epoch"]
                ].mean()
                epoch_label = "epoch"

            epoch_metrics = self._prepare_metrics_for_wandb(df_mean, phase)
            # Build final logging dict with strict Test prefixing convention
            final_epoch_metrics = {}
            if phase == "Test" and test_idx is not None:
                for key, value in epoch_metrics.items():
                    if key.startswith("Test/"):
                        rest = key[len("Test/") :]
                        new_key = f"Test/test_idx_{test_idx}/{rest}"
                        final_epoch_metrics[new_key] = value
                # Record step keys
                final_epoch_metrics[f"Step/test_idx_{test_idx}"] = test_idx
                final_epoch_metrics["Step/test_idx"] = test_idx
            else:
                # Training/Validation: keep standard epoch prefixing
                for key, value in epoch_metrics.items():
                    if key.startswith(phase + "/"):
                        final_epoch_metrics[
                            key.replace(phase, f"{phase}/{epoch_label}")
                        ] = value
                final_epoch_metrics.update(
                    {f"{phase}/{epoch_label}/{k}": v for k, v in paired.items()}
                )
                final_epoch_metrics[f"Step/{epoch_label}"] = self.step["epoch"]

            galleries = self._pop_wandb_galleries(phase)
            if self.wandb and not self._wandb_already_logged(final_epoch_metrics):
                self.wandb.log({**final_epoch_metrics, **galleries})
            # MLCP: one point per epoch (step = epoch index), next to epoch/Loss.
            self.mlcp.log(
                {
                    key: value
                    for key, value in final_epoch_metrics.items()
                    if not key.startswith("Step/")
                }
                | {f"{phase}/{epoch_label}/Loss": avg_loss},
                step=self.step["epoch"] if test_idx is None else test_idx,
            )

        return avg_loss

    def save_checkpoint(self, epoch, is_best=False, next_batch=None, path=None):
        """Save the full training state (utilities/train_state.py). Rank 0 only.

        Args:
            epoch: 0-based epoch index the state belongs to.
            next_batch: training batches of ``epoch`` already done; None when
                the epoch is complete (training and validation).
            path: target file; default ``checkpoint_epoch_{epoch + 1}.pt``.
        """
        if not self._is_main_process():
            return
        from utilities import train_state

        # Unwrap DataParallel and DDP so we save the real model state_dict
        m = getattr(self.model, "module", self.model)
        model_for_save = getattr(m, "module", m)
        checkpoint = {
            "resume_format": train_state.RESUME_FORMAT,
            "epoch": epoch,
            "next_batch": next_batch,
            "saved_at": time.time(),
            "model_state_dict": model_for_save.state_dict(),
            "model_class_name": model_for_save.__class__.__name__,
            "model_class_module": model_for_save.__class__.__module__,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
            "runname": getattr(self, "runname", None),
            "wandb_run_id": getattr(self.wandb, "id", None) if self.wandb else None,
            "wandb_step": getattr(self.wandb, "step", None) if self.wandb else None,
            "mlcp_run_id": self.mlcp.id,
            "step": dict(self.step),
            "metrics": {
                phase: df.copy()
                for phase, df in self.metrics.items()
                if phase in ("Training", "Validation")
            },
            "epoch_losses": list(getattr(self, "_epoch_losses", None) or [])
            if next_batch is not None
            else [],
            "in_optswitch_phase": getattr(self, "in_optswitch_phase", None),
            "rng": train_state.rng_state(),
        }

        # Add scheduler states if available (save what Engine actually uses)
        if hasattr(self, "LRscheduler") and self.LRscheduler is not None:
            try:
                checkpoint["LRscheduler_state_dict"] = self.LRscheduler.state_dict()
            except Exception as e:
                self.logger.warning(f"Could not save LRscheduler state: {e}")
        if hasattr(self, "LRschedulerPlateau") and self.LRschedulerPlateau is not None:
            try:
                checkpoint["LRschedulerPlateau_state_dict"] = (
                    self.LRschedulerPlateau.state_dict()
                )
            except Exception as e:
                self.logger.warning(f"Could not save LRschedulerPlateau state: {e}")

        # v2: EMA shadow weights (validation/test/best checkpoints use them)
        if getattr(self, "ema", None) is not None:
            checkpoint["ema_state_dict"] = self.ema.state_dict()

        # Core-GAN discriminator and its optimizer (not part of the model)
        if getattr(self, "core_gan", None) is not None:
            checkpoint["core_gan_state"] = {
                "discriminator": self.core_gan.discriminator.state_dict(),
                "optimizer": self.core_gan.optimizer.state_dict(),
            }

        # Early stopping: everything that decides "best" and patience
        if hasattr(self, "earlystopping") and self.earlystopping is not None:
            es = self.earlystopping
            checkpoint["earlystopping_state"] = {
                "val_loss_min": float(getattr(es, "val_loss_min", float("inf"))),
                "counter": getattr(es, "counter", 0),
                "patience": getattr(es, "patience", 0),
                "best_score": getattr(es, "best_score", None),
                "early_stop": getattr(es, "early_stop", False),
                "delta": getattr(es, "delta", 0),
            }

        checkpoint_path = path or os.path.join(
            self.MODELS_DIR, f"checkpoint_epoch_{epoch + 1}.pt"
        )
        train_state.atomic_save(checkpoint, checkpoint_path)
        self._last_checkpoint_time = time.time()
        if next_batch is not None:
            self.logger.info(
                f"Saved resume point: epoch {epoch + 1}, {next_batch} training batches done -> {checkpoint_path}",
                context="SAVE",
            )
        else:
            self._prune_epoch_checkpoints()

        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.MODELS_DIR, "best_model.pt")
            train_state.atomic_save(checkpoint, best_path)
            self.logger.info(f"Saved best model at epoch {epoch + 1}", context="SAVE")

    @torch.no_grad()
    def _real_highlight_metrics(
        self, phase, model_input, gt, surgical_rows, paired_rows, gloss, cfg
    ):
        """RealHL/{Surgical,Everyday}/*: the model on the clean frames.

        The clean validation frame still has its own highlights. Run the model
        on it and score detection and removal on the labelled ones (recall,
        removed share of their excess brightness, mean change elsewhere).
        Everyday frames with labels also go to images/Real_everyday panels.
        """
        rgb = gt["diffuse"][:, :3].float()
        b = rgb.shape[0]
        surgical = (
            surgical_rows.view(-1).bool()
            if surgical_rows is not None
            else torch.zeros(b, dtype=torch.bool, device=rgb.device)
        )
        keep = torch.ones(b, dtype=torch.bool, device=rgb.device)
        if paired_rows is not None:
            keep = keep & ~paired_rows.view(-1).bool()
        # Everyday labels are scored too, but only as candidates: there the
        # cues also catch white objects (see config/train_v2_r10.yaml).
        eval_cfg = dict(cfg, EVERYDAY=True, MIN_GLOSS=cfg.get("EVAL_MIN_GLOSS", 0.5))
        positive, _ = real_highlight_labels(rgb, surgical, eval_cfg, gloss=gloss)
        has = positive.flatten(1).any(1) & keep
        if not bool(has.any()):
            return {}
        real_input = dict(model_input)
        real_input["rgb"] = rgb
        real_input.pop("inpaint_mask_override", None)
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=self.amp_dtype)
            if self.use_amp
            else nullcontext()
        )
        with torch.no_grad(), amp_ctx:
            out = self.model(real_input)
        output = out["diffuse"][:, :3].float().clamp(0, 1)
        if output.shape[-2:] != rgb.shape[-2:]:
            output = F.interpolate(output, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        threshold = float(self.config.INPAINT_MASK_THRESHOLD)
        metrics = {}
        for name, rows in (("Surgical", has & surgical), ("EverydayCandidates", has & ~surgical)):
            if not bool(rows.any()):
                continue
            scores = real_highlight_scores(
                rgb[rows], output[rows], out["highlight"][rows], positive[rows], threshold
            )
            metrics.update({f"RealHL/{name}/{k}": float(v) for k, v in scores.items()})
        self._log_real_panels(phase, has & ~surgical, rgb, output, out, positive)
        return metrics

    def _real_paired_metrics(self):
        """RealPaired/<NAME>/<metric> on SHIQ / PSD test pairs, Real_<NAME> panels.

        Real photographs with a highlight-free ground truth, evaluation only
        (utilities/real_paired_eval.py): never in training or the validation
        loss. Runs on rank 0 with the weights being validated (EMA when on).
        """
        cfg = self.config.get("REAL_PAIRED_EVAL", {}) or {}
        if not cfg.get("ENABLED", False) or not self._is_main_process():
            return {}
        from utilities import real_paired_eval

        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=self.amp_dtype)
            if self.use_amp
            else nullcontext()
        )

        def forward(rgb):
            with amp_ctx:
                return self.model(self._inference_input(rgb))

        panels = int(cfg.get("PANELS", 6) or 0) if (self.wandb or self.mlcp.run is not None) else 0
        was_training = self.model.training
        self.model.eval()
        metrics = {}
        try:
            for name, dcfg in (cfg.get("DATASETS") or {}).items():
                pairs = real_paired_eval.list_pairs(name, dcfg.get("SPLIT", "test"))
                pairs = real_paired_eval.pick(pairs, int(dcfg.get("N", 200) or 0), int(cfg.get("SEED", 0)))
                if not pairs:
                    self.logger.warning(f"REAL_PAIRED_EVAL: no {name} pairs found", context="VALIDATION")
                    continue
                t0 = time.time()
                scores, shown = real_paired_eval.evaluate(
                    forward,
                    pairs,
                    float(self.config.INPAINT_MASK_THRESHOLD),
                    int(self.config.MODEL.RGB_ENCODER.IMAGE_SIZE),  # the decoders' fixed input size
                    self.device,
                    mask_threshold=float(dcfg.get("MASK_THRESHOLD", 0.1)),
                    panels=panels,
                )
                metrics.update({f"RealPaired/{name}/{k}": v for k, v in scores.items()})
                for k, panel in enumerate(shown):
                    self._add_image_safely(
                        {},
                        f"images/Real_{name}/{k:02d}",
                        panel,
                        f"{name} (real pair): input | output | ground truth | detector | highlight mask",
                        0,
                        "Validation",
                    )
                self.logger.info(
                    f"{name}: {len(pairs)} pairs in {time.time() - t0:.0f}s, "
                    + ", ".join(f"{k}={v:.3f}" for k, v in scores.items()),
                    context="VALIDATION",
                )
        finally:
            self.model.train(was_training)
        return metrics

    def _inference_input(self, rgb):
        """Model input for a plain RGB batch (detector decides the hole)."""
        return {
            "rgb": rgb,
            "inpaint_mask_threshold": self.config.INPAINT_MASK_THRESHOLD,
            "inpaint_mask_dilation": self.config.INPAINT_MASK_DILATION,
            "inpaint_feed_raw_mask": self.config.get("INPAINT_FEED_RAW_MASK", False),
            "inpaint_soft_composite": bool(self.config.get("INPAINT_SOFT_COMPOSITE", False)),
            "inpaint_composite_feather": int(self.config.get("INPAINT_COMPOSITE_FEATHER", 0) or 0),
        }

    def _log_real_panels(self, phase, rows, rgb, output, out, positive):
        """images/Real_everyday/{k}: photo | output | detector | labels (REAL_PANELS per epoch)."""
        limit = int(self.config.get("REAL_PANELS", 0) or 0)
        if not limit or not self._is_main_process() or phase != "Validation":
            return
        if not (self.wandb or self.mlcp.run is not None) or not bool(rows.any()):
            return
        if getattr(self, "_real_panel_epoch", None) != self.step["epoch"]:
            self._real_panel_epoch, self._real_panel_count = self.step["epoch"], 0
        if self._real_panel_count >= limit:
            return
        i = int(torch.nonzero(rows)[0])
        k = self._real_panel_count
        self._real_panel_count += 1

        def tile(t):
            x = t[i : i + 1].detach().float()
            if x.shape[-2:] != rgb.shape[-2:]:
                x = F.interpolate(x, size=rgb.shape[-2:], mode="bilinear")
            x = F.interpolate(x[:, :3], size=(448, 448), mode="area")[0].clamp(0, 1)
            return x.expand(3, -1, -1) if x.shape[0] == 1 else x

        self._add_image_safely(
            {},
            f"images/Real_everyday/{k:02d}",
            torch.cat([tile(rgb), tile(output), tile(out["highlight"]), tile(positive.float())], -1),
            "Real highlights (original photo): input | output | detector | real-highlight labels",
            0,
            phase,
        )

    def _log_surgical_panels(self, phase, rows, model_input, gt, pred):
        """Fixed endoscopic validation frames, SURGICAL_PANELS per epoch.

        Surgical_synthetic: input with rendered highlights | output | clean
        frame | inpaint weight. Surgical_real: the original frame with its own
        (real) highlights | the model's output on it | its inpaint weight; no
        target exists there, this is the use case.
        """
        limit = int(self.config.get("SURGICAL_PANELS", 0) or 0)
        if not limit or not self._is_main_process() or phase != "Validation":
            return
        if not (self.wandb or self.mlcp.run is not None):
            return
        if getattr(self, "_surgical_panel_epoch", None) != self.step["epoch"]:
            self._surgical_panel_epoch, self._surgical_panel_count = self.step["epoch"], 0
        if self._surgical_panel_count >= limit:
            return
        i = int(torch.nonzero(rows)[0])
        k = self._surgical_panel_count
        self._surgical_panel_count += 1

        def tile(t, row=i):
            x = t[row : row + 1].detach().float()
            if x.shape[-2:] != gt["diffuse"].shape[-2:]:
                x = F.interpolate(x, size=gt["diffuse"].shape[-2:], mode="bilinear")
            x = F.interpolate(x[:, :3], size=(448, 448), mode="area")[0].clamp(0, 1)
            return x.expand(3, -1, -1) if x.shape[0] == 1 else x

        synthetic = [tile(gt["rgb_highlighted"]), tile(pred["diffuse"]), tile(gt["diffuse"])]
        if "inpaint_weight" in pred:
            synthetic.append(tile(pred["inpaint_weight"]))
        self._add_image_safely(
            {},
            f"images/Surgical_synthetic/{k:02d}",
            torch.cat(synthetic, -1),
            "Rendered highlights: input | output | clean frame | inpaint weight",
            0,
            phase,
        )
        real_input = dict(model_input)
        real_input["rgb"] = gt["diffuse"][i : i + 1]
        real_input.pop("inpaint_mask_override", None)
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=self.amp_dtype)
            if self.use_amp
            else nullcontext()
        )
        with amp_ctx:
            real = self.model(real_input)
        real_tiles = [tile(gt["diffuse"]), tile(real["diffuse"], 0)]
        if "inpaint_weight" in real:
            real_tiles.append(tile(real["inpaint_weight"], 0))
        self._add_image_safely(
            {},
            f"images/Surgical_real/{k:02d}",
            torch.cat(real_tiles, -1),
            "Real highlights (original frame): input | output | inpaint weight",
            0,
            phase,
        )

    def _prune_epoch_checkpoints(self):
        """Keep the newest KEEP_EPOCH_CHECKPOINTS epoch files (0 = keep all)."""
        keep = int(self.config.get("KEEP_EPOCH_CHECKPOINTS", 0) or 0)
        if keep <= 0:
            return
        files = glob.glob(os.path.join(self.MODELS_DIR, "checkpoint_epoch_*.pt"))
        files.sort(key=lambda f: int(re.findall(r"checkpoint_epoch_(\d+)", f)[0]))
        for old in files[:-keep]:
            try:
                os.remove(old)
            except OSError:
                pass

    def _save_resume_point(self, next_batch):
        """Rolling mid-epoch checkpoint (models/last.pt) for the epoch in progress."""
        from utilities.train_state import LAST_CHECKPOINT

        self.save_checkpoint(
            self.step["epoch"],
            next_batch=next_batch,
            path=os.path.join(self.MODELS_DIR, LAST_CHECKPOINT),
        )

    @contextmanager
    def choose_if_grad(self, mode):
        """Conditionally use torch.no_grad based on the given mode."""
        with torch.no_grad() if mode in ["Validation", "Test"] else nullcontext():
            yield

    def create_visualization_images(
        self,
        gt_decomposition,
        pred_decomposition,
        sample,
        as_single_panel=True,
        batch_idx=0,
        phase: str = None,
        test_idx: Optional[int] = None,
        also_save_individual_images: bool = False,
        mobile_friendly: bool = False,
    ):
        """
        Creates visualization images for polarization-based reflection removal training.

        Args:
            gt_decomposition (dict): Ground truth decomposition (rgb, AoP, DoP, etc.)
            pred_decomposition (dict): Model output (specular, diffuse, recon, etc.)
            sample (dict): Original sample from dataset
            as_single_panel (bool): Whether to create a single comparison panel
            batch_idx (int): Batch index to visualize
            phase (str): Phase name (Training/Validation/Test)
            test_idx (Optional[int]): Test index for Test phase
            also_save_individual_images (bool): Also save key images separately

        Returns:
            dict: Dictionary of wandb.Image objects for visualization
        """

        def add_image_fn(viz_dict, key, tensor, caption, bi, ph, ti):
            if ph in ("Validation", "Test") and key.endswith(
                ("Comparison_panel", "Core_zoom")
            ):
                # One key per frozen eval image: each can be followed across epochs.
                key = f"{key}/{bi:03d}"
            self._add_image_safely(viz_dict, key, tensor, caption, bi, ph, ti)

        return engine_viz.create_visualization_images(
            gt_decomposition,
            pred_decomposition,
            sample,
            add_image_fn,
            as_single_panel=as_single_panel,
            batch_idx=batch_idx,
            phase=phase,
            test_idx=test_idx,
            also_save_individual_images=also_save_individual_images,
            mobile_friendly=mobile_friendly,
        )

    def reinstantiate_model_from_checkpoint(self, checkpoint_path=None):
        """
        Reinstantiate the model from checkpoint.
        """
        if checkpoint_path is None:
            # Try to load best model
            checkpoint_path = os.path.join(self.MODELS_DIR, "full_model_weights.pt")

        if not os.path.exists(checkpoint_path):
            self.logger.warning(
                f"Checkpoint not found at {checkpoint_path}", context="SAVE"
            )
            return

        try:
            if not os.path.exists(checkpoint_path):
                # Try swapping .pth <-> .pt if file not found
                if checkpoint_path.endswith(".pt"):
                    alt_checkpoint_path = checkpoint_path[:-3] + ".pth"
                elif checkpoint_path.endswith(".pth"):
                    alt_checkpoint_path = checkpoint_path[:-4] + ".pt"
                else:
                    alt_checkpoint_path = None

                if alt_checkpoint_path and os.path.exists(alt_checkpoint_path):
                    checkpoint_path = alt_checkpoint_path
                else:
                    return None

            checkpoint = torch.load(
                checkpoint_path, map_location=self.device, weights_only=False
            )
            state_dict = checkpoint["model_state_dict"]
            # Strip "module." prefix if checkpoint was saved with DataParallel
            state_dict = {
                k.replace("module.", "", 1) if k.startswith("module.") else k: v
                for k, v in state_dict.items()
            }
            # Load into unwrapped real model (DataParallel and/or DataParallelWrapper)
            load_target = getattr(
                getattr(self.model, "module", self.model),
                "module",
                getattr(self.model, "module", self.model),
            )
            load_target.load_state_dict(state_dict)
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            # Load schedulers if present (support both new and legacy keys)
            try:
                if (
                    "LRscheduler_state_dict" in checkpoint
                    and hasattr(self, "LRscheduler")
                    and self.LRscheduler is not None
                ):
                    self.LRscheduler.load_state_dict(
                        checkpoint["LRscheduler_state_dict"]
                    )
                if (
                    "LRschedulerPlateau_state_dict" in checkpoint
                    and hasattr(self, "LRschedulerPlateau")
                    and self.LRschedulerPlateau is not None
                ):
                    self.LRschedulerPlateau.load_state_dict(
                        checkpoint["LRschedulerPlateau_state_dict"]
                    )
                # Backward-compatibility: legacy single scheduler key
                if "scheduler_state_dict" in checkpoint:
                    loaded = False
                    if hasattr(self, "LRscheduler") and self.LRscheduler is not None:
                        try:
                            self.LRscheduler.load_state_dict(
                                checkpoint["scheduler_state_dict"]
                            )
                            loaded = True
                        except Exception:
                            pass
                    if (
                        not loaded
                        and hasattr(self, "LRschedulerPlateau")
                        and self.LRschedulerPlateau is not None
                    ):
                        try:
                            self.LRschedulerPlateau.load_state_dict(
                                checkpoint["scheduler_state_dict"]
                            )
                            loaded = True
                        except Exception:
                            pass
                    if not loaded:
                        self.logger.warning(
                            "Found legacy scheduler_state_dict but no compatible scheduler attribute to load into",
                            context="SAVE",
                        )
            except Exception as e:
                self.logger.warning(f"Could not load scheduler state(s): {e}")
            self.logger.info(
                f"Model reinstantiated from checkpoint: {checkpoint_path}",
                context="SAVE",
            )
        except Exception as e:
            self.logger.error(f"Error loading checkpoint: {e}", context="SAVE")

    @staticmethod
    def create_model_from_checkpoint(checkpoint_path, device=None):
        """
        Create a model instance from checkpoint information.

        Args:
            checkpoint_path (str): Path to the checkpoint file
            device (torch.device, optional): Device to load the model on

        Returns:
            dict with keys model, optimizer_state_dict, epoch, config, etc., or None if loading fails
        """
        return engine_helpers.create_model_from_checkpoint(checkpoint_path, device)

    def _reapply_config_lrs_on_resume(self):
        """Re-apply per-module learning rates from the CURRENT config after a resume has
        restored the optimizer + scheduler state.

        On --resume-run the engine restores ``optimizer.load_state_dict`` and the cosine /
        plateau scheduler states, which silently overrides any LR edits made in the YAML
        (``DECODER_LR``, ``TOKEN_INPAINTER_LR``, ``RGB_ENCODER_LR``, ``LR_SCHEDULER``). When
        the config flag ``REAPPLY_LRS_ON_RESUME`` is set, this overwrites the restored
        per-group LRs with the config values and rebuilds the schedulers from scratch, so the
        new LRs become the starting point of a fresh anneal over the remaining epochs.

        The optimizer param-group *structure* is never changed (components frozen via LR=0.0
        must stay frozen), so the preceding ``optimizer.load_state_dict`` still succeeds.
        """
        config = self.config

        # Resolve per-component config LRs exactly as initialize.optimizers does.
        encoder_lr = config.MODEL.RGB_ENCODER.RGB_ENCODER_LR
        token_lr = config.MODEL.TOKEN_INPAINTER.TOKEN_INPAINTER_LR
        decoders_config = config.MODEL.DECODERS
        decoder_lrs = {
            name: decoders_config[name].DECODER_LR for name in decoders_config.keys()
        }

        # Unwrap DataParallel / DDP / DataParallelWrapper so names match the real model.
        from utilities.model import DataParallelWrapper

        effective_model = self.model
        if isinstance(
            effective_model,
            (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel),
        ):
            effective_model = effective_model.module
        if isinstance(effective_model, DataParallelWrapper):
            effective_model = effective_model._modules.get("module", effective_model)

        # Map each parameter tensor (by id) to its config LR via the same bucketing as the
        # optimizer builder, so we can set the right LR on each (per-component) param group.
        id_to_lr = {}
        for name, p in effective_model.named_parameters():
            if name.startswith("dinov3."):
                id_to_lr[id(p)] = encoder_lr
            elif name.startswith("token_inpaint."):
                id_to_lr[id(p)] = token_lr
            elif name.startswith("decoders."):
                parts = name.split(".")
                if len(parts) >= 2:
                    id_to_lr[id(p)] = decoder_lrs.get(parts[1])

        # Overwrite each param group's lr AND initial_lr (so freshly-built schedulers adopt
        # the new value as base_lr; CosineAnnealingLR uses setdefault on initial_lr).
        new_group_lrs = []
        for group in self.optimizer.param_groups:
            group_lrs = {id_to_lr[id(p)] for p in group["params"] if id(p) in id_to_lr}
            group_lrs.discard(None)
            if len(group_lrs) == 1:
                lr = group_lrs.pop()
            elif group_lrs:
                lr = max(group_lrs)  # mixed group (unexpected) — pick the largest
            else:
                lr = group["lr"]  # unknown component — leave untouched
            group["lr"] = lr
            group["initial_lr"] = lr
            new_group_lrs.append(lr)

        # Rebuild schedulers from config: cosine base_lrs == the new LRs and the anneal
        # restarts from the top over config.EPOCHS, discarding the restored scheduler states.
        sched = initialize.schedulers(self.optimizer, config, self.training_dl)
        self.LRscheduler = sched["LRscheduler"]
        self.LRschedulerPlateau = sched["LRschedulerPlateau"]

        self.logger.info(
            "Re-applied config LRs on resume (REAPPLY_LRS_ON_RESUME=True): "
            + ", ".join(f"{lr:.2e}" for lr in new_group_lrs)
            + " — schedulers rebuilt from config.",
            context="RESUME",
        )
        return True

    def resume_from_run(self, run_identifier: str, checkpoint=None) -> bool:
        """
        Resume training from an existing run, seamlessly (utilities/train_state.py).

        Args:
            run_identifier (str): Run name or run ID to resume from
            checkpoint: (path, data) already selected and loaded by main.py;
                default: the most advanced readable checkpoint of the run.

        Returns:
            bool: True if resume was successful, False otherwise
        """
        from utilities import train_state
        from utilities.run_resume import get_resume_info

        self.logger.markup = False
        resume_info = get_resume_info(run_identifier, self.RUNS_DIR)
        if resume_info is None:
            self.logger.error(f"Failed to get resume info for run: {run_identifier}")
            return False

        # Set up directories using the existing run information
        self._setup_resume_directories(resume_info)

        if checkpoint is None:
            checkpoint = train_state.select_checkpoint(
                resume_info["models_dir"], log=self.logger.warning
            )
        checkpoint_path, checkpoint_data = checkpoint
        self.logger.info(f"Resuming from {checkpoint_path}", context="RESUME")

        # Load model state into unwrapped real model (DataParallel and/or DataParallelWrapper)
        try:
            state_dict = checkpoint_data["model_state_dict"]
            state_dict = {
                k.replace("module.", "", 1) if k.startswith("module.") else k: v
                for k, v in state_dict.items()
            }
            load_target = getattr(
                getattr(self.model, "module", self.model),
                "module",
                getattr(self.model, "module", self.model),
            )
            load_target.load_state_dict(state_dict)
            self.logger.info("Loaded model state from checkpoint", context="RESUME")
        except Exception as e:
            self.logger.error(f"Failed to load model state: {e}")
            return False

        # Load optimizer state
        try:
            self.optimizer.load_state_dict(checkpoint_data["optimizer_state_dict"])
            self.logger.info("Loaded optimizer state from checkpoint", context="RESUME")
        except Exception as e:
            self.logger.error(f"Failed to load optimizer state: {e}")
            return False

        # Load scheduler states if available (support both new and legacy keys)
        try:
            if (
                "LRscheduler_state_dict" in checkpoint_data
                and getattr(self, "LRscheduler", None) is not None
            ):
                self.LRscheduler.load_state_dict(
                    checkpoint_data["LRscheduler_state_dict"]
                )
            if (
                "LRschedulerPlateau_state_dict" in checkpoint_data
                and getattr(self, "LRschedulerPlateau", None) is not None
            ):
                self.LRschedulerPlateau.load_state_dict(
                    checkpoint_data["LRschedulerPlateau_state_dict"]
                )
            if "scheduler_state_dict" in checkpoint_data:  # legacy single key
                for sched in (
                    getattr(self, "LRscheduler", None),
                    getattr(self, "LRschedulerPlateau", None),
                ):
                    if sched is None:
                        continue
                    try:
                        sched.load_state_dict(checkpoint_data["scheduler_state_dict"])
                        break
                    except Exception:
                        pass
            self.logger.info("Loaded scheduler states", context="RESUME")
        except Exception as e:
            self.logger.error(f"Failed to load scheduler state(s): {e}")
            return False

        # Optionally re-apply config LRs over the just-restored optimizer/scheduler state so
        # YAML LR edits take effect on resume (opt-in via REAPPLY_LRS_ON_RESUME).
        if self.config.get("REAPPLY_LRS_ON_RESUME", False):
            try:
                self._reapply_config_lrs_on_resume()
            except Exception as e:
                self.logger.warning(
                    f"Failed to re-apply config LRs on resume: {e}", context="RESUME"
                )

        # EMA: the shadow continues (validation / best / test use it).
        if self.ema is not None:
            if "ema_state_dict" in checkpoint_data:
                self.ema.load_state_dict(checkpoint_data["ema_state_dict"])
                self.logger.info(
                    f"Restored EMA ({self.ema.updates} updates)", context="RESUME"
                )
            else:
                # Legacy checkpoint: restart the average from the loaded weights.
                base = load_target
                with torch.no_grad():
                    for name, p in base.named_parameters():
                        if name in self.ema.shadow:
                            self.ema.shadow[name].copy_(p.detach())
                self.logger.warning(
                    "Checkpoint has no EMA state: EMA restarted from the loaded weights",
                    context="RESUME",
                )

        # Core-GAN discriminator and its optimizer.
        if getattr(self, "core_gan", None) is not None:
            gan_state = checkpoint_data.get("core_gan_state")
            if gan_state is None:
                self.logger.warning(
                    "Checkpoint has no core-GAN state: the discriminator restarts",
                    context="RESUME",
                )
            else:
                self.core_gan.discriminator.load_state_dict(gan_state["discriminator"])
                self.core_gan.optimizer.load_state_dict(gan_state["optimizer"])
                self.logger.info("Restored core-GAN discriminator", context="RESUME")

        # Early stopping: best score, patience counter.
        es_state = checkpoint_data.get("earlystopping_state")
        if es_state and getattr(self, "earlystopping", None) is not None:
            for key in ("val_loss_min", "counter", "patience", "best_score", "early_stop", "delta"):
                if key in es_state:
                    setattr(self.earlystopping, key, es_state[key])
            if es_state.get("best_score") is None and np.isfinite(
                float(es_state.get("val_loss_min", np.inf))
            ):
                # Legacy checkpoints lack best_score; it is -val_loss_min.
                self.earlystopping.best_score = -float(es_state["val_loss_min"])
            self.logger.info("Restored early stopping state", context="RESUME")

        # Metric history (CSV files and epoch means continue).
        for phase, df in (checkpoint_data.get("metrics") or {}).items():
            self.metrics[phase] = df
        if checkpoint_data.get("in_optswitch_phase") is not None:
            self.in_optswitch_phase = checkpoint_data["in_optswitch_phase"]

        # Position: next epoch / batch; EPOCHS is the total schedule length.
        self.start_epoch, self._resume_batch = train_state.resume_position(checkpoint_data)
        self._resume_epoch_losses = list(checkpoint_data.get("epoch_losses") or [])
        saved_step = checkpoint_data.get("step")
        if saved_step:
            self.step.update(saved_step)
        self.step["epoch"] = self.start_epoch
        self.epochs = int(self.config["EPOCHS"])
        self.logger.info(
            f"Resuming at epoch {self.start_epoch + 1}/{self.epochs}, "
            f"training batch {self._resume_batch}",
            context="RESUME",
        )
        marks = getattr(self, "wandb_replay_marks", None) or {}
        if marks.get("Step/batch", 0) > self.step.get("Training_batch", 0):
            self.logger.info(
                f"W&B already has training steps up to {marks['Step/batch']} "
                f"(checkpoint: {self.step.get('Training_batch', 0)}); the "
                "replayed steps are not logged again",
                context="RESUME",
            )

        # Trackers: drop what was logged after this checkpoint (it is replayed).
        if self._is_main_process():
            try:
                n = train_state.rewind_mlcp(self.mlcp.run, checkpoint_data.get("saved_at"))
                if n:
                    self.logger.info(f"MLCP: removed {n} rows logged after the checkpoint", context="RESUME")
            except Exception as e:
                self.logger.warning(f"MLCP rewind failed: {e}", context="RESUME")
            if self.wandb is not None:
                self.wandb.summary["resumed_from"] = os.path.basename(checkpoint_path)

        # Update wandb run ID if available and re-initialize wandb only if needed.
        if "wandb_run_id" in checkpoint_data and checkpoint_data["wandb_run_id"]:
            target_run_id = checkpoint_data["wandb_run_id"]
            current_run_id = (
                getattr(self.wandb, "id", None)
                if getattr(self, "wandb", None)
                else None
            )
            if target_run_id != current_run_id and not self.config.get("NO_WANDB", False):
                self.resume_wandb_run_id = target_run_id
                self._reinitialize_wandb()

        # RNG last, so nothing above consumes it.
        if "rng" in checkpoint_data:
            train_state.set_rng_state(checkpoint_data["rng"])
            self.logger.info("Restored RNG states", context="RESUME")
        return True

    def _setup_resume_directories(self, resume_info):
        """Set up directories using existing run information"""
        # Extract run name from the run directory path
        run_dir = resume_info["run_dir"]
        runname = os.path.basename(run_dir)

        # Set up directory structure using existing run
        self.runname = runname
        self.RUN_DIR = run_dir
        self.MODELS_DIR = resume_info["models_dir"]
        self.TEST_DIR = os.path.join(run_dir, "tests")
        self.paths_file = os.path.join(run_dir, "loadeddata.csv")

        # Create test directory if it doesn't exist
        os.makedirs(self.TEST_DIR, exist_ok=True)

        # Initialize early stopping with the existing run name
        from utilities import engine_initializers as initialize

        earlystopping_result = initialize.earlystopping(
            self.earlystopping_patience,
            self.MODELS_DIR,
            self.runname,
        )

        # Set early stopping attributes
        for key, value in earlystopping_result.items():
            setattr(self, key, value)

        # Update config with the run name
        self.config["name"] = self.runname

        self.logger.info(
            f"Set up resume directories for run: {self.runname}", context="RESUME"
        )
        self.logger.info(f"Run directory: {self.RUN_DIR}", context="RESUME")

    def _reinitialize_wandb(self):
        """Re-initialize wandb with the correct run ID for resuming"""
        if self.wandb is not None:
            # Finish the current wandb run
            self.wandb.finish()

        # Re-initialize wandb with the resume run ID
        from utilities import engine_initializers as initialize

        wandb_result = initialize.wandb(
            self.config,
            self.model,
            self.config.get("NOTES", ""),
            False,  # no_wandb
            self.resume_wandb_run_id,
        )

        # Update the wandb reference
        self.wandb = wandb_result.get("wandb")
        self.wandb_replay_marks = wandb_result.get("wandb_replay_marks", {})
        self.logger.info(
            f"Re-initialized wandb with run ID: {self.resume_wandb_run_id}",
            context="RESUME",
        )

    def _wandb_already_logged(self, payload=None, phase=None):
        """True for W&B rows the resumed run logged before a crash.

        W&B rewind is not available on this account, so after resuming from a
        checkpoint older than the run's last logged step the replayed steps are
        not logged again: the run keeps one point per step and no seam.
        """
        marks = getattr(self, "wandb_replay_marks", None)
        if not marks:
            return False
        if payload is not None:
            for key in ("Step/batch", "Step/valbatch"):
                if key in payload and key in marks:
                    return payload[key] <= marks[key]
            # Epoch summaries: training and validation share the epoch index,
            # so only an earlier epoch counts as already logged.
            if "Step/epoch" in payload and "Step/epoch" in marks:
                return payload["Step/epoch"] < marks["Step/epoch"]
            return False
        key = {"Training": "Step/batch", "Validation": "Step/valbatch"}.get(phase)
        if key in marks:
            return self.step.get(f"{phase}_batch", 0) <= marks[key]
        return False

    def _log_memory_usage(self, context: str = ""):
        """Log current GPU memory usage for monitoring."""
        engine_memory.log_memory_usage(self.logger, context, self.memory_monitoring)

    def _aggressive_memory_cleanup(self, exclude_vars: list = None):
        """Perform aggressive memory cleanup using the gpuClean utility."""
        engine_memory.aggressive_memory_cleanup(
            self.logger,
            self.aggressive_cleanup,
            self.memory_monitoring,
            exclude_vars,
        )

    def _strategic_memory_cleanup(
        self, phase: str, batch_idx: int, exclude_vars: list = None
    ):
        """Perform strategic memory cleanup based on phase and batch index."""
        engine_memory.strategic_memory_cleanup(
            phase,
            batch_idx,
            self.memory_cleanup_frequency,
            self.logger,
            self.aggressive_cleanup,
            self.memory_monitoring,
            exclude_vars,
        )

    def _cleanup_tensor_dict(self, tensor_dict: dict, keys_to_keep: list = None):
        """Clean up a dictionary of tensors, optionally keeping specified keys."""
        engine_helpers.cleanup_tensor_dict(tensor_dict, keys_to_keep)

    def _prepare_metrics_for_wandb(self, metrics, phase):
        """Format metrics with phase prefix for wandb."""
        return engine_helpers.prepare_metrics_for_wandb(metrics, phase)

    def _to_cpu_image(self, tensor, batch_idx=0):
        """Convert tensor to PIL Image with memory optimization."""
        return engine_helpers.to_cpu_image(tensor, batch_idx)

    def _add_image_safely(
        self,
        viz_dict,
        key,
        tensor,
        caption,
        batch_idx=0,
        phase: str = None,
        test_idx: Optional[int] = None,
    ):
        """Add image to viz dict and log to wandb and MLCP."""
        if (
            any(k in key for k in ("Comparison_panel", "Core_zoom", "Surgical_", "Real_"))
            and self._is_main_process()
        ):
            log_key = key
            if isinstance(phase, str) and not key.startswith(
                ("Training/", "Validation/", "Test/")
            ):
                if phase == "Test" and test_idx is not None:
                    log_key = f"Test/test_idx_{test_idx}/{key}"
                else:
                    log_key = f"{phase}/{key}"
            self.mlcp.log_image(
                log_key,
                tensor,
                step=getattr(self, "_log_step", None),
                caption=caption,
            )
        gallery = self._wandb_gallery_key(key, phase, test_idx)
        if self.wandb and gallery is not None and tensor is not None:
            # Logged once at the end of the epoch, all frames under one key:
            # one W&B panel per group, scrolled across epochs with its slider.
            index = key.rsplit("/", 1)[1]
            image = wandb.Image(
                engine_helpers.to_cpu_image(tensor, batch_idx), caption=f"{index}: {caption}"
            )
            self._wandb_galleries.setdefault(gallery, []).append((index, image))
        elif self.wandb and not self._wandb_already_logged(phase=phase):
            engine_helpers.add_image_safely(
                viz_dict,
                key,
                tensor,
                caption,
                batch_idx,
                phase,
                test_idx,
                self.metrics["Test"] if "Test" in self.metrics else None,
            )

    # Validation/Test panels logged one key per frozen frame (``<group>/<index>``).
    WANDB_GALLERIES = (
        "Comparison_panel",
        "Core_zoom",
        "Surgical_synthetic",
        "Surgical_real",
        "Real_everyday",
        "Real_SHIQ",
        "Real_PSD",
    )

    def _wandb_gallery_key(self, key, phase, test_idx=None):
        """W&B key that gathers ``images/<group>/<index>`` panels, or None."""
        match = re.fullmatch(r"images/(\w+)/\d+", key)
        if phase not in ("Validation", "Test") or not match or match[1] not in self.WANDB_GALLERIES:
            return None
        if not hasattr(self, "_wandb_galleries"):
            self._wandb_galleries = {}
        group = key.rsplit("/", 1)[0]
        if phase == "Test" and test_idx is not None:
            return f"Test/test_idx_{test_idx}/{group}"
        return f"{phase}/{group}"

    def _pop_wandb_galleries(self, phase):
        """{key: [images in index order]} gathered during ``phase``; clears them."""
        galleries = getattr(self, "_wandb_galleries", {})
        mine = [k for k in galleries if k.startswith(f"{phase}/")]
        return {k: [img for _, img in sorted(galleries.pop(k), key=lambda t: t[0])] for k in mine}

    def _load_and_increment_test_index(self) -> int:
        """Load current test index from RUN_DIR and increment it for next test.
        Returns the current index to be used for this test.
        When DDP, only rank 0 reads/writes the file.
        """
        if self._is_ddp and not self._is_main_process():
            return 0
        idx_path = os.path.join(self.RUN_DIR, "test_index.txt")
        current = 0
        try:
            if os.path.exists(idx_path):
                with open(idx_path, "r") as f:
                    content = f.read().strip()
                    if content != "":
                        current = int(content)
        except Exception:
            current = 0
        # Increment and persist for the next test
        try:
            with open(idx_path, "w") as f:
                f.write(str(current + 1))
        except Exception:
            pass
        return current

    # except Exception as e:
    #     self.logger.warning(f"Failed to create {key} visualization: {e}")
