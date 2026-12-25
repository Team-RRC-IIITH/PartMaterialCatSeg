# -*- coding: utf-8 -*-
# Copyright (c) Facebook, Inc. and its affiliates.
"""Project-specific config keys, added on top of Detectron2's default config.

Detectron2's ``get_cfg()`` only knows Detectron2's own keys. ``train_net.setup()`` calls
``add_mask_former_config(cfg)`` (via ``baselines.add_mask_former_config``) to declare every extra key the
models, mappers and evaluators read, with its default value. A YAML config can then override them.

Two groups:
  * ``add_mask_former_default_config``: keys inherited from MaskFormer, the code base CAT-Seg grew out of.
    Most are legacy and are read by no live model; the comments below say which ones still matter.
  * ``add_our_config``: CAT-Seg / PartCATSeg keys (CLIP, cost aggregator sizes, prompts) and this repo's
    additions (extra part metrics, the C-RADIOv4 backbone, dual cost volume, SCRA).

Note: ``train_net.setup()`` also calls ``cfg.set_new_allowed(True)``, so a YAML file may add keys that are
declared nowhere here (e.g. ``SOLVER.ACCUM_STEPS``, ``TEST.VAL_LOSS_PERIOD``). That also means a mistyped key
in a YAML file is silently accepted instead of raising an error.
"""
from detectron2.config import CfgNode as CN


def add_mask_former_default_config(cfg):
    """Declare the MaskFormer-era keys (data, solver, MaskFormer head, Swin backbone).

    Args:
        cfg (CfgNode): Detectron2 config, modified in place.
    """
    # data config
    # select the dataset mapper. train_net.Trainer.build_mapper accepts "obj_part_semantic" (Pascal/ADE/PACO),
    # "obj_part_material_semantic" (parts + DMS materials), "partimagenet", "partimagenet_material",
    # "partimagenet_ood". The default "mask_former_semantic" is not among them, so every config must set it.
    cfg.INPUT.DATASET_MAPPER_NAME = "mask_former_semantic"
    # Color augmentation (SSD-style colour jitter in the training mappers)
    cfg.INPUT.COLOR_AUG_SSD = False
    # We retry random cropping until no single category in semantic segmentation GT occupies more
    # than `SINGLE_CATEGORY_MAX_AREA` part of the crop.
    cfg.INPUT.CROP.SINGLE_CATEGORY_MAX_AREA = 1.0
    # Pad image and segmentation GT in dataset mapper.
    cfg.INPUT.SIZE_DIVISIBILITY = -1

    # solver config
    # weight decay on embedding (applied to torch.nn.Embedding params in train_net.Trainer.build_optimizer)
    cfg.SOLVER.WEIGHT_DECAY_EMBED = 0.0
    # optimizer: "ADAMW" or "SGD" (train_net.Trainer.build_optimizer raises on anything else)
    cfg.SOLVER.OPTIMIZER = "ADAMW"
    # LR factor for every parameter whose module name contains "backbone" (the guidance backbone:
    # DINOv2 / RADIO / Swin). CLIP is not under "backbone". The repo's base YAMLs set 0.01.
    cfg.SOLVER.BACKBONE_MULTIPLIER = 0.1

    # mask_former model config. Legacy: of the MASK_FORMER keys below, the CAT-Seg / PartCATSeg / HOPS
    # meta-architectures read only SIZE_DIVISIBILITY. The rest are read only by the old MaskFormer
    # transformer_predictor.py or by nothing.
    cfg.MODEL.MASK_FORMER = CN()

    # loss
    cfg.MODEL.MASK_FORMER.DEEP_SUPERVISION = True
    cfg.MODEL.MASK_FORMER.NO_OBJECT_WEIGHT = 0.1
    cfg.MODEL.MASK_FORMER.CLASS_WEIGHT = 1.0
    cfg.MODEL.MASK_FORMER.DICE_WEIGHT = 1.0
    cfg.MODEL.MASK_FORMER.MASK_WEIGHT = 20.0

    # transformer config
    cfg.MODEL.MASK_FORMER.NHEADS = 8
    cfg.MODEL.MASK_FORMER.DROPOUT = 0.1
    cfg.MODEL.MASK_FORMER.DIM_FEEDFORWARD = 2048
    cfg.MODEL.MASK_FORMER.ENC_LAYERS = 0
    cfg.MODEL.MASK_FORMER.DEC_LAYERS = 6
    cfg.MODEL.MASK_FORMER.PRE_NORM = False

    cfg.MODEL.MASK_FORMER.HIDDEN_DIM = 256
    cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES = 100

    cfg.MODEL.MASK_FORMER.TRANSFORMER_IN_FEATURE = "res5"
    cfg.MODEL.MASK_FORMER.ENFORCE_INPUT_PROJ = False

    # mask_former inference config
    cfg.MODEL.MASK_FORMER.TEST = CN()
    cfg.MODEL.MASK_FORMER.TEST.PANOPTIC_ON = False
    cfg.MODEL.MASK_FORMER.TEST.OBJECT_MASK_THRESHOLD = 0.0
    cfg.MODEL.MASK_FORMER.TEST.OVERLAP_THRESHOLD = 0.0
    cfg.MODEL.MASK_FORMER.TEST.SEM_SEG_POSTPROCESSING_BEFORE_INFERENCE = False

    # Sometimes `backbone.size_divisibility` is set to 0 for some backbone (e.g. ResNet)
    # you can use this config to override.
    # Read by the meta-architectures (catseg.py, partcatseg.py, hops.py, ...): images are padded to a multiple
    # of this before the forward pass, which is why predictions must be cropped back afterwards.
    cfg.MODEL.MASK_FORMER.SIZE_DIVISIBILITY = 32

    # pixel decoder config (legacy MaskFormer; MASK_DIM is only read by transformer_predictor.py,
    # TRANSFORMER_ENC_LAYERS and PIXEL_DECODER_NAME by nothing in baselines/)
    cfg.MODEL.SEM_SEG_HEAD.MASK_DIM = 256
    # adding transformer in pixel decoder
    cfg.MODEL.SEM_SEG_HEAD.TRANSFORMER_ENC_LAYERS = 0
    # pixel decoder
    cfg.MODEL.SEM_SEG_HEAD.PIXEL_DECODER_NAME = "BasePixelDecoder"
    # swin transformer backbone: read by backbone/swin.py's D2SwinTransformer, which the base YAMLs name as
    # MODEL.BACKBONE.NAME; the PartCATSeg zero-shot configs override that with DINOv2Backbone / RADIOBackbone
    cfg.MODEL.SWIN = CN()
    cfg.MODEL.SWIN.PRETRAIN_IMG_SIZE = 224
    cfg.MODEL.SWIN.PATCH_SIZE = 4
    cfg.MODEL.SWIN.EMBED_DIM = 96
    cfg.MODEL.SWIN.DEPTHS = [2, 2, 6, 2]
    cfg.MODEL.SWIN.NUM_HEADS = [3, 6, 12, 24]
    cfg.MODEL.SWIN.WINDOW_SIZE = 7
    cfg.MODEL.SWIN.MLP_RATIO = 4.0
    cfg.MODEL.SWIN.QKV_BIAS = True
    cfg.MODEL.SWIN.QK_SCALE = None
    cfg.MODEL.SWIN.DROP_RATE = 0.0
    cfg.MODEL.SWIN.ATTN_DROP_RATE = 0.0
    cfg.MODEL.SWIN.DROP_PATH_RATE = 0.3
    cfg.MODEL.SWIN.APE = False
    cfg.MODEL.SWIN.PATCH_NORM = True
    cfg.MODEL.SWIN.OUT_FEATURES = ["res2", "res3", "res4", "res5"]


def add_our_config(cfg):
    """Declare the CAT-Seg / PartCATSeg keys and this repo's additions (RADIO, dual cost, SCRA, metrics).

    Args:
        cfg (CfgNode): Detectron2 config, modified in place.
    """
    # Legacy (zero-shot pseudo-labelling era): no code in baselines/ or train_net.py reads these four or
    # PSEUDO_FLAG_NAME.
    cfg.ORACLE = False
    cfg.PSEUDO = False
    cfg.PSEUDO_WITH_PRIOR = True
    cfg.PSEUDO_REJECT_THRESHOLD = 0.0
    # Sliding-window inference: read by catseg.py (CATSeg only) and test_time_augmentation.py.
    # PartCATSeg does not read it. (SLIDING_WINDOW is set again further down, to the same value.)
    cfg.TEST.SLIDING_WINDOW = False
    cfg.TEST.SLIDING_TILE_SIZE = 224
    cfg.TEST.SLIDING_OVERLAP = 2 / 3.0
    cfg.PSEUDO_FLAG_NAME = "trainable_flag"
    # Test-loader batch size (baselines/data/build.py). Keep it 1: the meta-architectures' object-
    # conditioned inference reads only batched_inputs[0].
    cfg.SOLVER.TEST_IMS_PER_BATCH = 1
    # Few-shot subsampling of the training set, read only by build.dataset_sample_per_class(), which
    # nothing calls; SAMPLE_PER_NOVEL_CLASS is read nowhere. Effectively unused.
    cfg.DATASETS.SAMPLE_PER_CLASS = -1
    cfg.DATASETS.SAMPLE_PER_NOVEL_CLASS = -1
    cfg.DATASETS.SAMPLE_SEED = 0
    # whether to use dense crf (train_net.build_evaluator passes dense_crf_post_process to the evaluator)
    cfg.TEST.DENSE_CRF = False

    # Not read by any code in baselines/ or train_net.py.
    cfg.TEST.PER_IMAGE = False
    # extra part metrics on the oracle_obj protocol: boundary IoU between parts, mIoU by part-size tercile,
    # recall on small part segments (baselines/evaluation/part_extra_metrics.py).
    # When True, train_net.build_evaluator swaps PartCATSegEvaluator for PartExtraMetricsEvaluator.
    cfg.TEST.PART_EXTRA_METRICS = False
    # embedding head (legacy: not read by any code in baselines/)
    cfg.MODEL.SEM_SEG_HEAD.EMBEDDING_DIM = 512
    cfg.MODEL.SEM_SEG_HEAD.EMBED_HIDDEN_DIM = 1024
    cfg.MODEL.SEM_SEG_HEAD.EMBED_LAYERS = 2
    # clip_adapter (legacy, from the region-classification baselines; the only reference in the dataset
    # mappers is commented out, so none of the CLIP_ADAPTER keys affects these models)
    cfg.MODEL.CLIP_ADAPTER = CN()
    cfg.MODEL.CLIP_ADAPTER.PROMPT_LEARNER = "imagenet"
    # for predefined
    cfg.MODEL.CLIP_ADAPTER.PREDEFINED_PROMPT_TEMPLATES = [
        "a sculpture of a {}."]
    # for learnable prompt
    cfg.MODEL.CLIP_ADAPTER.PROMPT_DIM = 512
    cfg.MODEL.CLIP_ADAPTER.PROMPT_SHAPE = (16, 0)
    cfg.MODEL.CLIP_ADAPTER.PROMPT_CHECKPOINT = ""
    cfg.MODEL.CLIP_ADAPTER.CLIP_MODEL_NAME = "ViT-B/16"
    cfg.MODEL.CLIP_ADAPTER.MASK_FILL = "mean"
    cfg.MODEL.CLIP_ADAPTER.MASK_EXPAND_RATIO = 1.0
    cfg.MODEL.CLIP_ADAPTER.MASK_THR = 0.5
    cfg.MODEL.CLIP_ADAPTER.MASK_MATTING = False
    cfg.MODEL.CLIP_ADAPTER.REGION_RESIZED = True
    cfg.MODEL.CLIP_ADAPTER.CLIP_ENSEMBLE = True
    cfg.MODEL.CLIP_ADAPTER.CLIP_ENSEMBLE_WEIGHT = 0.8
    #
    cfg.MODEL.CLIP_ADAPTER.SEPERATE_ADAPTER = False
    cfg.MODEL.CLIP_ADAPTER.REGION_CLIP_ADAPTER = CN()
    cfg.MODEL.CLIP_ADAPTER.REGION_CLIP_ADAPTER.CLIP_MODEL_NAME = "ViT-B/16"
    cfg.MODEL.CLIP_ADAPTER.REGION_CLIP_ADAPTER.PROMPT_LEARNER = "predefined"
    # for predefined
    cfg.MODEL.CLIP_ADAPTER.REGION_CLIP_ADAPTER.PREDEFINED_PROMPT_TEMPLATES = [
        "a sculpture of a {}."
    ]
    # for learnable prompt
    cfg.MODEL.CLIP_ADAPTER.REGION_CLIP_ADAPTER.PROMPT_DIM = 512
    cfg.MODEL.CLIP_ADAPTER.REGION_CLIP_ADAPTER.PROMPT_SHAPE = (16, 0)
    cfg.MODEL.CLIP_ADAPTER.REGION_CLIP_ADAPTER.PROMPT_CHECKPOINT = ""

    # wandb
    # cfg.WANDB = CN()
    # cfg.WANDB.PROJECT = "zero_shot_seg"
    # cfg.WANDB.NAME = None

    # --- CAT-Seg cost-aggregation head: these are read by the predictors' from_config()
    # (modeling/transformer/*_predictor.py) and the heads (modeling/heads/*.py). ---
    # CLIP model: "ViT-B/16" (OpenAI weights via baselines/third_party/clip.py), or "ViT-H" / "ViT-G"
    # (open_clip; not usable in this env, see CLAUDE.md). Also sets the CLIP input size (384 for ViT-B/16).
    cfg.MODEL.SEM_SEG_HEAD.CLIP_PRETRAINED = "ViT-B/16"
    # Channels of the CLIP text embeddings, and what the aggregator projects them to.
    cfg.MODEL.SEM_SEG_HEAD.TEXT_GUIDANCE_DIM = 512
    cfg.MODEL.SEM_SEG_HEAD.TEXT_GUIDANCE_PROJ_DIM = 128
    # Channels of the guidance backbone's coarsest feature (res4) and its projection. Must equal the
    # backbone's width: RADIOBackbone raises unless it is 1280.
    cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM = 512
    cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_PROJ_DIM = 128

    # Upsampling decoder: output channels of its two stages, and the channels of the backbone features
    # fed into them as guidance (res3, res2) plus what those are projected to.
    cfg.MODEL.SEM_SEG_HEAD.DECODER_DIMS = [64, 32]
    cfg.MODEL.SEM_SEG_HEAD.DECODER_GUIDANCE_DIMS = [256, 128]
    cfg.MODEL.SEM_SEG_HEAD.DECODER_GUIDANCE_PROJ_DIMS = [32, 16]

    # Aggregator: number of (spatial + class) aggregation layers, attention heads, hidden width of the
    # cost embedding, pooling size of the class aggregation, CLIP patch grid (H, W) the tokens are folded
    # into (24x24 = ViT-B/16 at 384x384), Swin window size, and class-attention type
    # ("linear" | "full" | "query", see part_cat_seg_model.py).
    cfg.MODEL.SEM_SEG_HEAD.NUM_LAYERS = 4
    cfg.MODEL.SEM_SEG_HEAD.NUM_HEADS = 4
    cfg.MODEL.SEM_SEG_HEAD.HIDDEN_DIMS = 128
    cfg.MODEL.SEM_SEG_HEAD.POOLING_SIZES = [6, 6]
    cfg.MODEL.SEM_SEG_HEAD.FEATURE_RESOLUTION = [24, 24]
    cfg.MODEL.SEM_SEG_HEAD.WINDOW_SIZES = 12
    cfg.MODEL.SEM_SEG_HEAD.ATTENTION_TYPE = "linear"

    # Visual prompt tuning in CLIP's image encoder (0 = off).
    cfg.MODEL.SEM_SEG_HEAD.PROMPT_DEPTH = 0
    cfg.MODEL.SEM_SEG_HEAD.PROMPT_LENGTH = 0
    # Append a learned "background / non-object" text embedding as an extra class.
    cfg.MODEL.SEM_SEG_HEAD.BG_ON = False
    # Meant as the LR factor for CLIP's parameters, but train_net.Trainer.build_optimizer never reads it
    # (no Python code does), so it currently has no effect.
    cfg.SOLVER.CLIP_MULTIPLIER = 0.01

    # Which CLIP image-encoder params train (meta-arch __init__): "attention" = attention + position
    # embeddings, "prompt" = prompt tokens only, "full" = all, anything else = frozen. Text encoder: frozen.
    cfg.MODEL.SEM_SEG_HEAD.CLIP_FINETUNE = "attention"
    cfg.TEST.SLIDING_WINDOW = False
    # PROMPT_ENSEMBLE (bool) is not read anywhere; the template set is chosen by PROMPT_ENSEMBLE_TYPE:
    # "single" (one template), "imagenet" (80 ImageNet templates), "imagenet_select" (a subset).
    cfg.MODEL.PROMPT_ENSEMBLE = False
    cfg.MODEL.PROMPT_ENSEMBLE_TYPE = "single"
    # CLIP's own normalisation (0-255 RGB scale), applied to the CLIP copy of the image; the pixel copy
    # for the guidance backbone uses MODEL.PIXEL_MEAN / PIXEL_STD instead.
    cfg.MODEL.CLIP_PIXEL_MEAN = [122.7709383, 116.7460125, 104.09373615]
    cfg.MODEL.CLIP_PIXEL_STD = [68.5005327, 66.6321579, 70.3231630]

    # C-RADIOv4 appearance-guidance backbone (baselines/modeling/backbone/radio_backbone.py),
    # used only when MODEL.BACKBONE.NAME is "RADIOBackbone"
    cfg.MODEL.RADIO = CN()
    cfg.MODEL.RADIO.VERSION = "c-radio_v4-h"   # passed as `version` to torch.hub.load("NVlabs/RADIO", ...)
    cfg.MODEL.RADIO.RESOLUTION = 512   # input side; 512 / 16 = 32x32 tokens, DINOv2's grid
    # second object-specific-part cost volume from RADIO's SigLIP2-g CLS adaptor on every patch token
    # (radio_backbone.py, part_cat_seg_predictor.py); TEXT_CACHE from export_radio_text_cache.py.
    # The predictor raises if TEXT_COST is True while MODEL.BACKBONE.NAME is not "RADIOBackbone".
    cfg.MODEL.RADIO.TEXT_COST = False
    cfg.MODEL.RADIO.TEXT_CACHE = ".cache/radio_text/siglip2-g_c-radio_v4-h.pt"
    # RADSeg's Self-Correlating Recursive Attention in RADIO's last block (radio_scra.py); 0 = off.
    # SCRA_GUIDANCE: SCRA features for the guidance (res2..res4); SCRA_TEXT: for "radio_text" (needs TEXT_COST)
    # RADIOBackbone raises if SCRA_TAU > 0 with neither flag set. Write SCRA_TAU as a float in YAML (15.0):
    # the default here is a float, and the config merge rejects an int for it.
    cfg.MODEL.RADIO.SCRA_TAU = 0.0
    cfg.MODEL.RADIO.SCRA_GUIDANCE = False
    cfg.MODEL.RADIO.SCRA_TEXT = False


def add_mask_former_config(cfg):
    """
    Add config for MASK_FORMER.

    Entry point used by train_net.setup() (and the inference scripts): declares the MaskFormer-era keys,
    then the CAT-Seg / PartCATSeg / RADIO keys, with their defaults. YAML files override them afterwards.

    Args:
        cfg (CfgNode): Detectron2 config from ``get_cfg()``, modified in place.
    """
    add_mask_former_default_config(cfg)
    add_our_config(cfg)
