# Copyright (c) Facebook, Inc. and its affiliates.
"""Detectron2 semantic-segmentation head for PartCATSeg.

The head is a thin wrapper. Detectron2 builds heads by name from ``MODEL.SEM_SEG_HEAD.NAME``
(through ``SEM_SEG_HEADS_REGISTRY``), so this class exists mainly to:

* read the head's settings from the config (``from_config``),
* build the ``PartCATSegPredictor``, which owns CLIP, the text embeddings and the Aggregator,
* turn CLIP's dense token sequence into a feature map and hand it to the predictor.

All the real work (cost volumes, aggregation, decoding) happens in the predictor and in
``Aggregator`` (``modeling/transformer/part_cat_seg_model.py``).
"""
import logging
from copy import deepcopy
from typing import Callable, Dict, List, Optional, Tuple, Union
from einops import rearrange

import fvcore.nn.weight_init as weight_init
from torch import nn
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.layers import Conv2d, ShapeSpec, get_norm
from detectron2.modeling import SEM_SEG_HEADS_REGISTRY

from ..transformer.part_cat_seg_predictor import PartCATSegPredictor


@SEM_SEG_HEADS_REGISTRY.register()
class PartCATSegHead(nn.Module):
    """Head that reshapes CLIP's dense tokens and runs the PartCATSeg predictor on them.

    Attributes:
        predictor: the ``PartCATSegPredictor``; the meta-architecture reaches into it directly
            (e.g. ``sem_seg_head.predictor.clip_model``, ``.bg_on``, ``.test_obj_classes``).
        feature_resolution: (H, W) of CLIP's patch grid, e.g. (24, 24) for ViT-B/16 at 384x384.
        ignore_value: label value that losses and evaluation skip.
    """

    @configurable
    def __init__(
        self,
        input_shape: Dict[str, ShapeSpec],
        *,
        num_classes: int,
        ignore_value: int = -1,
        # extra parameters
        feature_resolution: list,
        transformer_predictor: nn.Module,
    ):
        """
        NOTE: this interface is experimental.
        Args:
            input_shape: shapes (channels and stride) of the backbone features, keyed by name
                (e.g. "res2", "res3", "res4"). Only the names are kept, sorted by stride.
            num_classes: number of classes to predict (MODEL.SEM_SEG_HEAD.NUM_CLASSES); stored only.
            ignore_value: category id to be ignored during training.
            feature_resolution: [H, W] of CLIP's dense patch grid, used to fold tokens into a map.
            transformer_predictor: the predictor (PartCATSegPredictor) that makes the prediction.
        """
        # (Docstring corrected: it used to list pixel_decoder / loss_weight / transformer_in_feature,
        # which this head does not take, and missed feature_resolution.)
        super().__init__()
        # sort by stride so in_features is ordered finest -> coarsest (res2, res3, res4)
        input_shape = sorted(input_shape.items(), key=lambda x: x[1].stride)
        self.in_features = [k for k, v in input_shape]
        self.ignore_value = ignore_value
        self.predictor = transformer_predictor
        self.num_classes = num_classes
        self.feature_resolution = feature_resolution

    @classmethod
    def from_config(cls, cfg, input_shape: Dict[str, ShapeSpec]):
        """Map config keys to ``__init__`` arguments (Detectron2 ``@configurable`` convention).

        Building the predictor here also loads CLIP and encodes every class name, so it is slow.
        """
        return {
            "input_shape": {
                k: v for k, v in input_shape.items() if k in cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES
            },
            "ignore_value": cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE,
            "num_classes": cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES,
            "feature_resolution": cfg.MODEL.SEM_SEG_HEAD.FEATURE_RESOLUTION,
            "transformer_predictor": PartCATSegPredictor(
                cfg,
            ),
        }

    def forward(self, features, guidance_features, test_text=None):
        """Run the predictor on one batch.

        Arguments:
            features: CLIP dense image tokens, (B, 1 + H*W, C). Token 0 is CLIP's CLS token;
                the rest are patch tokens in row-major order. C is CLIP's embedding width.
            guidance_features: dict from the backbone (DINOv2Backbone or RADIOBackbone):
                "res2"/"res3"/"res4" appearance-guidance maps at 96/48/24 px, plus "radio_text"
                when MODEL.RADIO.TEXT_COST is on.
            test_text: optional list of class names to restrict the test vocabulary to.

        Returns:
            (part_obj_logits, specific_part_logits, costs) from PartCATSegPredictor.forward.
        """
        # (Docstring corrected: the old argument names img_feats / affinity_features did not exist.)
        # drop the CLS token, then fold the H*W patch tokens back into a (B, C, H, W) feature map
        img_feat = rearrange(features[:, 1:, :], "b (h w) c->b c h w", h=self.feature_resolution[0], w=self.feature_resolution[1])
        return self.predictor(img_feat, guidance_features, test_text)