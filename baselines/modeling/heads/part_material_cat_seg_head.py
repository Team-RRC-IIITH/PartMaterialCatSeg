"""Detectron2 head for PartMaterialCATSeg (parts + materials).

Same wrapper as ``PartCATSegHead`` (reshape CLIP tokens, call the predictor), but it builds a
``PartMaterialCATSegPredictor`` and adds ``forward_material`` for pathway ③ (materials).
Calling the head itself (``head(features, guidance)``) still runs only the part pathways ① and ②.
"""
from typing import Dict

from einops import rearrange
from detectron2.layers import ShapeSpec
from detectron2.modeling import SEM_SEG_HEADS_REGISTRY

from ..transformer.part_material_cat_seg_predictor import PartMaterialCATSegPredictor
from .part_cat_seg_head import PartCATSegHead


@SEM_SEG_HEADS_REGISTRY.register()
class PartMaterialCATSegHead(PartCATSegHead):
    """PartCATSegHead whose predictor also has a material branch. Calling the head still returns
    (part_obj, specific_part, costs) exactly like PartCATSegHead; forward_material gives materials."""

    @classmethod
    def from_config(cls, cfg, input_shape: Dict[str, ShapeSpec]):
        # not super().from_config: that would also build (and load CLIP for) a PartCATSegPredictor
        return {
            "input_shape": {
                k: v for k, v in input_shape.items() if k in cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES
            },
            "ignore_value": cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE,
            "num_classes": cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES,
            "feature_resolution": cfg.MODEL.SEM_SEG_HEAD.FEATURE_RESOLUTION,
            "transformer_predictor": PartMaterialCATSegPredictor(cfg),
        }

    def forward_material(self, features, guidance_features):
        """Material logits for a batch (pathway ③).

        Args:
            features: CLIP dense tokens, (B, 1 + H*W, C); token 0 (CLS) is dropped.
            guidance_features: backbone dict, as in ``PartCATSegHead.forward``.

        Returns:
            Material logits (B, M, 4H, 4W), M = size of the current material vocabulary.
        """
        # same token -> map fold as PartCATSegHead.forward: drop CLS, (B, H*W, C) -> (B, C, H, W)
        img_feat = rearrange(features[:, 1:, :], "b (h w) c->b c h w",
                             h=self.feature_resolution[0], w=self.feature_resolution[1])
        return self.predictor.forward_material(img_feat, guidance_features)
