"""PartCATSeg predictor with an extra open-vocabulary material branch.

The material branch is a fourth cost-aggregation pathway next to the part/object, object and
object-specific-part ones. It shares the CLIP image features and the DINOv2 appearance guidance
(and their projections) with them, and has its own:
    conv_material                           cost embedding    (initialised from conv1)
    layers_material                         aggregator layers (initialised from layers)
    material_decoder{1,2}, material_head    upsampling decoder (initialised from decoder{1,2}, head)
The copies are made from the *loaded* checkpoint, in PartMaterialCATSeg.load_state_dict, so a
material model fine-tuned from a PartCATSeg checkpoint starts from its trained aggregator.

Material names are encoded with CLIP prompt templates, so the vocabulary is open:
set_material_vocab() swaps it at test time without retraining. MODEL.MATERIAL.PROMPT_TEMPLATES picks
the templates: "" (default) = the part branch's (MODEL.PROMPT_ENSEMBLE_TYPE, ImageNet), "material" =
third_party/material_templates.py. A checkpoint must be used with the templates it was trained with.
"""
import copy

import torch
from einops import rearrange
from detectron2.config import configurable
from detectron2.data import MetadataCatalog

from baselines.third_party import imagenet_templates
from baselines.third_party.material_templates import MATERIAL_TEMPLATES
from .part_cat_seg_model import Aggregator
from .part_cat_seg_predictor import PartCATSegPredictor


def prompt_templates(prompt_ensemble_type):
    if prompt_ensemble_type == "imagenet_select":
        return imagenet_templates.IMAGENET_TEMPLATES_SELECT
    if prompt_ensemble_type == "imagenet":
        return imagenet_templates.IMAGENET_TEMPLATES
    if prompt_ensemble_type == "single":
        return ['A photo of a {} in the scene']
    if prompt_ensemble_type == "material":
        return MATERIAL_TEMPLATES
    raise NotImplementedError(prompt_ensemble_type)


class PartMaterialAggregator(Aggregator):
    """Aggregator plus the material pathway (added to an existing Aggregator by add_material_branch)."""

    def add_material_branch(self):
        self.conv_material = copy.deepcopy(self.conv1)
        self.layers_material = copy.deepcopy(self.layers)
        self.material_decoder1 = copy.deepcopy(self.decoder1)
        self.material_decoder2 = copy.deepcopy(self.decoder2)
        self.material_head = copy.deepcopy(self.head)

    def forward_material(self, img_feats, text_material_feats, appearance_guidance):
        """img_feats (B, C, H, W), text_material_feats (B, M, P, C) -> material logits (B, M, 4H, 4W)."""
        b = img_feats.shape[0]
        corr = self.correlation(img_feats, text_material_feats)  # B P M H W
        corr_embed = rearrange(corr, "B P T H W -> (B T) P H W")
        corr_embed = rearrange(self.conv_material(corr_embed), "(B T) C H W -> B C T H W", B=b)

        projected_guidance, projected_decoder_guidance, projected_text_guidance = None, [None, None], None
        if self.guidance_projection is not None:
            projected_guidance = self.guidance_projection(appearance_guidance[0])
        if self.decoder_guidance_projection is not None:
            projected_decoder_guidance = [
                proj(g) for proj, g in zip(self.decoder_guidance_projection, appearance_guidance[1:])]
        if self.text_guidance_projection is not None:
            text = text_material_feats.mean(dim=-2)
            projected_text_guidance = self.text_guidance_projection(text / text.norm(dim=-1, keepdim=True))

        for layer in self.layers_material:
            corr_embed = layer(corr_embed, projected_guidance, projected_text_guidance)

        x = rearrange(corr_embed, "B C T H W -> (B T) C H W")
        x = self.material_decoder1(x, projected_decoder_guidance[0])
        x = self.material_decoder2(x, projected_decoder_guidance[1])
        x = self.material_head(x)
        return rearrange(x, "(B T) () H W -> B T H W", B=b)


class PartMaterialCATSegPredictor(PartCATSegPredictor):
    @configurable
    def __init__(self, *, material_classes, material_prompt_templates="", **kwargs):
        super().__init__(**kwargs)
        part_templates = prompt_templates(self.prompt_ensemble_type)
        self.material_templates = prompt_templates(material_prompt_templates or self.prompt_ensemble_type)
        if len(self.material_templates) != len(part_templates):
            # conv_material has one input channel per template and is initialised from conv1
            raise ValueError(f"material templates ({len(self.material_templates)}) must number as many as "
                             f"the part templates ({len(part_templates)})")
        self.transformer.__class__ = PartMaterialAggregator
        self.transformer.add_material_branch()
        self.set_material_vocab(material_classes)

    @classmethod
    def from_config(cls, cfg):
        ret = super().from_config(cfg)
        dataset = cfg.MODEL.MATERIAL.DATASET
        meta = MetadataCatalog.get(dataset)
        if not hasattr(meta, "material_classes"):
            raise KeyError(f"MODEL.MATERIAL.DATASET {dataset!r} has no material_classes; "
                           "run datasets/dms_material_preprocess.py first")
        ret["material_classes"] = list(meta.material_classes)
        ret["material_prompt_templates"] = cfg.MODEL.MATERIAL.get("PROMPT_TEMPLATES", "")
        return ret

    @torch.no_grad()
    def set_material_vocab(self, names):
        """Material vocabulary (any names, e.g. "metal", "cardboard"): computes their text embeddings."""
        self.material_classes = list(names)
        features = self.class_embeddings(self.material_classes, self.material_templates, self.clip_model)
        features = features.permute(1, 0, 2).float()  # M(+1) P C
        # class_embeddings appends the learned "no object" embedding when BG_ON; materials have no
        # background class (unlabelled pixels are ignored), so drop it
        self.text_material_features = features[:len(self.material_classes)]

    def forward_material(self, x, vis_guidance):
        vis = [vis_guidance[k] for k in vis_guidance.keys() if k != "radio_text"][::-1]
        text = self.text_material_features.to(x.device).repeat(x.shape[0], 1, 1, 1)
        return self.transformer.forward_material(x, text, vis)
