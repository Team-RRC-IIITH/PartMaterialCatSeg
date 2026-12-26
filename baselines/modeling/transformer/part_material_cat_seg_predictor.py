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

In the architecture figure this is pathway ③, scored against the material text bank E_m. Pathways ①
(part+object, E_po) and ② (object-specific part, E_s) are inherited unchanged from PartCATSegPredictor.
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
    """Return the list of CLIP prompt templates (strings with one "{}") for a template-set name.

    Same choices as PartCATSegPredictor.__init__ ("imagenet_select", "imagenet", "single"), plus
    "material" for the material-specific set. Each class name is formatted into every template and
    the results are encoded separately, so the template count becomes the P (prompt) dimension of
    the text embeddings and the input-channel count of the cost-embedding conv.
    """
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
        """Create the material modules as deep copies of the part pathway's modules.

        Copying here only gives the right shapes; the weights are random at this point (the checkpoint
        is loaded later). PartMaterialCATSeg.load_state_dict refills them from the loaded checkpoint.
        """
        self.conv_material = copy.deepcopy(self.conv1)
        self.layers_material = copy.deepcopy(self.layers)
        self.material_decoder1 = copy.deepcopy(self.decoder1)
        self.material_decoder2 = copy.deepcopy(self.decoder2)
        self.material_head = copy.deepcopy(self.head)

    def forward_material(self, img_feats, text_material_feats, appearance_guidance):
        """img_feats (B, C, H, W), text_material_feats (B, M, P, C) -> material logits (B, M, 4H, 4W).

        Mirrors the first stage of Aggregator.forward (cost volume -> embed -> aggregator layers ->
        upsampling decoder), but with the material copies of each module.

        Args:
            img_feats: CLIP dense image features, (B, C, H, W) with H = W = 24 for ViT-B/16 at 384².
            text_material_feats: material text embeddings, (B, M, P, C): M materials, P prompt
                templates, C CLIP embedding width.
            appearance_guidance: list of guidance maps ordered coarse -> fine (24, 48, 96 px), i.e.
                the backbone dict reversed. [0] guides the aggregator, [1:] the two decoder stages.

        Returns:
            Material logits (B, M, 4H, 4W); each decoder stage upsamples 2x.
        """
        b = img_feats.shape[0]
        # cosine similarity of every pixel with every (material, template) text embedding
        corr = self.correlation(img_feats, text_material_feats)  # B P M H W
        # fold materials into the batch so conv_material sees the P templates as input channels
        corr_embed = rearrange(corr, "B P T H W -> (B T) P H W")
        # P -> hidden_dim channels, then unfold back to the 5-D cost layout the layers expect
        corr_embed = rearrange(self.conv_material(corr_embed), "(B T) C H W -> B C T H W", B=b)

        # the guidance projections (G24, G48/G96, Tg in the figure) are SHARED with the part pathways,
        # not copied; only the cost-side modules are material-specific
        projected_guidance, projected_decoder_guidance, projected_text_guidance = None, [None, None], None
        if self.guidance_projection is not None:
            projected_guidance = self.guidance_projection(appearance_guidance[0])
        if self.decoder_guidance_projection is not None:
            projected_decoder_guidance = [
                proj(g) for proj, g in zip(self.decoder_guidance_projection, appearance_guidance[1:])]
        if self.text_guidance_projection is not None:
            # text guidance: average over the P templates, re-normalise -> (B, M, C) -> Tg
            text = text_material_feats.mean(dim=-2)
            projected_text_guidance = self.text_guidance_projection(text / text.norm(dim=-1, keepdim=True))

        for layer in self.layers_material:
            corr_embed = layer(corr_embed, projected_guidance, projected_text_guidance)

        # decode each material's cost map independently: materials go into the batch dimension
        x = rearrange(corr_embed, "B C T H W -> (B T) C H W")
        x = self.material_decoder1(x, projected_decoder_guidance[0])
        x = self.material_decoder2(x, projected_decoder_guidance[1])
        x = self.material_head(x)
        # material_head outputs one channel; un-fold materials from the batch: (B*M, 1, H, W) -> (B, M, H, W)
        return rearrange(x, "(B T) () H W -> B T H W", B=b)


class PartMaterialCATSegPredictor(PartCATSegPredictor):
    """PartCATSegPredictor with a material vocabulary and the material pathway ③.

    Builds everything PartCATSegPredictor builds (CLIP, part/object text banks, Aggregator), then
    upgrades the Aggregator in place to a PartMaterialAggregator and encodes the material names.
    """

    @configurable
    def __init__(self, *, material_classes, material_prompt_templates="", **kwargs):
        """
        Args:
            material_classes: material names (e.g. DMS's 52), encoded into the bank E_m.
            material_prompt_templates: "" = reuse the part templates, or a name for prompt_templates().
            **kwargs: everything PartCATSegPredictor.__init__ takes.
        """
        super().__init__(**kwargs)
        part_templates = prompt_templates(self.prompt_ensemble_type)
        self.material_templates = prompt_templates(material_prompt_templates or self.prompt_ensemble_type)
        if len(self.material_templates) != len(part_templates):
            # conv_material has one input channel per template and is initialised from conv1
            raise ValueError(f"material templates ({len(self.material_templates)}) must number as many as "
                             f"the part templates ({len(part_templates)})")
        # Swap the class of the already-built Aggregator instead of building a new one: its existing
        # modules (and therefore checkpoint keys) stay as they are, it just gains the material methods.
        self.transformer.__class__ = PartMaterialAggregator
        self.transformer.add_material_branch()
        self.set_material_vocab(material_classes)

    @classmethod
    def from_config(cls, cfg):
        """PartCATSegPredictor's config arguments plus the material vocabulary and template choice."""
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
        """Material vocabulary (any names, e.g. "metal", "cardboard"): computes their text embeddings.

        Can be called at test time to swap in a new vocabulary without retraining: the material pathway
        only ever sees the names through these CLIP text embeddings.
        Stores ``text_material_features`` with shape (M, P, C).
        """
        self.material_classes = list(names)
        features = self.class_embeddings(self.material_classes, self.material_templates, self.clip_model)
        # class_embeddings returns (P, M(+1), C); put classes first
        features = features.permute(1, 0, 2).float()  # M(+1) P C
        # class_embeddings appends the learned "no object" embedding when BG_ON; materials have no
        # background class (unlabelled pixels are ignored), so drop it
        self.text_material_features = features[:len(self.material_classes)]

    def forward_material(self, x, vis_guidance):
        """Material logits (pathway ③).

        Args:
            x: CLIP dense image features, (B, C, H, W).
            vis_guidance: backbone dict {"res2", "res3", "res4"[, "radio_text"]}.

        Returns:
            (B, M, 4H, 4W) material logits.
        """
        # same guidance handling as PartCATSegPredictor.forward: drop radio_text (it feeds only the
        # object-specific-part cost of pathway ②), reverse res2,res3,res4 -> res4,res3,res2 (coarse first)
        vis = [vis_guidance[k] for k in vis_guidance.keys() if k != "radio_text"][::-1]
        # (M, P, C) -> (B, M, P, C): the same text bank for every image in the batch
        text = self.text_material_features.to(x.device).repeat(x.shape[0], 1, 1, 1)
        return self.transformer.forward_material(x, text, vis)
