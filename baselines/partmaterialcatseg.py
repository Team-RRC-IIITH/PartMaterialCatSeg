"""PartMaterialCATSeg: PartCATSeg plus a per-pixel, open-vocabulary material branch.

Training mixes part images (PACO: object + part maps, no materials) with material images (DMS:
material map, no parts); the mapper tags each with task = "part" | "material".
- part images go through PartCATSeg.forward unchanged (its BCE + JSD losses);
- material images only run the material branch: BCE over the material classes on labelled pixels.
A material image must not reach PartCATSeg's loss: with no object labels, every pixel would be
supervised as background. Losses are reported as loss_sem_seg (parts) and loss_material.

Inference: a "material" record returns {"material_seg": (M, H, W) sigmoid scores}; any other record
gets PartCATSeg's object-conditioned part inference. Test batches must hold one task (size 1, as
PartCATSeg already requires).

The material branch is initialised from the loaded checkpoint's part/object pathway (see
load_state_dict), so fine-tuning from a PartCATSeg checkpoint starts from its trained aggregator.

Material pathway (3) in the architecture figure: correlation() of the same CLIP features against the
material text bank E_m (52 DMS materials, no background) -> conv_material -> layers_material ->
material_decoder1/2 -> material_head, with the same appearance guidance (G24/G48/G96) as the part
pathways. It lives in PartMaterialAggregator (modeling/transformer/part_material_cat_seg_predictor.py)
and is reached through ``sem_seg_head.forward_material``.
"""
import logging

import torch
from torch.nn import functional as F
from detectron2.config import configurable
from detectron2.modeling import META_ARCH_REGISTRY
from detectron2.structures import ImageList

from .partcatseg import PartCATSeg

logger = logging.getLogger(__name__)

# material-branch module <- module it is initialised from, under sem_seg_head.predictor.transformer
# (state_dict key prefixes; the trailing "." keeps e.g. "layers." from matching "layers_object.")
MATERIAL_INIT = {
    "conv_material.": "conv1.",
    "layers_material.": "layers.",
    "material_decoder1.": "decoder1.",
    "material_decoder2.": "decoder2.",
    "material_head.": "head.",
}
TRANSFORMER = "sem_seg_head.predictor.transformer."
MATERIAL_IGNORE = 65535  # DMS labels (datasets/dms_material_preprocess.py)


@META_ARCH_REGISTRY.register()
class PartMaterialCATSeg(PartCATSeg):
    """PartCATSeg with an extra material pathway; routes each record by its ``task`` field.

    Expects ``MODEL.SEM_SEG_HEAD.NAME`` to be ``PartMaterialCATSegHead`` (which provides
    ``forward_material``). ``DATASETS.TRAIN[0]`` / ``TEST[0]`` must be part datasets, because
    ``PartCATSeg.init_metadata`` parses ``"<obj>'s <part>"`` names from them.
    """
    @configurable
    def __init__(self, *, material_loss_weight, **kwargs):
        """
        Args:
            material_loss_weight: multiplier on the material BCE (``MODEL.MATERIAL.LOSS_WEIGHT``).
            **kwargs: everything ``PartCATSeg.__init__`` takes.
        """
        super().__init__(**kwargs)
        self.material_loss_weight = material_loss_weight

    @classmethod
    def from_config(cls, cfg):
        """PartCATSeg's kwargs plus ``material_loss_weight`` (default 1.0)."""
        ret = super().from_config(cfg)
        ret["material_loss_weight"] = cfg.MODEL.MATERIAL.get("LOSS_WEIGHT", 1.0)
        return ret

    def load_state_dict(self, state_dict, strict=True):
        """A checkpoint without a material branch (e.g. a PartCATSeg one) initialises it from its own
        part/object pathway; a PartMaterialCATSeg checkpoint loads as is.

        This is done here rather than in ``__init__`` because detectron2 loads checkpoints after
        construction: a copy made at construction would copy the not-yet-loaded (random) weights.
        """
        # A checkpoint "has a material branch" iff it has any layers_material.* tensor.
        if not any(k.startswith(TRANSFORMER + "layers_material.") for k in state_dict):
            state_dict = dict(state_dict)  # shallow copy: don't mutate the caller's dict
            copied = 0
            for key in list(state_dict):  # list(): the dict grows inside the loop
                for dst, src in MATERIAL_INIT.items():
                    if key.startswith(TRANSFORMER + src):
                        # e.g. "...transformer.layers.0.x" -> "...transformer.layers_material.0.x";
                        # the tensor itself is shared, not cloned (load_state_dict copies it anyway)
                        state_dict[TRANSFORMER + dst + key[len(TRANSFORMER + src):]] = state_dict[key]
                        copied += 1
            logger.info(f"[PartMaterialCATSeg] material branch initialised from the part pathway ({copied} tensors)")
        return super().load_state_dict(state_dict, strict)

    def encode(self, batched_inputs):
        """The same image preprocessing and encoders as PartCATSeg.forward.

        Returns:
            images: ImageList of the backbone-normalised, padded images, (B, 3, Hp, Wp).
            clip_features: dense CLIP tokens of the 384x384 resized copy, (B, 1 + 24*24, C).
            backbone features: dict "res2"/"res3"/"res4" guidance maps (96/48/24).
        """
        images = [x["image"].to(self.device) for x in batched_inputs]
        clip_images = ImageList.from_tensors(
            [(x - self.clip_pixel_mean) / self.clip_pixel_std for x in images], self.size_divisibility)
        images = ImageList.from_tensors([(x - self.pixel_mean) / self.pixel_std for x in images],
                                        self.size_divisibility)
        clip_input = F.interpolate(clip_images.tensor, size=self.clip_resolution, mode="bilinear",
                                   align_corners=False)
        clip_features = self.sem_seg_head.predictor.clip_model.encode_image(clip_input, dense=True)
        return images, clip_features, self.backbone(images)

    def material_logits(self, batched_inputs):
        """Run pathway (3).

        Returns:
            images: the padded ImageList (needed to undo the padding at inference).
            logits: (B, M, 96, 96) material logits, M = number of material classes (no background);
                96 = 4x the 24x24 cost grid.
        """
        images, clip_features, features = self.encode(batched_inputs)
        return images, self.sem_seg_head.forward_material(clip_features, features)

    def material_loss(self, batched_inputs):
        """Multi-label BCE of the material logits against the one-hot DMS label, labelled pixels only.

        Args:
            batched_inputs: material records with "image" and "material_sem_seg" ((H, W) long,
                material ids, 65535 = ignore).

        Returns:
            Scalar loss (unweighted; ``forward`` applies ``material_loss_weight``).
        """
        _, logits = self.material_logits(batched_inputs)
        targets = torch.stack([x["material_sem_seg"] for x in batched_inputs]).to(self.device).long()
        # targets: (B, H, W). Logits (B, M, 96, 96) -> (B, M, H, W), the label resolution
        logits = F.interpolate(logits, size=targets.shape[-2:], mode="bilinear", align_corners=False)
        # DMS's ignore value (65535) is not the part head's on Pascal-Part (255): skip both
        valid = (targets != MATERIAL_IGNORE) & (targets != self.sem_seg_head.ignore_value)
        if not valid.any():
            # zero loss that is still connected to the graph, so backward() works and every
            # parameter gets a (zero) gradient
            return logits.sum() * 0.0
        logits = logits.permute(0, 2, 3, 1)[valid]  # (labelled pixels, M)
        # one_hot with M classes -> (labelled pixels, M); unlike the part losses there is no
        # background channel and no per-class weight
        return F.binary_cross_entropy_with_logits(logits, F.one_hot(targets[valid], logits.shape[-1]).float())

    @torch.no_grad()
    def material_inference(self, batched_inputs):
        """Per-image material scores, resized to each record's output size.

        Returns:
            list of {"material_seg": (M, height, width) sigmoid scores on CPU}, one per record.
        """
        images, logits = self.material_logits(batched_inputs)
        # (ph, pw): padded input size; (oh, ow): logit grid size. Their ratio maps input pixels
        # to logit cells.
        (ph, pw), (oh, ow) = images.tensor.shape[-2:], logits.shape[-2:]
        results = []
        for i, x in enumerate(batched_inputs):
            ih, iw = images.image_sizes[i]
            # drop the padded border before upsampling (sem_seg_postprocess can't: it crops with
            # input-pixel sizes on the low-resolution logit grid)
            crop = logits[i:i + 1, :, :round(oh * ih / ph), :round(ow * iw / pw)]
            size = (x.get("height", ih), x.get("width", iw))
            results.append({"material_seg": F.interpolate(
                crop.sigmoid(), size=size, mode="bilinear", align_corners=False)[0].cpu()})
        return results

    def forward(self, batched_inputs):
        """Split the batch by ``task`` and send each part to its own branch.

        Records without a ``task`` key count as part records, so plain part datasets work unchanged.

        Returns:
            Training: {"loss_sem_seg": part loss (0 if no part records),
                       "loss_material": weighted material loss (0 if no material records)}.
            Inference: ``material_inference`` output for a material record, else PartCATSeg's
                object-conditioned part results.
        """
        material = [x for x in batched_inputs if x.get("task") == "material"]
        parts = [x for x in batched_inputs if x.get("task") != "material"]
        if not self.training:
            if material and parts:
                raise ValueError("a test batch must hold a single task; use batch size 1")
            return self.material_inference(material) if material else super().forward(parts)

        # The two sub-batches run as separate forward passes (encoders run once per sub-batch).
        # Material records never reach PartCATSeg.forward: with an all-ignore object map its
        # object BCE would label every pixel background (see the module docstring).
        zero = torch.zeros((), device=self.device)
        return {
            "loss_sem_seg": super().forward(parts)["loss_sem_seg"] if parts else zero,
            "loss_material": self.material_loss_weight * self.material_loss(material) if material else zero,
        }
