# Copyright (c) Facebook, Inc. and its affiliates.
"""PartCATSeg meta-architecture: open-vocabulary part segmentation by CAT-Seg-style cost aggregation.

This is the top-level model that detectron2 builds when ``MODEL.META_ARCHITECTURE: PartCATSeg``.
It owns the two image encoders and the loss; the cost-volume work itself happens in the head
(``PartCATSegHead`` -> ``PartCATSegPredictor`` -> ``Aggregator`` in
``modeling/transformer/part_cat_seg_model.py``).

Pipeline (names match the architecture figure in ``assets/``):
  1. Image encoders.
     - CLIP ViT-B/16 (``clip_model.encode_image(dense=True)``) on a 384x384 copy of the image gives
       dense patch tokens; the head turns them into a 24x24 feature map.
     - The detectron2 backbone (``DINOv2Backbone`` or ``RADIOBackbone``) gives the "appearance
       guidance" maps res2/res3/res4 (96/48/24), projected inside the Aggregator (G24/G48/G96).
  2. Text banks, built once by the predictor from the dataset's ``"<object>'s <part>"`` class names:
     - E_po: generic part names + object names (+ a learned background embedding when BG_ON);
     - E_s:  the original object-specific ``"<object>'s <part>"`` names (+ background).
  3. Pathway (1), part+object: correlation() of image vs E_po -> conv1 -> ``layers`` -> decoder.
     Pathway (2), object-specific part: the aggregated part and object embeddings are gathered per
     ``"<object>'s <part>"`` class, correlated with E_s -> conv2 -> ``layers_specific_part`` -> decoder.
  4. Training loss (``forward``, training branch): BCE on the specific-part logits + BCE on the part
     logits + BCE on the object logits + a Jensen-Shannon term that ties the object cost volume to
     the specific-part cost volume summed per object.
  5. Inference is object-conditioned: the ground-truth object class of the (single) test record is
     read from ``instances`` and every specific-part channel of other objects is suppressed.
"""
from typing import Tuple
import gc
import torch
from torch import nn
from torch.nn import functional as F
from detectron2.config import configurable
from detectron2.data import MetadataCatalog
from detectron2.modeling import META_ARCH_REGISTRY, build_backbone, build_sem_seg_head
from detectron2.modeling.backbone import Backbone
from detectron2.modeling.postprocessing import sem_seg_postprocess
from detectron2.structures import ImageList
from collections import defaultdict

@META_ARCH_REGISTRY.register()
class PartCATSeg(nn.Module):
    """Open-vocabulary part segmentation model (PartCATSeg, CVPR 2025).

    Holds the guidance backbone (``self.backbone``, e.g. DINOv2) and the segmentation head
    (``self.sem_seg_head``, which also owns the CLIP model and the text embeddings). ``forward``
    returns a loss dict in training and per-image predictions at test time.

    Vocabulary bookkeeping (built by ``init_metadata`` for both the "train" and "test" datasets):
      - ``*_ori_text_classes``: dataset class names, ``"<object>'s <part>"`` (T classes).
      - ``*_part_classes``: sorted unique generic part names (Pp classes).
      - ``*_obj_in_part_classes``: sorted unique object names that have parts (Po classes).
      - ``*_text_to_part_map``, ``*_obj_to_obj_in_part_map``, ``*_text_to_obj_in_part_map``:
        lookup tensors used to turn label maps of one vocabulary into another (see init_metadata).
    """
    @configurable
    def __init__(
        self,
        *,
        backbone: Backbone,
        sem_seg_head: nn.Module,
        size_divisibility: int,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
        clip_pixel_mean: Tuple[float],
        clip_pixel_std: Tuple[float],
        clip_finetune: str,
        clip_pretrained: str,
        train_dataset: str,
        test_dataset: str,
    ):
        """
        Args:
            backbone: a backbone module, must follow detectron2's backbone interface
            sem_seg_head: a module that predicts semantic segmentation from backbone features
            size_divisibility: images are zero-padded to a multiple of this (-1 = ask the backbone).
            pixel_mean, pixel_std: normalisation for the backbone (guidance) copy of the image.
            clip_pixel_mean, clip_pixel_std: normalisation for the CLIP copy of the image.
            clip_finetune: which CLIP *visual* weights train: "prompt", "attention", "full",
                anything else (e.g. "") = frozen. The CLIP text encoder is always frozen.
            clip_pretrained: CLIP variant name; sets the CLIP input size (384 for ViT-B/16, else 336).
            train_dataset, test_dataset: detectron2 dataset names whose metadata define the
                train / test vocabularies (``cfg.DATASETS.TRAIN[0]`` / ``TEST[0]``).
        """
        super().__init__()
        
        self.backbone = backbone
        self.sem_seg_head = sem_seg_head
        if size_divisibility < 0:
            size_divisibility = self.backbone.size_divisibility
        self.size_divisibility = size_divisibility

        # Shapes (3, 1, 1) so they broadcast over a (3, H, W) image. persistent=False: not saved in
        # checkpoints (they come from the config).
        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)
        self.register_buffer("clip_pixel_mean", torch.Tensor(clip_pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("clip_pixel_std", torch.Tensor(clip_pixel_std).view(-1, 1, 1), False)

        # The ignore label of the *test* dataset is used for train-time maps too (255 on Pascal-Part /
        # ADE, 65535 on PartImageNet / PACO). Train and test datasets of one config share it.
        self.ignore_label = MetadataCatalog.get(test_dataset).ignore_label
        self.init_metadata(train_dataset, "train")
        self.init_metadata(test_dataset, "test")
        # Goes through the `device` property setter below: moves the normalisation buffers and the
        # lookup tensors built by init_metadata to the GPU (the lookup tensors are plain attributes,
        # not buffers, so model.to(...) would not move them). Hard-codes CUDA.
        self.device = "cuda"

        self.clip_finetune = clip_finetune
        # Choose which CLIP parameters train. Only the image tower ("visual") can be trainable; the
        # text tower is frozen because the text embeddings are precomputed once by the predictor.
        for name, params in self.sem_seg_head.predictor.clip_model.named_parameters():
            if "visual" in name:
                if clip_finetune == "prompt":
                    params.requires_grad = True if "prompt" in name else False
                elif clip_finetune == "attention":
                    # if "attn" in name or "position" in name:
                    #     print(name,params.shape)
                    params.requires_grad = True if "attn" in name or "position" in name else False
                elif clip_finetune == "full":
                    params.requires_grad = True
                else:
                    params.requires_grad = False
            else:
                params.requires_grad = False

        # Initialise the object-specific pathway (2) as copies of the part+object pathway (1):
        # conv2 <- conv1 and layers_specific_part <- layers; layers_object <- layers as well.
        # NOTE: this runs at construction, i.e. *before* detectron2 loads MODEL.WEIGHTS. So it copies
        # whatever `layers`/`conv1` hold right now; a checkpoint that already contains conv2 /
        # layers_object / layers_specific_part overwrites these copies when it is loaded.
        self.sem_seg_head.predictor.transformer.conv2.load_state_dict(self.sem_seg_head.predictor.transformer.conv1.state_dict())
        self.sem_seg_head.predictor.transformer.layers_object.load_state_dict(self.sem_seg_head.predictor.transformer.layers.state_dict())
        self.sem_seg_head.predictor.transformer.layers_specific_part.load_state_dict(self.sem_seg_head.predictor.transformer.layers.state_dict())

        # layers_object is frozen. In the active one-pass Aggregator.forward it is only zipped with
        # `layers` and never called (part and object classes both go through `layers`), so it has no
        # effect on the output; the separate-branch variant that used it is commented out there.
        self.sem_seg_head.predictor.transformer.conv2.requires_grad_(True)
        self.sem_seg_head.predictor.transformer.layers_object.requires_grad_(False)
        self.sem_seg_head.predictor.transformer.layers_specific_part.requires_grad_(True)

        # CLIP input size; with ViT-B/16, 384 / 16 = 24x24 patch tokens (the cost-volume resolution).
        self.clip_resolution = (384, 384) if clip_pretrained == "ViT-B/16" else (336, 336)
        self.sequential = False  # leftover from catseg.py (sliding-window flag); unused in PartCATSeg
        # Weights of the loss terms (fixed, not configurable): total =
        # specific_part + lambda_part * part + lambda_obj * obj + lambda_jsd * jsd.
        self.lambda_part = 1.0
        self.lambda_obj = 1.0
        self.lambda_jsd = 1.0

    @classmethod
    def from_config(cls, cfg):
        """Build the constructor kwargs from a detectron2 config (used by ``@configurable``).

        Builds the backbone from ``MODEL.BACKBONE.NAME`` and the head from
        ``MODEL.SEM_SEG_HEAD.NAME`` (the head builds the predictor, CLIP and the text banks).
        """
        backbone = build_backbone(cfg)
        sem_seg_head = build_sem_seg_head(cfg, backbone.output_shape())

        return {
            "backbone": backbone,
            "sem_seg_head": sem_seg_head,
            "size_divisibility": cfg.MODEL.MASK_FORMER.SIZE_DIVISIBILITY,
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
            "clip_pixel_mean": cfg.MODEL.CLIP_PIXEL_MEAN,
            "clip_pixel_std": cfg.MODEL.CLIP_PIXEL_STD,
            "clip_finetune": cfg.MODEL.SEM_SEG_HEAD.CLIP_FINETUNE,
            "clip_pretrained": cfg.MODEL.SEM_SEG_HEAD.CLIP_PRETRAINED,
            "train_dataset": cfg.DATASETS.TRAIN[0],
            "test_dataset": cfg.DATASETS.TEST[0],
        }

    def init_metadata(self, dataset_name, prefix):
        """Parse a dataset's ``"<object>'s <part>"`` class names into part/object vocabularies.

        Sets ``{prefix}_*`` attributes (prefix is "train" or "test"):
          - ``ori_text_classes``: the T original names, e.g. "car's wheel" (label ids of
            ``obj_part_sem_seg`` index this list).
          - ``text_classes``: the same names with "'s" removed, e.g. "car wheel".
          - ``obj_classes``: the dataset's object list (label ids of ``sem_seg`` index this list);
            may contain objects without parts.
          - ``part_classes``: sorted unique generic part names, e.g. "wheel" (Pp of them).
          - ``obj_in_part_classes``: sorted unique objects that appear in a part name (Po of them).
          - ``text_to_part_map``: long tensor, specific-part id -> generic part id.
          - ``obj_to_obj_in_part_map``: long tensor, object id (``obj_classes``) -> id in
            ``obj_in_part_classes``; objects without parts map to ``ignore_label``.
          - ``text_to_obj_in_part_map``: long tensor (T,), specific-part id -> its object's id in
            ``obj_in_part_classes``.
          - ``class_to_part``, ``obj_to_obj_in_part``, ``obj_in_part_to_text``: the same maps as
            Python dicts (the last one is object id -> list of its specific-part ids).

        The predictor has an identical copy of this method; both must agree on class order.

        Args:
            dataset_name: a registered detectron2 dataset with ``stuff_classes`` and ``obj_classes``.
            prefix: "train" or "test".
        """
        text_classes = MetadataCatalog.get(dataset_name).stuff_classes
        setattr(self, f"{prefix}_ori_text_classes", text_classes)

        # Create generalized and object-specific classes
        setattr(self, f"{prefix}_text_classes", [c.replace("'s", "") for c in text_classes])
        setattr(self, f"{prefix}_obj_classes", MetadataCatalog.get(dataset_name).obj_classes)
        # "car's wheel".split("'s") -> ["car", " wheel"]: [1] is the part, [0] the object.
        # This is why every class name must contain exactly one "'s".
        part_classes = sorted(list(set([c.split("'s")[1].strip() for c in text_classes])))
        setattr(self, f"{prefix}_part_classes", part_classes)
        obj_in_part_classes = sorted(list(set([c.split("'s")[0].strip() for c in text_classes])))
        setattr(self, f"{prefix}_obj_in_part_classes", obj_in_part_classes)

        # Maps for text to part, object to object-in-part, etc.
        # The two label-map lookups have ignore_label + 1 entries, all initialised to ignore_label,
        # so `map[label_map]` works directly on a GT map: real ids are translated and the
        # ignore value (255 / 65535) is the last index and maps to itself.
        text_to_part_map = torch.full(
            (self.ignore_label + 1,),
            self.ignore_label,
            dtype=torch.long,
            device=self.device
        )
        setattr(self, f"{prefix}_text_to_part_map", text_to_part_map)

        obj_to_obj_in_part_map = torch.full(
            (self.ignore_label + 1,),
            self.ignore_label,
            dtype=torch.long,
            device=self.device
        )
        setattr(self, f"{prefix}_obj_to_obj_in_part_map", obj_to_obj_in_part_map)

        # Indexed by specific-part *class* ids (not by GT maps), so only T entries; every entry is
        # overwritten in the last loop below, so the fill value T is never used.
        text_to_obj_in_part_map = torch.full(
            (len(getattr(self, f"{prefix}_text_classes")),),
            len(getattr(self, f"{prefix}_text_classes")),
            dtype=torch.long,
            device=self.device
        )
        setattr(self, f"{prefix}_text_to_obj_in_part_map", text_to_obj_in_part_map)

        # Create class to part and object to object-in-part mappings
        class_to_part = {
            index: part_classes.index(class_text.split("'s")[1].strip())
            for index, class_text in enumerate(text_classes)
        }
        setattr(self, f"{prefix}_class_to_part", class_to_part)
        for index, part_index in class_to_part.items():
            getattr(self, f"{prefix}_text_to_part_map")[index] = part_index

        obj_to_obj_in_part = {}
        for index, class_text in enumerate(getattr(self, f"{prefix}_obj_classes")):
            if class_text in obj_in_part_classes:
                obj_to_obj_in_part[index] = obj_in_part_classes.index(class_text)
            else:
                obj_to_obj_in_part[index] = self.ignore_label
        setattr(self, f"{prefix}_obj_to_obj_in_part", obj_to_obj_in_part)
        for index, obj_in_part_index in obj_to_obj_in_part.items():
            getattr(self, f"{prefix}_obj_to_obj_in_part_map")[index] = obj_in_part_index

        # Create object-in-part to text mapping
        obj_in_part_to_text = defaultdict(list)
        for index, class_text in enumerate(text_classes):
            # Unlike above, obj_class is not .strip()-ed; fine for names like "car's wheel"
            # (no space before "'s"), otherwise .index() below would raise.
            obj_class, _ = class_text.split("'s", maxsplit=1)
            obj_in_part_index = obj_in_part_classes.index(obj_class)
            obj_in_part_to_text[obj_in_part_index].append(index)
            getattr(self, f"{prefix}_text_to_obj_in_part_map")[index] = obj_in_part_index
        setattr(self, f"{prefix}_obj_in_part_to_text", obj_in_part_to_text)

        return None

    @property
    def device(self):
        """The model's device, read from the ``pixel_mean`` buffer."""
        return self.pixel_mean.device

    @device.setter
    def device(self, value):
        """Move the normalisation buffers and the train/test lookup tensors to ``value``.

        The lookup tensors are plain attributes, so ``model.to()`` / ``.cuda()`` does not move them;
        this setter does. ``__init__`` calls it once with "cuda".
        """
        self.pixel_mean = self.pixel_mean.to(value)
        self.pixel_std = self.pixel_std.to(value)
        self.clip_pixel_mean = self.clip_pixel_mean.to(value)
        self.clip_pixel_std = self.clip_pixel_std.to(value)
        for prefix in ["train", "test"]:
            setattr(self, f"{prefix}_text_to_part_map", getattr(self, f"{prefix}_text_to_part_map").to(value))
            setattr(self, f"{prefix}_obj_to_obj_in_part_map", getattr(self, f"{prefix}_obj_to_obj_in_part_map").to(value))
            setattr(self, f"{prefix}_text_to_obj_in_part_map", getattr(self, f"{prefix}_text_to_obj_in_part_map").to(value))

    def jensen_shannon_divergence(self, p, q, dim, eps=1e-10):
        """Mean Jensen-Shannon divergence between two distributions, JSD = (KL(p||m) + KL(q||m)) / 2.

        Symmetric and bounded (<= log 2), unlike KL.

        Args:
            p, q: tensors of the same shape, each a probability distribution along ``dim``.
            dim: the class dimension to sum over.
            eps: added before the log so zero probabilities don't give -inf.

        Returns:
            Scalar: the JSD averaged over all remaining positions (batch, pixels).
        """
        p = p + eps
        q = q + eps
        m = 0.5 * (p + q)
        jsd = 0.5 * (p * (p.log() - m.log())).sum(dim=dim) + 0.5 * (q * (q.log() - m.log())).sum(dim=dim)
        return jsd.mean()

    def forward(self, batched_inputs):
        """
        Args:
            batched_inputs: a list, batched outputs of :class:`DatasetMapper`.
                Each item in the list contains the inputs for one image.
                For now, each item in the list is a dict that contains:
                   * "image": Tensor, image in (C, H, W) format.
                   * "instances": per-region ground truth
                   * Other information that's included in the original dicts, such as:
                     "height", "width" (int): the output resolution of the model (may be different
                     from input resolution), used in inference.
                   * "obj_part_sem_seg": (H, W) long, specific-part label map (ids into
                     ``ori_text_classes``, ignore_label elsewhere). Read in both modes.
                   * "sem_seg": (H, W) long, object label map (ids into ``obj_classes``).
                   At test time "instances" holds the single object this record is about; its
                   ``gt_classes[0]`` is the object used for conditioning.
        Returns:
            Training: dict ``{"loss_sem_seg": scalar}`` (all four loss terms summed).

            Inference: list[dict]:
                each dict has the results for one image. The dict contains the following keys:

                * "sem_seg":
                    A Tensor that represents the
                    per-pixel segmentation prediced by the head.
                    The prediction has shape KxHxW that represents the logits of
                    each class for each pixel.
                    (In fact sigmoid scores in (0, 1), K = T specific-part classes without the
                    background channel, and channels of other objects set to -1.)
                * "sem_seg_all": (T [+1 background], H, W) sigmoid scores, no object masking.
                * "costs": the head's cost volumes (moved to CPU), see Aggregator.forward.
                Only ``batched_inputs[0]`` is used, so the test batch size must be 1.
        """
        images = [x["image"].to(self.device) for x in batched_inputs]
        gts = [x["obj_part_sem_seg"].to(self.device) for x in batched_inputs]
        obj_gts = [x["sem_seg"].to(self.device) for x in batched_inputs]

        # Two normalised copies of each (3, H, W) image: one for CLIP, one for the guidance backbone.
        # ImageList zero-pads both to a common size divisible by size_divisibility -> (B, 3, Hp, Wp).
        clip_images = [(x - self.clip_pixel_mean) / self.clip_pixel_std for x in images]
        clip_images = ImageList.from_tensors(clip_images, self.size_divisibility)
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.size_divisibility)  # [[3, 384, 384], ...]
        # The whole padded batch is resized to CLIP's fixed input size (B, 3, 384, 384), so the
        # aspect ratio is not kept (padding included). dense=True returns per-patch tokens,
        # (B, 1 + 24*24, C) for ViT-B/16; the head drops the CLS token and reshapes to (B, C, 24, 24).
        clip_images = F.interpolate(clip_images.tensor, size=self.clip_resolution, mode='bilinear', align_corners=False, )
        clip_features = self.sem_seg_head.predictor.clip_model.encode_image(clip_images, dense=True)

        # ------
        # DINOv2
        # ------
        # Appearance guidance: dict of feature maps "res2"/"res3"/"res4" (96/48/24 for DINOv2 and
        # RADIO). The variable name is historical: with MODEL.BACKBONE.NAME RADIOBackbone it holds
        # RADIO features instead.
        features_dino = self.backbone(images)

        # ======================= TRAINING: build multi-label targets and the four losses =========
        if self.training:
            num_text_classes = len(self.train_text_classes)
            num_part_classes = len(self.train_part_classes)
            num_obj_classes = len(self.train_obj_in_part_classes)
            num_part_obj_classes = num_part_classes + num_obj_classes
            # Notation below: B batch, H x W GT resolution, T = num_text_classes (specific parts),
            # Pp = num_part_classes, Po = num_obj_classes; "+1" is the background channel.

            # (B, H, W) label maps. The squeezes only drop extra singleton dims (no-op for (H, W) maps).
            targets = torch.stack([gt for gt in gts], dim=0).long().squeeze(1).squeeze(1)
            obj_targets = torch.stack([gt for gt in obj_gts], dim=0).long().squeeze(1).squeeze(1)
            # Translate the GT maps with the lookup tensors (ignore -> ignore):
            #   specific-part id -> generic part id, and object id -> object-with-parts id.
            part_targets = self.train_text_to_part_map[targets]
            obj_in_part_targets = self.train_obj_to_obj_in_part_map[obj_targets]

            # part_obj_outputs: (B, Pp + Po + 1, h', w') logits of pathway (1) over E_po;
            # specific_part_outputs: (B, T + 1, h', w') logits of pathway (2) over E_s;
            # costs: raw and embedded cost volumes (see Aggregator.forward). h' x w' is the decoder
            # output (4x the 24x24 cost grid); both are upsampled to the GT size.
            part_obj_outputs, specific_part_outputs, costs = self.sem_seg_head(clip_features, features_dino)
            part_obj_outputs = F.interpolate(part_obj_outputs, size=(targets.shape[-2], targets.shape[-1]), mode="bilinear", align_corners=False)
            specific_part_outputs = F.interpolate(specific_part_outputs, size=(targets.shape[-2], targets.shape[-1]), mode="bilinear", align_corners=False)

            bs, num_classes, h, w = part_obj_outputs.shape
            # The +1 background channel exists only when BG_ON, so training effectively requires it.
            assert num_classes == num_part_obj_classes + 1, f"{num_classes} != {num_part_obj_classes + 1}"

            # Boolean (B, H, W) masks of pixels that carry a label in each vocabulary.
            # `mask` uses the head's ignore value (MODEL.SEM_SEG_HEAD.IGNORE_VALUE); the other two
            # use the dataset's ignore_label (the lookup tensors' fill value); they are expected to match.
            mask = targets != self.sem_seg_head.ignore_value
            part_mask = part_targets != self.ignore_label
            obj_mask = obj_in_part_targets != self.ignore_label  # pixel lies on an object that has parts

            # Channels-last, (B, C, H, W) -> (B, H, W, C), so a (B, H, W) boolean mask selects
            # whole per-pixel class vectors: x[mask] -> (N_pixels, C).
            part_obj_outputs = part_obj_outputs.permute(0,2,3,1)
            specific_part_outputs = specific_part_outputs.permute(0,2,3,1)

            # Multi-label (BCE) targets: (B, H, W, Pp + Po + 1) and (B, H, W, T + 1), zeros by default.
            part_obj_targets = torch.zeros(part_obj_outputs.shape, device=self.device)
            specific_part_targets = torch.zeros((bs, h, w, num_text_classes + 1), device=self.device)

            part_onehot = F.one_hot(part_targets[part_mask], num_classes=num_part_classes).float()
            obj_onehot = F.one_hot(obj_in_part_targets[obj_mask], num_classes=num_obj_classes).float()
            specific_part_onehot = F.one_hot(targets[mask], num_classes=num_text_classes).float()

            # Write the one-hots into channel slices. `t[..., a:b]` is a view, so the masked
            # assignment on it writes into t. Channel layout of part_obj: [parts | objects | bg].
            part_obj_targets[..., :num_part_classes][part_mask] = part_onehot
            part_obj_targets[..., num_part_classes:-1][obj_mask] = obj_onehot
            specific_part_targets[..., :num_text_classes][mask] = specific_part_onehot

            # Per-class BCE weights (only the background entry is changed below). Hard-codes CUDA.
            part_obj_weight = torch.ones(num_classes).cuda()
            specific_part_weight = torch.ones(num_text_classes + 1).cuda()

            if self.sem_seg_head.predictor.bg_on:
                # Every pixel not on a part-bearing object (incl. unlabelled ones) is background in
                # both heads. Background is down-weighted to 0.05 because it covers most pixels.
                part_obj_targets[..., -1][~obj_mask] = 1
                specific_part_targets[..., -1][~obj_mask] = 1

                part_obj_weight[-1] = 0.05
                specific_part_weight[-1] = 0.05

            specific_part_loss, part_loss, obj_loss = 0.0, 0.0, 0.0

            # (a) Specific-part and generic-part BCE, on pixels that have a part label only.
            # Object pixels without a part label are not supervised by these two terms.
            if part_mask.sum() > 0:
                specific_part_loss = F.binary_cross_entropy_with_logits(
                    specific_part_outputs[part_mask],
                    specific_part_targets[part_mask],
                    weight=specific_part_weight,
                )
                part_loss = F.binary_cross_entropy_with_logits(
                    part_obj_outputs[..., :num_part_classes][part_mask],
                    part_obj_targets[..., :num_part_classes][part_mask],
                    weight=part_obj_weight[:num_part_classes],
                )

            # (b) Background pixels also supervise the specific-part head (target: background only),
            # so it learns to reject non-object regions. Skipped unless the batch has both object
            # and non-object pixels.
            if obj_mask.sum() > 0 and (~obj_mask).sum() > 0:
                specific_part_loss += F.binary_cross_entropy_with_logits(
                    specific_part_outputs[~obj_mask],
                    specific_part_targets[~obj_mask],
                    weight=specific_part_weight,
                )

            # (c) Object BCE over [objects | bg] channels, on *all* pixels (no mask): every pixel is
            # either a part-bearing object or background. Note: an image with no object labels at
            # all would be supervised as background everywhere (see partmaterialcatseg.py).
            obj_loss = F.binary_cross_entropy_with_logits(
                part_obj_outputs[..., num_part_classes:],
                part_obj_targets[..., num_part_classes:],
                weight=part_obj_weight[num_part_classes:],
            )

            # (d) Jensen-Shannon consistency between the two pathways' raw cost volumes, on the
            # 24x24 cost grid (ch x cw). P = number of prompt templates, T = classes (+bg).
            # Pathway (1) gives a distribution over objects per pixel; pathway (2) gives one over
            # specific parts, which is summed per object ("car's wheel" + "car's door" -> "car").
            # The JSD pushes the two to agree on which object a pixel belongs to.
            eps = 1e-10
            bs, _, _, ch, cw = costs["part_obj_cost"].shape
            # [:, num_part_classes:] keeps the object channels + background: (B, Po + 1, P, ch, cw)
            obj_costs = costs["part_obj_cost"].permute(0, 2, 1, 3, 4)[:, num_part_classes:] # B P T H W -> B T P H W (include background)
            # Average over the P prompt templates and flatten space: (B, Po + 1, ch * cw)
            obj_costs = obj_costs.mean(dim=2, keepdim=True).view(bs, num_obj_classes + 1, -1) # B T P H W -> B T 1 H W -> B T (H * W)
            
            specific_part_costs = costs["specific_part_cost"].permute(0, 2, 1, 3, 4) # B P T H W -> B T P H W (include background)
            specific_part_costs = specific_part_costs.mean(dim=2, keepdim=True).view(bs, num_text_classes + 1, -1) # B T P H W -> B T 1 H W -> B T (H * W)

            # Cosine similarities -> per-pixel probability distributions over classes (dim 1).
            specific_part_costs = specific_part_costs.softmax(dim=1) + eps
            obj_costs = obj_costs.softmax(dim=1) + eps

            # For each specific-part channel, the object channel it belongs to; the background
            # channel (last) maps to the object background channel (index Po). Shape (T + 1,).
            mapping = torch.cat([self.train_text_to_obj_in_part_map, torch.tensor(num_obj_classes).to(self.device).unsqueeze(0)], dim=-1) # T -> T+1 (include background)

            # (T + 1,) -> (B, T + 1, ch * cw): same index for every batch item and pixel.
            indices = mapping.unsqueeze(0).unsqueeze(2).expand(bs, -1, ch * cw).long()
            mapped_specific_part_costs = torch.zeros(obj_costs.shape, device=self.device)

            # Sum the specific-part probabilities of each object into that object's channel:
            # (B, T + 1, ch * cw) -> (B, Po + 1, ch * cw). Still sums to ~1 over dim 1.
            mapped_specific_part_costs = mapped_specific_part_costs.scatter_reduce(
                dim=1,
                index=indices,
                src=specific_part_costs,
                reduce='sum',
                include_self=False 
            )
        
            jsd_loss = self.jensen_shannon_divergence(mapped_specific_part_costs, obj_costs, dim=1)

            loss = specific_part_loss + self.lambda_part * part_loss + self.lambda_obj * obj_loss + self.lambda_jsd * jsd_loss

            losses = {"loss_sem_seg" : loss}
            return losses
        # ======================= INFERENCE: object-conditioned specific-part prediction ==========
        else:
            num_text_classes = len(self.test_text_classes)
            num_part_classes = len(self.test_part_classes)
            num_obj_classes = len(self.test_obj_in_part_classes)
            num_part_obj_classes = num_part_classes + num_obj_classes  # these four are unused below

            with torch.no_grad():
                # Only pathway (2)'s output is used: (B, T + 1, h', w') specific-part logits.
                _, outputs, costs = self.sem_seg_head(clip_features, features_dino)
                costs = {k: v.cpu() for k, v in costs.items()}

                # Object conditioning: the test splits ("*_obj_condition") yield one record per
                # object instance, and its GT object class picks which parts may be predicted.
                # Only batched_inputs[0] is read, hence test batch size 1.
                obj_instances = [x["instances"].to(self.device) for x in batched_inputs]
                obj_class = self.sem_seg_head.predictor.test_obj_classes[obj_instances[0].gt_classes[0].item()]
                obj_part_classes = self.sem_seg_head.predictor.test_ori_text_classes
                # Channels to suppress: every "<object>'s <part>" whose name does not contain the
                # object name. This is a *substring* test, so an object name contained in another
                # (e.g. "pen" in "pencil's tip") would also keep the other object's parts.
                select_mask = [i for i, name in enumerate(obj_part_classes) if obj_class not in name] 

                # Sigmoid scores. `outputs` drops the background channel (-> T channels, on CPU);
                # `outputs_all` keeps every channel and is not object-masked.
                if self.sem_seg_head.predictor.bg_on:
                    outputs_all = outputs.sigmoid()
                    outputs = outputs.sigmoid()[:,:-1,:,:].cpu()
                else:
                    outputs_all = outputs.sigmoid()
                    outputs = outputs.sigmoid().cpu()

                # Sigmoid scores lie in (0, 1), so -1 guarantees these channels never win an argmax.
                outputs[:,select_mask,:,:] = -1.0

                # Resize to the requested output size. sem_seg_postprocess crops `image_size` (the
                # un-padded input size, in input pixels) from the low-resolution score map, which is
                # smaller than that, so in effect the padded border is not removed (see CLAUDE.md;
                # infer_image.forward crops proportionally instead). Left as upstream.
                image_size = images.image_sizes[0]
                height = batched_inputs[0].get("height", image_size[0])
                width = batched_inputs[0].get("width", image_size[1])
                output = sem_seg_postprocess(outputs[0].cpu(), image_size, height, width)
                output_all = sem_seg_postprocess(outputs_all[0].cpu(), image_size, height, width)
                processed_results = [
                    {'sem_seg': output.detach().cpu(), 'sem_seg_all': output_all.detach().cpu(), 'costs': costs}
                ]

            # Free GPU memory between test images (the cost volumes are large).
            gc.collect()
            torch.cuda.empty_cache()

            return processed_results