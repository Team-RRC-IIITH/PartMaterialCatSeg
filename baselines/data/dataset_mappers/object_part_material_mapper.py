"""Mapper for joint part + material training (INPUT.DATASET_MAPPER_NAME "obj_part_material_semantic").

Part datasets (e.g. PACO) and material datasets (DMS) are mixed in one training stream, and no
image has both kinds of labels. Every output therefore carries all three maps, with the ones the
image lacks filled with the ignore value:
    obj_part_sem_seg   object-specific part labels    (part images)
    sem_seg            object labels                  (part images)
    material_sem_seg   material labels                (material images)
plus "task" ("part" or "material"), which PartMaterialCATSeg uses to pick the losses.

Why every map is always present: detectron2 batches records together, and the model stacks e.g.
x["material_sem_seg"] over a batch, so each record must have every key with a matching shape. A map
that is entirely ignore contributes nothing to its loss. The "task" tag is what keeps material images
out of PartCATSeg's part/object losses: an all-ignore object map would otherwise make PartCATSeg
supervise "background everywhere" (see CLAUDE.md, "Parts + materials").

Part records are mapped by the unchanged parent mapper; only material records take map_material().
"""
import copy

import numpy as np
import torch
from torch.nn import functional as F
from detectron2.data import detection_utils as utils

from baselines.data import transforms as T
from .object_part_mapper import SemanticObjPartDatasetMapper
from .partimagenet_mapper import PartImagenetDatasetMapper

__all__ = ["SemanticObjPartMaterialDatasetMapper", "PartImagenetMaterialDatasetMapper"]

# Material labels use DMS's ignore value, whatever the part dataset's is (Pascal-Part: 255).
MATERIAL_IGNORE = 65535


class SemanticObjPartMaterialDatasetMapper(SemanticObjPartDatasetMapper):
    """Routes each record to the part mapper or the material mapper and fills the missing maps.

    Inherits all configuration (augmentations self.tfm_gens, self.ignore_label, self.size_divisibility,
    self.is_train, self.img_format) from SemanticObjPartDatasetMapper.from_config, which builds them from
    DATASETS.TRAIN[0] / TEST[0], i.e. the part dataset. Material images therefore go through the same
    resize / crop / colour / flip augmentations as part images.
    """

    def _part_call(self, dataset_dict):
        """Map a part record with the parent (part) mapper. Overridden by PartImagenetMaterialDatasetMapper.

        Args:
            dataset_dict: one detectron2 dataset record.

        Returns:
            dict or None: the parent's output (None when the crop holds no labelled part pixel).
        """
        return SemanticObjPartDatasetMapper.__call__(self, dataset_dict)

    def __call__(self, dataset_dict):
        """Map one record of either task.

        Args:
            dataset_dict: detectron2 record. Material (DMS) records have task == "material" and
                "material_sem_seg_file_name"; any other record is treated as a part record.

        Returns:
            dict or None: with "image" (3, H, W) uint8, "obj_part_sem_seg", "sem_seg" and "material_sem_seg"
            (all (H, W) long, same shape), and "task". None means "skip this sample" (detectron2 then draws
            another), e.g. a training crop with no labelled pixel.
        """
        if dataset_dict.get("task") == "material":
            return self.map_material(dataset_dict)
        out = self._part_call(dataset_dict)
        if out is not None:
            out["task"] = "part"
            # A part image has no material labels: an all-ignore map of the same (padded) shape as sem_seg.
            out["material_sem_seg"] = torch.full_like(out["sem_seg"], MATERIAL_IGNORE)
        return out

    def map_material(self, dataset_dict):
        """Map a material (DMS) record: image + material labels, with all-ignore part and object maps.

        Args:
            dataset_dict: record with "file_name" (image) and "material_sem_seg_file_name" (uint16 label PNG,
                65535 = ignore). Its "task" is already "material" and is kept.

        Returns:
            dict or None: the record plus "image" (3, H, W), "material_sem_seg" (H, W) long, and
            "sem_seg" / "obj_part_sem_seg" (H, W) filled with self.ignore_label (the part dataset's ignore
            value, which is what the part losses expect). None during training if the crop has no
            labelled material pixel.
        """
        dataset_dict = copy.deepcopy(dataset_dict)  # the caller's record is reused across epochs: don't mutate
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        utils.check_image_size(dataset_dict, image)
        # uint16 labels: torch/PIL transforms don't take uint16, so go through double (as the parent does)
        material = utils.read_image(dataset_dict["material_sem_seg_file_name"]).astype("double")

        # The material map rides in the sem_seg slot, so geometric augmentations (resize, crop, flip) are
        # applied to it exactly as to an object map (nearest-neighbour for segmentation maps). AugInput2 also
        # carries a part map; an all-ignore dummy is passed so every transform has something to apply to.
        # Note: the category-area crop constraint reads sem_seg, so here it acts on material labels.
        aug_input = T.AugInput2(image, sem_seg=material, part_sem_seg=np.full_like(material, MATERIAL_IGNORE))
        aug_input, _ = T.apply_transform_gens(self.tfm_gens, aug_input)
        image, material = aug_input.image, aug_input.sem_seg
        if self.is_train and (material == MATERIAL_IGNORE).all():
            return None  # the crop holds no labelled pixel

        image = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))  # HWC -> CHW
        material = torch.as_tensor(material.astype("long"))
        # Same padding scheme as the parent: SIZE_DIVISIBILITY (training only; -1 at test) is used as the fixed
        # target side, padding right/bottom up to it. Image padded with grey 128, labels with ignore.
        if self.size_divisibility > 0:
            image_size = (image.shape[-2], image.shape[-1])
            dataset_dict["ori_size"] = image_size  # size before padding
            padding_size = [0, self.size_divisibility - image_size[1], 0, self.size_divisibility - image_size[0]]
            image = F.pad(image, padding_size, value=128).contiguous()
            material = F.pad(material, padding_size, value=MATERIAL_IGNORE).contiguous()

        dataset_dict["image"] = image
        dataset_dict["material_sem_seg"] = material.long()
        # No object / part labels on a material image. These maps use the PART dataset's ignore value (not
        # 65535), because they are consumed by the part code paths; the task tag keeps them out of its loss.
        dataset_dict["sem_seg"] = torch.full_like(material, self.ignore_label).long()
        dataset_dict["obj_part_sem_seg"] = torch.full_like(material, self.ignore_label).long()
        return dataset_dict


class PartImagenetMaterialDatasetMapper(PartImagenetDatasetMapper):
    """PartImageNet parts + DMS materials ("partimagenet_material"): the same routing as
    SemanticObjPartMaterialDatasetMapper on top of the PartImageNet part mapper."""

    # Borrow the routing and material mapping as plain functions (no inheritance from the Pascal/ADE mapper);
    # they only rely on attributes PartImagenetDatasetMapper also defines, plus _part_call below.
    __call__ = SemanticObjPartMaterialDatasetMapper.__call__
    map_material = SemanticObjPartMaterialDatasetMapper.map_material

    def _part_call(self, dataset_dict):
        """Map a part record with the PartImageNet part mapper (see SemanticObjPartMaterialDatasetMapper)."""
        return PartImagenetDatasetMapper.__call__(self, dataset_dict)
