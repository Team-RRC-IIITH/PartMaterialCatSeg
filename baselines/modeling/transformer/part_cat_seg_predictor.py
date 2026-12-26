# Copyright (c) Facebook, Inc. and its affiliates.
# Modified by Bowen Cheng from: https://github.com/facebookresearch/detr/blob/master/models/detr.py
# Modified by Jian Ding from: https://github.com/facebookresearch/MaskFormer/blob/main/mask_former/modeling/transformer/transformer_predictor.py
"""PartCATSeg predictor: text embeddings, CLIP plumbing and the call into the Aggregator.

What lives here (and what does not):

* CLIP itself (``self.clip_model``). The meta-architecture calls ``clip_model.encode_image`` for the
  dense image features; this module uses ``clip_model.encode_text`` to build the text banks.
* The text banks, built once in ``__init__`` from the dataset's class names:
    - E_po: part + object names (pathway ① "part+object"), ``text_part_obj_features[_test]``;
    - E_s:  the original ``"object's part"`` names (pathway ② "object-specific part"),
      ``text_specific_part_features[_test]``.
  Each is encoded with every prompt template, giving shape (num_classes, P, C):
  P = number of templates (80 for "imagenet"), C = CLIP text embedding width.
* Index maps between the three vocabularies (``init_metadata``), used by the Aggregator and the loss.
* The ``Aggregator`` (``self.transformer``, in part_cat_seg_model.py), which builds the cost volumes,
  aggregates them with the appearance guidance and decodes logits.
* Optionally (``MODEL.RADIO.TEXT_COST``) the RADIO "dual cost volume" for pathway ②:
  ``radio_text_cost_volume()`` turns the backbone's ``radio_text`` features into a second cost
  volume, which the Aggregator adds to the CLIP one scaled by ``radio_gain``.
"""
import fvcore.nn.weight_init as weight_init
import torch
from detectron2.data import MetadataCatalog
from torch import nn
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.layers import Conv2d

from .part_cat_seg_model import Aggregator
from baselines.third_party import clip
from baselines.third_party import imagenet_templates
from collections import defaultdict
import numpy as np
import open_clip


class PartCATSegPredictor(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        clip_pretrained: str,
        prompt_ensemble_type: str,
        text_guidance_dim: int,
        text_guidance_proj_dim: int,
        appearance_guidance_dim: int,
        appearance_guidance_proj_dim: int,
        prompt_depth: int,
        prompt_length: int,
        decoder_dims: list,
        decoder_guidance_dims: list,
        decoder_guidance_proj_dims: list,
        num_heads: int,
        num_layers: tuple,
        hidden_dims: tuple,
        pooling_sizes: tuple,
        feature_resolution: tuple,
        window_sizes: tuple,
        attention_type: str,
        train_dataset: str,
        test_dataset: str,
        bg_on: bool,
        prompt_learner: None,
        radio_text_cost: bool = False,
        radio_text_cache: str = "",
    ):
        """
        Args:
            clip_pretrained: CLIP variant, e.g. "ViT-B/16" (OpenAI, via third_party/clip.py) or
                "ViT-H"/"ViT-G" (OpenCLIP; not installed in this env).
            prompt_ensemble_type: template set: "imagenet", "imagenet_select" or "single".
            text_guidance_dim / text_guidance_proj_dim: text guidance width in / out of the projection Tg.
            appearance_guidance_dim / appearance_guidance_proj_dim: width of the coarsest backbone
                guidance map (res4) in / out of its projection (G24 in the figure).
            prompt_depth, prompt_length: visual prompt-tuning settings passed to clip.load.
            decoder_dims: channel widths of the two upsampling decoder stages.
            decoder_guidance_dims / decoder_guidance_proj_dims: widths of the res3/res2 guidance maps
                in / out of their projections (G48, G96).
            num_heads, num_layers, hidden_dims, pooling_sizes, feature_resolution, window_sizes,
                attention_type: Aggregator settings (see Aggregator in part_cat_seg_model.py).
            train_dataset / test_dataset: registered dataset names; their metadata provide the
                class vocabularies (see init_metadata).
            bg_on: append a background ("non-object") text embedding to every text bank.
            prompt_learner: unused (from_config always passes None).
            radio_text_cost: build the RADIO dual cost volume for pathway ② (MODEL.RADIO.TEXT_COST).
            radio_text_cache: path of the file written by export_radio_text_cache.py.
        """
        super().__init__()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        # the TEST dataset's ignore label is used to size the index maps of both train and test
        self.ignore_label = MetadataCatalog.get(test_dataset).ignore_label
        # parse "<obj>'s <part>" names into part / object lists and index maps (train_* and test_*)
        self.init_metadata(train_dataset, "train")
        self.init_metadata(test_dataset, "test")

        self.tokenizer = None
        if clip_pretrained == "ViT-G" or clip_pretrained == "ViT-H":
            # for OpenCLIP models
            name, pretrain = ('ViT-H-14', 'laion2b_s32b_b79k') if clip_pretrained == 'ViT-H' else (
                'ViT-bigG-14', 'laion2b_s39b_b160k')
            clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
                name,
                pretrained=pretrain,
                device=device,
                force_image_size=336,)

            self.tokenizer = open_clip.get_tokenizer(name)
        else:
            # for OpenAI models
            clip_model, clip_preprocess = clip.load(
                clip_pretrained, device=device, jit=False, prompt_depth=prompt_depth, prompt_length=prompt_length)

        self.prompt_ensemble_type = prompt_ensemble_type

        # Prompt templates such as "a photo of a {}." Each class name is put into every template and
        # each sentence is encoded separately (see class_embeddings), so P = len(prompt_templates) is
        # kept as its own dimension of the text embeddings rather than averaged away; the Aggregator's
        # cost-embedding convs (conv1/conv2) take those P cosine maps as input channels.
        if self.prompt_ensemble_type == "imagenet_select":
            prompt_templates = imagenet_templates.IMAGENET_TEMPLATES_SELECT
        elif self.prompt_ensemble_type == "imagenet":
            prompt_templates = imagenet_templates.IMAGENET_TEMPLATES
        elif self.prompt_ensemble_type == "single":
            prompt_templates = ['A photo of a {} in the scene',]
        else:
            raise NotImplementedError
        self.bg_on = bg_on

        if self.bg_on:
            # Background ("non-object") text vector, appended as the last class of every text bank.
            # It is drawn at random HERE, and class_embeddings (no_grad) bakes its current value into
            # the text features computed just below. Those features are plain tensors made once, so:
            #   * the parameter receives no gradient through them and never trains;
            #   * a checkpoint's copy, loaded after __init__, does not reach the cached features.
            # The background vector actually used is therefore fixed by the RNG state at this point
            # (cfg.SEED and every random draw made before it). That is why radio_backbone.py builds its
            # MLP inside torch.random.fork_rng and why infer_image.load_model seeds before build_model.
            self.non_object_embedding = nn.Parameter(
                torch.empty(1, clip_model.text_projection.shape[-1])
            )
            nn.init.normal_(
                self.non_object_embedding.data,
                std=clip_model.transformer.width ** -0.5,
            )

        # Text banks. class_embeddings returns (P, N(+1 bg), C); permute -> (N(+1), P, C).
        # E_po: generic part names followed by object names, in that order. The Aggregator relies on
        # it: the first num_part_classes rows are parts, the rest objects (+ background last).
        self.text_part_obj_features = self.class_embeddings(
            self.train_part_classes + self.train_obj_in_part_classes, 
            prompt_templates, clip_model
        ).permute(1, 0, 2).float()

        # E_s: the original "<obj>'s <part>" names (+ background last)
        self.text_specific_part_features = self.class_embeddings(
            self.train_ori_text_classes,
            prompt_templates, clip_model
        ).permute(1, 0, 2).float()

        # same two banks for the test vocabulary (can differ from train, e.g. zero-shot novel classes)
        self.text_part_obj_features_test = self.class_embeddings(
            self.test_part_classes + self.test_obj_in_part_classes,
            prompt_templates, clip_model
        ).permute(1, 0, 2).float()

        self.text_specific_part_features_test = self.class_embeddings(
            self.test_ori_text_classes,
            prompt_templates, clip_model
        ).permute(1, 0, 2).float()

        self.clip_model = clip_model.float()
        self.clip_preprocess = clip_preprocess

        transformer = Aggregator(
            text_guidance_dim=text_guidance_dim,
            text_guidance_proj_dim=text_guidance_proj_dim,
            appearance_guidance_dim=appearance_guidance_dim,
            appearance_guidance_proj_dim=appearance_guidance_proj_dim,
            decoder_dims=decoder_dims,
            decoder_guidance_dims=decoder_guidance_dims,
            decoder_guidance_proj_dims=decoder_guidance_proj_dims,
            num_layers=num_layers,
            nheads=num_heads,
            hidden_dim=hidden_dims,
            pooling_size=pooling_sizes,
            feature_resolution=feature_resolution,
            window_size=window_sizes,
            attention_type=attention_type,
            prompt_channel=len(prompt_templates)  # input channels of conv1/conv2 = P templates
        )
        self.transformer = transformer

        # Optional second object-specific-part cost volume from RADIO's text-aligned patch features
        # (MODEL.RADIO.TEXT_COST; RADIOBackbone supplies them as guidance key "radio_text"). It is added to
        # the embedded CLIP cost through a per-channel gain that starts at zero, so a model built with it
        # behaves exactly like one without until the gain is trained. Off by default: nothing is created.
        self.radio_text_cost = radio_text_cost
        if radio_text_cost:
            cache = torch.load(radio_text_cache, map_location="cpu")
            if cache["templates"] != prompt_ensemble_type:
                raise ValueError(f"{radio_text_cache} embeds names with {cache['templates']!r} templates, "
                                 f"MODEL.PROMPT_ENSEMBLE_TYPE is {prompt_ensemble_type!r}")
            for prefix in ("train", "test"):
                names = getattr(self, f"{prefix}_ori_text_classes")
                missing = [n for n in names if n not in cache["text"]]
                if missing:
                    raise KeyError(f"{len(missing)} {prefix} class names not in {radio_text_cache} (e.g. "
                                   f"{missing[:3]}): run export_radio_text_cache.py with this vocabulary")
                self.register_buffer(f"radio_text_{prefix}",
                                     torch.stack([cache["text"][n] for n in names]).float(), persistent=False)
            self.transformer.radio_gain = nn.Parameter(torch.zeros(1, self.transformer.hidden_dim, 1, 1, 1))

    def radio_text_cost_volume(self, feats, text, size, num_text):
        """feats [B, D, h, w] unit RADIO text-aligned patch features, text [T, D] -> [B, 1, num_text, H, W]:
        template-averaged cosine, resized to the CLIP grid, z-scored per pixel over the T classes, plus a
        zero plane for the background class when num_text > T.

        This is the second ("dual") cost volume of pathway ②. The z-score puts it on a comparable,
        class-relative scale; the Aggregator adds it after cost_corr_embed, times radio_gain.

        Args:
            feats: the backbone's "radio_text" output, (B, D, h, w), e.g. D = 1536, h = w = 32.
            text: cached per-class text embeddings (one vector per class, already averaged over
                the templates), (T, D).
            size: (H, W) of the CLIP cost grid to resize to (x.shape[-2:], 24x24 for ViT-B/16).
            num_text: number of classes in the CLIP specific-part bank (T, or T + 1 with background).

        Returns:
            (B, 1, num_text, H, W): one "prompt" channel, so it broadcasts over the hidden channels
            of the embedded cost (B, hidden, T, H, W) when multiplied by radio_gain (1, hidden, 1, 1, 1).
        """
        # dot product per pixel and class: (B, D, h, w) x (T, D) -> (B, T, h, w)
        s = torch.einsum("bdhw,td->bthw", feats, text.to(feats.dtype))
        if tuple(s.shape[-2:]) != tuple(size):
            s = F.interpolate(s, size=tuple(size), mode="bilinear", align_corners=False)
        s = (s - s.mean(1, keepdim=True)) / (s.std(1, keepdim=True, unbiased=False) + 1e-6)
        if num_text > s.shape[1]:
            s = torch.cat([s, s.new_zeros(s.shape[0], num_text - s.shape[1], *s.shape[2:])], dim=1)
        return s.unsqueeze(1)  # (B, num_text, H, W) -> (B, 1, num_text, H, W)

    @classmethod
    def from_config(cls, cfg):  # , in_channels, mask_classification):
        """Map config keys to ``__init__`` arguments (Detectron2 ``@configurable`` convention).

        Only DATASETS.TRAIN[0] and DATASETS.TEST[0] provide the vocabularies; further datasets in
        those lists are not seen by the predictor.
        """
        ret = {}

        ret["clip_pretrained"] = cfg.MODEL.SEM_SEG_HEAD.CLIP_PRETRAINED
        ret["prompt_ensemble_type"] = cfg.MODEL.PROMPT_ENSEMBLE_TYPE

        # Aggregator parameters:
        ret["text_guidance_dim"] = cfg.MODEL.SEM_SEG_HEAD.TEXT_GUIDANCE_DIM
        ret["text_guidance_proj_dim"] = cfg.MODEL.SEM_SEG_HEAD.TEXT_GUIDANCE_PROJ_DIM
        ret["appearance_guidance_dim"] = cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM
        ret["appearance_guidance_proj_dim"] = cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_PROJ_DIM

        ret["decoder_dims"] = cfg.MODEL.SEM_SEG_HEAD.DECODER_DIMS
        ret["decoder_guidance_dims"] = cfg.MODEL.SEM_SEG_HEAD.DECODER_GUIDANCE_DIMS
        ret["decoder_guidance_proj_dims"] = cfg.MODEL.SEM_SEG_HEAD.DECODER_GUIDANCE_PROJ_DIMS

        ret["prompt_depth"] = cfg.MODEL.SEM_SEG_HEAD.PROMPT_DEPTH
        ret["prompt_length"] = cfg.MODEL.SEM_SEG_HEAD.PROMPT_LENGTH

        ret["num_layers"] = cfg.MODEL.SEM_SEG_HEAD.NUM_LAYERS
        ret["num_heads"] = cfg.MODEL.SEM_SEG_HEAD.NUM_HEADS
        ret["hidden_dims"] = cfg.MODEL.SEM_SEG_HEAD.HIDDEN_DIMS
        ret["pooling_sizes"] = cfg.MODEL.SEM_SEG_HEAD.POOLING_SIZES
        ret["feature_resolution"] = cfg.MODEL.SEM_SEG_HEAD.FEATURE_RESOLUTION
        ret["window_sizes"] = cfg.MODEL.SEM_SEG_HEAD.WINDOW_SIZES
        ret["attention_type"] = cfg.MODEL.SEM_SEG_HEAD.ATTENTION_TYPE
        ret["train_dataset"] = cfg.DATASETS.TRAIN[0]
        ret["test_dataset"] = cfg.DATASETS.TEST[0]
        ret["bg_on"] = cfg.MODEL.SEM_SEG_HEAD.BG_ON
        ret["prompt_learner"] = None
        rcfg = cfg.MODEL.get("RADIO", None)
        if rcfg is not None and rcfg.get("TEXT_COST", False):
            if cfg.MODEL.BACKBONE.NAME != "RADIOBackbone":
                raise ValueError("MODEL.RADIO.TEXT_COST needs MODEL.BACKBONE.NAME RADIOBackbone")
            ret["radio_text_cost"] = True
            ret["radio_text_cache"] = rcfg.get("TEXT_CACHE", "")
        return ret

    def init_metadata(self, dataset_name, prefix):
        """Parse a dataset's ``"<obj>'s <part>"`` class names into vocabularies and index maps.

        Sets attributes named ``f"{prefix}_..."`` (prefix is "train" or "test"). Example with
        stuff_classes = ["cat's head", "cat's leg", "dog's head"] and obj_classes = ["cat", "dog", "sky"]:

        * ``ori_text_classes``      ["cat's head", "cat's leg", "dog's head"]  (pathway ② names, E_s)
        * ``text_classes``          ["cat head", "cat leg", "dog head"]         ("'s" removed)
        * ``part_classes``          ["head", "leg"]          sorted unique parts   (first part of E_po)
        * ``obj_in_part_classes``   ["cat", "dog"]           sorted unique objects (rest of E_po)
        * ``obj_classes``           the dataset's object list, as given (may include part-less objects)
        * ``text_to_part_map``      class index -> part index; tensor of length ignore_label + 1
        * ``obj_to_obj_in_part_map`` dataset object index -> obj_in_part index ("sky" -> ignore_label)
        * ``text_to_obj_in_part_map`` class index -> obj_in_part index
        * ``class_to_part``, ``obj_to_obj_in_part``, ``obj_in_part_to_text``: the same maps as dicts
          (the last one is object -> list of its class indices).

        Args:
            dataset_name: registered dataset whose metadata has ``stuff_classes`` and ``obj_classes``.
            prefix: "train" or "test".
        """
        text_classes = MetadataCatalog.get(dataset_name).stuff_classes
        setattr(self, f"{prefix}_ori_text_classes", text_classes)

        # Create generalized and object-specific classes
        setattr(self, f"{prefix}_text_classes", [c.replace("'s", "") for c in text_classes])
        setattr(self, f"{prefix}_obj_classes", MetadataCatalog.get(dataset_name).obj_classes)
        part_classes = sorted(list(set([c.split("'s")[1].strip() for c in text_classes])))
        setattr(self, f"{prefix}_part_classes", part_classes)
        obj_in_part_classes = sorted(list(set([c.split("'s")[0].strip() for c in text_classes])))
        setattr(self, f"{prefix}_obj_in_part_classes", obj_in_part_classes)

        # Maps for text to part, object to object-in-part, etc.
        # These two maps are indexed directly with label maps (e.g. `train_text_to_part_map[targets]` in
        # partcatseg.py), which contain the ignore value, so they are ignore_label + 1 long and every
        # unused entry (including the ignore value itself) maps to ignore_label.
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

        # class index -> object index; default value len(text_classes) is overwritten for every class below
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

        # objects that have no parts in this vocabulary map to ignore_label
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
            obj_class, _ = class_text.split("'s", maxsplit=1)
            obj_in_part_index = obj_in_part_classes.index(obj_class)
            obj_in_part_to_text[obj_in_part_index].append(index)
            getattr(self, f"{prefix}_text_to_obj_in_part_map")[index] = obj_in_part_index
        setattr(self, f"{prefix}_obj_in_part_to_text", obj_in_part_to_text)

        return None

    def forward(self, x, vis_guidance, test_text=None):
        """Run pathways ① and ② for one batch.

        Args:
            x: CLIP dense image features, (B, C, H, W) (H = W = 24 for ViT-B/16 at 384x384).
            vis_guidance: backbone output dict, keys in order "res2", "res3", "res4" (96, 48, 24 px),
                plus "radio_text" (B, D, h, w) as the last key when MODEL.RADIO.TEXT_COST is on.
            test_text: optional list of names to restrict the test vocabulary to. The same list is
                looked up in the part+object list and in the "<obj>'s <part>" list, so a name must
                be in both. PartCATSeg's meta-architecture never passes it.

        Returns:
            part_obj_logits: (B, T_po, 4H, 4W), T_po = parts + objects (+1 background).
            specific_part_logits: (B, T_s, 4H, 4W), T_s = "<obj>'s <part>" classes (+1 background).
            costs: dict of raw and embedded cost volumes (see Aggregator.forward).
        """

        # TODO: 2024.11.04
        # vis_guidance
        radio_text = vis_guidance.get("radio_text") if self.radio_text_cost else None
        # Appearance guidance list for the Aggregator, coarse -> fine. radio_text is not appearance
        # guidance (it is the dual cost for pathway ②), so it is left out. Reversing the
        # res2, res3, res4 dict order gives [res4 (24 px), res3 (48 px), res2 (96 px)]: vis[0] guides
        # the aggregator layers at the cost grid's resolution, vis[1:] the two 2x decoder stages.
        vis = [vis_guidance[k] for k in vis_guidance.keys() if k != "radio_text"][::-1]
        # Shapes below are from an older backbone (with DINOv2 ViT-S the three maps all have 384 channels,
        # with RADIO 1280); the spatial sizes 24 / 48 / 96 are what matters:
        # vis[0].shape: torch.Size([4, 1024, 24, 24])
        # vis[1].shape: torch.Size([4, 512, 48, 48])
        # vis[2].shape: torch.Size([4, 256, 96, 96])

        # Pick the vocabulary. The index maps get three leading singleton dims, (1, 1, 1, T), which the
        # Aggregator permutes and repeats to gather per-class part / object cost features.
        # [:len(text_classes)] cuts the ignore_label+1-long part map down to one entry per class.
        if self.training:
            part_obj_text = self.text_part_obj_features
            specific_part_text = self.text_specific_part_features
            part_index_map = self.train_text_to_part_map[None, None, None, :len(self.train_text_classes)]
            obj_index_map = self.train_text_to_obj_in_part_map[None, None, None, :]
            num_part_classes = len(self.train_part_classes)
        elif test_text is not None:
            part_obj_text = self.text_part_obj_features_test[[
                (self.test_part_classes + self.test_obj_in_part_classes).index(t) for t in test_text]]
            specific_part_text = self.text_specific_part_features_test[[
                self.test_ori_text_classes.index(t) for t in test_text]]
            part_index_map = self.test_text_to_part_map[None, None, None, :len(self.test_text_classes)]
            obj_index_map = self.test_text_to_obj_in_part_map[None, None, None, :]
            num_part_classes = len(self.test_part_classes)
        else:
            part_obj_text = self.text_part_obj_features_test
            specific_part_text = self.text_specific_part_features_test
            part_index_map = self.test_text_to_part_map[None, None, None, :len(self.test_text_classes)]
            obj_index_map = self.test_text_to_obj_in_part_map[None, None, None, :]
            num_part_classes = len(self.test_part_classes)

        # (T, P, C) -> (B, T, P, C): the same text bank for every image in the batch
        part_obj_text = part_obj_text.repeat(x.shape[0], 1, 1, 1)
        specific_part_text = specific_part_text.repeat(x.shape[0], 1, 1, 1)
        extra_cost = None
        if radio_text is not None:
            # dual cost volume: cached RADIO text vectors for the same class list as specific_part_text
            if self.training:
                rtext = self.radio_text_train
            elif test_text is not None:
                rtext = self.radio_text_test[[self.test_ori_text_classes.index(t) for t in test_text]]
            else:
                rtext = self.radio_text_test
            extra_cost = self.radio_text_cost_volume(radio_text, rtext, x.shape[-2:], specific_part_text.shape[1])
        part_obj_out, specific_part_out, costs = self.transformer(
            x, 
            part_obj_text, 
            specific_part_text, 
            vis,  # appearance guidance
            part_index_map, 
            obj_index_map,
            num_part_classes,
            extra_specific_cost=extra_cost,
        )
        return part_obj_out, specific_part_out, costs

    @torch.no_grad()
    def class_embeddings(self, classnames, templates, clip_model):
        """Encode class names with CLIP's text encoder, one embedding per (template, class).

        A name containing ", " is treated as a list of synonyms (e.g. "mug, cup"): every synonym is put
        into every template, and the synonyms' embeddings are averaged per template.

        Args:
            classnames: list of N class names.
            templates: list of P prompt templates, each with one "{}".
            clip_model: CLIP model whose ``encode_text`` is used.

        Returns:
            (P, N, C) unit-norm text embeddings, or (P, N + 1, C) when ``bg_on``: the normalised
            ``non_object_embedding`` is appended as the last class, identical for every template.
            Runs under no_grad, so the result is a constant (see the note in __init__).
        """
        zeroshot_weights = []
        for classname in classnames:
            if ', ' in classname:
                classname_splits = classname.split(', ')
                texts = []
                for template in templates:
                    for cls_split in classname_splits:
                        texts.append(template.format(cls_split))
            else:
                # format with class
                texts = [template.format(classname) for template in templates]

            # .cuda() is hard-coded here (not self.device)
            if self.tokenizer is not None:
                texts = self.tokenizer(texts).cuda()
            else:
                texts = clip.tokenize(texts).cuda()
            class_embeddings = clip_model.encode_text(texts)  # (number of sentences, C)
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            # Synonyms: the sentences were built template-major (all synonyms of template 0, then of
            # template 1, ...), so reshape to (P, n_synonyms, C) and average the synonyms -> (P, C)
            if len(templates) != class_embeddings.shape[0]:
                class_embeddings = class_embeddings.reshape(
                    len(templates), -1, class_embeddings.shape[-1]).mean(dim=1)
                class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings
            zeroshot_weights.append(class_embedding)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).cuda()  # N x (P, C) -> (P, N, C)
        if self.bg_on:
            non_object_text_features = (
                self.non_object_embedding
                / self.non_object_embedding.norm(dim=-1, keepdim=True)
            )
            # (1, C) -> (1, 1, C) -> (P, 1, C), concatenated on the class axis -> (P, N + 1, C)
            zeroshot_weights = torch.cat([zeroshot_weights, non_object_text_features.unsqueeze(
                0).repeat(len(zeroshot_weights), 1, 1).cuda()], dim=-2)
        return zeroshot_weights
