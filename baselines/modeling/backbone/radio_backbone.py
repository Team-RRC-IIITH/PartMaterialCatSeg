"""C-RADIOv4 as the appearance-guidance backbone, in place of DINOv2 ViT-S/14 (DINOv2Backbone).

Why: a frozen C-RADIOv4-H plus a 3-layer conv head scores 51.5 part mIoU on PACO tabletop test at 384²
(53.6 at 768²), against 32.3 for PartMaterialCATSeg with DINOv2 guidance (results/samsung_part_material_radio/).

Same interface as DINOv2Backbone: returns {"res2", "res3", "res4"} at 96/48/24 px, made by bilinear
resizing of one patch-token map. Differences:
  * channels are RADIO's 1280 (set MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM and DECODER_GUIDANCE_DIMS to
    1280; the three guidance-projection convs then start untrained, everything else loads unchanged);
  * RADIO is FROZEN, kept in bf16 and run under no_grad: 653 M params are too many to fine-tune on one 24 GB
    GPU, and SOLVER.BACKBONE_MULTIPLIER is ignored;
  * RADIO is NOT a registered submodule, so its weights stay out of state_dict(), checkpoints (2.6 GB each
    otherwise) and the optimizer, and model.to() does not move it: it follows the input's device on the
    first forward. It is reloaded from torch.hub's cache ($TORCH_HOME/hub) every time the model is built.
  * RADIO expects RGB in [0, 1] and normalises internally; the meta-arch hands the backbone images
    normalised with MODEL.PIXEL_MEAN/STD, so that normalisation is undone here.

Needs timm >= 1.0 (RADIO's code imports timm.layers.AttentionPoolLatent); the env's timm 0.9.1 is too old.

Config (MODEL.RADIO): VERSION (default "c-radio_v4-h"), RESOLUTION (input side, default 512 -> 32x32
tokens, the same grid as DINOv2's 448/14).

TEXT_COST (default False) adds one more output, "radio_text": every patch token passed through RADIO's
SigLIP2-g *summary* (CLS) adaptor MLP, unit-normalised, [B, 1536, 32, 32]. Those features are text-aligned
(results/radio_dualcost_zeroshot/: 17.7 zero-shot part mIoU on PACO val vs 11.7 for CLIP's raw cost), and
the predictor turns them into a second object-specific-part cost volume. The MLP comes from TEXT_CACHE
(export_radio_text_cache.py), so SigLIP2's text tower is never loaded here; it is frozen and, like RADIO,
not a submodule. Off by default, and the output dict is then exactly as before.
"""
import os
import sys
import torch
import torch.nn.functional as F
from detectron2.modeling import Backbone, ShapeSpec, BACKBONE_REGISTRY


@BACKBONE_REGISTRY.register()
class RADIOBackbone(Backbone):
    def __init__(self, cfg, input_shape):
        super().__init__()
        rcfg = cfg.MODEL.get("RADIO", None)
        self.version = rcfg.get("VERSION", "c-radio_v4-h") if rcfg is not None else "c-radio_v4-h"
        self.resolution = int(rcfg.get("RESOLUTION", 512)) if rcfg is not None else 512
        model = torch.hub.load("NVlabs/RADIO", "radio_model", version=self.version, progress=False,
                               skip_validation=True, trust_repo=True)
        model.eval().to(torch.bfloat16)
        for p in model.parameters():
            p.requires_grad = False
        self.__dict__["radio"] = model  # deliberately not a submodule: see the module docstring
        self.embed_dim = model.embed_dim if hasattr(model, "embed_dim") else 1280
        if cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM != self.embed_dim:
            raise ValueError(f"RADIOBackbone gives {self.embed_dim} channels: set "
                             f"MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM {self.embed_dim} "
                             f"(and DECODER_GUIDANCE_DIMS [{self.embed_dim}, {self.embed_dim}])")
        self.register_buffer("pixel_mean", torch.tensor(cfg.MODEL.PIXEL_MEAN).view(1, -1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(cfg.MODEL.PIXEL_STD).view(1, -1, 1, 1), False)

        self.text_cost = bool(rcfg.get("TEXT_COST", False)) if rcfg is not None else False
        if self.text_cost:
            self.__dict__["text_mlp"] = load_text_mlp(rcfg.get("TEXT_CACHE", ""), self.version)

        self._out_features = ["res2", "res3", "res4"]
        self._out_feature_channels = {k: self.embed_dim for k in self._out_features}
        self._out_feature_strides = {"res2": 4, "res3": 8, "res4": 16}

    def forward(self, images):
        x = images.tensor if hasattr(images, "tensor") else images
        x = ((x * self.pixel_std + self.pixel_mean) / 255.0).clamp(0, 1)  # back to RGB in [0, 1]
        x = F.interpolate(x, size=(self.resolution, self.resolution), mode="bilinear", align_corners=False)
        radio = self.__dict__["radio"]
        if next(radio.parameters()).device != x.device:
            radio.to(x.device)
        with torch.no_grad(), torch.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                                             enabled=x.device.type == "cuda"):
            out = radio(x.to(torch.bfloat16) if x.device.type != "cuda" else x, feature_fmt="NCHW")
        feats = out[1] if isinstance(out, (tuple, list)) else out["backbone"][1]
        feats = feats.float()
        sizes = {"res2": 96, "res3": 48, "res4": 24}
        ret = {k: F.interpolate(feats, size=(s, s), mode="bilinear", align_corners=False) for k, s in sizes.items()}
        if self.text_cost:
            mlp = self.__dict__["text_mlp"]
            if next(mlp.parameters()).device != x.device:
                mlp.to(x.device)
            b, c, h, w = feats.shape
            with torch.no_grad(), torch.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                                                 enabled=x.device.type == "cuda"):
                t = mlp(feats.flatten(2).transpose(1, 2))           # B, h*w, D
            t = F.normalize(t.float(), dim=-1)
            ret["radio_text"] = t.transpose(1, 2).reshape(b, -1, h, w)  # last key: predictors skip it
        return ret

    def output_shape(self):
        return {name: ShapeSpec(channels=self._out_feature_channels[name], stride=self._out_feature_strides[name])
                for name in self._out_features}


def load_text_mlp(cache_path, version):
    """RADIO's SigLIP2-g summary MLP, rebuilt from export_radio_text_cache.py's file with RADIO's own
    factory, frozen, fp32, and checked against the reference output saved at export time."""
    if not cache_path or not os.path.isfile(cache_path):
        raise FileNotFoundError(f"MODEL.RADIO.TEXT_CACHE {cache_path!r} not found: run export_radio_text_cache.py")
    cache = torch.load(cache_path, map_location="cpu")
    if cache["version"] != version:
        raise ValueError(f"{cache_path} is for {cache['version']}, the backbone is {version}")
    hub_dir = os.path.join(torch.hub.get_dir(), "NVlabs_RADIO_main")
    if "radio" not in sys.modules and hub_dir not in sys.path:
        sys.path.insert(0, hub_dir)
    from radio.adaptor_module_factory import create_mlp_from_config
    m = cache["mlp"]
    # fork_rng: building the MLP's Linear layers draws random init values (overwritten by load_state_dict).
    # Without the fork that shifts the global RNG stream, so every module built afterwards, including the
    # predictor's background text vector (drawn at init and baked into the text features), would differ
    # from the plain RADIO-guidance model built with the same SEED.
    with torch.random.fork_rng(devices=[]):
        mlp = create_mlp_from_config(m["version"], *m["dims"], is_summary=True)
    mlp.load_state_dict(m["state"])
    mlp.eval()
    for p in mlp.parameters():
        p.requires_grad = False
    with torch.no_grad():
        err = (mlp(m["check_x"]) - m["check_y"]).abs().max().item()
    if err > 1e-4:
        raise RuntimeError(f"rebuilt RADIO text MLP differs from the exported one by {err}")
    return mlp
