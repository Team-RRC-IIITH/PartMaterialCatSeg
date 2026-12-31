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

SCRA_TAU > 0 replaces RADIO's last block by RADSeg's Self-Correlating Recursive Attention (radio_scra.py) for
the features chosen by SCRA_GUIDANCE (res2/res3/res4) and SCRA_TEXT ("radio_text"); the other set keeps the
original block. Both sets come out of one RADIO pass (only the last block runs twice). Shapes are unchanged, so
the guidance projections and checkpoints are compatible. SCRA_TAU 0 (default) leaves the code path untouched.

Background: what the "summary MLP" is. RADIO is distilled from several teacher models. For each teacher it
keeps an adaptor with two small MLPs: a *summary* MLP (RADIO's summary/CLS token -> that teacher's global
image embedding) and a *feature* MLP (patch tokens -> that teacher's dense features). SigLIP2's global
embedding lives in the same space as SigLIP2's text embeddings, so feeding every *patch* token (instead of the
CLS token) through the SigLIP2-g summary MLP gives one text-comparable vector per patch. That is what
"radio_text" is. (The dense feature adaptor, by contrast, was measured to be barely text-aligned.)

Reading order for a student: RADIOBackbone.__init__ (load + freeze RADIO, optional text MLP, optional SCRA
patch) -> RADIOBackbone.forward (undo normalisation, run RADIO, resize to res2/3/4, optional radio_text) ->
load_text_mlp (how the summary MLP is rebuilt and checked).
"""
import os
import sys
import torch
import torch.nn.functional as F
from detectron2.modeling import Backbone, ShapeSpec, BACKBONE_REGISTRY


@BACKBONE_REGISTRY.register()
class RADIOBackbone(Backbone):
    """Frozen C-RADIO appearance-guidance backbone (drop-in for DINOv2Backbone).

    Selected with MODEL.BACKBONE.NAME "RADIOBackbone". Produces multi-scale guidance maps for the
    cost-aggregation head and, optionally, text-aligned per-patch features ("radio_text").

    Attributes:
        version: torch.hub RADIO version string, e.g. "c-radio_v4-h".
        resolution: side length RADIO sees; the input is resized to resolution x resolution.
        text_cost: whether forward() also returns "radio_text".
        scra_tau: SCRA temperature; 0 disables SCRA.
        scra_sets: None without SCRA, else (n_sets, guidance_set_idx, text_set_idx), see __init__.
        embed_dim: channel count of RADIO's patch features (1280 for c-radio_v4-h).
    """

    def __init__(self, cfg, input_shape):
        """Load RADIO from torch.hub, freeze it, and optionally build the text MLP and SCRA patch.

        Args:
            cfg: detectron2 CfgNode. Reads MODEL.RADIO.* (VERSION, RESOLUTION, TEXT_COST, TEXT_CACHE,
                SCRA_TAU, SCRA_GUIDANCE, SCRA_TEXT), MODEL.PIXEL_MEAN/STD and
                MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM.
            input_shape: detectron2 ShapeSpec of the input; unused (kept for the registry signature).

        Raises:
            ValueError: on an inconsistent SCRA setting, or if APPEARANCE_GUIDANCE_DIM != RADIO's width.
        """
        super().__init__()
        # Each MODEL.RADIO key falls back to its default if the RADIO node (or the key) is missing.
        rcfg = cfg.MODEL.get("RADIO", None)
        self.version = rcfg.get("VERSION", "c-radio_v4-h") if rcfg is not None else "c-radio_v4-h"
        self.resolution = int(rcfg.get("RESOLUTION", 512)) if rcfg is not None else 512
        self.text_cost = bool(rcfg.get("TEXT_COST", False)) if rcfg is not None else False
        # SCRA flags, checked before the 2.6 GB RADIO load
        self.scra_tau = float(rcfg.get("SCRA_TAU", 0.0)) if rcfg is not None else 0.0
        scra_g = bool(rcfg.get("SCRA_GUIDANCE", False)) if rcfg is not None else False
        scra_t = bool(rcfg.get("SCRA_TEXT", False)) if rcfg is not None else False
        if self.scra_tau > 0 and not (scra_g or scra_t):
            raise ValueError("MODEL.RADIO.SCRA_TAU > 0 needs SCRA_GUIDANCE and/or SCRA_TEXT")
        if self.scra_tau > 0 and scra_t and not self.text_cost:
            raise ValueError("MODEL.RADIO.SCRA_TEXT needs MODEL.RADIO.TEXT_COST")
        model = torch.hub.load("NVlabs/RADIO", "radio_model", version=self.version, progress=False,
                               skip_validation=True, trust_repo=True)
        # Frozen and in bf16: halves memory for the ~653 M params; no gradients ever flow into RADIO.
        model.eval().to(torch.bfloat16)
        for p in model.parameters():
            p.requires_grad = False
        # Writing into __dict__ bypasses nn.Module.__setattr__, so RADIO is not registered as a child module:
        # it is invisible to state_dict() (no 2.6 GB per checkpoint), parameters() (the optimizer never sees
        # it) and model.to()/.cuda() (hence the lazy device move in forward()).
        self.__dict__["radio"] = model  # deliberately not a submodule: see the module docstring
        self.embed_dim = model.embed_dim if hasattr(model, "embed_dim") else 1280
        if cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM != self.embed_dim:
            raise ValueError(f"RADIOBackbone gives {self.embed_dim} channels: set "
                             f"MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM {self.embed_dim} "
                             f"(and DECODER_GUIDANCE_DIMS [{self.embed_dim}, {self.embed_dim}])")
        # Kept so forward() can undo the meta-arch's (x - mean) / std. Non-persistent (last arg False): they
        # follow model.to() but are not saved in checkpoints.
        self.register_buffer("pixel_mean", torch.tensor(cfg.MODEL.PIXEL_MEAN).view(1, -1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(cfg.MODEL.PIXEL_STD).view(1, -1, 1, 1), False)

        if self.text_cost:
            # The SigLIP2-g summary MLP; hidden from module registration exactly like RADIO (same reasons).
            self.__dict__["text_mlp"] = load_text_mlp(rcfg.get("TEXT_CACHE", ""), self.version)

        # SCRA: which RADIO feature set (index into the tau-major batch RADIO returns) feeds what.
        # One set when SCRA feeds everything RADIO is used for, else [original, SCRA].
        # scra_sets = (number of sets, set index for res2/3/4 guidance, set index for radio_text).
        # E.g. SCRA_GUIDANCE only with TEXT_COST: taus [0, tau] -> guidance uses set 1, radio_text set 0.
        self.scra_sets = None
        if self.scra_tau > 0:
            from .radio_scra import patch_radio
            g, t = scra_g, scra_t
            taus = [self.scra_tau] if (g and (t or not self.text_cost)) else [0.0, self.scra_tau]
            patch_radio(model, taus)  # swaps vit.blocks[-1] for SCRALastBlock(taus), in place
            scra_idx, plain_idx = len(taus) - 1, 0
            self.scra_sets = (len(taus), scra_idx if g else plain_idx, scra_idx if t else plain_idx)

        self._out_features = ["res2", "res3", "res4"]
        self._out_feature_channels = {k: self.embed_dim for k in self._out_features}
        # Nominal strides for detectron2's ShapeSpec; the maps are actually fixed 96/48/24 px (see forward()).
        self._out_feature_strides = {"res2": 4, "res3": 8, "res4": 16}

    def forward(self, images):
        """Run frozen RADIO and return the appearance-guidance maps.

        Args:
            images: ImageList or tensor (B, 3, H, W), normalised as (pixel - PIXEL_MEAN) / PIXEL_STD on a
                0-255 scale (any padding included).

        Returns:
            dict[str, Tensor], all fp32:
                "res2": (B, C, 96, 96), "res3": (B, C, 48, 48), "res4": (B, C, 24, 24), C = embed_dim (1280).
                    All three are bilinear resizes of the same RADIO patch-token map (32x32 at RESOLUTION 512).
                "radio_text" (only if TEXT_COST): (B, 1536, h, w), h = w = RESOLUTION / patch size (32 at 512);
                    per-patch SigLIP2-aligned features, L2-normalised along the channel dim.
        """
        x = images.tensor if hasattr(images, "tensor") else images
        # Undo the meta-arch's PIXEL_MEAN/STD normalisation: RADIO wants raw RGB in [0, 1] and applies its own
        # normalisation internally, so feeding it mean/std-normalised input would double-normalise.
        x = ((x * self.pixel_std + self.pixel_mean) / 255.0).clamp(0, 1)  # back to RGB in [0, 1]
        # Square resize to the configured side, whatever the input aspect ratio.
        x = F.interpolate(x, size=(self.resolution, self.resolution), mode="bilinear", align_corners=False)
        radio = self.__dict__["radio"]
        # Lazy device move: model.to(device) never reaches RADIO (not a submodule), so follow the input here,
        # once, on the first forward.
        if next(radio.parameters()).device != x.device:
            radio.to(x.device)
        # autocast on CPU too: RADIO's patch generator hands fp32 patches to its bf16 embedder, which only
        # autocast reconciles (the CUDA path is unchanged)
        with torch.no_grad(), torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            out = radio(x, feature_fmt="NCHW")
        # RADIO returns RadioOutput(summary, features), or a dict {"backbone": RadioOutput, <adaptor>: ...} when
        # the hub model carries adaptors. Index 1 = the patch features, (B, embed_dim, h, w) in NCHW.
        feats = out[1] if isinstance(out, (tuple, list)) else out["backbone"][1]
        feats = feats.float()
        text_feats = feats  # without SCRA, guidance and radio_text use the same features
        if self.scra_sets is not None:  # RADIO returned n * B samples, one block per tau (radio_scra.py)
            # SCRALastBlock concatenates its per-tau outputs along the batch dim, tau-major:
            # [all B images at taus[0], all B images at taus[1], ...], so chunk(n) splits them back per tau.
            n, gi, ti = self.scra_sets
            chunks = feats.chunk(n, 0)
            feats, text_feats = chunks[gi], chunks[ti]
        # Fixed output sizes, the same ones DINOv2Backbone gives, so the guidance-projection convs and the
        # aggregator's spatial sizes are unchanged when swapping backbones.
        sizes = {"res2": 96, "res3": 48, "res4": 24}
        ret = {k: F.interpolate(feats, size=(s, s), mode="bilinear", align_corners=False) for k, s in sizes.items()}
        if self.text_cost:
            feats = text_feats
            mlp = self.__dict__["text_mlp"]
            if next(mlp.parameters()).device != x.device:  # same lazy device move as RADIO above
                mlp.to(x.device)
            b, c, h, w = feats.shape
            # The MLP is a token-wise network, so flatten the grid into a sequence of h*w tokens of width c.
            # bf16 autocast only on CUDA (for speed); on CPU it runs in fp32.
            with torch.no_grad(), torch.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                                                 enabled=x.device.type == "cuda"):
                t = mlp(feats.flatten(2).transpose(1, 2))           # B, h*w, D
            # Unit-norm per patch, so a dot product with (unit-norm) SigLIP2 text embeddings is a cosine.
            t = F.normalize(t.float(), dim=-1)
            # Back to (B, D, h, w), D = 1536. It is kept at the native token grid (not resized to res2/3/4).
            # It is added last; predictors that use it pick it out by name ("radio_text") and drop it from
            # the guidance list, which is built from the remaining keys in order.
            ret["radio_text"] = t.transpose(1, 2).reshape(b, -1, h, w)  # last key: predictors skip it
        return ret

    def output_shape(self):
        """Detectron2 ShapeSpec per guidance level (radio_text is not listed).

        Returns:
            dict[str, ShapeSpec]: for "res2"/"res3"/"res4", channels = embed_dim and the nominal strides.
        """
        return {name: ShapeSpec(channels=self._out_feature_channels[name], stride=self._out_feature_strides[name])
                for name in self._out_features}


def load_text_mlp(cache_path, version):
    """RADIO's SigLIP2-g summary MLP, rebuilt from export_radio_text_cache.py's file with RADIO's own
    factory, frozen, fp32, and checked against the reference output saved at export time.

    Architecture (RADIO's "MLP2", built by its factory; dims come from the cache): Linear 1280 -> 1520, two
    residual blocks [LayerNorm, GELU, Linear 1520 -> 1520], final LayerNorm, GELU, Linear -> 1536 (~8.9 M params).

    Args:
        cache_path: path to the export_radio_text_cache.py file (MODEL.RADIO.TEXT_CACHE). Its "mlp" entry holds
            the factory "version", the "dims" args, the weights ("state") and a reference input/output pair
            ("check_x", "check_y").
        version: the backbone's RADIO version; must equal the version the cache was exported for.

    Returns:
        nn.Module: the summary MLP in eval mode with requires_grad False. Maps (..., 1280) -> (..., 1536).

    Raises:
        FileNotFoundError: no cache file. ValueError: cache made for another RADIO version.
        RuntimeError: the rebuilt MLP does not reproduce the reference output.
    """
    if not cache_path or not os.path.isfile(cache_path):
        raise FileNotFoundError(f"MODEL.RADIO.TEXT_CACHE {cache_path!r} not found: run export_radio_text_cache.py")
    cache = torch.load(cache_path, map_location="cpu")
    if cache["version"] != version:
        raise ValueError(f"{cache_path} is for {cache['version']}, the backbone is {version}")
    # Import RADIO's own MLP factory from the torch.hub checkout (already downloaded when RADIO was loaded), so
    # the module structure and parameter names match the exported state dict exactly.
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
    # Reference check: export_radio_text_cache.py saved an input and the original MLP's output. If the rebuilt
    # MLP disagrees (wrong factory version, RADIO code drift, bad state dict), fail loudly at build time
    # instead of silently producing a garbage text cost volume.
    with torch.no_grad():
        err = (mlp(m["check_x"]) - m["check_y"]).abs().max().item()
    if err > 1e-4:
        raise RuntimeError(f"rebuilt RADIO text MLP differs from the exported one by {err}")
    return mlp
