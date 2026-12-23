"""Export what the RADIO dual cost volume (MODEL.RADIO.TEXT_COST) needs, so this repo's env never loads
SigLIP2's 7.5 GB text tower (which needs transformers 5; the vendored transformers/ here is 4.29):

  * the C-RADIOv4 SigLIP2-g *summary* (CLS) adaptor MLP: version, dims and state_dict, rebuilt in
    RADIOBackbone with RADIO's own create_mlp_from_config;
  * SigLIP2-g text embeddings of class names, one 1536-d vector per name: the mean of the unit-normalised
    per-template embeddings (not renormalised), so <unit image feature, vector> is the template-averaged
    cosine, like the CLIP cost volume averaged over its prompt channels;
  * a reference input/output pair for the MLP, checked when the backbone rebuilds it.

Run with SegObjectMaterial's python (transformers 5, timm >= 1.0), from the repo root:
  PYTHONPATH=.tmp/radio/shim SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
  HF_HOME=/scratch2/ennovatex.Soumo/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$PWD/.cache/torch \
  /scratch2/ennovatex.Soumo/SegObjectMaterial/.pixi/envs/default/bin/python export_radio_text_cache.py \
      [--classes-json F ...] [--names "mug's handle" ...]

Default class list: PACO tabletop's CLASS_NAMES. Existing names in the cache are kept, so other
vocabularies can be appended later. Templates are the part branch's (MODEL.PROMPT_ENSEMBLE_TYPE, default
"imagenet" = 80); the predictor refuses a cache made with different templates.
"""
import argparse
import json
import os
import sys

import torch

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != REPO]  # vendored transformers/ shadows 5.x

ap = argparse.ArgumentParser()
ap.add_argument("--version", default="c-radio_v4-h")
ap.add_argument("--adaptor", default="siglip2-g")
ap.add_argument("--templates", default="imagenet", choices=["imagenet", "imagenet_select", "single"])
ap.add_argument("--classes-json", nargs="*",
                default=["/scratch2/ennovatex.Soumo/part_datasets/PACO_tabletop/classes.json"],
                help="JSON files with a CLASS_NAMES list (or a plain list)")
ap.add_argument("--names", nargs="*", default=[])
ap.add_argument("--out", default=None, help="default .cache/radio_text/<adaptor>_<version>.pt")
a = ap.parse_args()
out = a.out or os.path.join(REPO, ".cache", "radio_text", f"{a.adaptor}_{a.version}.pt")

ns = {}
exec(open(os.path.join(REPO, "baselines/third_party/imagenet_templates.py")).read(), ns)
templates = {"imagenet": ns["IMAGENET_TEMPLATES"], "imagenet_select": ns["IMAGENET_TEMPLATES_SELECT"],
             "single": ["A photo of a {} in the scene"]}[a.templates]

names = list(a.names)
for f in a.classes_json:
    d = json.load(open(f))
    names += d["CLASS_NAMES"] if isinstance(d, dict) else d
names = list(dict.fromkeys(names))

cache = torch.load(out, map_location="cpu") if os.path.isfile(out) else None
if cache is not None and (cache["templates"] != a.templates or cache["version"] != a.version):
    sys.exit(f"{out} was made with {cache['version']} / {cache['templates']} templates; use another --out")

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.hub.load("NVlabs/RADIO", "radio_model", version=a.version, progress=False, skip_validation=True,
                       adaptor_names=[a.adaptor], trust_repo=True).to(dev).eval()
ad = model.adaptors[a.adaptor]
from radio.adaptor_module_factory import get_mlp_info_from_state  # importable once torch.hub loaded RADIO

head = ad.head_mlp.float().cpu()
mlp_version = {"MLP": "v1", "MLP2": "v2"}[type(head).__name__]
state = {k: v.clone() for k, v in head.state_dict().items()}
dims = get_mlp_info_from_state(mlp_version, state)
g = torch.Generator().manual_seed(0)
x = torch.randn(4, dims[0], generator=g)
with torch.no_grad():
    y = head(x)

text = dict(cache["text"]) if cache is not None else {}
todo = [n for n in names if n not in text]
with torch.no_grad():
    for i in range(0, len(todo), 32):
        chunk = todo[i:i + 32]
        per = []
        for t in templates:
            tok = ad.tokenizer([t.format(n) for n in chunk]).to(dev)
            per.append(ad.encode_text(tok, normalize=True).float().cpu())
        mean = torch.stack(per).mean(0)                    # [len(chunk), D]
        text.update({n: v.clone() for n, v in zip(chunk, mean)})
        print(f"{min(i + 32, len(todo))}/{len(todo)} names", flush=True)

os.makedirs(os.path.dirname(out), exist_ok=True)
torch.save({"version": a.version, "adaptor": a.adaptor, "templates": a.templates, "n_templates": len(templates),
            "mlp": {"version": mlp_version, "dims": tuple(dims), "state": state, "check_x": x, "check_y": y},
            "text": text}, out)
print(f"wrote {out}: {len(text)} names ({len(todo)} new), MLP {mlp_version} dims {dims}, "
      f"text dim {next(iter(text.values())).shape[0]}")
