#!/usr/bin/env python
"""Part-level material accuracy of PartMaterialCATSeg on PACO's material tags.

Ground truth comes from datasets/paco_material_eval_preprocess.py: tabletop-object masks (whole objects and
their parts) that PACO tagged with a material, each with the DMS names that count as correct (paper ->
paper or cardboard, plastic -> clear/opaque by PACO's transparency tag, ...; see that file).

Each tagged mask gets one predicted material: the majority vote of the per-pixel argmax over DMS's 52
materials inside the mask (as in the FMMC comparison). Two protocols:
  whole   one pass over the whole image (the model's native material output; like the DMS benchmark)
  object  one pass per object on the square crop around its GT mask, resized to 384^2 (what
          infer_part_material.py --masks-dir does on GC6D / Samsung)

Predicting (GPU; one model per process; resumable, appends to <out>/<model>_<split>_<protocol>.jsonl):
    pixi run python eval_paco_material.py predict --model dinov2
    PYTHONPATH=.cache/radio_timm pixi run python eval_paco_material.py predict --model radio_dualcost
    ... --dry-run oracle|constant   no model, CPU: checks the data and scoring plumbing
Scoring (CPU; every jsonl found in <out>, writes <out>/RESULTS.md and results.json):
    pixi run python eval_paco_material.py score

Headline numbers use single-material masks of >= --min-area pixels:
  acc         share of masks whose prediction is accepted (plastic must match clear/opaque when PACO says)
  acc coarse  the same with any plastic accepted for plastic
  macc        mean over material classes with >= 30 masks of the per-class acc
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
DATA = Path("/scratch2/ennovatex.Soumo/part_datasets/PACO_material_eval")
OUT = REPO / "results" / "paco_material_eval"
MODELS = {  # name: (config, checkpoint)
    "dinov2": ("configs/zero_shot/partmaterialcatseg_paco_dms.yaml",
               "output/partmaterialcatseg_paco_dms/model_final.pth"),
    "radio": ("configs/zero_shot/partmaterialcatseg_radio_paco_dms.yaml",
              "output/partmaterialcatseg_radio_paco_dms/model_final.pth"),
    "radio_dualcost": ("configs/zero_shot/partmaterialcatseg_radio_dualcost_paco_dms.yaml",
                       "output/partmaterialcatseg_radio_dualcost_paco_dms/model_final.pth"),
    # material branch trained on PACO's own 11 material classes instead of DMS (paco_material_preprocess.py)
    "radio_dualcost_pacomat": ("configs/zero_shot/partmaterialcatseg_radio_dualcost_paco_pacomat.yaml",
                               "output/partmaterialcatseg_radio_dualcost_paco_pacomat/model_final.pth"),
}
# Predicted names that stand for several DMS names. The ground truth's accepted names are DMS names; a model
# with the PACO vocabulary (paco_material_preprocess.MATERIAL_NAMES) predicts e.g. "paper, cardboard", which is
# right wherever paper or cardboard is accepted: the same rule the DMS models are scored by. Any name not
# listed stands for itself, so DMS models score exactly as before.
TO_DMS = {
    "stone": ["natural stone", "polished stone", "engineered stone"],
    "wicker, rattan": ["wicker"],
    "paper, cardboard": ["paper", "cardboard"],
}


def is_correct(pred, accepted):
    """True if the predicted material name (or a DMS name it stands for) is among the accepted DMS names."""
    return any(n in accepted for n in TO_DMS.get(pred, [pred]))
NO_LABEL = 65535
MIN_CLASS = 30  # classes with fewer masks are listed but left out of macc


def decode(rle):
    from pycocotools import mask as mask_utils
    return mask_utils.decode(rle).astype(bool)


def vote(labels, mask):
    """Majority label inside mask (pixels without a label ignored) and its share, or (None, 0)."""
    v = labels[mask]
    v = v[v != NO_LABEL]
    if v.size == 0:
        return None, 0.0
    counts = np.bincount(v)
    best = int(counts.argmax())
    return best, float(counts[best] / v.size)


# ---------------------------------------------------------------------------------------------- predict
def predict(args):
    records = json.loads((DATA / f"{args.split}.json").read_text())
    if args.limit:
        records = records[:args.limit]
    name = args.model if not args.dry_run else f"dryrun-{args.dry_run}"
    args.out.mkdir(parents=True, exist_ok=True)
    files = {p: args.out / f"{name}_{args.split}_{p}.jsonl" for p in args.protocols}
    done = {p: {json.loads(line)["image_id"] for line in f.open()} if f.exists() else set()
            for p, f in files.items()}

    if args.dry_run:  # the same names the model's material head uses (register_dms_material reads this file)
        mat_names = json.loads((DATA.parent / "DMS_material" / "classes.json").read_text())["MATERIAL_NAMES"]
        cfg = model = None
    else:
        import torch
        from infer_image import load_model
        if not torch.cuda.is_available():
            sys.exit("needs a GPU (the CLIP text encoder is hard-wired to .cuda())")
        config, ckpt = MODELS[args.model]
        cfg, model = load_model("paco_material", REPO / ckpt, config=config)
        mat_names = list(model.sem_seg_head.predictor.material_classes)
    index = {n: i for i, n in enumerate(mat_names)}
    covered = {d for n in mat_names for d in TO_DMS.get(n, [n])}
    unknown = {a for r in records for o in r["objects"] for t in o["tagged"] for a in t["accept_coarse"]} - covered
    if unknown:
        sys.exit(f"accepted names missing from the model's materials: {sorted(unknown)}")
    print(f"{name}: {len(records)} images, protocols {args.protocols}, {len(mat_names)} materials")

    handles = {p: f.open("a") for p, f in files.items()}
    for n, rec in enumerate(records, 1):
        todo = [p for p in args.protocols if rec["image_id"] not in done[p]]
        if not todo:
            continue
        image = None if args.dry_run else load_rgb(rec["file_name"])
        for p in todo:
            rows = []
            if p == "whole":
                labels = fake_labels(rec, index, args.dry_run, None) if args.dry_run \
                    else whole_labels(cfg, model, image)
            for obj in rec["objects"]:
                obj_mask = decode(obj["mask"])
                if p == "object":
                    labels = fake_labels(rec, index, args.dry_run, obj) if args.dry_run \
                        else object_labels(model, image, obj_mask, args.crop_size, args.crop_margin)
                for t in obj["tagged"]:
                    m = obj_mask if t["mask"] is None else decode(t["mask"])
                    pred, share = vote(labels, m)
                    rows.append({"ann_id": t["ann_id"], "pred": mat_names[pred] if pred is not None else None,
                                 "share": round(share, 3)})
            handles[p].write(json.dumps({"image_id": rec["image_id"], "masks": rows}) + "\n")
            handles[p].flush()
        if n % 100 == 0 or n == len(records):
            print(f"[{n}/{len(records)}]", flush=True)
    for h in handles.values():
        h.close()


def load_rgb(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


def whole_labels(cfg, model, image):
    from infer_part_material import predict_material
    scores = predict_material(cfg, model, image)            # (M, H, W) sigmoid, CPU
    return scores.argmax(0).numpy().astype(np.uint16)


def object_labels(model, image, obj_mask, crop_size, margin):
    """Material argmax on the object's square crop, pasted back; NO_LABEL outside the crop."""
    import torch
    from detectron2.data import transforms as T
    from infer_image import crop_box
    labels = np.full(obj_mask.shape, NO_LABEL, dtype=np.uint16)
    t, b, l, r = crop_box(obj_mask, margin)
    crop = T.ResizeTransform(b - t, r - l, crop_size, crop_size).apply_image(image[t:b, l:r])
    x = torch.as_tensor(np.ascontiguousarray(crop.transpose(2, 0, 1))).float()
    with torch.no_grad():
        scores = model.material_inference([{"image": x, "height": b - t, "width": r - l, "task": "material"}])
    labels[t:b, l:r] = scores[0]["material_seg"].argmax(0).numpy().astype(np.uint16)
    return labels


def fake_labels(rec, index, mode, obj):
    """Dry run: 'oracle' paints every tagged mask with an accepted name, 'constant' paints 'metal'."""
    labels = np.full((rec["height"], rec["width"]), NO_LABEL, dtype=np.uint16)
    for o in ([obj] if obj else rec["objects"]):
        om = decode(o["mask"])
        for t in sorted(o["tagged"], key=lambda t: -t["area"]):   # parts drawn over their object
            m = om if t["mask"] is None else decode(t["mask"])
            labels[m] = index[t["accept"][0]] if mode == "oracle" else index["metal"]
    return labels


# ------------------------------------------------------------------------------------------------ score
def score(args):
    files = sorted(args.out.glob(f"*_{args.split}_*.jsonl"))
    if not files:
        sys.exit(f"no predictions in {args.out}")
    gt = {}
    for rec in json.loads((DATA / f"{args.split}.json").read_text()):
        for o in rec["objects"]:
            for t in o["tagged"]:
                gt[t["ann_id"]] = dict(t, object=o["object_display"])
    results, lines = {}, [f"# PACO part-level material accuracy ({args.split})", "",
                          f"Single-material masks of >= {args.min_area} px; predictions = majority vote of the "
                          "per-pixel argmax over the model's materials (DMS's 52, or PACO's 11 for *_pacomat) inside each mask. See eval_paco_material.py.", ""]
    for f in files:
        model, protocol = f.stem.rsplit(f"_{args.split}_", 1)
        preds = {m["ann_id"]: m for line in f.open() for m in json.loads(line)["masks"]}
        r = summarise(preds, gt, args.min_area)
        r["images"] = sum(1 for _ in f.open())
        results[f"{model}/{protocol}"] = r
    lines += overview_table(results) + [""] + class_table(results) + [""] + confusion_lines(results)
    (args.out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    (args.out / "results.json").write_text(json.dumps(results, indent=1))
    print("\n".join(lines))
    print(f"\n-> {args.out / 'RESULTS.md'}")


def summarise(preds, gt, min_area):
    r = {}
    for kind in ["part", "object", "all"]:
        sel = [(g, preds[a]) for a, g in gt.items() if a in preds and g["single"] and g["area"] >= min_area
               and (kind == "all" or g["kind"] == kind)]
        per_class = defaultdict(lambda: [0, 0])
        hit = coarse = 0
        confusion = defaultdict(Counter)
        for g, p in sel:
            ok = is_correct(p["pred"], g["accept"])
            hit += ok
            coarse += is_correct(p["pred"], g["accept_coarse"])
            per_class[g["eval_class"]][0] += ok
            per_class[g["eval_class"]][1] += 1
            confusion[g["eval_class"]][p["pred"]] += 1
        big = [k for k, (h, n) in per_class.items() if n >= MIN_CLASS and k != "plastic (unsure)"]
        r[kind] = {
            "n": len(sel), "acc": hit / max(1, len(sel)), "acc_coarse": coarse / max(1, len(sel)),
            "macc": float(np.mean([per_class[k][0] / per_class[k][1] for k in big])) if big else 0.0,
            "macc_classes": sorted(big),
            "per_class": {k: {"acc": h / n, "n": n} for k, (h, n) in per_class.items()},
            "confusion": {k: c.most_common(4) for k, c in confusion.items()},
        }
    multi = [(g, preds[a]) for a, g in gt.items() if a in preds and not g["single"] and g["area"] >= min_area]
    r["multi"] = {"n": len(multi), "hit": sum(is_correct(p["pred"], g["accept"]) for g, p in multi) / max(1, len(multi))}
    r["named_parts"] = {}
    for key in ["knife:blade", "knife:handle", "scissors:blade", "scissors:handle", "bottle:cap", "bottle:body",
                "mug:body", "mug:handle", "cup:body", "spoon:bowl", "box:side", "book:cover"]:
        sel = [(g, preds[a]) for a, g in gt.items() if a in preds and g["single"] and g["area"] >= min_area
               and g["category"] == key]
        if sel:
            r["named_parts"][key] = {"n": len(sel), "acc": sum(is_correct(p["pred"], g["accept"]) for g, p in sel) / len(sel),
                                     "pred": Counter(p["pred"] for _, p in sel).most_common(3),
                                     "gt": Counter(g["eval_class"] for g, _ in sel).most_common(2)}
    return r


def overview_table(results):
    lines = ["| model / protocol | images | part acc | part acc coarse | part macc | object acc | object macc |"
             " multi-material hit |", "|---|---|---|---|---|---|---|---|"]
    for k, r in results.items():
        p, o = r["part"], r["object"]
        lines.append(f"| {k} | {r['images']} | {100*p['acc']:.1f} | {100*p['acc_coarse']:.1f} | {100*p['macc']:.1f} "
                     f"| {100*o['acc']:.1f} | {100*o['macc']:.1f} | {100*r['multi']['hit']:.1f} |")
    n = next(iter(results.values()))
    lines += ["", f"Masks scored: {n['part']['n']} parts, {n['object']['n']} objects (single material), "
              f"{n['multi']['n']} multi-material masks (hit = prediction is one of their materials)."]
    return lines


def class_table(results):
    keys = list(results)
    classes = sorted({c for r in results.values() for c in r["part"]["per_class"]},
                     key=lambda c: -next(iter(results.values()))["part"]["per_class"].get(c, {"n": 0})["n"])
    lines = ["Part masks, accuracy per PACO material:", "",
             "| material | n | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for c in classes:
        n = max(r["part"]["per_class"].get(c, {"n": 0})["n"] for r in results.values())
        cells = [f"{100*r['part']['per_class'][c]['acc']:.1f}" if c in r["part"]["per_class"] else "-"
                 for r in results.values()]
        lines.append(f"| {c}{'' if n >= MIN_CLASS else ' *'} | {n} | " + " | ".join(cells) + " |")
    lines += ["", f"\\* fewer than {MIN_CLASS} masks: not in macc. 'plastic (unsure)' (translucent or no transparency "
              "tag) accepts either plastic and is not in macc either."]
    return lines


def confusion_lines(results):
    lines = ["Most common predictions per PACO material (part masks):", ""]
    for k, r in results.items():
        lines.append(f"**{k}**")
        for c, top in sorted(r["part"]["confusion"].items(), key=lambda kv: -sum(n for _, n in kv[1])):
            lines.append(f"- {c}: " + ", ".join(f"{p} {n}" for p, n in top))
        lines.append("")
        lines.append("Named parts: " + "; ".join(
            f"{p} {100*v['acc']:.0f}% (n {v['n']}, GT {v['gt'][0][0]}, pred {v['pred'][0][0]})"
            for p, v in r["named_parts"].items()))
        lines.append("")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["predict", "score"])
    ap.add_argument("--model", choices=sorted(MODELS), default="dinov2")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--protocols", nargs="+", default=["whole", "object"], choices=["whole", "object"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--limit", type=int, help="only the first N images")
    ap.add_argument("--crop-size", type=int, default=384)
    ap.add_argument("--crop-margin", type=float, default=0.15)
    ap.add_argument("--min-area", type=int, default=100, help="score masks of at least this many pixels")
    ap.add_argument("--dry-run", choices=["oracle", "constant"], help="predict without a model (CPU)")
    args = ap.parse_args()
    (predict if args.mode == "predict" else score)(args)


if __name__ == "__main__":
    main()
