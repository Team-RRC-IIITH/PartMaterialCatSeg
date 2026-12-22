<h2 align="center">
    PartCATSeg for tabletop parts and materials
</h2>
<h5 align="center">
    A research fork of <a href="https://github.com/kaist-cvml/part-catseg">PartCATSeg</a> (CVPR 2025):
    <i>Fine-Grained Image-Text Correspondence with Cost Aggregation for Open-Vocabulary Part Segmentation</i><br/>
    Jiho Choi*, Seonho Lee*, Seungho Lee, Minhyun Lee, Hyunjung Shim (KAIST, Yonsei)
</h5>

<h4 align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2501.09688-b31b1b.svg)](https://arxiv.org/abs/2501.09688)
[![CVPR](https://img.shields.io/badge/CVPR-2025-203B70.svg)](https://cvpr.thecvf.com/virtual/2025/poster/32627)

</h4>

<div align="center">
    <img src="assets/partmaterialcatseg_architecture.png" alt="PartMaterialCATSeg architecture" width="100%"/>
    <br/>
    <sub>PartMaterialCATSeg with C-RADIOv4 guidance (DINOv2 ViT-S/14 in the original): PartCATSeg's
    part + object (①) and object-specific part (②) pathways, plus the added material pathway (③).
    Our best model also adds a second cost volume to ② (dual cost volume): RADIO tokens through RADIO's SigLIP2-g
    summary adaptor, compared with SigLIP2 text (opt-in: <code>MODEL.RADIO.TEXT_COST</code>).
    Aggregation and upsampling layers in detail:
    <a href="assets/partmaterialcatseg_architecture_detailed.png">full figure</a>.
    Upstream PartCATSeg diagram: <a href="assets/part_catseg_overall_architecture.png">here</a>.</sub>
</div>

PartCATSeg segments object parts open-vocabulary, by aggregating a CLIP image–text cost volume with
DINOv2 guidance. This fork extends it toward **robot grasping**: segmenting the **parts** of tabletop
objects and the **material** of each part ("mug's handle: ceramic"). It also runs the result on real
cluttered scenes (GraspClutter6D, Samsung captures). The upstream model and its benchmarks still work
unchanged.

## Contents

1. [What this fork adds](#what-this-fork-adds)
2. [Results](#results)
3. [Setup](#setup)
4. [Datasets](#datasets)
5. [Weights](#weights)
6. [Training and evaluation](#training-and-evaluation)
7. [Inference on your own images](#inference-on-your-own-images)
8. [Repository map](#repository-map)
9. [Detailed docs](#detailed-docs)
10. [Acknowledgement](#acknowledgement)

---

## What this fork adds

| | what | where |
|---|---|---|
| **Tabletop parts** | PACO-LVIS restricted to 39 tabletop objects / 197 object-part classes (bottle, box, can, cup, mug, jar, bowl, plate, knife, scissors, drill, …), converter, registration and config | `datasets/paco_tabletop_preprocess.py`, `configs/zero_shot/partcatseg_paco_tabletop.yaml` |
| **Parts + materials** | `PartMaterialCATSeg`: a fourth cost-aggregation pathway for open-vocabulary **materials**, trained jointly on PACO (parts) and DMS (52 materials). +2.2 M parameters (1.2 %); `partcatseg.py` is untouched | `baselines/partmaterialcatseg.py`, [docs/part_material.md](docs/part_material.md) |
| **Per-object inference** | One forward pass per object mask (GT or SAM 3), conditioned on a given or predicted object class. This fixes whole-image mode, where background gets part labels | `infer_image.py`, `infer_part_material.py`, [docs/gc6d_part_segmentation.md](docs/gc6d_part_segmentation.md) |
| **HOPS port** | HOPS (CVPR 2026, a PartCATSeg fork) as meta-architecture `Hops`, plus `PartMaterialHops` with the material branch | `baselines/hops.py`, `baselines/partmaterialhops.py`, [docs/hops.md](docs/hops.md) |
| **C-RADIOv4** | Frozen RADIO probes for object class, material and parts; `RADIOBackbone` as a drop-in for DINOv2 guidance; a second (dual) cost volume from RADIO's SigLIP2-g adaptor | `baselines/modeling/backbone/radio_backbone.py`, `export_radio_text_cache.py`, [docs/radio.md](docs/radio.md) |
| **Real scenes** | GraspClutter6D (GT and SAM 3 masks) and the Samsung captures (75 frames, SAM 3 table/item/tray ROI), with figure and HTML-viewer scripts | `run_part_seg.sh`, `run_samsung_part_material.sh`, `samsung_*.py` |
| **Engineering** | pixi env (torch 2.2.2 + cu121, detectron2 built against it), gradient accumulation for one 24 GB GPU (`SOLVER.ACCUM_STEPS`), progress bar, held-out loss tracking (`ValLossHook`), `plot_training.py` | `pixi.toml`, `train_net.py` |

Bugs fixed along the way:
- **Padding shift in inference.** The logits cover the padded input, and inference shifted predictions
  by up to ~4 % vertically. `infer_image.forward` now crops before upsampling; upstream's evaluator was
  left as is.
- **VOC object-map path.** `str.replace('part', 'obj')` also rewrote the data root `part_datasets`.
- **DINOv2 hub pin.** torch.hub's latest DINOv2 needs Python >= 3.10, so `fetch_dinov2.py` pins it to
  the commit from PartCATSeg's release.
- **Mis-rotated DMS label.** One train pair in DMS has its label rotated against the image; the
  preprocessor now drops it.

## Results

All numbers come from this repo's runs on one RTX 4090. Part numbers are object-conditioned
(`oracle_obj`), as in the PartCATSeg paper.

### 1. Upstream zero-shot benchmarks: parts hold up when materials are added

`PartMaterialCATSeg` was trained on each benchmark's base classes plus DMS, with the same number of part
images as PartCATSeg (`configs/zero_shot/partmaterialcatseg_{voc,ade,partimagenet}_dms.yaml`). The
baseline is the released PartCATSeg checkpoints, re-evaluated here. Source:
`output/benchmarks/ZEROSHOT_TABLE.txt`.

| benchmark | model | base | novel | **h-IoU** | h-IoU, all classes |
|---|---|---|---|---|---|
| Pascal-Part-116 | PartCATSeg (released) | 60.4 | 43.3 | **50.4** | 45.9 |
| | PartMaterialCATSeg + DMS | 61.9 | 40.5 | 49.0 | **46.1** |
| ADE20K-Part-234 | PartCATSeg (released) | 51.6 | 43.6 | 47.3 | 38.5 |
| | PartMaterialCATSeg + DMS | 52.5 | 44.2 | **48.0** | **39.9** |
| PartImageNet | PartCATSeg (released) | 66.0 | 57.4 | 61.4 | 56.1 |
| | PartMaterialCATSeg + DMS | 69.6 | 62.0 | **65.6** | **61.0** |

PartImageNet and ADE improve. On Pascal-Part, novel classes drop (43.3 → 40.5) and so does the
reported h-IoU (50.4 → 49.0), although the all-classes h-IoU is level. The "base / novel / h-IoU" columns are the evaluator's numbers, as reported in the paper; they average
only classes with IoU > 0. "All classes" counts zero-IoU classes too, and is the fairer number to
track (`summarize_benchmarks.py`).

### 2. PACO tabletop parts and DMS materials (test sets)

| model | config | PACO test part mIoU | DMS test material mIoU / mAcc / pAcc |
|---|---|---|---|
| PartCATSeg, fine-tuned from the ADE model | `partcatseg_paco_tabletop.yaml` | 26.6 | — |
| **PartMaterialCATSeg** | `partmaterialcatseg_paco_dms.yaml` | 28.3 | 43.4 / 51.8 / 79.9 |
| HOPS | `hops_paco_tabletop.yaml` | 10.5 | — |
| PartMaterialHops | `partmaterialhops_paco_dms.yaml` | 8.8 | 44.9 / 53.5 / 81.2 |
| PartMaterialCATSeg, RADIO guidance | `partmaterialcatseg_radio_paco_dms.yaml` | 28.8 | 47.2 / 55.6 / 82.7 |
| PartMaterialCATSeg, RADIO guidance + dual cost volume | `partmaterialcatseg_radio_dualcost_paco_dms.yaml` | **30.6** | **47.5 / 56.1 / 82.8** |

PACO val `mIoU-base` peaks at 44.95 (PartCATSeg, step 17k) and 44.65 (PartMaterialCATSeg, step 15k);
test (PACO's `test` split, the original LVIS val) is scored once at the end. HOPS's released code has several
deviations from its paper, reproduced on purpose; see [docs/hops.md](docs/hops.md).

**RADIO guidance** (C-RADIOv4-H instead of DINOv2, everything else the same) helps materials clearly and
parts only a little. The **dual cost volume** on top of it then helps parts:

| test set | DINOv2 | RADIO | RADIO + dual cost | Δ RADIO vs DINOv2 | Δ dual cost vs RADIO |
|---|---|---|---|---|---|
| PACO parts mIoU, GT object class (`oracle_obj`) | 28.3 | 28.8 | **30.6** | +0.5 | **+1.8** |
| PACO parts mIoU, no GT object (`pred_all`) | 16.6 | 18.6 | **20.3** | +2.0 | **+1.7** |
| DMS materials mIoU | 43.4 | 47.2 | **47.5** | **+3.9** | +0.3 |

On PACO val, RADIO's parts `mIoU-base` ends at 48.2 vs DINOv2's 43.7 (peak 44.65). On test that gain shrinks
to 40.0 vs 39.4. Training took 16.5 GB at 0.74 s/step, the same cost as DINOv2.

The dual cost volume is the teal band in the figure.
- RADIO's patch tokens go through RADIO's own SigLIP2-g summary (CLS) adaptor and are scored against SigLIP2
  text of the part names. The resulting cost is added to the object-specific part pathway (②), scaled by a
  per-channel gain that starts at zero.
- Zero-shot, that raw cost is better aligned with the text than CLIP's: 17.7 vs 11.7 PACO val mIoU.
- It was trained from the same start checkpoint, on the same data and schedule as the RADIO run.
- The part gain shows at every val checkpoint (10k / 15k / 20k), but it is one run per config. It is also
  uneven: of 193 classes, 67 got better and 40 got worse.
- Only ② sees the new cost, so materials are unchanged. Training cost is the same: 16.4 GB, 0.74 s/step.

See [docs/radio.md](docs/radio.md).

### 3. What limits it on real scenes

- **Object classification is the bottleneck, not part quality.** On GC6D scenes 000000 and 000003, the
  model's own object class was wrong for 6 of 27 GT masks. With the class given, parts are mostly
  right (mug body/handle, bottle body/cap, plate rim/inner wall, drill body/handle).
- **Zero-shot C-RADIOv4 classifies objects better** than our trained head on PACO test: top-1 79.8 vs
  71.2, mean per class 83.0 vs 60.9. Use it through `--obj-classes`.
- **Frozen RADIO features + light heads** beat our model on held-out data:
  - parts: 53.6 vs 32.3 PACO test mIoU with GT class (fixed vocabulary, not open-vocabulary);
  - materials: 62.9 vs 28.4 per-object mIoU on DMS, also above FMMC's 49.0.

  This motivated the RADIO-guidance run (section 2). Swapping RADIO into our architecture recovers little
  of the parts gap (28.3 → 28.8, vs 53.6 for the probe), so for parts the limit seems to be the CLIP
  cost volume and aggregation, not the guidance features. Adding a second cost volume, built from RADIO
  and SigLIP2 text, does help: 30.6 (section 2). The probe's "ours" (32.3) comes from the probe's own
  scoring script, so compare it only with 53.6, not with the table above.
- Our material head beats zero-shot RADIO (61.5 vs 25.9 per-object accuracy), so materials still come
  from our model in the RADIO-class pipeline.

Qualitative outputs (not tracked in git):
- `results/samsung_part_material*/figures/index.html` (75 Samsung frames);
- `results/<scene>/` and `results/gc6d_radio_compare/` (GC6D);
- `docs/partmaterial/slide*.png` (meeting slides).

## Setup

The environment is managed by [pixi](https://pixi.sh) and locked in `pixi.toml` / `pixi.lock`.
The upstream conda/pip recipe is not used; `requirements.txt` is stale (torch 1.12.1).

```sh
source ./pixi_setup.sh      # keeps pixi/torch/HF/pip caches inside the repo; source it before every pixi command
pixi install
pixi run fetch-dinov2       # once: pins DINOv2's torch.hub code to the release-era commit (85a2460)
```

- Set `DETECTRON2_DATASETS` in `pixi.toml` (`[activation.env]`) to your datasets root.
- **Never `pip install` into this env.** Use `pixi add` / `pixi add --pypi`. torch is a conda package
  and detectron2's `_C` is compiled against it, so a PyPI torch would break it.
- Deliberate deviations from upstream, each explained in `pixi.toml`:
  - Pillow 9.4;
  - the ops-free `mmcv`;
  - no mmsegmentation;
  - no `open_clip_torch`, so ViT-H/G CLIP is unavailable, as upstream.
- On a shared server whose `/` is full: everything (temp files, caches) goes under the repo, never `~` or
  `/tmp`.
- SAM 3 (used for object masks) needs `transformers>=5`, which this env cannot have. It runs from a
  separate python (`SOM_PYTHON` in the scripts) with gated `facebook/sam3` weights in an `HF_HOME` cache.

## Datasets

Everything lives under `$DETECTRON2_DATASETS`. The upstream benchmarks follow the
[upstream instructions](https://github.com/kaist-cvml/part-catseg#prepare-datasets), summarized here:

| dataset | get it | preprocess |
|---|---|---|
| PascalPart116 | `gdown 1QF0BglrcC0teKqx15vP8qJNakGgCWaEH`, untar, delete `._*` files ([OV-PARTS](https://github.com/OpenRobotLab/OV_PARTS)) | `baselines/data/datasets/mask_cls_collect.py` on `annotations_detectron2_{part,obj}/val` (writes `val_{part,obj}_label_count.json`) |
| ADE20KPart234 | `gdown 1EBVPW_tqzBOQ_DC6yLcouyxR7WrctRKi`, untar | none |
| PartImageNet (Seg) | [PartImageNet](https://github.com/TACJu/PartImageNet) + `LOC_synset_mapping.txt` ([Kaggle](https://www.kaggle.com/c/imagenet-object-localization-challenge/data)) in `datasets/` | `python datasets/partimagenet_preprocess.py --data_dir PartImageNet` |
| PartImageNet (OOD) | [PartImageNet](https://github.com/TACJu/PartImageNet) | flatten `images/{train,val}/*/*` into `images/{train,val}/` |
| **PACO tabletop** | `bash datasets/paco_download.sh $DETECTRON2_DATASETS` (annotations + only the ~57.6k COCO images PACO uses, ~9 GB; resumable, re-run until `ALL DONE`) | `datasets/paco_tabletop_preprocess.py` (below) |
| **DMS materials** | a flat `images/` + `labels/` dump of [DMS](https://github.com/apple/ml-dms-dataset) | `datasets/dms_material_preprocess.py` (below) |

```sh
# PACO -> PACO_tabletop (~30 s, CPU). The object list is the TABLETOP dict in the script.
pixi run python datasets/paco_tabletop_preprocess.py \
    --paco-ann $DETECTRON2_DATASETS/PACO/annotations --coco-root $DETECTRON2_DATASETS/coco \
    --out $DETECTRON2_DATASETS/PACO_tabletop

# DMS -> DMS_material (~2 min, CPU). Images are read in place; only remapped uint16 labels are written.
pixi run python datasets/dms_material_preprocess.py --dms-root /path/to/Dense-Material-Segmentation \
    --split-ids $DETECTRON2_DATASETS/DMS_material/split_ids.json --out $DETECTRON2_DATASETS/DMS_material
```

- Both converters write **absolute paths**: re-run them after moving the data.
- **PACO tabletop**
  - The object display names are cleaned for CLIP ("drinking glass", "ink pen"). No name may be a
    substring of another, and the converter asserts this.
  - There is no zero-shot split, so read `mIoU-base`.
- **DMS**
  - A flat dump has lost DMS's split. `split_ids.json` restores it (22,492 / 9,412 / 9,492); it comes
    from the `image_id` column of HF `AllanK24/apple-dms-materials` (`fetch_split_ids.py`).
  - The one train pair whose label is rotated (`25262`) is dropped, leaving 22,491.
  - The classes are DMS's 52 semantic labels, renamed for CLIP.

## Weights

| file | used by | get it |
|---|---|---|
| `pretrain_weights/model_final_base.pth` | every config trained from scratch, and `DINOv2Backbone` | `wget https://huggingface.co/hamacojr/CAT-Seg/resolve/main/model_final_base.pth` |
| `weights/partcatseg_voc.pth` | upstream eval | `gdown 1JUJjJQLMKE96H5SLNs4EMm4jiU6fPgRb` |
| `weights/partcatseg_ade.pth` | upstream eval; **start point of the PACO model** | `gdown 1MKQEk71o9Xvs4aBY_GLyGa1lWTaW10fv` |
| `weights/partcatseg_partimagenet_seg.pth` | upstream eval | `gdown 1zvV6achGzDS_tAwulaSkFYblMTghMHO6` |

CLIP ViT-B/16 and DINOv2 are downloaded on first use (into the repo caches set by `pixi_setup.sh`). This
fork's own checkpoints are in `output/<config>/model_final.pth` and are not distributed.

## Training and evaluation

All training goes through `train_net.py`, run from the repo root. Trailing `KEY VALUE` pairs override the
config. A mistyped key is silently accepted, because configs allow new keys. A 24 GB GPU cannot hold
batch 4, so the configs use 1 image × `SOLVER.ACCUM_STEPS 4`, which gives the same effective batch and
LR schedule.

| model | command | output | cost (RTX 4090) |
|---|---|---|---|
| PartCATSeg, upstream benchmarks | `pixi run python train_net.py --num-gpus 1 --config-file configs/zero_shot/partcatseg_voc.yaml` | `output/partcatseg_voc` | — |
| PartCATSeg, PACO tabletop | `bash train_paco.sh` | `output/partcatseg_paco_tabletop` | 16 GB, ~7 h for 20k steps |
| **PartMaterialCATSeg**, PACO + DMS | `bash train_partmaterial.sh` | `output/partmaterialcatseg_paco_dms` | 16 GB, ~6.5 h incl. evals and test |
| + material prompt templates | `CFG=configs/zero_shot/partmaterialcatseg_paco_dms_mattmpl.yaml bash train_partmaterial.sh` | `output/partmaterialcatseg_paco_dms_mattmpl` | same |
| + RADIO guidance | `CFG=configs/zero_shot/partmaterialcatseg_radio_paco_dms.yaml bash train_partmaterial.sh` | `output/partmaterialcatseg_radio_paco_dms` | 16.5 GB, 0.74 s/step |
| + dual cost volume | `CFG=configs/zero_shot/partmaterialcatseg_radio_dualcost_paco_dms.yaml bash train_partmaterial.sh`, after `export_radio_text_cache.py` ([docs/radio.md](docs/radio.md)) | `output/partmaterialcatseg_radio_dualcost_paco_dms` | 16.4 GB, 0.74 s/step |
| PartMaterialCATSeg, zero-shot rows | `configs/zero_shot/partmaterialcatseg_{voc,ade,partimagenet}_dms.yaml` | `output/benchmarks/partmaterialcatseg_dms/<b>` | 40k steps each |
| HOPS / PartMaterialHops | `CFG=configs/zero_shot/hops_voc.yaml bash train_hops.sh` | `output/hops_voc` | ~2 h (VOC) |

```sh
# evaluate any checkpoint
pixi run python train_net.py --num-gpus 1 --config-file configs/zero_shot/partcatseg_voc.yaml \
    --eval-only MODEL.WEIGHTS weights/partcatseg_voc.pth

# smoke test any script: 20 steps, no evaluation
OUT=output/pm_smoke bash train_partmaterial.sh SOLVER.MAX_ITER 20 TEST.EVAL_PERIOD 0

# training curves (train vs held-out loss, val mIoU) of a finished or running run
pixi run python plot_training.py output/partmaterialcatseg_paco_dms

# zero-shot benchmark table from run_benchmarks.sh outputs
pixi run python summarize_benchmarks.py output/benchmarks/partcatseg_released output/benchmarks/partmaterialcatseg_dms
```

- **Resuming:** the `train_*.sh` scripts resume from `$OUT/last_checkpoint`.
- **Final test:** at the end, they score `model_final.pth` on the test sets (`SKIP_TEST=1` to skip).
- **Shared GPU:** they refuse to start while another process holds the GPU. `FORCE=1` overrides this;
  don't use it while a training run may be live.
- **Metrics**
  - parts: `oracle_obj` `mIoU-base` (PACO), `h-IoU` (benchmarks), `mIoU-unbase` (PartImageNet_OOD,
    whose val set has no base classes);
  - materials: `material_seg/mIoU`, `mAcc`, `pAcc`.
- **Test batch size must stay 1:** evaluation is object-conditioned and reads only the first record.

## Inference on your own images

PartCATSeg was trained and evaluated **inside a given object mask**, so it never learned background. On a
whole image it labels almost every pixel, the table included. Run it **per object**: give one mask per
object, ideally with the object class.

```sh
S=/path/to/GraspClutter6D-2/scenes/000000

# parts, per object, GT masks + given classes (recommended)
pixi run python infer_image.py $S/rgb/000001.png --obj-masks $S/mask_visib/000001_*.png \
    --obj-classes datasets/gc6d_obj_classes.json

# parts + materials, per object, SAM 3 masks (any image or folder)
pixi run python infer_part_material.py /path/to/images/ --sam3 --sam3-prompts pitcher=mug box can bottle

# one meeting-ready figure per image from a per-object run (CPU)
pixi run python viz_part_material_report.py results/part_material/<dir>

# all of the above for GC6D, configured at the top of the script (MODE=gt|sam3|both)
bash run_part_seg.sh

# Samsung captures end to end: ROI crop, SAM 3, parts + materials, figures, HTML viewer
bash run_samsung_part_material.sh --serve
```

Outputs:
- `*_parts.png` / `*_material.png` / `*_part_material.png`: overlays;
- `*_labels.png`: uint16 label maps, 65535 = none;
- `*.json`: classes, scores and per-part material mix.

Options worth knowing:
- `--obj-classes <json>` (keys: mask name or GC6D obj_id);
- `--objects ...` restricts the model's object choice;
- `--min-score`;
- `--vocab "mug's handle" ...` for a zero-shot part vocabulary;
- `--material-vocab metal glass ...` for a zero-shot material vocabulary.

Full details: [docs/gc6d_part_segmentation.md](docs/gc6d_part_segmentation.md) and
[docs/part_material.md](docs/part_material.md).

## Repository map

```text
train_net.py                      entry point: DefaultTrainer + AccumTrainer, ValLossHook, ProgressBarHook
train_{paco,partmaterial,hops}.sh training wrappers (resume, GPU guard, final test)
infer_image.py                    parts on any image (whole-image or per-object)
infer_part_material.py            parts + materials (whole-image, --sam3, --masks-dir)
infer_hops.py                     HOPS on any image (SAM 3 masks by default)
export_sam3_masks.py              SAM 3 object masks (runs in a separate env)
run_part_seg.sh                   GC6D pipeline, GT and/or SAM 3 masks
run_samsung_part_material.sh      Samsung pipeline (samsung_roi.py, samsung_render_labels.py, viz_samsung_viewer.py)
viz_*.py, plot_training.py        figures
summarize_benchmarks.py           zero-shot benchmark table
configs/
  base_{partcatseg,catseg,hops}_config.yaml
  zero_shot/                      partcatseg_*, partmaterialcatseg_*, hops_*, partmaterialhops_*
datasets/                         preprocessors (PACO, DMS, PartImageNet), gc6d_obj_classes.json
baselines/
  partcatseg.py                   upstream model (unchanged)
  partmaterialcatseg.py           + material branch
  hops.py, partmaterialhops.py    HOPS port, + material branch
  modeling/backbone/              dinov2_backbone.py, radio_backbone.py
  modeling/heads/                 part_cat_seg_head.py, part_material_cat_seg_head.py, hops_head.py
  modeling/transformer/           cost aggregators and predictors
  data/                           dataset registration and mappers (incl. object_part_material_mapper.py)
  evaluation/                     partcatseg, material and HOPS evaluators
  third_party/                    modified OpenAI CLIP (dense features), material prompt templates
docs/                             detailed docs and meeting slides
```

`open_clip/` and `transformers/` are vendored upstream code. `transformers/` shadows any installed
`transformers` when python runs from the repo root.

## Detailed docs

| doc | contents |
|---|---|
| [docs/partmaterial/README.md](docs/partmaterial/README.md) | why and how the material branch is built, with slides |
| [docs/part_material.md](docs/part_material.md) | PartMaterialCATSeg training, loss curves, prompt-template ablation, inference outputs, meeting figure |
| [docs/gc6d_part_segmentation.md](docs/gc6d_part_segmentation.md) | per-object inference on GraspClutter6D, SAM 3 masks, object classes |
| [docs/hops.md](docs/hops.md) | HOPS port, its released-code oddities, runs and GC6D findings |
| [docs/radio.md](docs/radio.md) | C-RADIOv4 probes, the RADIO-guidance model and the dual cost volume |
| [CLAUDE.md](CLAUDE.md) | full engineering log: environment traps, measurements, decisions |

## Acknowledgement

This fork builds on [PartCATSeg](https://github.com/kaist-cvml/part-catseg) and
[HOPS](https://github.com/TJU-IDVLab/HOPS). Upstream PartCATSeg acknowledges
[PartCLIPSeg](https://github.com/kaist-cvml/part-clipseg), [OV-PARTS](https://github.com/OpenRobotLab/OV_PARTS),
[CLIPSeg](https://github.com/timojl/clipseg), [Mask2Former](https://github.com/facebookresearch/Mask2Former),
[CLIP](https://github.com/openai/CLIP) and [OV-DETR](https://github.com/yuhangzang/OV-DETR). Data:
[PACO](https://github.com/facebookresearch/paco), [DMS](https://github.com/apple/ml-dms-dataset),
GraspClutter6D. Models: [SAM 3](https://huggingface.co/facebook/sam3),
[C-RADIO](https://github.com/NVlabs/RADIO).
