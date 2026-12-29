# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

PartCATSeg (CVPR 2025): open-vocabulary **part** segmentation built on CAT-Seg's cost-aggregation
design, as a Detectron2 project. Upstream: `github.com/kaist-cvml/part-catseg`.

## Commands

There is no build step, linter, or test suite for the project code (`open_clip/tests` belongs to the
vendored library). Everything runs through the one entry point, `train_net.py`, a Detectron2
`DefaultTrainer` launcher. Run it from the repo root: dataset roots and weight paths in the configs are
relative.

```sh
# train
python train_net.py --num-gpus 4 --config-file configs/zero_shot/partcatseg_voc.yaml

# evaluate a checkpoint
python train_net.py --num-gpus 4 --config-file configs/zero_shot/partcatseg_voc.yaml \
    --eval-only MODEL.WEIGHTS ./weights/partcatseg_voc.pth

# any config key can be overridden as trailing KEY VALUE pairs, e.g. a quick 1-GPU smoke run
python train_net.py --num-gpus 1 --config-file configs/zero_shot/partcatseg_voc.yaml \
    SOLVER.IMS_PER_BATCH 1 SOLVER.MAX_ITER 10 OUTPUT_DIR output/smoke
```

Configs: `configs/zero_shot/{partcatseg,catseg}_{voc,ade,partimagenet,partimagenet_ood}.yaml`, which
inherit from `configs/base_{partcatseg,catseg}_config.yaml` through `_BASE_`. `setup()` calls
`cfg.set_new_allowed(True)`, so **a mistyped config key is silently accepted, not rejected**.

Dataset preprocessing (one-off, see README for downloads):
`baselines/data/datasets/mask_cls_collect.py` (PascalPart116 label counts) and
`datasets/partimagenet_preprocess.py` (needs `datasets/LOC_synset_mapping.txt`).

## Required files on disk

- `pretrain_weights/model_final_base.pth` (CAT-Seg weights). Every PartCATSeg config sets it as
  `MODEL.WEIGHTS`, and `DINOv2Backbone.__init__` also reads it directly to pull the `backbone.dinov2.*`
  tensors.
- Datasets under `datasets/` (`PascalPart116`, `ADE20KPart234`, `PartImageNet`, `PartImageNet_OOD`).
  The root can be overridden with `$DETECTRON2_DATASETS`.
- Internet access on first run: the DINOv2 backbone is fetched with
  `torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')`, and the CLIP ViT-B/16 weights are
  downloaded by `baselines/third_party/clip.py`.

## Environment (pixi)

The env is defined in `pixi.toml` / `pixi.lock` and lives in `.pixi/envs/default`.
**Always `source ./pixi_setup.sh` before any `pixi` command.** pixi takes its cache location from
env vars, not from the manifest, and its default `~/.cache/rattler` is on `/`, which is ~100% full
and shared by every user of this server. `[activation.env]` additionally points the runtime caches
(`TORCH_HOME`, `HF_HOME`, `CLIP_CACHE_DIR`, `XDG_CACHE_HOME`, `TMPDIR`) into the project, so
`pixi run` / `pixi shell` never write to `~`.

```sh
source ./pixi_setup.sh && pixi install          # create / sync the env
pixi run python train_net.py --num-gpus 1 --config-file configs/zero_shot/partcatseg_voc.yaml ...
```

Never `pip install` into this env. Add packages with `pixi add` / `pixi add --pypi` so the lock
stays authoritative. torch 2.2.2+cu121 is a **conda** package (pytorch channel), and detectron2 is
compiled against it from a pinned git commit (`no-build-isolation`, using the env's `cuda-nvcc`
12.1; there is no system nvcc). A PyPI torch arriving by any route would break detectron2's
`_C` extension.

Deliberate deviations from the README, each explained in `pixi.toml`:
- Pillow is 9.4 (`<10`), not 9.5.
- `mmcv` is the ops-free version, not `mmcv-full`.
- mmsegmentation is omitted.
- **`open_clip_torch` is not installed.** With it installed, `import open_clip` imports the
  vendored `transformers/` and crashes, so ViT-H/ViT-G CLIP don't work (same as upstream).

`requirements.txt` is stale (it pins torch 1.12.1).

**Run `pixi run fetch-dinov2` once after `pixi install`.** `DINOv2Backbone` loads
`torch.hub.load('facebookresearch/dinov2', ...)` without a pinned version, so it fetches DINOv2's
latest `main`. Since 2025-06-11 that code uses `float | None` (Python >= 3.10) and fails with
`TypeError: unsupported operand type(s) for |`. `fetch_dinov2.py` fills torch.hub's cache dir
(`$TORCH_HOME/hub/facebookresearch_dinov2_main`) with commit `85a2460`, which was `main` when
PartCATSeg was released. torch.hub then reuses that copy ("Using cache found in ...").
**Never pass `force_reload=True`**: it would re-download the incompatible code.

## Single-image inference

`infer_image.py <image or dir> [--models paco|voc|ade] [--weights X.pth] [--vocab ...|--vocab-file F]
[--objects ...] [--min-score ...]` writes `results/<scene>/`. The default model is `paco`
(`output/partcatseg_paco_tabletop/model_final.pth`); `--weights` loads any checkpoint for a single model.
`--vocab`/`--vocab-file` give a zero-shot vocabulary of `"<object>'s <part>"` names. They are
registered as metadata-only and set as `DATASETS.TEST`, which is where the predictor builds its test
text embeddings, so nothing is retrained. Outputs:
- `*_parts.png`: overlay with part names;
- `*_labels.png`: uint16 label map, 65535 = no part;
- `*_parts.json`;
- `*_comparison.png`: the input next to each model's overlay.

It reproduces the inference branch of `PartCATSeg.forward` with one difference: there is **no
ground-truth object conditioning**. The benchmark masks every part channel that doesn't belong to
the GT object and scores only pixels inside the object, so the model never learned to reject
background. On whole images, the background channel (loss weight 0.05) almost never wins and
nearly every pixel gets a part label. Use `--objects` and/or `--min-score` to limit this.
On GC6D scene 000000 it takes ~5 GB of GPU and ~40 s once the weights are cached.

`--obj-masks <png ...>` (one binary mask per object, e.g. GraspClutter6D
`mask_visib/<frame>_*.png`) fixes this. It runs the model once per object: a square crop around the
mask (`--crop-margin` 0.15) resized to 384² (`--crop-size`; the training crop size), conditioned on the
object class with the highest mean object score inside the mask. The object class comes from the
object channels of the part+object head. Only pixels inside a mask are labelled, and `*_objects.png`
shows the predicted object per mask. On GC6D 000000 frame 1 (16 GT masks) it takes ~15 s, and its
boundaries follow the objects, unlike the whole-image mode, which yields ~80×45 px blobs because
CLIP sees the 16:9 image squashed to a 24×24 patch grid. Object classes there are right for the
mugs, cans and most boxes, but wrong for some boxes (book / carton / mug) and are inconsistent
across instances that share an obj_id. Output names carry a mode tag
(`_<mask dir name>`, e.g. `_mask_visib` / `_sam3_masks`, and `_ms<min-score>`) so runs don't overwrite each other.

`run_part_seg.sh` wraps both mask sources: set `MODE` (gt | sam3 | both), `SCENE_DIR`, `FRAME`
(or `IMAGE`), `WEIGHTS` and `EXTRA_ARGS` at the top, then run `bash run_part_seg.sh`.

SAM 3 masks: `export_sam3_masks.py <image>` writes `results/<scene>/sam3_masks/<stem>_sam3_*.png`.
SAM 3 needs transformers 5, so it runs with **SegObjectMaterial's** env, called directly, not via
`pixi run`. That repo's `pixi.toml` still sets `HF_HOME`/`TORCH_HOME` to the old
`/scratch2/soumo_roy/...` path, so `pixi run` would try to re-download the gated weights:
`HF_HOME=/scratch2/ennovatex.Soumo/.cache/huggingface HF_HUB_OFFLINE=1 /scratch2/ennovatex.Soumo/SegObjectMaterial/.pixi/envs/default/bin/python export_sam3_masks.py <img>`.
The script drops this repo from `sys.path` because the vendored `transformers/` would shadow 5.x.
On GC6D 000000 frame 1, prompt `item` returns 16 objects against 16 GT, with near-GT masks. The
per-object classes are about as good as with GT masks but flip on a few objects (pitcher
cup↔bottle, small bottle → cup). Object scores are often 0.06–0.2, so the object choice, not the
masks, is now the weak link.

`--obj-classes <json>` gives the class per mask instead (keys: mask file name, stem, or GC6D
obj_id; `_`-prefixed keys are comments; `null` / unknown names fall back to the model, with a
warning). Output names then carry `_given`, and each record has `object_source` given | predicted.
`datasets/gc6d_obj_classes.json` maps GC6D obj_ids to PACO names for scenes 000000 and 000003. GC6D
has **no object names anywhere** (`models_info.json` is geometry only), so they were named by eye.
`export_sam3_masks.py --prompt pitcher=mug box can bottle` runs one SAM 3 pass per prompt, dedups
overlapping masks (IoU > 0.5, best score wins) and writes `<stem>_sam3_classes.json`.
`run_part_seg.sh` exposes both (`OBJ_CLASSES`, `SAM3_PROMPTS`).
Measured 2026-11-04: on 000000 + 000003 the model's own object choice was wrong for 6 of 27 GT masks.
With the class given, parts look mostly right on both GT and SAM 3 masks.
**So the bottleneck for GC6D is object classification, not part quality.** That is why porting
HOPS (CVPR 2026, a PartCATSeg fork that improves object extent and part under-segmentation, still
evaluated with GT object classes, no released checkpoints) was judged not worth a retrain yet.

Fixed 2026-10-28: the model's logits cover the *padded* input (ImageList pads to a multiple of 32).
`sem_seg_postprocess` crops by input-pixel size on the low-res logit grid, i.e. not at all, so the
padded rows were stretched over the image, shifting predictions by up to ~4 % vertically.
`infer_image.forward` now crops the logits proportionally before upsampling. Upstream's evaluator
has the same issue and was left untouched.

`GraspClutter6D` now lives at `/scratch2/ennovatex.Rath/dataset/GraspClutter6D-2` (another user's
tree: read only).

`baselines/third_party/clip.py:_download` was changed to honour `CLIP_CACHE_DIR`. Its default
(`~/.cache/clip`) is unchanged.

## PACO tabletop dataset (added for GraspClutter6D part segmentation)

The goal is part segmentation of tabletop objects (GraspClutter6D scenes). Neither VOC's nor
ADE's vocabulary covers those objects, so the model is trained on **PACO-LVIS restricted to 39
tabletop objects / 197 object-part classes**. Examples: bottle, box, can, cup, mug, jar, bowl,
plate, knife, scissors, drill.

| stage | location |
|---|---|
| raw annotations | `/scratch2/ennovatex.Soumo/part_datasets/PACO/annotations/paco_lvis_v1_{train,val,test}.json` |
| images | `/scratch2/ennovatex.Soumo/part_datasets/coco/{train,val}2017/` — only the ~57.6k PACO images, fetched by `PACO/download_images.sh` |
| converted | `/scratch2/ennovatex.Soumo/part_datasets/PACO_tabletop/` (by `datasets/paco_tabletop_preprocess.py`) |
| registration | `baselines/data/datasets/register_paco_tabletop.py`; registers nothing if `classes.json` is absent |
| config | `configs/zero_shot/partcatseg_paco_tabletop.yaml` |
| train + test | `bash train_paco.sh [KEY VALUE ...]` (env: `OUT`, `NUM_GPUS`, `FORCE`); resumes, then scores `model_final.pth` on PACO test |

About the images:
- The script fetches them one at a time, 48 in parallel. A single connection to
  `images.cocodataset.org` runs at ~67 KB/s from this server, which would make the 20 GB COCO zips
  a multi-day download.
- The script is resumable: re-run it to fill gaps. All 57,643 present as of 2026-10-28.
- The data root was renamed from `/scratch2/soumo_roy` to `/scratch2/ennovatex.Soumo` (2026-10-28).
  The converter bakes **absolute** paths into `PACO_tabletop/*.json`, so after any move re-run it.

`DETECTRON2_DATASETS` is set to `/scratch2/ennovatex.Soumo/part_datasets` in `pixi.toml`, which the VOC
and ADE configs need too.

The tabletop object list is the `TABLETOP` dict in the converter. Change the list there and
re-run the converter (~30 s, CPU only).

Design decisions:
- **No zero-shot split:** every class is trained on. The evaluator reports `mIoU-base` over all
  classes and skips the `-unbase` metrics.
- Splits are PACO's own. Train on `train`, validate on `val` (`*_val_obj_condition`); `test` is
  the original LVIS val set.
- The object map is **pre-rendered** (`annotations_detectron2_obj/`) rather than drawn by the
  mapper from object polygons. Every part pixel overrides it with its own parent's class.
  Otherwise overlapping objects (a mug inside a bowl) leave mug parts inside the "bowl" region,
  and conditioning on "bowl" supervises and scores mug parts. This was caught by a check and
  fixed.
- Object display names are cleaned for CLIP ("drinking glass", "computer mouse", …). **No object
  name may be a substring of another.** Upstream's object-conditioned inference selects parts
  with `obj_class in class_name`, so "pen" would also admit "pencil" parts; PACO's pen is
  therefore named "ink pen". The converter asserts this.
- Training starts from `weights/partcatseg_ade.pth` (fine-tune). The paper instead starts from
  the CAT-Seg base checkpoint, which is not downloaded here.
- In COCO images the tabletop objects are usually small; parts cover ~6 % of pixels per image.
- **One 4090 cannot hold upstream's batch of 4** (22 GB at iter 0, OOM): upstream runs it as
  4 GPUs x 1 image. The PACO config therefore uses `IMS_PER_BATCH 1` + `SOLVER.ACCUM_STEPS 4`
  (`AccumTrainer` in `train_net.py`), which gives the same effective batch and LR schedule. Measured:
  16.1 GB peak, 1.23 s/step (about 6.8 h for 20k steps), and val eval about 11 min per pass (4.3 GB).

## Parts + materials: PartMaterialCATSeg (added 2026-11-24)

The model is `baselines/partmaterialcatseg.py`, a subclass of `PartCATSeg`; **`partcatseg.py` is not
edited**.

- **Head and predictor.** `PartMaterialCATSegHead` (`heads/part_material_cat_seg_head.py`) builds a
  `PartMaterialCATSegPredictor` (`transformer/part_material_cat_seg_predictor.py`). That predictor
  turns its `Aggregator` into a `PartMaterialAggregator` via `__class__` and adds:
  - `conv_material`;
  - `layers_material`;
  - `material_decoder{1,2}`;
  - `material_head`.
- **Calling the head is unchanged.** It still returns `(part_obj, specific, costs)`, so
  `infer_image.forward` works on the new model. `head.forward_material` gives the material logits.
- **Material initialisation.** `PartMaterialCATSeg.load_state_dict` fills missing material tensors
  from conv1 / layers / decoder1 / decoder2 / head of the *checkpoint being loaded*, not at
  construction. Checkpoints are loaded after `__init__`, so a copy made at construction would copy
  random weights. A smoke run showed no "not found in the checkpoint" warnings.
- **Material vocabulary.** It comes from the `material_classes` metadata of `MODEL.MATERIAL.DATASET`
  (`dms_material_train`). `predictor.set_material_vocab(names)` swaps it at test time.
  `class_embeddings` appends the learned BG embedding when `BG_ON`, and `set_material_vocab` drops it,
  because materials have no background class.
- **Tasks.** Records carry `task`: DMS records are `"material"`, everything else is `"part"`. The
  mapper `obj_part_material_semantic` (`object_part_material_mapper.py`) gives every output all three
  maps, filled with 65535 where absent.
- **Training.** Part records go to `PartCATSeg.forward` unchanged. Material records only run the
  material branch, with BCE on labelled pixels, reported as `loss_material`.
  **Never let a material image into PartCATSeg's loss.** With an all-ignore object map,
  `obj_mask` is all False, so BG_ON sets the background target to 1 everywhere and `obj_loss` is
  computed unmasked, which teaches "everything is background".
- **Evaluation.** A `"material"` record returns `material_seg` (M×H×W sigmoid, padding cropped
  correctly). `MaterialSemSegEvaluator` is chosen by `evaluator_type == "material_sem_seg"` in
  `train_net.build_evaluator`.
- **Dataset order.** `DATASETS.TRAIN[0]` and `TEST[0]` must be the PACO (part) datasets, because
  `init_metadata` parses `"<obj>'s <part>"` from them. DMS metadata has `stuff_classes` = material
  names only for the Visualizer.

DMS data:
- The source is a read-only flat dump in Rath's tree,
  `/scratch2/ennovatex.Rath/dataset/Dense-Material-Segmentation`: 41,396 `images/<id>.jpg` and
  `labels/<id>.png` (uint8 DMS ids), plus `taxonomy.json`. Its split was lost.
- `DMS_material/split_ids.json` restores DMS's original split (22,492 / 9,412 / 9,492). It was fetched
  from the `image_id` column of HF `AllanK24/apple-dms-materials` with
  `Material_Seg_AppleDMS/dataset_helpers/fetch_split_ids.py`, run from a throwaway pyarrow venv in
  `.tmp/pqvenv` (no env here has pyarrow; never pip into pixi).
- One train pair in Rath's dump, `25262`, has its label rotated against the image (image 768×1024,
  label 1024×768). It crashed the first full run at iteration 6467 with detectron2's
  `SizeMismatchError`. The preprocessor now drops any pair whose image and label sizes differ, so
  train holds 22,491. val / val_1k / test have no such pair and were unchanged byte for byte.
- `datasets/dms_material_preprocess.py` writes `$DETECTRON2_DATASETS/DMS_material/`: uint16 labels
  (65535 = ignore), `{train,val,test,val_1k}.json` (images by absolute path into Rath's tree) and
  `classes.json`.
- Classes are DMS's `semantic_labels` (52). No label / I cannot tell / Not on list / Bad polygon /
  Multiple materials are ignored.
- Names are rewritten for CLIP. `", "` means synonyms to `class_embeddings`, which averages them, so
  "Plastic, clear" → "clear plastic", "Wood, tree" → "tree bark", and "/" → ", ".

Measured (smoke run, 2026-11-24):
- 16.0 GB peak, ~0.73 s per optimizer step (4 images).
- PACO 21,126 + DMS 22,491 training images, so roughly a 50/50 mix by plain concatenation.
- The config's `EVAL_PERIOD` is 5000: PACO val takes ~12.5 min per pass (0.47 s/image).
- Detectron2 runs the final evaluation even with `TEST.EVAL_PERIOD 0`.

`ProgressBarHook` (`train_net.py`, main process only) is a tqdm bar over optimizer steps that starts at
the resumed iteration and shows the median of the last 20 losses; `PROGRESS_BAR False` disables it.
Detectron2's 20-iteration log lines still print, so the bar is redrawn below them.

Material prompt templates:
- `MODEL.MATERIAL.PROMPT_TEMPLATES`: `""` (default) = the part templates (ImageNet, 80);
  `"material"` = `baselines/third_party/material_templates.py` (80).
- The count must stay 80, because `conv_material` (80 → 128 channels) is initialised from `conv1`;
  the predictor raises otherwise.
- Ablation config: `partmaterialcatseg_paco_dms_mattmpl.yaml`. `train_partmaterial.sh` takes
  `CFG=`, and `OUT` defaults to `output/<config name>`. `infer_part_material.py --config` loads it.
- The default stayed ImageNet on purpose: runs and checkpoints made before the option existed must
  keep the text embeddings they were trained with.
- `docs/partmaterial/compare_templates.py` scores the raw, untrained cost volume zero-shot on DMS val
  (CPU) for both sets.

Over-fitting checks:
- `ValLossHook` in `train_net.py` (`TEST.VAL_LOSS_PERIOD` > 0) logs `val_<loss>` on a fixed held-out
  set, each loss averaged over its own task's images only.
- The held-out images are mapped once at start-up, so their random crops are frozen.
- `plot_training.py <run dir>` plots train vs held-out losses and the validation mIoU.
- The hook was added 2026-11-24 16:52. The first full run (`output/partmaterialcatseg_paco_dms`,
  started 16:48) predates it, so it has no `val_*` series.
- **Never use `FORCE=1` for a test while a training run may be live.** A smoke test OOM'd next to the
  user's 16.6 GB run, because the GPU only has ~7 GB of headroom then. It only crashed itself, but it
  could equally have been the other way round.

Run: `bash train_partmaterial.sh`, then `pixi run python infer_part_material.py <image dir>`. Both
are documented in the README.

`infer_part_material.py --sam3` (or `--masks-dir DIR`, masks `DIR/<stem>_*.png`) is the per-object
mode, and the one to use on GC6D. It reuses `infer_image.label_map_per_object` for parts, and predicts
materials on the same square crop, keeping only pixels inside the mask (`material_per_object`).
- Whole-image material maps are 96×96 before upsampling, so on a GC6D frame small objects took the
  bin's "opaque plastic".
- SAM 3 runs first in a subprocess with SegObjectMaterial's python, so the two models never share
  the GPU.
- `export_sam3_masks.py` takes several images and uses `Path.absolute()`, not `resolve()`: resolving
  a symlink to `scenes/<id>/rgb/000001.png` gave every scene the stem `000001`, so their masks
  overwrote each other.
- `viz_part_material_report.py` makes the meeting figure from a per-object run (CPU, label PNGs + JSON).
  It needs `part_classes` / `material_colors` in the JSON, which `infer_part_material.py` has written
  since 2026-11-25; rerun inference for older results.

**PACO part-level material evaluation (added 2026-12-28).** PACO tags object and part masks with
attributes, 13 of them materials (+ other). `paco_tabletop_preprocess.py` drops all attributes, so they
were never used before. Tags are per mask, not per pixel, and only some masks were tagged (an untagged
mask means "not annotated"). On the 39 tabletop objects: 21 % of object masks and 29 % of part masks are
tagged; plastic, ceramic, metal, glass and paper dominate.
- `datasets/paco_material_eval_preprocess.py` (CPU, seconds) writes
  `$DETECTRON2_DATASETS/PACO_material_eval/{val,test}.json`: per image, the tabletop objects with ≥ 1
  tagged mask and their tagged masks (RLE), each with the DMS names accepted as correct. Plastic is
  split by PACO's transparency tag (transparent → clear plastic, opaque → opaque plastic,
  translucent/none → either). Paper accepts paper or cardboard; rattan → wicker; fabric / crochet / wool /
  velvet → "fabric, cloth". test: 3,456 images, 4,648 objects, 11,440 part + 4,638 object masks.
- `eval_paco_material.py predict --model dinov2|radio|radio_dualcost` (GPU, resumable jsonl in
  `results/paco_material_eval/`) gives each mask the majority vote of the per-pixel argmax. Two
  protocols: `whole` (one pass per image) and `object` (crop around the GT object mask, as
  `infer_part_material.py --masks-dir`). `score` (CPU) writes `RESULTS.md` / `results.json`. Headline:
  single-material masks ≥ 100 px. `--dry-run oracle|constant` checks the plumbing on CPU: the oracle
  scores 99.5 %, every miss being a mask covered by a smaller mask of another material.
- `run_paco_material_eval.sh` runs all three models in tmux `paco-mat`. Before each one it waits for
  three free-GPU minutes in a row. GPU time: 10–16 min per model for both protocols on test.
- **Result (test, 2026-12-28), part accuracy / part macc / object accuracy:**

  | | `object` | `whole` |
  |---|---|---|
  | DINOv2 | 69.7 / 54.7 / 70.8 | 58.2 / 45.5 / 62.0 |
  | RADIO | 75.1 / 59.6 / 76.7 | 64.9 / 52.6 / 68.0 |
  | RADIO + dual cost | 76.3 / 60.6 / 77.5 | 66.0 / 52.5 / 69.3 |

  - The object crop adds ~10 points for every model.
  - RADIO guidance adds ~5. That contrasts with Samsung, where RADIO materials collapse to "paint".
  - The dual cost doesn't feed the material pathway, and there is one run per model, so radio vs
    radio_dualcost isn't attributable.
  - Weakest classes: transparent plastic 28–32 % (mostly called glass), wood ~34 %, crochet < 12 %
    (called wicker).

**Material branch trained on PACO's own materials (trained 2026-12-29, results below).** The same images
as the part branch, with no DMS.
- `datasets/paco_material_preprocess.py` (CPU, ~30 s) writes `$DETECTRON2_DATASETS/PACO_material/`:
  uint16 label maps (65535 = ignore), `{train,val,test}.json` in the DMS_material record format, and
  `classes.json`.
  - 11 classes: PACO's 13 with crochet / wool / velvet merged into "fabric, cloth", and plastic split by
    the transparency tag (translucent or untagged plastic is ignored).
  - Rattan is named "wicker, rattan" and paper "paper, cardboard", because PACO tags boxes as paper.
  - Object tags are painted first, then part tags on top. Multi-material masks paint ignore, and so do
    pixels where same-stage masks conflict.
  - Train: 16,596 images, 6.7 % of their pixels labelled. Stone has only 4 images, so it is effectively
    untrained.
  - It reuses `build_records` from the eval converter. That function was split out of `convert`, and the
    eval JSON was checked byte-identical afterwards.
- Registered as `paco_material_{train,val,test}` (`register_paco_material.py`).
- Config `partmaterialcatseg_radio_dualcost_paco_pacomat.yaml`: the dual-cost config with
  `MATERIAL.DATASET paco_material_train` and TRAIN = PACO parts + PACO materials.
  - About 17 % of material crops hold no labelled pixel and are redrawn, so the mix is ~60/40 parts.
- `train_partmaterial.sh` now tests on `paco_material_test` for any config naming `paco_material_train`.
- `eval_paco_material.py --model radio_dualcost_pacomat` is wired up.
  - `TO_DMS` scores "paper, cardboard" as correct wherever paper or cardboard is accepted, the same rule
    as for the DMS models.
  - Re-scoring the DMS models with this change gave a byte-identical `results.json`.
- `run_pacomat_chain.sh` (tmux `pacomat`, log `results/pacomat_compare/logs/chain.log`) chains five steps:
  smoke test (it stops on failure), full training (checkpoints every 2,500 steps, since disk is 97 % full),
  the PACO material evaluation, GC6D 0/1/3 inference on the `results/dualcost_compare` inputs, and the figures.
  - Before each GPU step it waits until no SegObjectMaterial job is alive and the GPU has no compute process
    on 3 checks 60 s apart.
  - It detects jobs with anchored `pgrep` patterns: the job scripts' and python's own command lines, not the
    tmux / zsh wrappers.
  - Rerun it to resume.
- `results/pacomat_compare/make_material_compare.py` (CPU) shows material maps side by side, with a
  per-object / per-part table.
  - It decodes each run with **its own** `material_classes`. `make_compare3.py` applies the first run's
    names to all runs, so it must not be used across vocabularies.
  - `samsung_render_labels.MATERIAL_COLORS` gained the PACO names "paper, cardboard", "stone" and
    "wicker, rattan", coloured like their DMS counterparts. DMS colours are unchanged.
- **Result (2026-12-29, one run; output `output/partmaterialcatseg_radio_dualcost_paco_pacomat`).** Trained 07:01 → 13:11
  (incl. test evaluation); compared with the DMS-trained dual-cost run it replaces:

  | | DMS materials | PACO materials |
  |---|---|---|
  | PACO parts mIoU, `oracle_obj` / `pred_all` | 30.6 / 20.3 | 29.2 / 19.2 |
  | PACO part-level material acc / macc, `object` | 76.3 / 60.6 | **86.9 / 69.7** |
  | same, `whole` | 66.0 / 52.5 | **84.4 / 66.4** |

  - The material comparison favours the new model twice over: PACO test is in-domain for it, and it picks from 11
    classes, not 52 (the DMS models lose many masks to "paint, plaster, enamel", which the new vocabulary lacks).
  - Per class: transparent plastic 30 → 57, metal 69 → 91, paper 73 → 92; wood 36 → 29 and crochet 9 → 0 got worse.
  - GC6D 0/1/3 (`results/pacomat_compare/`, no ground truth): "paint" cans become metal and "paint" pens/soap plastic,
    but the wooden board in scene 3 goes wood → paper/cardboard, and the red dishes stay ceramic in both.
  - `paco_material_test` pixel mIoU 54.0 (11 classes) is not comparable with DMS test 47.5 (52 classes).

**Never write to the home directory (`~`, `/home/ennovatex`) or `/tmp`; use `/scratch2` for
everything** (user rule, 2026-11-26). Both are on `/`, which is ~100 % full and shared. In practice:
- Temp files go in `.tmp/`, not the session scratchpad (which is under `/tmp`).
- `source ./pixi_setup.sh` before any `pixi` command *and* before running
  `.pixi/envs/default/bin/python` directly. It points TMPDIR and the pip, uv, rattler, torch, HF, CLIP
  and matplotlib caches into the project. Without it, a direct python call would default to
  `~/.cache` and `~/.config`.
- Other envs called directly, e.g. SegObjectMaterial's for SAM 3, need `HF_HOME` set explicitly to
  `/scratch2/ennovatex.Soumo/.cache/huggingface`.

## Samsung_dataset (real captures), added 2026-12-07

Location: `/media/ennovatex/Extreme SSD/Samsung_dataset`. Treat it as read-only.
- 25 scenes: scene001–015 and scene026–035.
- Each scene has `camera_{1,2,3}/{images,depth}/camera_<c>_<timestamp>.png` (1280×720) with 9–10 frames,
  plus `transformation/` and `pointclouds/`.
- The objects sit on a table, sometimes in a tray, inside a full room scene.
- `annotations_predicted/` (2026-10-30) comes from an older, different pipeline. Its `cvat/` folder
  holds those predictions packaged for CVAT; **there are no ground-truth labels**.

**Frame 0 of cam1 is all black in scene030/031/034** (mean pixel value ≈ 0).

`results/samsung_part_material/` holds the first frame per camera through PartMaterialCATSeg, with
ID-tagged figures. Its README explains the pipeline. Two scripts were added:
- `samsung_roi.py`: crops to the objects on the table, using SAM 3 table/item/tray masks.
- `run_samsung_part_material.sh [--serve|--serve-only]`: the whole pipeline end to end.
- `samsung_render_labels.py`: draws the main on-image figure (part fill = material colour, big object
  labels), a `_grid.png` view with every O#/P#/M# ID plus the legend, and
  `figures/index.html`, CPU only.

SAM 3's `table` mask excludes the objects on the table, so "is this item on the table" must test
against the mask's convex hull. SAM 3 `item` also returns tray rims; the README gives the filter.

**GC6D annotation viewer (2026-12-22).** `bash run_gc6d_annotation_viewer.sh [--build-only|--serve-only]` builds
`results/gc6d_cvat_fixed_viewer/` with `viz_gc6d_annotations.py` (CPU, ~11 s) and serves it on `127.0.0.1:8767`
(tmux session `gc6d-viewer`). The page template is `viz_gc6d_annotations.html`.
- Source: `/media/ennovatex/Extreme SSD/Graspclutter6D_part_material/cvat_fixed` (read-only, 235 scenes, one 1920×1080
  frame each). It reads each scene's `annotations/instances_default.json` (COCO; RLE is CVAT's uncompressed column-major
  form). `.annofix/` is the fixing tool's copy, exported at the same moment; only its `review_status` is used.
- CVAT label colours differ between scenes (66 variants), so the viewer uses fixed material colours.
- Masks are pre-rendered into `lbl/<scene>.png`: R = part index × 5, G = object index × 5. The page rounds when it
  decodes, so a small browser colour shift can't change an index.
- Rerun `--build-only` after the annotations change; the running server picks the new files up.
- Scene sets for the page's filter come from `--set NAME=FILE` (6-digit ids, `#` comments). The default is
  "team fixed" = `datasets/gc6d_team_fixed_scenes.txt`: the 108 scenes the team had fixed as of 2026-12-22. The search
  box also accepts a pasted list of scene numbers.
- In that export, 1,747 annotations are "water" (food cans, toy animals, caps, ball bearings), and 1,733 of them are
  not marked reviewed.

**C-RADIOv4 object classes (2026-12-16)**, in `results/samsung_part_material_radio/` (README there):
- C-RADIOv4-H + SigLIP2-g adaptor, zero-shot, classifies each mask over our 38 objects (context crop + masked
  crop summaries, z-score fused). The classes go to `infer_part_material.py --obj-classes`.
- On PACO test it beats our trained head: 79.8 vs 71.2 top-1, 83.0 vs 60.9 mean per class. Its dense
  adaptor features are not text-aligned (1 %).
- On DMS materials, zero-shot RADIO is worse than ours (accuracy 25.9 vs 61.5), so materials still come
  from our model.
- An MLP probe on frozen RADIO *backbone* features (context crop, masked crop, mask-pooled dense) is a
  different story. It was trained on 51k stratified DMS-train components and scored on FMMC's 39,804 test
  components: 62.9 / 70.0 / 83.9 mIoU / mAcc / acc, against FMMC 49.0 / 66.9 / 74.5 and ours 28.4 / 36.9 / 61.5.
  Features are in `.tmp/radio/probe_feats_*.npz` (1.9 GB); scripts are in the results folder's `scripts/`.
- Parts, same recipe (frozen RADIO dense at 768² + 3-layer conv head, object-conditioned, 6 epochs on PACO
  tabletop train): PACO test part mIoU **53.6 vs ours 32.3** with the GT object class, and **41.4 vs 24.0**
  with RADIO's zero-shot class (ours with its own class: 20.2). Fixed 197-class output, so not open-vocabulary.
  384² control (same input size as our model): 51.5 / 39.6, so resolution explains only ~2 of the 21 points.
  Head `results/samsung_part_material_radio/parts_probe_head.pt`. Run on all 75 Samsung frames
  (`results/samsung_part_material_radio_partprobe/`) and GC6D 0/1/3 (`results/gc6d_radio_compare/radio_partprobe`);
  side-by-side part figures in `results/slides_radio/parts/`.
- `results/samsung_part_material_radio_probe/` uses that probe on Samsung, with one material per
  object x part region (>= 500 px; others take the object's material). Metal tool heads and can bodies are
  fixed, but some bottle/bowl surfaces become "fabric".
- How to run: SegObjectMaterial's python with `PYTHONPATH=.tmp/radio/shim` (einops symlink),
  `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`, `HF_HOME` as for SAM 3 and `TORCH_HOME=$PWD/.cache/torch`.
- Weights: 1.7 GB RADIO + 7.5 GB SigLIP2-g text tower, already cached.

**RADIO as PartMaterialCATSeg's guidance backbone (added 2026-12-16).** Motivated by the part probe: at
the same 384² input, frozen RADIO features + a small head beat our trained model by ~19 mIoU points.
- `baselines/modeling/backbone/radio_backbone.py` (`RADIOBackbone`) is a drop-in for `DINOv2Backbone`.
  It returns RADIO's 1280-channel dense features at `MODEL.RADIO.RESOLUTION` (512 → 32×32 tokens, like
  DINOv2 at 448), resized to res2/res3/res4 = 96/48/24.
  - The model's input is PIXEL_MEAN/STD-normalised, so the backbone undoes that normalisation (RADIO
    wants RGB in [0,1]).
  - RADIO is **frozen, bf16, and deliberately not a submodule** (`self.__dict__["radio"]`). This keeps
    it out of `state_dict`, the checkpoints (+2.6 GB each otherwise) and the optimizer. It moves to the
    input's device on the first forward.
- Config: `configs/zero_shot/partmaterialcatseg_radio_paco_dms.yaml`.
  - It is `partmaterialcatseg_paco_dms.yaml` with `BACKBONE.NAME RADIOBackbone`,
    `APPEARANCE_GUIDANCE_DIM 1280` and `DECODER_GUIDANCE_DIMS [1280, 1280]`: same start checkpoint,
    data and schedule.
  - Only the guidance-projection convs (whose input width changes from 384 to 1280) start untrained.
  - Defaults `MODEL.RADIO.{VERSION c-radio_v4-h, RESOLUTION 512}` are in `baselines/config.py`.
- **RADIO needs timm >= 1.0; the env pins 0.9.1** (`AttentionPoolLatent` import error).
  - Until the env is upgraded, `train_partmaterial.sh` detects a RADIO config and puts
    `.cache/radio_timm` (a symlink to SegObjectMaterial's timm 1.0.28) first on `PYTHONPATH`; it can be
    overridden with `RADIO_TIMM_PATH`.
  - Any other entry point that builds this config (e.g. `infer_part_material.py --config ...radio...`)
    needs `PYTHONPATH=.cache/radio_timm` too.
  - The CPU check (`.tmp/radio_port/check_build.py`) builds the full model under that timm.
- Run: `CFG=configs/zero_shot/partmaterialcatseg_radio_paco_dms.yaml bash train_partmaterial.sh`
  → `output/partmaterialcatseg_radio_paco_dms`.
- **Result (trained 2026-12-17, test sets):**

  | | DINOv2 | RADIO |
  |---|---|---|
  | PACO parts mIoU, `oracle_obj` | 28.3 | 28.8 |
  | PACO parts mIoU, `pred_all` | 16.6 | 18.6 |
  | DMS materials mIoU | 43.4 | 47.2 |

  Val parts `mIoU-base` was 48.2 vs 43.7, but on test that gain shrinks to 40.0 vs 39.4.
- **Real images (`results/radio_guidance_compare/`, README there).** Same masks and object classes for both models.
  - On GC6D the result is mixed. Some fixes are real: the plastic pitcher, cardboard boxes and clamp parts.
  - On Samsung, RADIO-guided materials collapse to "paint, plaster, enamel": 273 of 622 objects vs 73 with
    DINOv2. So the DMS gain does not transfer there.
- The README architecture figure (`assets/partmaterialcatseg_architecture*.png`) shows RADIO guidance and,
  since 2026-12-22, the dual cost volume (the teal band under pathway ②).
  - It is rendered from `assets/architecture_src/*.svg` by `/usr/bin/python3 assets/architecture_src/render.py`.
  - That script uses the system python on purpose: it has librsvg and pycairo through `gi`. Fonts are
    downloaded to `.tmp/fonts`.
  - The snap Firefox can't read `/scratch2`, and running it would write to `~/snap`. Don't use it.

**Dual cost volume, zero-shot check (2026-12-21, `results/radio_dualcost_zeroshot/`, README there).** Idea: a
second cost volume from RADIO patch tokens through the SigLIP2-g **summary (CLS)** adaptor vs SigLIP2 text, added
after `cost_corr_embed` (`part_cat_seg_model.py:843`) with a zero-init gain. Raw cost volumes on PACO val,
oracle-object protocol, whole image / object crop mIoU:
- RADIO CLS adaptor on patch tokens: **17.7 / 22.5**;
- CLIP ViT-B/16, pretrained: 11.7 / 12.5;
- CLIP fine-tuned (RADIO-guidance checkpoint): 12.1 / 13.2;
- RADIO dense adaptor: 7.7 / 7.7;
- no-image baseline (each object's most common part): 13.4.

So the CLS-on-patches route **is** text-aligned. It is the only raw cost above the no-image baseline. The earlier
"not text-aligned (1 %)" applies to the *dense* adaptor only. `feature_normalizer` is Identity for c-radio_v4-h,
so raw and normalised patch tokens are the same.

**Dual cost volume, implemented (2026-12-21), opt-in with `MODEL.RADIO.TEXT_COST True`.**
Config: `configs/zero_shot/partmaterialcatseg_radio_dualcost_paco_dms.yaml`, the RADIO-guidance config plus the
flag (same start checkpoint, data and schedule) → `output/partmaterialcatseg_radio_dualcost_paco_dms`.
- **Text cache first:** `export_radio_text_cache.py` (SegObjectMaterial's env, same env vars as SAM 3 / RADIO)
  writes `.cache/radio_text/siglip2-g_c-radio_v4-h.pt`: the SigLIP2-g summary MLP's weights plus each class's
  SigLIP2 text embedding (mean over the same 80 ImageNet templates). It appends to an existing cache. A new
  vocabulary needs a re-export, because the predictor raises KeyError on a name that isn't in the cache.
  This exists because SigLIP2's text tower needs transformers 5, which can't load in this env.
- `RADIOBackbone` rebuilds that MLP with RADIO's own factory, checks it against a saved reference output, and
  adds `radio_text` (B×1536×32×32, unit-norm) to its output dict. Like RADIO, the MLP is not a submodule.
- The predictor turns it into a cost volume against the cached text: per-pixel z-score over classes, resized
  to 24×24, zero plane for BG. That gets added after `cost_corr_embed` (`Aggregator.forward(extra_specific_cost=)`)
  scaled by `transformer.radio_gain`, a zero-init `[1,128,1,1,1]` parameter. It is the only new
  state_dict key. The cached text is held as non-persistent buffers.
- Every other `vis_guidance` consumer skips the `radio_text` key.
- **The `fork_rng` in `load_text_mlp` is load-bearing.** The predictor's background text vector is drawn
  at init (`non_object_embedding`) and baked into the text features in `__init__`. `class_embeddings` is
  `no_grad`, so that parameter never trains and the checkpoint's copy is never used. The BG vector is
  therefore a function of `SEED` and how much RNG was drawn before it. Building the MLP without the fork
  gave the dual-cost model a different BG vector from the RADIO model it fine-tunes, and broke bit-identity.
- Check, `.tmp/radio_dualcost/check_dualcost.py`, GPU deterministic, ~35 s (on CPU, model builds take hours):
  - with gain 0, the output is bit-identical to the RADIO model on PACO val + DMS val_1k (all costs too);
  - with gain 0.5, part argmax changes on 5.5 % of pixels and materials don't change;
  - `radio_gain` receives a gradient on a part step. PASSED 2026-12-21 23:32.
- Trained 2026-12-21 23:32 → 2026-12-22 04:27 (0.74 s/step, 16.4 GB). The test evaluation finished at 05:52.
- **Result (test sets):**

  | | RADIO guidance | + dual cost |
  |---|---|---|
  | PACO parts mIoU, `oracle_obj` | 28.8 | **30.6** |
  | PACO parts mIoU, `pred_all` | 18.6 | **20.3** |
  | DMS materials mIoU | 47.2 | 47.5 |

  - The part gain appears at every val checkpoint (10k / 15k / 20k: +2.7 / +1.6 / +1.6 `oracle_obj`).
  - It is concentrated in some classes: 67 better, 40 worse, median change 0; e.g. drill body 1.6 → 88.5,
    hammer face 32.8 → 1.9.
  - There is one run per config, so run-to-run variance is unmeasured.
  - Compare on `mIoU`, not `mIoU-base`: the latter averages only over classes with IoU > 0, a set that changes
    between models.
  - Details and scripts: `results/radio_dualcost_zeroshot/README.md`.
- **Real images (`results/dualcost_compare/`, README there):** GC6D 0/1/3 and Samsung, with the same masks and
  classes for DINOv2, RADIO and dual cost. `before_after/` has figures in the earlier before/after layout.
  - Parts improve visibly: drill body/handle, marker cap, bogus soap cap gone.
  - Can lids seen from above become "body".
  - The Samsung "paint, plaster, enamel" majority drops from 273 to 208 objects (DINOv2: 73); tools recover the most.
  - No bottle is "clear plastic" any more.
- `infer_image.load_model` seeds with `cfg.SEED` before `build_model` (2026-12-22), so inference uses the training
  BG text vector. This changes 2–5 % of part pixels vs the older unseeded figures and 0 % of material pixels.

**SCRA in RADIO's last block (2026-12-23), code + CPU checks only, no GPU run yet.** This is RADSeg's (CVPR 2026
Findings) Self-Correlating Recursive Attention, on top of the dual-cost model. Details and commands are in
`results/radio_scra/README.md`; the runner is `run_scra.sh` (check | zeroshot | baseline | smoke | train | train-all | table).
- `baselines/modeling/backbone/radio_scra.py` ports RADSeg's *code* (`custom_attn`), which differs from the paper's
  Eq. 6: the similarity comes from the post-`proj` attention output. `SCRALastBlock` replaces `vit.blocks[-1]` and
  runs it once per τ, concatenated tau-major along the batch (τ 0 = the original block, bit-identical).
- Config keys: `MODEL.RADIO.SCRA_TAU` (0 = off, the default), `SCRA_GUIDANCE`, `SCRA_TEXT` (needs `TEXT_COST`).
  Configs `partmaterialcatseg_radio_dualcost_scra{1,2,3}_paco_dms.yaml` are SCRA-1 (guidance only), SCRA-2 (text cost
  only) and SCRA-3 (both), at τ 10. Other τ: `run_scra.sh train <v> <τ>` writes `configs/zero_shot/scra_tau/`.
  `SCRA_TAU` must be a float in YAML (`15.0`), or detectron2 rejects the type.
- Checked 2026-12-23 on CPU (`results/radio_scra/scripts/check_scra.py`):
  - our SCRA matches RADSeg's verbatim `custom_attn` on v4-H's real last block to 7e-7;
  - SCRA-1 leaves `radio_text` bit-identical to the dual-cost model, and SCRA-2 leaves the guidance bit-identical;
  - pass 2 runs in fp32, because RADSeg's code in bf16 is 3–4× further from the fp32 result.
- New metrics, opt-in with `TEST.PART_EXTRA_METRICS True` (on in the SCRA configs):
  - `PartExtraMetricsEvaluator` (`evaluation/part_extra_metrics.py`) adds part-to-part boundary IoU at 0.5 % / 2 % of the
    image diagonal, mIoU by GT-defined part-size tercile, and small-segment (< 5 % of the object) recall to `oracle_obj`;
  - it also writes `part_extra_metrics.json`. The maths is in `part_boundary_stats.py` (numpy + cv2 only).
- `zs_scra.py` (zero-shot τ sweep) takes the SigLIP2-g summary MLP and text embeddings from the dual-cost text cache, so it
  runs in this env with `.cache/radio_timm` and ~3 GB of GPU: no SigLIP2 text tower, no SegObjectMaterial env.
- `RADIOBackbone` now autocasts on CPU too. Its CPU forward never worked before: RADIO's patch generator hands fp32
  patches to the bf16 embedder. The CUDA path is unchanged.
- `PartCATSegEvaluator.__init__` hard-codes `device="cuda"` (two unused lookup tensors). A CPU test must stub `torch.full`
  while building it.

## HOPS (AFM + AEM), ported 2026-11-25, not yet trained

Port of HOPS (CVPR 2026, `github.com/TJU-IDVLab/HOPS`, a PartCATSeg fork; read-only clone in
`.tmp/hops_src/repo`, never run code from it). It is the meta-arch `Hops` (`baselines/hops.py`, standalone,
not a PartCATSeg subclass) with:
- head `HopsHead` (`heads/hops_head.py`);
- `transformer/hops_{predictor,model}.py`;
- evaluator `HopsEvaluator` (`evaluation/hops_evaluation.py`, mapped in `train_net.evaluator_classes`);
- configs `configs/base_hops_config.yaml` and `configs/zero_shot/hops_{voc,ade,partimagenet}.yaml`.

`transformer/AFM_module.py` is copied for reference but nothing imports it. HOPS's `baselines/tagclip/`
and top-level `clip/` were not ported: they are never imported, and `tagclip` would need a top-level
`clip` package.
Run: `bash train_hops.sh` (detached with nohup, log in `output/<config>/train.log`, resumes; `CFG=`, `OUT=`,
`FG=1`, `FORCE=1` as in `train_partmaterial.sh`). Use `TEST.EVAL_PERIOD 5000`. A VOC val pass is 1,209
images at ~0.95 s each, ~19 min, so the config's 1000 would add ~6.5 h of evaluation to ~4 h of training.
- `pretrain_weights/model_final_base.pth` (CAT-Seg base, 1,199,696,707 bytes) was downloaded 2026-11-26
  from `huggingface.co/hamacojr/CAT-Seg`. It has no DINOv2 tensors, so `DINOv2Backbone` keeps torch.hub's
  pretrained weights (frozen). The `*_part`, `layers_object`, `conv2` and guidance-projection layers start
  untrained, as upstream.
- Smoke run (20 steps, VOC): 0.74 s per optimizer step, 11.0 GB peak.

Shared files gained opt-in arguments only. With their defaults, outputs are bit-identical to before
(checked with `torch.equal` on CPU, scripts in `.tmp/hops_port/`):
- `third_party/model_vpt.py` (the file `clip.load` builds): `need_weights` returns 12 per-block attention
  maps of shape [B, 577, 577], averaged over heads. `hops_compat` reproduces HOPS's edit, which applies
  the **last block twice** for dense features: `forward_dense`, then the full block. Features differ by
  up to ~2.9 from the default. Only `Hops` passes `hops_compat=True`. `encode_image_with_attn` is new.
- `third_party/model.py`: `need_weights` (unused by `clip.load`).
- `backbone/dinov2_backbone.py`: `forward(images, need_weights=False)`. If True, it also returns the 12
  per-block DINOv2 attention maps of shape [B, 6, 1025, 1025]. They are recomputed by forward hooks
  because HOPS's modified local DINOv2 is not available and the torch.hub cache must not be edited.
  `Hops` asks for them only with `MODEL.HOPS.COMPUTE_AFM_A True`, because the released code never uses
  the fused attention.

**Trained 2026-11-26 on VOC** (`output/hops_voc/model_final.pth`): 20k steps in 2 h 03 min
(0.37 s/step after warmup), final val `pred_with_gt` mIoU 36.4 / `pred_without_gt` 23.0 (5k: 24.7,
10k: 33.2, 15k: 35.6).
- `viz_hops_voc.py` draws VOC val records (image | GT | HOPS). Run it through `pixi run`: the dataset
  root comes from pixi's activation env, so a direct python call can't find `datasets/PascalPart116`.
- `infer_hops.py <image or dir>` runs HOPS on any image with any registered vocabulary
  (`--vocab-dataset`, default PACO tabletop test). `Hops.forward` reads `obj_part_sem_seg` / `sem_seg`
  before it branches, so the script passes dummy maps. Masks are only used for display.
- **On GC6D (scenes 0, 1, 3) the VOC model finds nothing.** Its stage-1 object map is 97–100 %
  background with the PACO vocabulary and with VOC's own, even on a crop of a single mug, so no parts
  are produced. On VOC it works (a bus is 39 % of its image), and it also misses VOC's unseen dog. HOPS
  needs object classes it was trained on, so a GC6D comparison needs HOPS trained on PACO tabletop.
- So `infer_hops.py` by default replaces HOPS's object stage with the SAM 3 masks: one forward per mask
  (HOPS writes whole boxes, so same-class masks would overwrite each other in one pass). The class is
  chosen either from HOPS's object scores inside the mask (background excluded, p ≈ 0.00, so it is
  noise) or from our model's class for that mask (`<stem>_sam3_masks.json`). `--whole-image` gives the
  native pipeline. `viz_hops_compare.py` (CPU) draws `results/hops_gc6d/report/<stem>_hops_vs_ours.png`
  from the label PNGs. Even with our class, VOC-HOPS gets mug/pitcher outsides as "inner body" and box
  faces as "inner side", while ours gives body + handle and side.

**HOPS on PACO, and HOPS inside PartMaterialCATSeg (`PartMaterialHops`, `baselines/partmaterialhops.py`,
the user's integration).** It is HOPS plus PartMaterialCATSeg's material branch, task routing and
`PartCATSegEvaluator`. At test, `MODEL.HOPS.TEST_REGION gt_class` restricts HOPS's object map to the
GT class, so oracle_obj numbers are comparable. Two configs, each copying its PartCATSeg counterpart's
start checkpoint, data, schedule and evaluation:
- `hops_paco_tabletop.yaml`: PACO only, starts from `weights/partcatseg_ade.pth`, compared with
  PartCATSeg PACO (26.6). The material branch is built but never trained.
- `partmaterialhops_paco_dms.yaml`: PACO + DMS, starts from the PACO PartCATSeg model, compared with
  PartMaterialCATSeg (28.3 / 43.4).
- Measured 2026-11-26, 20-step smokes:
  - `MAX_TRAIN_REGIONS 3` fixes the earlier 23 GB OOM;
  - training: 5.9 GB at 0.74 s/step (PACO only), 6.2 GB at 0.50 s/step (joint);
  - a PACO val pass takes ~17 min (0.64 s/image).
- HOPS's `*_part` stage-2 modules start random, as upstream.
- Both runs were launched back to back at 11:02 via `.tmp/hops_paco_chain.sh`. It logs to
  `.tmp/hops_paco_chain.log` and `output/<config>/train.log`, and each run ends with the test-set
  evaluation (`output/<config>/test/`).

**PartMaterialCATSeg zero-shot benchmark rows (queued 2026-11-26).** Configs:
`configs/zero_shot/partmaterialcatseg_{voc,ade,partimagenet}_dms.yaml`. Each trains like
`partcatseg_<b>.yaml` (CAT-Seg base start, the benchmark's base classes, same crop and LR) plus DMS.
- **Equal part budget:** PartCATSeg saw 80k part images (20k × 4). These runs are 40k steps with
  parts:DMS at about 50:50, so they also see ~80k part images.
- **How the 50:50 mix is reached:** the part train set is listed several times in `DATASETS.TRAIN`
  (VOC ×4, ADE ×3, PartImageNet ×8).
  - VOC needs 4 copies because 34 % of VOC crops have no label. Detectron2 then redraws from the whole
    mixed set, so with 3 copies the part share would drop below 50 %.
  - Measured empty-crop rates: ADE 3 %, PartImageNet 0 %, DMS 0 %.
- **Evaluation:** `EVAL_PERIOD` is 10k (ADE 20k: one ADE pass takes ~56 min).
- **Outputs:** `output/benchmarks/partmaterialcatseg_dms/<b>`.
- **Chain:** `.tmp/pm_zeroshot_chain.sh` (log `.tmp/pm_zeroshot_chain.log`) waits for the HOPS chain,
  runs VOC → PartImageNet → ADE, then writes `output/benchmarks/ZEROSHOT_TABLE.txt` with
  `summarize_benchmarks.py`.
- **Two code changes made for these runs** (backups `.tmp/*.bak-preIgnore`, `.tmp/train_net.py.bak-prePINmaterial`):
  - **Material ignore is now always 65535** (DMS) in the material mapper and `material_loss`. Before,
    it used the part dataset's ignore value, which is 255 on Pascal-Part, so DMS's 65535 would have
    hit `one_hot` and crashed. Behaviour on PACO and DMS is identical, since both use 65535.
  - **`PartImagenetMaterialDatasetMapper`** (`INPUT.DATASET_MAPPER_NAME partimagenet_material`).
- Checked on CPU: the data pipeline of all three configs (part and material routing, label ranges,
  ignore values). No GPU smoke test: the GPU was busy with HOPS and a 16 GB smoke run could have
  OOM'd it.
- `configs/eval/partmaterialcatseg_on_*.yaml` (cross-dataset evaluation of the PACO model) exist but
  that run was cancelled. The user wants zero-shot rows.

**Benchmark slides (2026-11-26):** `docs/partmaterial/make_figures.py` builds `slide7_benchmarks.png`
(parts h-IoU) and `slide8_materials.png` (DMS and FMMC). All literature numbers were checked against the
paper PDFs:
- PartCATSeg Tables 1–3 (arXiv 2501.09688);
- HOPS Tables 3–5 (CVPR 2026 open access; Pred-All only; also gives PBAPS);
- DMS abstract (arXiv 2207.10614: 42.0 mIoU / 58.5 mAcc / 72.9 pAcc, 46 classes).

**FMMC** is SegObjectMaterial's per-object material classifier. Its reported 47.4 / 66.7 / 74.9 on DMS
(`results/eval_table/summary.csv`, "DINOv2-CLIP MLP (paper)") is not comparable with ours, for three
reasons:
- it is given each GT segment and scored per object;
- its held-out set is a random 20 % of DMS, and 4,486 of those images are in the official train split
  we train on;
- it has 57 labels.

The like-for-like comparison (`.tmp/fmmc_cmp/`: `fmmc_predict.py` runs with SOM's python on CPU from its
feature cache; `ours_predict.py`; `score.py`) uses the 1,859 images held out by both, our 52 classes, and
FMMC's 39,804 components rebuilt exactly:
- per object: FMMC 49.0 / 66.9 / 74.5 vs ours (majority vote in the mask) 28.4 / 36.9 / 61.5;
- per pixel inside FMMC's segments: 65.2 / 78.5 / 88.0 vs 44.2 / 52.0 / 81.2;
- ours without masks: 43.1 / 51.0 / 80.2.

HOPS's own `partcatseg.py` is a copy of `hops.py` under the class name PartCATSeg, and it is not even
imported there. **Ours is untouched.**

Released-code oddities, reproduced on purpose and commented at the top of `baselines/hops.py`:
- **AEM is off in training too**: `AEM=1` lands in the `AEM_A` argument.
- `AFM_A` is computed but never used.
- The aggregator layers are not chained, and `layers_part` starts from random init.
- The JSD loss is unused.
- The evaluator scores without GT object conditioning, with background in the mIoU, under the keys
  `pred_with_gt` / `pred_without_gt`, so its numbers are not comparable with PartCATSeg's `oracle_obj`.
- `osi-*` is meaningless on PartImageNet: the part-to-object table falls back to ADE's.

The port's only other changes are `"cuda"` → `"cuda" if available` and `.cuda()` → `.to(self.device)`.
These are identical on a GPU and let the model build on CPU.

Verified on CPU, without weights, using `.tmp/hops_port/build_hops.py` and the PartImageNet config.
- One real training sample: forward + backward, `loss_sem_seg` 1.31. Gradients reach `layers`,
  `layers_part`, the decoder and DINOv2.
- One test image through `HopsEvaluator`.
- Nothing has run on the GPU yet.

**Fixed: VOC object-map paths.** `baselines/data/datasets/utils.py:19` used
`sem_seg_file_name.replace('part','obj')`, which also turned the data root `part_datasets` into
`obj_datasets`. It now replaces only `annotations_detectron2_part`; verified 2026-11-26 that all 8,431
VOC train records find their object map.

`PROGRESS_BAR` is declared in `train_net.setup()`, so `PROGRESS_BAR False` works as a command-line
override. `merge_from_list` rejects undeclared keys even with `set_new_allowed`.

## Architecture

Registration happens at import time. `train_net.py` imports `baselines`, which registers:
- the meta-architectures `CATSeg`, `PartCATSeg`, `ObjCATSeg` and `ObjPartCATSeg` (`baselines/*.py`);
- the heads (`baselines/modeling/heads/`) and backbones such as `DINOv2Backbone` and the Swin variants;
- every dataset split, through the `register_*.py` modules in `baselines/data/datasets/`.

The config picks components by name: `MODEL.META_ARCHITECTURE`, `MODEL.BACKBONE.NAME`,
`MODEL.SEM_SEG_HEAD.NAME`. Only `CATSeg` and `PartCATSeg` have evaluators wired up in
`train_net.py:evaluator_classes`. The `Obj*` variants are present but commented out there.

**Data flow (`baselines/partcatseg.py: PartCATSeg.forward`)**
1. The image is normalised two ways. The CLIP copy is resized to 384² (ViT-B/16) and run through
   `clip_model.encode_image(dense=True)`, which gives the dense CLIP features. The pixel copy goes to
   `DINOv2Backbone`, which resizes it to 448² and produces ViT-S/14 patch tokens, interpolated to
   `res2/res3/res4` at 96/48/24 (the "appearance guidance").
2. `PartCATSegHead`, then `PartCATSegPredictor`, then `Aggregator`
   (`modeling/transformer/part_cat_seg_*.py`) build image–text cost volumes against two sets of
   text embeddings:
   - **part + object** text: the generic part names plus the object names, e.g. "wheel", "car";
   - **specific part** text: the original `"object's part"` class names.
   The Aggregator has three parallel layer stacks. `layers` and `layers_object` serve the
   part/object pathway, and `layers_specific_part` serves the object-specific parts. Two embedding
   convs, `conv1` and `conv2`, sit alongside them. In `PartCATSeg.__init__`, `layers_object` and
   `layers_specific_part` are **initialised as copies of `layers`**, and `conv2` as a copy of `conv1`.
   After that, `layers_object` is frozen.
3. The training loss is BCE on the specific-part output, plus BCE on the part and object outputs,
   plus a Jensen–Shannon divergence term. The JSD term compares the object cost with the
   specific-part cost scattered onto the objects. A learned "non-object" text embedding is appended
   when `BG_ON`, with a loss weight of 0.05.

**The class vocabulary is derived from strings.** Dataset metadata exposes `stuff_classes` in the
form `"object's part"`, plus `obj_classes`. `init_metadata`, which exists in both the meta-arch and
the predictor, splits on `'s` to build the part list, the object list and the index maps
(`text_to_part_map` and similar). New dataset class names must follow the `"<obj>'s <part>"` format.
Base/novel splits are defined by the `BASE_CLASS_NAMES` lists in each `register_*.py`.

**Evaluation is object-conditioned.** Test splits are the `*_obj_condition` variants, which yield one
record per object instance. At inference the model reads the ground-truth object class from
`instances` and sets every part channel not belonging to that object to -1. The code only reads
`batched_inputs[0]`, so test batch size must stay 1.
`baselines/evaluation/partcatseg_evaluation.py` reports `mIoU-base`, `mIoU-unbase` and `h-IoU`
(their harmonic mean). For **PartImageNet_OOD, use `mIoU-unbase`**: its val set has no base classes.

**Dataset mappers** are selected by `INPUT.DATASET_MAPPER_NAME`:
- `obj_part_semantic` for Pascal and ADE;
- `partimagenet`;
- `partimagenet_ood`.

These produce `obj_part_sem_seg` (part labels), `sem_seg` (object labels) and `instances`. The ignore
value is 255, except on PartImageNet, where it is 65535.

## Vendored code

- `baselines/third_party/clip.py` is a modified OpenAI CLIP. It supports `encode_image(dense=True)`
  and prompt-depth arguments. ViT-B/16 loads through it.
- `open_clip/` is the full open_clip repo, with the package under `open_clip/src/open_clip`. It is
  only used for `CLIP_PRETRAINED` set to `ViT-H` or `ViT-G`. It is not installed, so
  `import open_clip` resolves to this directory as an empty namespace package (see Environment).
- `transformers/` is a cut-down copy of HuggingFace `transformers` 4.29.0.dev0. Its `models/`
  holds only auto, clip, clipseg, partclipseg and vit. The project code never imports it, but it
  shadows any installed `transformers` for Python run from the repo root. Because it is
  incomplete, a failed import raises `RuntimeError` instead of `ImportError`, which defeats
  optional-import guards such as open_clip's.
