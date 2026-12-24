# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
MaskFormer Training Script.
This script is a simplified version of the training script in detectron2/tools.

It is the single entry point of the repo for both training and evaluation of every model here
(CATSeg, PartCATSeg, PartMaterialCATSeg, HOPS, PartMaterialHops). Run it from the repo root, e.g.

    python train_net.py --num-gpus 1 --config-file configs/zero_shot/partcatseg_voc.yaml
        [--eval-only] [--resume] [KEY VALUE ...]      (all on one line)

Flow:
  1. ``default_argument_parser()`` parses the command line; ``launch()`` starts one ``main`` process per GPU.
  2. ``setup()`` builds the config: Detectron2 defaults + DeepLab keys + this repo's keys
     (``baselines/config.py``), then the YAML file, then the trailing ``KEY VALUE`` overrides.
  3. ``import baselines`` (above) has already registered the meta-architectures, heads, backbones and
     datasets, so the names in the config (``MODEL.META_ARCHITECTURE``, ``MODEL.BACKBONE.NAME``, ...) resolve.
  4. Training: ``Trainer(cfg)`` builds model (``build_model``), optimizer (``build_optimizer``), data loader
     (``build_train_loader`` -> ``build_mapper``) and LR scheduler, adds hooks (``build_hooks``: checkpointing,
     periodic evaluation via ``build_evaluator``, logging, plus the optional val-loss and progress-bar hooks),
     optionally resumes, then ``trainer.train()`` runs ``MAX_ITER`` optimizer steps.
  5. ``--eval-only``: build the model, load ``MODEL.WEIGHTS`` (or the last checkpoint with ``--resume``) and run
     ``Trainer.test`` on every dataset in ``DATASETS.TEST`` (optionally with test-time augmentation).
"""
from functools import partial
import copy
import itertools
import logging
import os
import random
import time
from collections import OrderedDict, defaultdict
from typing import Any, Dict, List, Set

import detectron2.utils.comm as comm
import torch
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.benchmark import DataLoaderBenchmark
from detectron2.engine import (
    DefaultTrainer,
    HookBase,
    SimpleTrainer,
    default_argument_parser,
    default_setup,
    launch,
)
from detectron2.evaluation import (
    DatasetEvaluators,
    verify_results,
)
from detectron2.projects.deeplab import add_deeplab_config, build_lr_scheduler
from detectron2.solver.build import maybe_add_gradient_clipping
from detectron2.utils.logger import setup_logger
from detectron2.utils.events import CommonMetricPrinter, JSONWriter

# MaskFormer
from baselines import add_mask_former_config, SemanticSegmentorWithTTA
from baselines.data import (
    SemanticObjPartDatasetMapper,
    SemanticObjPartMaterialDatasetMapper,
    PartImagenetMaterialDatasetMapper,
    PartImagenetDatasetMapper,
    PartImagenetOODDatasetMapper,
)
from baselines.data import (
    build_detection_test_loader,
    build_detection_train_loader,
)
from baselines.evaluation import (
    CATSegEvaluator,
    PartCATSegEvaluator,
    PartExtraMetricsEvaluator,
    MaterialSemSegEvaluator,
    HopsEvaluator,
    # ObjCATSegEvaluator
)
from baselines.utils.post_process_utils import dense_crf_post_process
from baselines.utils.misc import random_seed


# MODEL.META_ARCHITECTURE -> evaluator class used for "sem_seg" datasets (see Trainer.build_evaluator).
# A meta-architecture missing here makes build_evaluator raise KeyError on those datasets.
evaluator_classes = {
    "CATSeg": CATSegEvaluator,
    "PartCATSeg": PartCATSegEvaluator,
    "PartMaterialCATSeg": PartCATSegEvaluator,
    "Hops": HopsEvaluator,  # HOPS's own protocol, see baselines/evaluation/hops_evaluation.py
    "PartMaterialHops": PartCATSegEvaluator,  # parts scored oracle_obj, like PartMaterialCATSeg
    # "ObjCATSeg": ObjCATSegEvaluator,
    # "ObjPartCATSeg": ObjCATSegEvaluator,
}


class AccumTrainer(SimpleTrainer):
    """
    SimpleTrainer that accumulates gradients over `accum_steps` loader batches per optimizer step.
    One GPU with IMS_PER_BATCH 1 and SOLVER.ACCUM_STEPS 4 reproduces the paper's 4 GPUs x 1 image:
    DDP averages the per-GPU gradients, which is what dividing each loss by accum_steps does here.

    One trainer "iteration" (what MAX_ITER, the LR schedule, checkpoint and eval periods count) is one
    optimizer step, i.e. accum_steps loader batches. It is not built directly: Trainer.__init__ swaps the
    class of the SimpleTrainer that DefaultTrainer created.
    """
    accum_steps = 1  # overwritten per instance by Trainer.__init__ from SOLVER.ACCUM_STEPS

    def run_step(self):
        """Run one optimizer step: accum_steps forward/backward passes, then a single optimizer.step()."""
        assert self.model.training, "[AccumTrainer] model was changed to eval mode!"
        self.optimizer.zero_grad()
        data_time, loss_dict = 0.0, {}
        for _ in range(self.accum_steps):
            start = time.perf_counter()
            data = next(self._data_loader_iter)
            data_time += time.perf_counter() - start
            losses = self.model(data)
            # backward() adds into .grad, so the gradients of the accum_steps batches sum up; dividing by
            # accum_steps turns that sum into the mean, as if one batch accum_steps times larger were used
            (sum(losses.values()) / self.accum_steps).backward()
            for k, v in losses.items():
                # logged losses are the mean over the accumulated batches too
                loss_dict[k] = loss_dict.get(k, 0) + v.detach() / self.accum_steps
        self.after_backward()
        self._write_metrics(loss_dict, data_time)
        # gradient clipping, if enabled, is wrapped into optimizer.step (build_optimizer), so it acts on the
        # accumulated gradient
        self.optimizer.step()


class ValLossHook(HookBase):
    """
    Every `period` iterations (and at the last one), the training losses on a fixed set of held-out
    images, computed without gradients and logged as val_<loss> next to the training losses in
    metrics.json; plot both with plot_training.py to see over-fitting.
    The images go through the training mapper once, at start-up, so their random crop / flip /
    colour jitter is frozen and every evaluation sees exactly the same inputs.
    A loss only averages over its own task's images: loss_material over "material" records, the
    other losses over the rest (PartMaterialCATSeg reports 0 for the task a record lacks).

    Enabled by TEST.VAL_LOSS_PERIOD > 0 (see Trainer.build_hooks), main process only.
    """

    def __init__(self, cfg, period, dataset_names, images_per_dataset, mapper):
        """
        Args:
            cfg (CfgNode): the config (unused here, kept for the hook's signature).
            period (int): log val losses every `period` iterations (TEST.VAL_LOSS_PERIOD).
            dataset_names (list[str]): registered datasets to draw held-out images from
                (TEST.VAL_LOSS_DATASETS).
            images_per_dataset (int): images sampled from each dataset (TEST.VAL_LOSS_IMAGES).
            mapper (callable): the *training* mapper, so the model's training branch gets the inputs it expects.
        """
        self._period = period
        rng = random.Random(0)  # fixed seed: the same held-out images on every run and every resume
        self._samples = []
        for name in dataset_names:
            records = DatasetCatalog.get(name)
            for record in rng.sample(records, min(images_per_dataset, len(records))):
                mapped = mapper(record)
                if mapped is not None:  # a mapper may drop a record (returns None)
                    self._samples.append(mapped)
        logging.getLogger("detectron2.trainer").info(
            f"[ValLossHook] {len(self._samples)} images from {list(dataset_names)}, every {period} iterations")

    def after_step(self):
        """Every `period` iterations and at the last one, compute and log the mean held-out losses."""
        it = self.trainer.iter + 1
        if it % self._period and it != self.trainer.max_iter:
            return
        model = self.trainer.model
        sums, counts = defaultdict(float), defaultdict(int)
        # The model stays in training mode: that is the branch that returns the loss dict. no_grad keeps
        # these passes out of the next optimizer step's gradients.
        with torch.no_grad():
            for sample in self._samples:
                material = sample.get("task") == "material"
                for k, v in model([sample]).items():
                    # count loss_material only on material images and every other loss only on part images,
                    # so the zeros reported for the missing task don't dilute the average
                    if (k == "loss_material") == material:
                        sums[k] += float(v)
                        counts[k] += 1
        self.trainer.storage.put_scalars(**{f"val_{k}": sums[k] / counts[k] for k in sums},
                                         smoothing_hint=False)


class ProgressBarHook(HookBase):
    """
    A tqdm bar over the optimizer steps (iteration / MAX_ITER, rate, ETA), starting at the resumed
    iteration, with the losses (median of the last 20 logged values) as its postfix.
    Detectron2's own 20-iteration log lines keep printing; the bar is redrawn below them.
    Off with PROGRESS_BAR False in the config.
    """

    def before_train(self):
        """Create the bar; `initial` = start_iter so a resumed run shows the right position and ETA."""
        from tqdm import tqdm

        self._bar = tqdm(total=self.trainer.max_iter, initial=self.trainer.start_iter, desc="train",
                         unit="step", dynamic_ncols=True, mininterval=2.0, smoothing=0.05)

    def after_step(self):
        """Advance by one optimizer step; every 20 steps refresh the loss postfix."""
        self._bar.update(1)
        if (self.trainer.iter + 1) % 20 == 0:
            storage = self.trainer.storage
            # training losses only (keys "loss_*"); ValLossHook's keys start with "val_", so the second
            # test is a redundant safety check
            losses = {k: storage.history(k).median(20) for k in storage.histories()
                      if k.startswith("loss_") and not k.startswith("val_")}
            self._bar.set_postfix({k[len("loss_"):]: f"{v:.4f}" for k, v in sorted(losses.items())},
                                  refresh=False)

    def after_train(self):
        """Close the bar so the terminal is left clean."""
        self._bar.close()


class Trainer(DefaultTrainer):
    """
    Extension of the Trainer class adapted to DETR.

    Detectron2's DefaultTrainer with this project's choices plugged in: the dataset mapper picked by
    INPUT.DATASET_MAPPER_NAME, the evaluator picked by the dataset's evaluator_type and the meta-architecture,
    an AdamW/SGD optimizer with per-parameter LR / weight-decay groups, optional gradient accumulation
    (AccumTrainer) and two extra hooks (ValLossHook, ProgressBarHook). The model itself is built by
    DefaultTrainer.build_model from MODEL.META_ARCHITECTURE (registered when `baselines` is imported).
    """

    def __init__(self, cfg):
        """Build everything via DefaultTrainer, then enable gradient accumulation if SOLVER.ACCUM_STEPS > 1."""
        super().__init__(cfg)
        # ACCUM_STEPS is not declared in baselines/config.py: it exists only if the YAML sets it
        # (allowed by set_new_allowed in setup()), hence .get with a default of 1
        accum_steps = cfg.SOLVER.get("ACCUM_STEPS", 1)
        if accum_steps > 1:
            # DefaultTrainer builds AMPTrainer when SOLVER.AMP.ENABLED; AccumTrainer only re-implements
            # SimpleTrainer.run_step, so AMP + accumulation is refused rather than silently losing AMP
            assert type(self._trainer) is SimpleTrainer, "SOLVER.ACCUM_STEPS is not supported with AMP"
            # swap the class of the already-built trainer, keeping its model / loader / optimizer
            self._trainer.__class__ = AccumTrainer
            self._trainer.accum_steps = accum_steps

    def build_hooks(self):
        """Detectron2's default hooks plus ValLossHook and ProgressBarHook (both optional, main process only).

        Default hooks, in order: IterationTimer, LRScheduler, (PreciseBN), PeriodicCheckpointer
        (main process), EvalHook (every TEST.EVAL_PERIOD and after the last step), PeriodicWriter
        (main process, writes metrics every 20 iterations).
        """
        hooks = super().build_hooks()
        period = self.cfg.TEST.get("VAL_LOSS_PERIOD", 0)  # YAML-only key, like ACCUM_STEPS; 0 = off
        if period > 0 and comm.is_main_process():
            # the training mapper (is_train=True), since the losses come from the model's training branch
            hook = ValLossHook(self.cfg, period, self.cfg.TEST.VAL_LOSS_DATASETS,
                               self.cfg.TEST.get("VAL_LOSS_IMAGES", 200), self.build_mapper(self.cfg, True))
            hooks.insert(len(hooks) - 1, hook)  # before the PeriodicWriter, so the values get written
        # PROGRESS_BAR is declared in setup(), so it can also be switched off from the command line
        if self.cfg.get("PROGRESS_BAR", True) and comm.is_main_process():
            hooks.append(ProgressBarHook())
        return hooks

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        """
        Create evaluator(s) for a given dataset.
        This uses the special metadata "evaluator_type" associated with each
        builtin dataset. For your own dataset, you can simply create an
        evaluator manually in your script and do not have to worry about the
        hacky if-else logic here.

        Selection in this repo:
          * evaluator_type "material_sem_seg" (DMS material datasets, register_dms_material.py)
            -> MaterialSemSegEvaluator, whatever the model;
          * evaluator_type "sem_seg" (all part datasets) -> evaluator_classes[MODEL.META_ARCHITECTURE],
            upgraded to PartExtraMetricsEvaluator when TEST.PART_EXTRA_METRICS is on.

        Args:
            cfg (CfgNode): the config.
            dataset_name (str): a registered test dataset (one entry of DATASETS.TEST).
            output_folder (str, optional): where evaluators write results; default OUTPUT_DIR/inference.

        Returns:
            DatasetEvaluator: one evaluator, or a DatasetEvaluators wrapper if several were built.
        """
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        evaluator_list = []
        # evaluator_type is metadata set when the dataset was registered (baselines/data/datasets/register_*.py)
        evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type
        if evaluator_type == "material_sem_seg":
            evaluator_list.append(MaterialSemSegEvaluator(dataset_name, distributed=True, output_dir=output_folder))
        elif evaluator_type in ["sem_seg", "ade20k_panoptic_seg"]:
            # the part metric depends on the model family (e.g. HOPS has its own protocol), so it is
            # looked up by meta-architecture name rather than by dataset
            evaluator = evaluator_classes[cfg.MODEL.META_ARCHITECTURE]
            if evaluator is PartCATSegEvaluator and cfg.TEST.get("PART_EXTRA_METRICS", False):
                evaluator = PartExtraMetricsEvaluator  # + boundary / small-part metrics, oracle_obj only
            evaluator_list.append(
                evaluator(
                    dataset_name,
                    distributed=True,
                    output_dir=output_folder,
                    post_process_func=dense_crf_post_process if cfg.TEST.DENSE_CRF else None,
                    visualize=cfg.TEST.VISUALIZE if hasattr(cfg.TEST, "VISUALIZE") else False,
                )
            )

        if len(evaluator_list) == 0:
            raise NotImplementedError(
                "no Evaluator for the dataset {} with the type {}".format(
                    dataset_name, evaluator_type
                )
            )
        elif len(evaluator_list) == 1:
            return evaluator_list[0]
        return DatasetEvaluators(evaluator_list)

    @classmethod
    def build_mapper(cls, cfg, is_train):
        """Return the dataset mapper named by INPUT.DATASET_MAPPER_NAME.

        A mapper turns one dataset record (file names + metadata) into the model's input dict: it reads
        the image and label maps, applies augmentation when is_train, and builds tensors
        (obj_part_sem_seg, sem_seg, instances, and for the *_material mappers material_sem_seg and task).

        Args:
            cfg (CfgNode): the config.
            is_train (bool): True for the training loader (random crop / flip / colour jitter), False for test.

        Returns:
            callable: the mapper. Raises NotImplementedError for an unknown name.
        """
        if cfg.INPUT.DATASET_MAPPER_NAME == "obj_part_semantic":  # Pascal-Part, ADE-Part, PACO tabletop
            return SemanticObjPartDatasetMapper(cfg, is_train)
        if cfg.INPUT.DATASET_MAPPER_NAME == "obj_part_material_semantic":  # parts + DMS materials
            return SemanticObjPartMaterialDatasetMapper(cfg, is_train)
        if cfg.INPUT.DATASET_MAPPER_NAME == "partimagenet_material":  # PartImageNet parts + DMS materials
            return PartImagenetMaterialDatasetMapper(cfg, is_train)
        if cfg.INPUT.DATASET_MAPPER_NAME == "partimagenet":
            return PartImagenetDatasetMapper(cfg, is_train)
        if cfg.INPUT.DATASET_MAPPER_NAME == "partimagenet_ood":
            return PartImagenetOODDatasetMapper(cfg, is_train)
        raise NotImplementedError

    @classmethod
    def build_train_loader(cls, cfg):
        """Infinite training loader over all of DATASETS.TRAIN, batches of SOLVER.IMS_PER_BATCH images.

        dataset=None makes baselines/data/build.py concatenate the records of every dataset listed in
        DATASETS.TRAIN (listing one several times repeats it, which is how configs set the part:material mix).
        """
        return build_detection_train_loader(cfg, mapper=cls.build_mapper(cfg, True), dataset=None)

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        """
        Returns:
            iterable
        It now calls :func:`detectron2.data.build_detection_test_loader`.
        Overwrite it if you'd like a different data loader.

        (Here it is the copy in baselines/data/build.py, with the test mapper and SOLVER.TEST_IMS_PER_BATCH
        images per batch, which must stay 1 for the object-conditioned part evaluation.)
        """

        return build_detection_test_loader(cfg, dataset_name, mapper=cls.build_mapper(cfg, False))

    def build_writers(self):
        """
        Build a list of writers to be used. By default it contains
        writers that write metrics to the screen,
        a json file, and a tensorboard event file respectively.
        If you'd like a different list of writers, you can overwrite it in
        your trainer.
        Returns:
            list[EventWriter]: a list of :class:`EventWriter` objects.
        It is now implemented by:
        ::
            return [
                CommonMetricPrinter(self.max_iter),
                JSONWriter(os.path.join(self.cfg.OUTPUT_DIR, "metrics.json")),
                TensorboardXWriter(self.cfg.OUTPUT_DIR),
            ]
        """
        # Here the default print/log frequency of each writer is used.
        # This repo drops the TensorboardXWriter: metrics go to the console and OUTPUT_DIR/metrics.json
        # (which plot_training.py reads).
        return [
            # It may not always print what you want to see, since it prints "common" metrics only.
            CommonMetricPrinter(self.max_iter),
            JSONWriter(os.path.join(self.cfg.OUTPUT_DIR, "metrics.json")),
            # WandbWriter(),
        ]

    @classmethod
    def build_lr_scheduler(cls, cfg, optimizer):
        """
        It now calls :func:`detectron2.solver.build_lr_scheduler`.
        Overwrite it if you'd like a different scheduler.

        (Actually the DeepLab project's version, imported above: it adds "WarmupPolyLR" to Detectron2's
        schedulers; the repo's base configs use SOLVER.LR_SCHEDULER_NAME "WarmupCosineLR".)
        """
        return build_lr_scheduler(cfg, optimizer)

    @classmethod
    def build_optimizer(cls, cfg, model):
        """Build AdamW or SGD with one parameter group per trainable tensor.

        Per-parameter rules:
          * frozen tensors (requires_grad False) are left out entirely, so the optimizer never touches
            them: e.g. the CLIP text encoder, the CLIP image-encoder params not selected by CLIP_FINETUNE,
            and the aggregator's `layers_object` copy in PartCATSeg;
          * params of modules whose name contains "backbone" (the guidance backbone) get
            BASE_LR * SOLVER.BACKBONE_MULTIPLIER;
          * Swin position tables, normalisation layers and nn.Embedding get their own weight decay.
        Note: SOLVER.CLIP_MULTIPLIER is not applied here, so trainable CLIP params use BASE_LR.

        Gradient clipping: CLIP_TYPE "full_model" clips the global norm of all params together (wrapper
        below); any other CLIP_TYPE goes through Detectron2's per-parameter maybe_add_gradient_clipping.
        Both only act when SOLVER.CLIP_GRADIENTS.ENABLED.

        Args:
            cfg (CfgNode): the config.
            model (nn.Module): the built model.

        Returns:
            torch.optim.Optimizer
        """
        weight_decay_norm = cfg.SOLVER.WEIGHT_DECAY_NORM
        weight_decay_embed = cfg.SOLVER.WEIGHT_DECAY_EMBED

        defaults = {}
        defaults["lr"] = cfg.SOLVER.BASE_LR
        defaults["weight_decay"] = cfg.SOLVER.WEIGHT_DECAY

        norm_module_types = (
            torch.nn.BatchNorm1d,
            torch.nn.BatchNorm2d,
            torch.nn.BatchNorm3d,
            torch.nn.SyncBatchNorm,
            # NaiveSyncBatchNorm inherits from BatchNorm2d
            torch.nn.GroupNorm,
            torch.nn.InstanceNorm1d,
            torch.nn.InstanceNorm2d,
            torch.nn.InstanceNorm3d,
            torch.nn.LayerNorm,
            torch.nn.LocalResponseNorm,
        )

        params: List[Dict[str, Any]] = []
        memo: Set[torch.nn.parameter.Parameter] = set()
        # walk every module and its *own* params (recurse=False), so each param is seen together with the
        # module that owns it; that lets the rules below look at the module's name and type
        for module_name, module in model.named_modules():
            for module_param_name, value in module.named_parameters(recurse=False):
                if not value.requires_grad:  # frozen parts of the model are not optimised at all
                    continue
                # Avoid duplicating parameters
                if value in memo:
                    continue
                memo.add(value)

                hyperparams = copy.copy(defaults)
                # matched by name: anything under model.backbone (DINOv2 / Swin); CLIP lives under
                # sem_seg_head.predictor.clip_model and is not matched
                if "backbone" in module_name:
                    hyperparams["lr"] = (
                        hyperparams["lr"] * cfg.SOLVER.BACKBONE_MULTIPLIER
                    )
                if (
                    "relative_position_bias_table" in module_param_name
                    or "absolute_pos_embed" in module_param_name
                ):
                    print(module_param_name)
                    hyperparams["weight_decay"] = 0.0  # no decay on Swin position tables
                # norm layers and embeddings usually get no weight decay (both default 0.0)
                if isinstance(module, norm_module_types):
                    hyperparams["weight_decay"] = weight_decay_norm
                if isinstance(module, torch.nn.Embedding):
                    hyperparams["weight_decay"] = weight_decay_embed
                params.append({"params": [value], **hyperparams})  # one param group per tensor

        def maybe_add_full_model_gradient_clipping(optim):
            """Return `optim` or a subclass whose step() first clips the global grad norm of all params."""
            # detectron2 doesn't have full model gradient clipping now
            clip_norm_val = cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE
            enable = (
                cfg.SOLVER.CLIP_GRADIENTS.ENABLED
                and cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model"
                and clip_norm_val > 0.0
            )

            class FullModelGradientClippingOptimizer(optim):
                def step(self, closure=None):
                    all_params = itertools.chain(
                        *[x["params"] for x in self.param_groups]
                    )
                    torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                    super().step(closure=closure)

            return FullModelGradientClippingOptimizer if enable else optim

        optimizer_type = cfg.SOLVER.OPTIMIZER
        if optimizer_type == "SGD":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
                params, cfg.SOLVER.BASE_LR, momentum=cfg.SOLVER.MOMENTUM
            )
        elif optimizer_type == "ADAMW":
            # LR / weight decay passed here are only defaults; every group above sets its own
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(
                params, cfg.SOLVER.BASE_LR
            )
        else:
            raise NotImplementedError(f"no optimizer type {optimizer_type}")
        if not cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model":
            # Detectron2's per-parameter clipping ("value" / "norm"), a no-op unless CLIP_GRADIENTS.ENABLED
            optimizer = maybe_add_gradient_clipping(cfg, optimizer)
        return optimizer

    @classmethod
    def test_with_TTA(cls, cfg, model):
        """Evaluate `model` wrapped in SemanticSegmentorWithTTA (test-time augmentation, TEST.AUG.*).

        Results go to OUTPUT_DIR/inference_TTA and their keys get a "_TTA" suffix. Used by --eval-only
        when TEST.AUG.ENABLED.
        """
        logger = logging.getLogger("detectron2.trainer")
        # In the end of training, run an evaluation with TTA.
        logger.info("Running inference with test-time augmentation ...")
        model = SemanticSegmentorWithTTA(cfg, model)
        evaluators = [
            cls.build_evaluator(
                cfg, name, output_folder=os.path.join(
                    cfg.OUTPUT_DIR, "inference_TTA"
                )
            )
            for name in cfg.DATASETS.TEST
        ]
        res = cls.test(cfg, model, evaluators)
        res = OrderedDict({k + "_TTA": v for k, v in res.items()})
        return res


def setup(args):
    """
    Create configs and perform basic setups.

    Order matters: declare keys (Detectron2 defaults, DeepLab, baselines/config.py), allow new keys, merge
    the YAML (its _BASE_ chain first), merge the command-line KEY VALUE pairs, freeze. default_setup then
    sets up logging, writes OUTPUT_DIR/config.yaml and seeds the RNGs.

    Args:
        args: parsed command line (config_file, opts, eval_only, resume, ...).

    Returns:
        CfgNode: the frozen config.
    """
    cfg = get_cfg()
    # for poly lr schedule
    add_deeplab_config(cfg)
    add_mask_former_config(cfg)
    # Lets the YAML introduce keys that were never declared (e.g. SOLVER.ACCUM_STEPS, TEST.VAL_LOSS_*,
    # MODEL.MATERIAL.*). Downside: a mistyped key in a YAML file is accepted silently instead of erroring.
    cfg.set_new_allowed(True)
    # declared here so `PROGRESS_BAR False` also works as a command-line override (merge_from_list
    # rejects keys that don't exist yet, even with set_new_allowed)
    cfg.PROGRESS_BAR = True

    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    default_setup(cfg, args)
    return cfg


def main(args):
    """Per-process entry point (launch() runs it once per GPU): train, or evaluate with --eval-only.

    Args:
        args: parsed command line.

    Returns:
        Evaluation results (eval-only) or the trainer's result after training.
    """
    cfg = setup(args)

    # Seed Python / NumPy / torch with cfg.SEED (same seed on every rank) and make cuDNN deterministic
    # (baselines/utils/misc.py). Needs SEED >= 0; the repo's configs set 12345678.
    random_seed(cfg.SEED)
    print(f"cfg.SEED: {cfg.SEED}")

    if args.eval_only:
        # dict.update bypasses the freeze; no code in the repo reads EVAL_ONLY
        cfg.update({'EVAL_ONLY': args.eval_only})
        model = Trainer.build_model(cfg)
        # --resume: load the last checkpoint in OUTPUT_DIR if there is one; otherwise MODEL.WEIGHTS
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )

        if cfg.TEST.AUG.ENABLED:
            res = Trainer.test_with_TTA(cfg, model)
        else:
            res = Trainer.test(cfg, model)
        if comm.is_main_process():
            verify_results(cfg, res)
        return res

    trainer = Trainer(cfg)
    # --resume continues from OUTPUT_DIR's last checkpoint (iteration, optimizer, scheduler);
    # without it the model starts from MODEL.WEIGHTS at iteration 0
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    args = default_argument_parser().parse_args()

    print("Command Line Args:", args)
    # spawns args.num_gpus processes (DDP) that each run main(args); with 1 GPU it just calls main
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )
