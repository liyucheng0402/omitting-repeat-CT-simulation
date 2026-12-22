# -*- coding: utf-8 -*-
"""``nnUNetv2_train``：训练一个 fold。

    python -m nnunetv2_ptv.run.nnunetv2_train -d 101 -c 3d_fullres -f 0
    c     # 续训
    python -m nnunetv2_ptv.run.nnunetv2_train -d 101 -c 3d_fullres -f 0 -tr nnUNetTrainer_PTV_Smoke

输出在 ``nnUNet_results/<Dataset>/<trainer>__<plans>__<config>/fold_<n>/``：
``checkpoint_best.pth`` / ``checkpoint_latest.pth`` / ``metrics.csv`` / ``training_config.json`` /
``plans.json`` / ``dataset.json``（后两个是副本，保证权重目录自包含）。
"""
import argparse
import json
import os
import shutil
import sys

import torch

from ..configuration import (DEFAULT_CONFIGURATION, DEFAULT_DATASET_ID, DEFAULT_PLANS_IDENTIFIER,
                            DEFAULT_TRAINER, check_and_update_config)
from ..dataset.dataset_json import load_dataset_json, save_dataset_json
from ..experiment_planning.plans_handler import PlansManager
from ..paths import find_dataset_folder, get_plans_path, join_preprocessed
from ..training import get_trainer_class
from ..utilities.logging_utils import log


def main(argv=None):
    ap = argparse.ArgumentParser(description="训练 nnUNet 风格的分割模型")
    ap.add_argument("-d", "--dataset-id", default=DEFAULT_DATASET_ID)
    ap.add_argument("-c", "--configuration", default=DEFAULT_CONFIGURATION,
                    choices=[DEFAULT_CONFIGURATION])
    ap.add_argument("-f", "--fold", default="0", help="fold 编号，或 all")
    ap.add_argument("-tr", "--trainer", default=DEFAULT_TRAINER)
    ap.add_argument("-p", "--plans-identifier", default=DEFAULT_PLANS_IDENTIFIER)
    ap.add_argument("--c", action="store_true", help="从 checkpoint_latest.pth 继续训练")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--val-every", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None,
                    help="覆盖 plans 里的 batch（只为显存，会记进 training_config.json）")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--num-samples", type=int, default=None, help="每例每 epoch 的 patch 数")
    ap.add_argument("--lr-schedule", default=None, choices=["constant", "poly"],
                    help="constant=恒定学习率（旧行为，默认）；poly=按 (1-epoch/N)^p 衰减")
    ap.add_argument("--poly-power", type=float, default=None, help="poly 衰减的幂次，默认 0.9")
    ap.add_argument("--early-stop-patience", type=int, default=None,
                    help="连续多少次验证未刷新 best 就停（按验证次数计，0=关闭）")
    ap.add_argument("--sw-batch", type=int, default=None, help="验证时滑窗的 batch 数")
    ap.add_argument("--device", default=None, help="cuda / cuda:0 / cpu")
    ap.add_argument("--no-unpack", action="store_true", help="不读 .npy 快照，直接解压 npz")
    args = ap.parse_args(argv)

    check_and_update_config()
    name = find_dataset_folder(args.dataset_id)
    pre_dir = join_preprocessed(name)
    dataset_json = load_dataset_json(os.path.join(pre_dir, "dataset.json"))
    plans_path = get_plans_path(name, args.plans_identifier)
    plans = PlansManager(plans_path, dataset_json).plans
    plans["dataset_name"] = name
    if args.batch_size:
        plans["configurations"][args.configuration]["batch_size"] = int(args.batch_size)

    cls = get_trainer_class(args.trainer)
    device = torch.device(args.device) if args.device else None
    trainer = cls(plans, args.configuration, args.fold, dataset_json, device=device,
                  unpack_dataset=not args.no_unpack)
    # CLI 覆盖
    for attr, val in (("num_epochs", args.epochs), ("val_every", args.val_every),
                      ("initial_lr", args.lr), ("weight_decay", args.weight_decay),
                      ("num_workers", args.num_workers),
                      ("num_samples_per_case", args.num_samples),
                      ("lr_schedule", args.lr_schedule),
                      ("poly_power", args.poly_power),
                      ("early_stop_patience", args.early_stop_patience),
                      ("val_sw_batch_size", args.sw_batch)):
        if val is not None:
            setattr(trainer, attr, val)

    trainer.initialize()
    if args.c:
        trainer.load_checkpoint()

    # 让 run 目录自包含：plans / dataset.json 放 run 根目录（nnUNetv2 布局），
    # 同时拷一份进 fold_<n>/，这样把单独的 fold 目录搬走也能推理
    os.makedirs(trainer.output_folder_base, exist_ok=True)
    os.makedirs(trainer.output_folder, exist_ok=True)
    for d in (trainer.output_folder_base, trainer.output_folder):
        shutil.copy2(plans_path, os.path.join(d, "plans.json"))
        save_dataset_json(dataset_json, os.path.join(d, "dataset.json"))

    trainer.run_training()
    log.info("完成。权重目录：%s", trainer.output_folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
