# -*- coding: utf-8 -*-
"""``nnUNetv2_plan_and_preprocess``：fingerprint → splits → plans → 预处理。

    python -m nnunetv2_ptv.run.nnunetv2_plan_and_preprocess -d 101

默认**沿用既有实验的几何设置**（patch 128³、batch 4、spacing 3 mm），因为权重是按这套
配置训出来的；想按 nnUNetv2 的方式自动规划就加 ``--auto``。

    --splits-from <旧 workdir/split.json>   直接沿用旧划分（复现既有实验）
    --val-ratio / --seed                    自动划分参数（默认 0.15 / 42，与旧配置相同）
    --no-preprocess                         只出 plans 和划分，不跑预处理
"""
import argparse
import os
import shutil
import sys

from ..configuration import (DEFAULT_BATCH_SIZE, DEFAULT_CONFIGURATION, DEFAULT_DATASET_ID,
                            DEFAULT_PATCH_SIZE, DEFAULT_PLANS_IDENTIFIER, DEFAULT_SPACING,
                            check_and_update_config, determine_num_input_channels)
from ..dataset.dataset_json import check_dataset_json_valid, load_dataset_json, save_dataset_json
from ..experiment_planning.experiment_planner import (build_plans, compute_dataset_fingerprint,
                                                      compute_intensity_properties, save_plans)
from ..experiment_planning.plans_handler import PlansManager
from ..experiment_planning.splits import (load_splits_from_legacy, make_kfold_splits, make_splits,
                                          save_splits, train_case_ids)
from ..paths import find_dataset_folder, get_splits_path, join_preprocessed, join_raw
from ..preprocessing.preprocessing import PreprocessRunner
from ..utilities.logging_utils import log, set_log_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description="生成 plans / 划分，并预处理数据集")
    ap.add_argument("-d", "--dataset-id", default=DEFAULT_DATASET_ID)
    ap.add_argument("-c", "--configuration", default=DEFAULT_CONFIGURATION,
                    choices=[DEFAULT_CONFIGURATION])
    ap.add_argument("-pl", "--plans-identifier", default=DEFAULT_PLANS_IDENTIFIER)
    ap.add_argument("--patch-size", type=int, nargs=3, default=None,
                    help="默认 128 128 128（既有配置）")
    ap.add_argument("--batch-size", type=int, default=None, help="默认 4")
    ap.add_argument("--spacing", type=float, nargs=3, default=None, help="默认 3 3 3")
    ap.add_argument("--auto", action="store_true", help="按显存预算自动规划 patch/batch")
    ap.add_argument("--voxel-budget", type=int, default=8_388_608)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=1, help=">1 时做真正 k 折（默认 1 折）")
    ap.add_argument("--splits-from", default=None, help="沿用旧 workdir/split.json 的 train/val")
    ap.add_argument("--no-preprocess", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--num-processes", type=int, default=4)
    ap.add_argument("--skip-unpack", action="store_true", help="不把 npz 摊成 npy（省磁盘）")
    args = ap.parse_args(argv)

    check_and_update_config()
    name = find_dataset_folder(args.dataset_id)
    raw_dir = join_raw(name)
    pre_dir = join_preprocessed(name)
    os.makedirs(pre_dir, exist_ok=True)
    set_log_dir(pre_dir)

    dataset_json = load_dataset_json(os.path.join(raw_dir, "dataset.json"))
    check_dataset_json_valid(dataset_json, determine_num_input_channels(dataset_json))
    save_dataset_json(dataset_json, os.path.join(pre_dir, "dataset.json"))

    # ---- 1. fingerprint ----
    fp = None
    try:
        fp = compute_dataset_fingerprint(raw_dir, dataset_json)
    except Exception as e:
        log.warning("fingerprint 计算失败（不影响预处理）：%s", e)

    # ---- 2. 划分 ----
    # 只取 imagesTr 的病例：images 里还有 imagesTs（外部测试中心 C2），
    # 它们同样带 label（labelsTs），按"有没有 label"筛会把测试集划进训练。
    case_ids = train_case_ids(dataset_json)
    splits_path = get_splits_path(name)
    if args.splits_from:
        splits = load_splits_from_legacy(args.splits_from, case_ids)
        log.info("沿用旧划分：%s（train %d / val %d）",
                 args.splits_from, len(splits[0]["train"]), len(splits[0]["val"]))
    elif os.path.isfile(splits_path) and not args.overwrite:
        from ..experiment_planning.splits import load_splits
        splits = load_splits(splits_path)
        log.info("已存在 splits_final.json，沿用（要重划请加 --overwrite）")
        stale = sorted(set(splits[0]["train"]) | set(splits[0]["val"])) if splits else []
        stale = [c for c in stale if c not in set(case_ids)]
        if stale:
            log.warning("警告：splits_final.json 里有 %d 例不在当前训练集（%s ...），"
                        "训练时会报「没有预处理文件」；确认要按当前病例重划请加 --overwrite",
                        len(stale), stale[:5])
    else:
        splits = (make_kfold_splits(case_ids, args.folds, args.seed) if args.folds > 1
                  else make_splits(case_ids, args.val_ratio, args.seed))
        log.info("新划分：%d 折，train %d / val %d", len(splits),
                 len(splits[0]["train"]), len(splits[0]["val"]))
    save_splits(splits, splits_path)

    # ---- 3. plans ----
    intensity = None
    try:
        intensity = compute_intensity_properties(raw_dir, dataset_json)
    except Exception as e:
        log.warning("前景强度统计失败（plans 里留空）：%s", e)
    plans = build_plans(name, dataset_json, fingerprint=fp, intensity_properties=intensity,
                        patch_size=args.patch_size, batch_size=args.batch_size,
                        spacing=args.spacing, plans_name=args.plans_identifier,
                        auto=args.auto, voxel_budget=args.voxel_budget)
    save_plans(plans, pre_dir, args.plans_identifier)

    cm = PlansManager(plans, dataset_json).get_configuration(args.configuration)
    log.info("plans：patch=%s batch=%d spacing=%s norm=%s",
             list(cm.patch_size), cm.batch_size, list(cm.spacing), cm.normalization_schemes)

    # ---- 4. 预处理 ----
    if args.no_preprocess:
        log.info("--no-preprocess：跳过预处理")
        return 0
    runner = PreprocessRunner(name, PlansManager(plans, dataset_json), dataset_json,
                             pre_dir, num_processes=args.num_processes)
    runner.run(overwrite=args.overwrite, unpack=not args.skip_unpack)
    # 把 plans / splits / dataset.json 复制到 results 运行目录，便于权重目录自包含
    log.info("下一步： python -m nnunetv2_ptv.run.nnunetv2_train -d %s -c %s -f 0",
             args.dataset_id, args.configuration)
    return 0


if __name__ == "__main__":
    sys.exit(main())
