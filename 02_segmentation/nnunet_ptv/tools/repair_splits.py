# -*- coding: utf-8 -*-
"""按**当前**实际病例重划 ``splits_final.json``（病例增删/改名后救场用）。

病例集取自两点，必须完全一致才会写文件：
    1. ``dataset.json`` 的 imagesTr 条目（排除 imagesTs，见 splits.train_case_ids）
    2. ``nnUNet_preprocessed/<Dataset>/<data_identifier>/*.npz`` 实际存在的病例

    python tools/repair_splits.py -d 101
    python tools/repair_splits.py -d 101 --val-ratio 0.15 --seed 42 --dry-run

旧文件会先备份成 ``splits_final.json.bak_<时间戳>``，不会静默覆盖。
"""
import argparse
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nnunetv2_ptv.configuration import check_and_update_config  # noqa: E402
from nnunetv2_ptv.dataset.dataset_json import load_dataset_json  # noqa: E402
from nnunetv2_ptv.experiment_planning.plans_handler import PlansManager  # noqa: E402
from nnunetv2_ptv.experiment_planning.splits import (make_splits, save_splits,  # noqa: E402
                                                      train_case_ids)
from nnunetv2_ptv.paths import (find_dataset_folder, get_plans_path,  # noqa: E402
                               get_splits_path, join_preprocessed)


def main(argv=None):
    ap = argparse.ArgumentParser(description="按当前病例重划 splits_final.json")
    ap.add_argument("-d", "--dataset-id", default="101")
    ap.add_argument("-c", "--configuration", default="3d_fullres")
    ap.add_argument("-p", "--plans-identifier", default="nnUNetPlans")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    check_and_update_config(verbose=False)
    name = find_dataset_folder(args.dataset_id)
    pre_dir = join_preprocessed(name)
    dataset_json = load_dataset_json(os.path.join(pre_dir, "dataset.json"))

    plans = PlansManager(get_plans_path(name, args.plans_identifier), dataset_json).plans
    data_id = PlansManager(plans, dataset_json).get_data_identifier(args.configuration)
    npz_dir = os.path.join(pre_dir, data_id)

    declared = train_case_ids(dataset_json)
    on_disk = sorted(f[:-4] for f in os.listdir(npz_dir) if f.endswith(".npz"))
    print("dataset.json imagesTr 病例：%d" % len(declared))
    print("预处理 npz 病例：%d（%s）" % (len(on_disk), npz_dir))

    only_declared = sorted(set(declared) - set(on_disk))
    only_disk = sorted(set(on_disk) - set(declared))
    if only_declared:
        print("  声明了但没有 npz（%d）：%s" % (len(only_declared), only_declared[:8]))
        print("  → 先跑 plan_and_preprocess 补齐预处理，本脚本不臆造划分")
        return 1
    if only_disk:
        print("  有 npz 但 dataset.json 没声明（%d）：%s" % (len(only_disk), only_disk[:8]))

    splits = make_splits(on_disk, args.val_ratio, args.seed)
    print("新划分：%d 折 | train %d / val %d"
          % (len(splits), len(splits[0]["train"]), len(splits[0]["val"])))
    print("  val 示例：%s" % splits[0]["val"][:5])

    path = get_splits_path(name)
    if args.dry_run:
        print("[dry-run] 不写文件：%s" % path)
        return 0
    if os.path.isfile(path):
        bak = "%s.bak_%s" % (path, time.strftime("%Y%m%d_%H%M%S"))
        shutil.copy2(path, bak)
        print("旧划分已备份：%s" % bak)
    save_splits(splits, path)
    print("已写入：%s" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
