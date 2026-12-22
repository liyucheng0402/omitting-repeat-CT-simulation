# -*- coding: utf-8 -*-
"""``nnUNetv2_convert_raw``：DICOM 中心目录 → nnUNet_raw 数据集。

用法（Windows）：

    python -m nnunetv2_ptv.run.nnunetv2_convert_raw ^
        -d 101 --dataset-name CervixPTV ^
        --center C1:"E:\\...\\center1_anony10ROI" ^
        --center C2:"E:\\...\\center2_anony_10ROI" ^
        --test-center C2 --num-processes 4

也可以直接复用旧项目的配置，一条命令迁移：

    python -m nnunetv2_ptv.run.nnunetv2_convert_raw --from-legacy-config ..\\code\\configs\\run.yaml
"""
import argparse
import os
import sys

from ..configuration import DEFAULT_DATASET_ID, DEFAULT_DATASET_NAME, check_and_update_config
from ..preprocessing import dataset_conversion as dc
from ..utilities.logging_utils import log, set_log_dir
from ..utilities import dicom as du


def _parse_center(s: str):
    if ":" not in s:
        raise argparse.ArgumentTypeError("--center 需要 NAME:DIR 形式，例如 C1:E:\\data\\center1")
    name, path = s.split(":", 1)
    return name.strip(), path.strip()


def _centers_from_legacy_config(path: str):
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = os.path.dirname(os.path.abspath(path))
    centers = []
    for c in cfg.get("centers") or []:
        d = str(c.get("dir", ""))
        if d and not os.path.isabs(d):
            d = os.path.abspath(os.path.join(base, d))
        centers.append((str(c["name"]), d))
    return centers, str(cfg.get("test_center", "C2")), cfg


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="DICOM -> nnUNet_raw（imagesTr/labelsTr/imagesTs + dataset.json）")
    ap.add_argument("-d", "--dataset-id", type=int, default=DEFAULT_DATASET_ID)
    ap.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    ap.add_argument("--center", action="append", type=_parse_center, default=None,
                    help="NAME:DIR，可重复。例：--center C1:E:\\data\\center1")
    ap.add_argument("--test-center", default="C2",
                    help="该中心的病例进 imagesTs（外部测试，不参与训练）")
    ap.add_argument("--from-legacy-config", default=None,
                    help="从旧项目 configs/run.yaml 读取 centers / test_center")
    ap.add_argument("--cases", nargs="*", default=None, help="只转指定病例（调试用）")
    ap.add_argument("--label-encoding", choices=["multi_hot", "argmax"], default="multi_hot",
                    help="multi_hot=多标签（默认，保留重叠结构）；argmax=nnUNet 原生单标签")
    ap.add_argument("--num-processes", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--test-labels", dest="test_labels", action="store_true",
                    help="外部测试中心的标注也写进 labelsTs/（要算 d_pred_gt / Dice 就必须开）")
    ap.add_argument("--no-test-labels", dest="test_labels", action="store_false",
                    help="严格按 nnUNet 约定：imagesTs 不带任何标注")
    ap.set_defaults(test_labels=True)
    args = ap.parse_args(argv)

    check_and_update_config()
    centers = args.center
    test_center = args.test_center
    if args.from_legacy_config:
        legacy_centers, legacy_test, _ = _centers_from_legacy_config(args.from_legacy_config)
        centers = centers or legacy_centers
        if args.test_center == ap.get_default("test_center"):
            test_center = legacy_test
    if not centers:
        ap.error("必须给出 --center 或 --from-legacy-config")

    log.info("输入中心：%s", centers)
    log.info("外部测试中心：%s（影像进 imagesTs，标注 %s）", test_center,
             "另存 labelsTs" if args.test_labels else "不导出")
    out = dc.convert_dataset(
        centers=centers, test_center=test_center,
        dataset_id=args.dataset_id, dataset_name=args.dataset_name,
        rois=du.ROI_NAMES, label_encoding=args.label_encoding,
        overwrite=args.overwrite, only_cases=args.cases,
        num_processes=args.num_processes, test_labels=args.test_labels)
    log.info("下一步： python -m nnunetv2_ptv.run.nnunetv2_plan_and_preprocess -d %d",
             args.dataset_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
