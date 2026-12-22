# -*- coding: utf-8 -*-
"""``nnUNetv2_centroid``：PTV 质心误差（本研究主指标 d_pred_gt）。

    python -m nnunetv2_ptv.run.nnunetv2_centroid -d 101 \
        --centers "E:\\...\\center2_anony_10ROI"

``--centers`` 只在 ``--gt-source dicom``（回原始 RTSTRUCT 栅格化取真值）时需要；
默认 ``--gt-source label`` 用预处理 npz 里的 PTV 通道，更快且与预测同网格。
"""
import argparse
import os
import sys

from ..configuration import (DEFAULT_CONFIGURATION, DEFAULT_DATASET_ID, DEFAULT_PLANS_IDENTIFIER,
                            DEFAULT_TRAINER, check_and_update_config)
from ..evaluation import run_centroid
from ..paths import find_dataset_folder
from ..utilities.cli import default_run_dir, resolve_dataset
from ..utilities.logging_utils import log


def main(argv=None):
    ap = argparse.ArgumentParser(description="PTV 质心误差评估")
    ap.add_argument("-d", "--dataset-id", default=DEFAULT_DATASET_ID)
    ap.add_argument("-c", "--configuration", default=DEFAULT_CONFIGURATION)
    ap.add_argument("-tr", "--trainer", default=DEFAULT_TRAINER)
    ap.add_argument("-p", "--plans-identifier", default=DEFAULT_PLANS_IDENTIFIER)
    ap.add_argument("-f", "--fold", default=0)
    ap.add_argument("--predictions", default=None)
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--gt-source", default="label", choices=["label", "dicom"])
    ap.add_argument("--centers", nargs="*", default=None,
                    help="原始 DICOM 中心目录（--gt-source dicom 时用）")
    ap.add_argument("--no-plan-metric", action="store_true", help="不算与计划等中心的对照")
    args = ap.parse_args(argv)

    check_and_update_config()
    name, pre_dir, dataset_json, _pm = resolve_dataset(args.dataset_id)
    run_dir = default_run_dir(name, args.trainer, args.configuration, args.plans_identifier)
    pred_dir = args.predictions or os.path.join(run_dir, "fold_%s" % args.fold, "predictions")
    if not os.path.isdir(pred_dir):
        raise FileNotFoundError("找不到预测目录：%s（先跑 nnunetv2_predict）" % pred_dir)

    data_id = "%s_%s" % (args.plans_identifier, args.configuration)
    preprocess_data_dir = os.path.join(pre_dir, data_id)
    ext = dataset_json.get("external_test") or {}
    cases = args.cases or ext.get("cases") or None

    log.info("数据集 %s | 预测 %s | 病例 %s 例", name, pred_dir,
             len(cases) if cases else "全部")
    summary = run_centroid(pred_dir, preprocess_data_dir, case_ids=cases,
                          gt_center_source=args.gt_source, centers=args.centers,
                          report_plan_metric=not args.no_plan_metric,
                          out_dir=os.path.dirname(os.path.abspath(pred_dir)))
    return 0 if summary.get("n_ok") else 1


if __name__ == "__main__":
    sys.exit(main())
