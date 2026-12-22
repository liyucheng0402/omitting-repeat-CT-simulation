# -*- coding: utf-8 -*-
"""``nnUNetv2_evaluate``：外部测试集逐结构 Dice / HD95 / ASD。

    python -m nnunetv2_ptv.run.nnunetv2_evaluate -d 101

默认对 ``imagesTs``（= 外部测试中心）的预测结果做评估，只出报告、不参与模型选择。
"""
import argparse
import os
import sys

from ..configuration import (DEFAULT_CONFIGURATION, DEFAULT_DATASET_ID, DEFAULT_PLANS_IDENTIFIER,
                            DEFAULT_TRAINER, check_and_update_config)
from ..evaluation import run_evaluate
from ..paths import find_dataset_folder
from ..utilities.cli import default_run_dir, resolve_dataset
from ..utilities.logging_utils import log


def main(argv=None):
    ap = argparse.ArgumentParser(description="外部测试集分割指标")
    ap.add_argument("-d", "--dataset-id", default=DEFAULT_DATASET_ID)
    ap.add_argument("-c", "--configuration", default=DEFAULT_CONFIGURATION)
    ap.add_argument("-f", "--fold", default=0)
    ap.add_argument("-tr", "--trainer", default=DEFAULT_TRAINER)
    ap.add_argument("-p", "--plans-identifier", default=DEFAULT_PLANS_IDENTIFIER)
    ap.add_argument("--predictions", default=None, help="预测目录（默认 <run>/fold_X/predictions）")
    ap.add_argument("--cases", nargs="*", default=None)
    args = ap.parse_args(argv)

    check_and_update_config()
    name, pre_dir, dataset_json, _pm = resolve_dataset(args.dataset_id)
    run_dir = default_run_dir(name, args.trainer, args.configuration, args.plans_identifier)
    pred_dir = args.predictions or os.path.join(run_dir, "fold_%s" % args.fold, "predictions")
    if not os.path.isdir(pred_dir):
        raise FileNotFoundError("找不到预测目录：%s（先跑 nnunetv2_predict）" % pred_dir)
    ckpt_dir = os.path.join(run_dir, "fold_%s" % args.fold)
    if args.predictions and os.path.abspath(pred_dir) != os.path.abspath(
            os.path.join(ckpt_dir, "predictions")):
        log.warning("预测目录来自 --predictions，权重 epoch 仍按 %s 记录；"
                    "若该目录不是用这里的 checkpoint_best 生成的，summary 里的 "
                    "ckpt_epoch 不代表这批预测。", ckpt_dir)

    rois = [k for k, v in sorted(dataset_json["labels"].items(), key=lambda kv: int(kv[1]))
            if int(v) != 0]
    data_id = "%s_%s" % (args.plans_identifier, args.configuration)
    preprocess_data_dir = os.path.join(pre_dir, data_id)

    ext = dataset_json.get("external_test") or {}
    cases = args.cases or ext.get("cases") or None
    log.info("评估数据集 %s | 外部测试中心 %s | %d 例", name, ext.get("center", "?"),
             len(cases) if cases else len(os.listdir(pred_dir)))
    # 不要 return summary：sys.exit(dict) 会以退出码 1 结束并把整个字典打到 stderr，
    # 让 CI / 批处理误判评估失败（评估本身是成功的）。
    run_evaluate(pred_dir, preprocess_data_dir, rois, case_ids=cases,
                 dataset_name=name, checkpoint=ckpt_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
