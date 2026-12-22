# -*- coding: utf-8 -*-
"""``nnUNetv2_predict``：对 imagesTs（或任意病例文件夹）做滑窗推理。

    # 外部测试中心（imagesTs）
    python -m nnunetv2_ptv.run.nnunetv2_predict -d 101 -i nnUNet_raw/Dataset101_CervixPTV/imagesTs

    # 打开镜像 TTA（默认 4 路 = D/H，与 3D_unet / Swin_UNETR 同口径；
    # 会额外产出质心置信度，耗时约 4 倍）
    python -m nnunetv2_ptv.run.nnunetv2_predict -d 101 -i ... --tta

产物（默认写到 fold_X/predictions/）：
    {case}.npz      概率体 + PTV mask + ckpt 元信息（下游 centroid/evaluate 读它）
    {case}.nii.gz   argmax 标签图（--save-nifti 时）
"""
import argparse
import os
import sys

import numpy as np

from ..configuration import (DEFAULT_CONFIGURATION, DEFAULT_DATASET_ID, DEFAULT_PLANS_IDENTIFIER,
                            DEFAULT_TRAINER, DEFAULT_TTA_AXES, check_and_update_config)
from ..inference import nnUNetPredictor
from ..inference.export import build_prediction_payload, export_segmentation_nifti, save_prediction_npz
from ..paths import find_dataset_folder, join_raw
from ..preprocessing.preprocessing import preprocess_case_to_npz
from ..utilities.cli import default_predictions_dir, default_run_dir, resolve_case_list, resolve_dataset
from ..utilities.logging_utils import log, set_log_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description="滑窗推理（支持镜像 TTA）")
    ap.add_argument("-d", "--dataset-id", default=DEFAULT_DATASET_ID)
    ap.add_argument("-i", "--input", required=True,
                    help="病例文件夹（含 *_0000.nii.gz）或单个 nii.gz")
    ap.add_argument("-o", "--output", default=None,
                    help="输出目录（默认 <run>/fold_X/predictions）")
    ap.add_argument("-c", "--configuration", default=DEFAULT_CONFIGURATION)
    ap.add_argument("-f", "--fold", default=0)
    ap.add_argument("-tr", "--trainer", default=DEFAULT_TRAINER)
    ap.add_argument("-chk", "--checkpoint", default="checkpoint_best.pth")
    ap.add_argument("-p", "--plans-identifier", default=DEFAULT_PLANS_IDENTIFIER)
    ap.add_argument("--tta", dest="tta", action="store_true",
                    help="开启镜像 TTA。默认 4 路（恒等+D+H+D&H），与 3D_unet / Swin_UNETR "
                         "的 tta_flips=4/mirror/[0,1] 逐项同序")
    ap.add_argument("--no-tta", dest="tta", action="store_false", help="关闭镜像 TTA（默认）")
    ap.set_defaults(tta=False)
    ap.add_argument("--tta-flips", type=int, default=0,
                    help="按旧 predict.py 的翻转顺序取前 N 种（N=4 → 恒等+三个单轴，含 W）。"
                         "给了这个就忽略 --tta / --mirroring-axes")
    ap.add_argument("--mirroring-axes", type=int, nargs="*", default=list(DEFAULT_TTA_AXES),
                    help="允许镜像的轴（0=D 1=H 2=W）。默认 [0,1]（训练见过的 D/H）；"
                         "加 2 变 8 路，实测会毁掉股骨头（Dice 0.63→0.06），仅作敏感性分析")
    ap.add_argument("--sw-batch", type=int, default=2)
    ap.add_argument("--save-nifti", action="store_true", help="同时导出 argmax 分割 nii.gz")
    ap.add_argument("--cases", nargs="*", default=None, help="只跑指定病例")
    ap.add_argument("--no-seg", action="store_true",
                    help="不把参考标注写进预处理 npz（默认会自动找 labelsTr/labelsTs，"
                         "有了 GT 下游才能算 d_pred_gt / Dice）")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    check_and_update_config()
    name, pre_dir, dataset_json, pm = resolve_dataset(args.dataset_id, require_plans=True)
    run_dir = default_run_dir(name, args.trainer, args.configuration, args.plans_identifier)
    if not os.path.isdir(run_dir):
        raise FileNotFoundError("找不到训练结果目录：%s（先训练一次）" % run_dir)
    out_dir = args.output or os.path.join(run_dir, "fold_%s" % args.fold, "predictions")
    os.makedirs(out_dir, exist_ok=True)
    set_log_dir(os.path.dirname(os.path.abspath(out_dir)))

    predictor = nnUNetPredictor(
        tile_step_size=0.75, use_gaussian=False,
        use_mirroring=bool(args.tta),
        device=(None if not args.device else __import__("torch").device(args.device)))
    predictor.initialize_from_trained_model_folder(run_dir, use_folds=(args.fold,),
                                                  checkpoint_name=args.checkpoint)
    if args.tta_flips and args.tta_flips > 0:
        predictor.tta_flips = int(args.tta_flips)
        predictor.mirroring_axes = ()
        log.info("TTA：旧口径 tta_flips=%d（%d 种翻转，含 W 轴）",
                 predictor.tta_flips, predictor.tta_flips)
    elif args.tta:
        # 命令行覆盖镜像轴（默认只允许训练时见过的 D/H）
        predictor.tta_flips = 0
        predictor.mirroring_axes = tuple(int(a) for a in args.mirroring_axes)
        log.info("TTA：镜像轴 %s（%d 种翻转）", list(predictor.mirroring_axes),
                 2 ** len(predictor.mirroring_axes))
    else:
        predictor.tta_flips = 0
        predictor.mirroring_axes = ()

    cases = resolve_case_list(args.input, dataset_json.get("file_ending", ".nii.gz"),
                              only=args.cases)
    raw_dir = join_raw(name)
    fe = dataset_json.get("file_ending", ".nii.gz")

    def find_ref_label(image_files):
        """找同一病例的参考标注：labelsTr（训练）/ labelsTs（外部测试）。

        有了它，预处理 npz 里就会带 ``seg``，下游 centroid / evaluate 才算得出 GT。
        """
        if args.no_seg:
            return None
        img = image_files[0] if isinstance(image_files, (list, tuple)) else image_files
        cid = os.path.basename(img)
        if cid.endswith(fe):
            cid = cid[: -len(fe)]
        if cid.endswith("_0000"):
            cid = cid[:-5]
        for sub in ("labelsTr", "labelsTs"):
            p = os.path.join(raw_dir, sub, cid + fe)
            if os.path.isfile(p):
                return p
        return None

    rois = [k for k, v in sorted(dataset_json["labels"].items(), key=lambda kv: int(kv[1]))
            if int(v) != 0]
    # 从 dataset.json 取每例的 iso（计划等中心），预处理时一并写进 npz，
    # 供 centroid 阶段算 d_pred_plan 对照指标
    meta_by_case = {}
    for e in dataset_json.get("images", []):
        p = os.path.basename(e["image"] if isinstance(e["image"], str) else e["image"][0])
        if p.endswith(fe):
            p = p[: -len(fe)]
        if p.endswith("_0000"):
            p = p[:-5]
        meta_by_case[p] = {"iso": e.get("iso"), "center": e.get("center")}
    log.info("推理 %d 例 -> %s", len(cases), out_dir)

    for i, (cid, image_files) in enumerate(cases, 1):
        seg_file = find_ref_label(image_files)
        case_data = preprocess_case_to_npz(name, predictor.plans_manager, dataset_json, pre_dir,
                                          image_files, seg_file=seg_file,
                                          case_meta=meta_by_case.get(cid), cache=True)
        # 缓存里没有 seg 但这次找到了标注 → 重算一次，别让旧缓存把 GT 吃掉
        if seg_file and "seg" not in case_data:
            case_data = preprocess_case_to_npz(name, predictor.plans_manager, dataset_json,
                                              pre_dir, image_files, seg_file=seg_file,
                                              case_meta=meta_by_case.get(cid), cache=False)
        prob, vote, source_shape, n_flips = predictor.predict_detailed(
            case_data, sw_batch_size=args.sw_batch)
        # npz 里的 tta_flips 沿用旧口径：0 = 无 TTA；>1 = 实际用了几种翻转
        # （predict_detailed 在无 TTA 时返回 1，因为恒等也算一种"增强"，这里折回 0）
        # vote 图只在真开 TTA 时才写，保证 npz 键集与旧版本一致
        tta_used = n_flips if n_flips > 1 else 0
        payload = build_prediction_payload(
            prob, (vote if tta_used else None), source_shape, case_data["spacing"], rois,
            predictor.checkpoint_meta, tta_flips=tta_used,
            ptv_index=predictor.index_of_ptv())
        save_prediction_npz(payload, os.path.join(out_dir, cid + ".npz"))
        if args.save_nifti:
            export_segmentation_nifti(np.argmax(prob, axis=0), case_data["spacing"],
                                      case_data["origin"], os.path.join(out_dir, cid + ".nii.gz"))
        log.info("[%d/%d] %s OK  PTV 体素=%d  TTA=%d", i, len(cases), cid,
                 int(payload["ptv"].sum()), payload["tta_flips"])

    log.info("完成：%d 例 -> %s", len(cases), out_dir)
    log.info("下一步： python -m nnunetv2_ptv.run.nnunetv2_centroid -d %s --predictions \"%s\"",
             args.dataset_id, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
