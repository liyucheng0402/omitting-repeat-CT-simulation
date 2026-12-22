# -*- coding: utf-8 -*-
"""
外部测试集（C2）独立评估：逐结构 Dice / HD95 / ASD。

**本脚本只做最终报告，不参与任何模型选择、阈值调整或超参搜索。**
模型权重必须是训练阶段按验证集选出的 best_model.pt（或用户另行指定的权重）。

推理走仓库根的 ``iso_tta.predict_volume``，与 ``predict.py`` 是**同一份**实现，
因此 ``tta_flips`` 只要在 config 里打开，预测与评估自动同口径——不会再出现
"npz 是 TTA 的、evaluate 又自己重算一遍不开 TTA"这种两套结果打架的情况。

用法：
    python main.py --config configs/run.yaml --stage evaluate
输出：
    workdir/test_metrics_per_case.csv   每例每结构指标
    workdir/test_metrics_summary.json   各结构均值/中位数 + 总体 + TTA 口径
"""
import csv
import json
import os

import numpy as np
import torch
from monai.data import DataLoader, Dataset
from monai.metrics import compute_average_surface_distance, compute_hausdorff_distance

import dataset_index
from common import log, set_log_dir
from config import resolve_device
from data_transforms import build_infer_transforms, unpad_to
from iso_tta import describe, predict_volume, resolve_flip_sets


def _dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """pred/gt: bool。两空视为 nan（该例无此结构标注，不参与统计）。"""
    ps, gs = pred.sum(), gt.sum()
    if ps == 0 and gs == 0:
        return float("nan")
    if ps == 0 or gs == 0:
        return 0.0
    inter = np.logical_and(pred, gt).sum()
    return float(2.0 * inter / (ps + gs))


def _surface_metrics(pred, gt, spacing):
    """HD95 / ASD（mm）。任一为空 -> nan。"""
    if pred.sum() == 0 or gt.sum() == 0:
        return float("nan"), float("nan")
    a = torch.from_numpy(pred[None, None].astype(np.float32))
    b = torch.from_numpy(gt[None, None].astype(np.float32))
    try:
        hd = compute_hausdorff_distance(a, b, include_background=True, percentile=95,
                                        spacing=tuple(float(x) for x in spacing))
        asd = compute_average_surface_distance(a, b, include_background=True, symmetric=True,
                                               spacing=tuple(float(x) for x in spacing))
        return float(np.asarray(hd).ravel()[0]), float(np.asarray(asd).ravel()[0])
    except Exception as e:
        log.warning("  表面距离计算失败: %s", e)
        return float("nan"), float("nan")


def _ckpt_meta(ck, ckpt_path):
    """权重身份：必须写进 summary，否则事后无法判断指标属于哪个 epoch。

    历史教训：workdir 里的 best_model.pt 会被后续训练覆盖，而 summary 的
    checkpoint 字段只记路径，导致 epoch=30 与 epoch=950 的结果无法区分。
    """
    def _int(v, default=-1):
        try:
            return int(v)
        except (TypeError, ValueError):
            return default

    def _float(v, default=None):
        try:
            return round(float(v), 6)
        except (TypeError, ValueError):
            return default

    return {
        "checkpoint": ckpt_path,
        "ckpt_epoch": _int(ck.get("epoch")),
        "ckpt_val_dice": _float(ck.get("dice")),
        "ckpt_preprocess_version": _int(ck.get("preprocess_version"), 1),
    }


def run(cfg):
    set_log_dir(cfg.workdir)
    device = resolve_device(cfg)

    index = dataset_index.build_index(cfg, verbose=False)
    splits = dataset_index.make_splits(cfg, index)
    ids = list(splits["test"])
    if not ids:
        raise RuntimeError("外部测试集为空，无法评估（center=%s）" % cfg.test_center)
    info = {c["case_id"]: c for c in index["valid"]}
    bad = [i for i in ids if info[i]["center"] != cfg.test_center]
    if bad:
        raise RuntimeError("测试集中出现非 %s 中心病例: %s" % (cfg.test_center, bad[:5]))

    # 载入权重（与 predict 共用逻辑，确保同一份 best_model.pt）
    from predict import load_model
    model, out_channels, roi_names, ckpt, ck = load_model(cfg, device)
    log.info("外部测试集: center=%s, %d 例（不参与训练/验证/模型选择）", cfg.test_center, len(ids))
    log.info("权重: %s (epoch=%s, val_dice=%s)", ckpt, ck.get("epoch"), ck.get("dice"))

    ds_dir = cfg.dataset_dir
    ds = Dataset(data=[{"image": os.path.join(ds_dir, c + "_img.npy")} for c in ids],
                 transform=build_infer_transforms(cfg))
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=int(cfg.num_workers))
    multi = bool(cfg.get("multi_label", True))
    spacing = np.asarray(cfg.target_spacing, dtype=float)

    # TTA：与 predict 阶段读同一组配置（tta_flips / tta_mode / tta_axes），保证同口径
    tta_flips = int(cfg.get("tta_flips", 0))
    tta_mode = str(cfg.get("tta_mode", "legacy") or "legacy")
    tta_axes = tuple(int(a) for a in (cfg.get("tta_axes") or (0, 1, 2)))
    flip_sets = resolve_flip_sets(tta_flips, tta_axes, tta_mode)
    n_tta = len(flip_sets) if tta_flips > 0 else 0
    if n_tta > 1:
        log.info("评估口径：TTA 开启（%s）%s", tta_mode, describe(flip_sets))
    else:
        n_tta = 0
        log.info("评估口径：TTA 关闭（单次推理）")

    rows = []
    for i, batch in enumerate(loader):
        cid = ids[i]
        gt_all = np.load(os.path.join(ds_dir, cid + "_lbl.npy"))   # (C,D,H,W) 未 pad
        shape = gt_all.shape[1:]
        out = predict_volume(model, batch["image"], patch_size=cfg.patch_size,
                             sw_batch=int(cfg.val_sw_batch), multi_label=multi,
                             tta_flips=tta_flips, tta_axes=tta_axes, tta_mode=tta_mode,
                             device=device)
        prob = out["prob"]
        if multi:
            # PTV 与其余 ROI 走同一条规则（概率平均后取阈值），所以不需要对通道 1
            # 特判。npz 里的 ptv 也是这条规则 -> centroid 的质心与这里的 Dice
            # 用的是同一个 mask，不会出现"两套 PTV"。
            pred_all = prob > 0.5
        else:
            # 单标签口径（仅对照用）：注意 prob 是 **pad 后**形状，不能用 gt_all 建数组
            pred_all = np.zeros(prob.shape, dtype=bool)
            am = np.argmax(prob, axis=0)
            for c in range(1, min(out_channels, prob.shape[0])):
                pred_all[c] = (am == c)
        # 裁掉 SpatialPadd 居中补的零，对齐 GT 形状（前置 = diff//2，不能从 0 裁）
        pred_c = np.zeros((min(pred_all.shape[0], gt_all.shape[0]),) + shape, dtype=bool)
        for c in range(pred_c.shape[0]):
            pred_c[c] = unpad_to(pred_all[c], shape)

        for c in range(1, gt_all.shape[0]):
            gt = gt_all[c].astype(bool)
            pr = pred_c[c] if c < pred_c.shape[0] else np.zeros(shape, dtype=bool)
            d = _dice(pr, gt)
            h, a = _surface_metrics(pr, gt, spacing)
            rows.append({"case_id": cid, "roi": roi_names[c - 1] if c - 1 < len(roi_names) else "ch%d" % c,
                         "dice": d, "hd95_mm": h, "asd_mm": a,
                         "pred_voxels": int(pr.sum()), "gt_voxels": int(gt.sum())})
        log.info("评估完成 %s (%d/%d)", cid, i + 1, len(ids))

    out_csv = os.path.join(cfg.workdir, "test_metrics_per_case.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "roi", "dice", "hd95_mm", "asd_mm",
                                          "pred_voxels", "gt_voxels"])
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.4f" % v if isinstance(v, float) and np.isfinite(v)
                            else ("" if isinstance(v, float) else v)) for k, v in r.items()})

    # 汇总
    per_roi = {}
    for r in rows:
        per_roi.setdefault(r["roi"], []).append(r)
    summary = {"n_cases": len(ids), "center": cfg.test_center,
               **_ckpt_meta(ck, ckpt),
               "tta_flips": n_tta,
               "note": "外部测试集仅用于最终报告，未参与模型选择", "per_roi": {}}
    for roi, rs in per_roi.items():
        d = np.array([x["dice"] for x in rs], dtype=float)
        h = np.array([x["hd95_mm"] for x in rs], dtype=float)
        a = np.array([x["asd_mm"] for x in rs], dtype=float)
        summary["per_roi"][roi] = {
            "n_evaluable": int(np.isfinite(d).sum()),
            "dice_mean": round(float(np.nanmean(d)), 4),
            "dice_median": round(float(np.nanmedian(d)), 4),
            "dice_std": round(float(np.nanstd(d)), 4),
            "hd95_mean_mm": round(float(np.nanmean(h)), 2) if np.isfinite(h).any() else None,
            "asd_mean_mm": round(float(np.nanmean(a)), 2) if np.isfinite(a).any() else None,
        }
    all_d = np.array([r["dice"] for r in rows], dtype=float)
    summary["overall_dice_mean"] = round(float(np.nanmean(all_d)), 4) if np.isfinite(all_d).any() else None

    out_json = os.path.join(cfg.workdir, "test_metrics_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log.info("=== 外部测试汇总（%s, %d 例, ckpt epoch=%s, val_dice=%s, TTA=%s）===",
             cfg.test_center, len(ids), summary["ckpt_epoch"], summary["ckpt_val_dice"],
             ("%d flip" % n_tta) if n_tta else "off")
    for roi, s in summary["per_roi"].items():
        log.info("  %-16s Dice=%.4f (中位 %.4f)  HD95=%s mm  ASD=%s mm  n=%d",
                 roi, s["dice_mean"], s["dice_median"], s["hd95_mean_mm"], s["asd_mean_mm"],
                 s["n_evaluable"])
    log.info("  总体平均 Dice = %s", summary["overall_dice_mean"])
    log.info("结果 -> %s ; %s", out_csv, out_json)
    return summary
