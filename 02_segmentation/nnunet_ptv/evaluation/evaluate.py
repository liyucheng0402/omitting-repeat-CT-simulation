# -*- coding: utf-8 -*-
"""外部测试集逐结构分割指标（Dice / HD95 / ASD）。

**只做最终报告，不参与模型选择、阈值调整或超参搜索**；权重必须是训练阶段按
验证集选出的 ``checkpoint_best.pth``。

口径与旧 ``evaluate.py`` 一致：
    * 逐例、逐结构算，两空（预测空且真值空）记 NaN 并从统计里剔除
    * 预测概率取自 ``predictions/{case}.npz`` 的 ``prob``（= 推理时保存的同一份）
    * 真值取自预处理 npz 的 ``seg``（同网格、同离散化）
    * HD95 / ASD 用 MONAI 的 ``compute_hausdorff_distance(percentile=95)`` 与
      ``compute_average_surface_distance(symmetric=True)``，按 spacing 折算 mm
"""
import csv
import json
import os
from typing import List, Optional, Sequence

import numpy as np
import torch
from monai.metrics import compute_average_surface_distance, compute_hausdorff_distance

from ..utilities.logging_utils import log


_CKPT_CANDIDATES = ("checkpoint_best.pth", "checkpoint_final.pth", "checkpoint_latest.pth")


def _as_int(v, default=-1):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _as_float(v, default=None):
    try:
        return round(float(v), 6)
    except (TypeError, ValueError):
        return default


def _ckpt_meta(checkpoint: str) -> dict:
    """权重身份。必须写进 summary：只记路径不足以事后判断指标出自哪个 epoch。

    ``checkpoint_latest.pth`` 会被后续训练覆盖，训练目录也可能被复用；本项目就曾把
    ep30 的结果当成最终权重的结果用了半年才查出来。这里从 checkpoint 内嵌的元数据
    读出 epoch / 验证 Dice / 几何版本 / 划分指纹，写进 summary。

    ``checkpoint`` 接受目录（取其中优先级最高的 checkpoint_best）或单个 .pth。
    读不到只警告、不抛异常——元数据缺失不该挡住出指标。
    """
    meta = {"checkpoint": checkpoint, "ckpt_file": None, "ckpt_epoch": -1,
            "ckpt_val_dice": None, "ckpt_preprocess_version": None,
            "ckpt_split_fingerprint": None, "ckpt_patch_size": None,
            "ckpt_trainer": None}
    if not checkpoint:
        return meta
    path = checkpoint
    if os.path.isdir(checkpoint):
        for name in _CKPT_CANDIDATES:
            cand = os.path.join(checkpoint, name)
            if os.path.isfile(cand):
                path = cand
                break
        else:
            log.warning("  目录内没有 checkpoint 文件，权重身份未记录：%s", checkpoint)
            return meta
    elif not os.path.isfile(checkpoint):
        log.warning("  checkpoint 不存在，权重身份未记录：%s", checkpoint)
        return meta

    meta["ckpt_file"] = path
    try:
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:                      # torch < 2.0 无 weights_only 参数
            ck = torch.load(path, map_location="cpu")
    except Exception as e:                     # 损坏/格式不符
        log.warning("  读取权重元数据失败（不影响指标）：%s", e)
        return meta

    ep = ck.get("epoch")
    if ep is None:                             # 部分存档只写 current_epoch
        ep = ck.get("current_epoch")
    meta["ckpt_epoch"] = _as_int(ep, -1)
    meta["ckpt_val_dice"] = _as_float(ck.get("dice"))
    meta["ckpt_preprocess_version"] = _as_int(ck.get("preprocess_version"), None)
    meta["ckpt_split_fingerprint"] = ck.get("split_fingerprint")
    ps = ck.get("patch_size")
    meta["ckpt_patch_size"] = [int(x) for x in ps] if isinstance(ps, (list, tuple)) else ps
    meta["ckpt_trainer"] = ck.get("trainer_name")
    return meta


def _dice(pred: np.ndarray, gt: np.ndarray) -> float:
    ps, gs = int(pred.sum()), int(gt.sum())
    if ps == 0 and gs == 0:
        return float("nan")
    if ps == 0 or gs == 0:
        return 0.0
    inter = int(np.logical_and(pred, gt).sum())
    return float(2.0 * inter / (ps + gs))


def _surface_metrics(pred: np.ndarray, gt: np.ndarray, spacing):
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
    except Exception as e:                     # 极端形状/空表面
        log.warning("  表面距离计算失败：%s", e)
        return float("nan"), float("nan")


def run(predictions_dir: str, preprocess_dir: str, roi_names: Sequence[str],
        case_ids: Optional[Sequence[str]] = None, out_dir: Optional[str] = None,
        dataset_name: str = "", checkpoint: str = "") -> dict:
    out_dir = out_dir or os.path.dirname(os.path.abspath(predictions_dir))
    ids = sorted(f[:-4] for f in os.listdir(predictions_dir) if f.endswith(".npz"))
    if case_ids:
        keep = set(case_ids)
        ids = [i for i in ids if i in keep]
    if not ids:
        raise RuntimeError("没有可评估的预测：%s" % predictions_dir)

    ckpt_meta = _ckpt_meta(checkpoint)
    log.info("=== 外部测试集分割指标（%d 例, ckpt epoch=%s）===", len(ids),
             ckpt_meta["ckpt_epoch"])
    log.info("  权重身份：%s | val_dice=%s | 几何v%s | split=%s | patch=%s",
             os.path.basename(ckpt_meta["ckpt_file"]) if ckpt_meta["ckpt_file"] else "未记录",
             ckpt_meta["ckpt_val_dice"], ckpt_meta["ckpt_preprocess_version"],
             ckpt_meta["ckpt_split_fingerprint"], ckpt_meta["ckpt_patch_size"])
    rows: List[dict] = []
    excluded: List[str] = []
    tta_seen: Optional[int] = None      # 从预测 npz 反读本批推理实际用了几路 TTA
    for cid in ids:
        with np.load(os.path.join(predictions_dir, cid + ".npz"), allow_pickle=False) as z:
            prob = np.asarray(z["prob"])
            spacing = np.asarray(z["spacing"], dtype=float)
            if "tta_flips" in z.files and tta_seen is None:
                tta_seen = int(z["tta_flips"])
        with np.load(os.path.join(preprocess_dir, cid + ".npz"), allow_pickle=False) as z:
            seg = np.asarray(z["seg"])
        if seg.ndim == 4:
            gt_all = seg
        else:
            k = int(seg.max()) + 1
            gt_all = np.stack([(seg == c) for c in range(k)], axis=0)
        # 全空标注（没有任何结构被勾画）不计入统计：算 0 分会把均值/标准差带偏，
        # 旧实现是在建索引阶段就把这类病例判为 invalid 剔除的，这里等价处理。
        if int(np.asarray(gt_all[1:]).sum()) == 0:
            excluded.append(cid)
            log.warning("%s 标注为空（无任何结构），不计入统计", cid)
            continue
        n = min(prob.shape[0], gt_all.shape[0])
        pred_all = (prob[:n] > 0.5)
        for c in range(1, n):
            gt = gt_all[c].astype(bool)
            pr = pred_all[c]
            d = _dice(pr, gt)
            h, a = _surface_metrics(pr, gt, spacing)
            rows.append({"case_id": cid, "roi": roi_names[c - 1] if c - 1 < len(roi_names)
                         else "ch%d" % c, "dice": d, "hd95_mm": h, "asd_mm": a,
                         "pred_voxels": int(pr.sum()), "gt_voxels": int(gt.sum())})
        log.info("评估完成 %s（%d/%d）", cid, ids.index(cid) + 1, len(ids))

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "test_metrics_per_case.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "roi", "dice", "hd95_mm", "asd_mm",
                                          "pred_voxels", "gt_voxels"])
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.4f" % v if isinstance(v, float) and np.isfinite(v)
                            else ("" if isinstance(v, float) else v)) for k, v in r.items()})

    per_roi = {}
    for r in rows:
        per_roi.setdefault(r["roi"], []).append(r)
    summary = {"n_cases": len(ids) - len(excluded), "dataset": dataset_name,
               **ckpt_meta,
               # 本批预测的 TTA 口径。不记下来，事后就分不清这行指标是 0 路还是 4 路
               # （与 ckpt_epoch 同一类教训）。
               "tta_flips": tta_seen if tta_seen is not None else None,
               "excluded_cases": excluded,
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
    summary["overall_dice_mean"] = (round(float(np.nanmean(all_d)), 4)
                                    if np.isfinite(all_d).any() else None)

    json_path = os.path.join(out_dir, "test_metrics_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    for roi, s in summary["per_roi"].items():
        log.info("  %-16s Dice=%.4f (中位 %.4f)  HD95=%s mm  ASD=%s mm  n=%d",
                 roi, s["dice_mean"], s["dice_median"], s["hd95_mean_mm"], s["asd_mean_mm"],
                 s["n_evaluable"])
    log.info("  总体平均 Dice = %s", summary["overall_dice_mean"])
    log.info("  TTA 口径：%s（从预测 npz 反读）",
             ("%d 路" % tta_seen) if tta_seen else "未开启 / 未记录")
    log.info("结果 -> %s ; %s", csv_path, json_path)
    return summary
