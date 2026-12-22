# -*- coding: utf-8 -*-
"""PTV 质心误差评估（本项目扩展，nnUNetv2 没有这一步）。

主指标
    C_pred    = 预测 PTV mask 的体素质心
    C_GT      = 医师勾画 PTV 的体素质心
    d_pred_gt = ||C_pred - C_GT||₂  (mm)

辅助（仅对照，不进主汇总）
    d_pred_plan = ||C_pred - C_plan||   预测 vs 计划等中心
    d_gt_plan   = ||C_GT   - C_plan||   真实 PTV 中心 vs 计划等中心

坐标链（预测与 GT 走同一条还原链，系统误差相互抵消）
    推理网格 mask --裁掉居中补齐--> 原尺寸 --按 spacing 比例 zoom 回原网格--> 算体素质心
    物理坐标：x = x0 + (c+0.5)*sx, y = y0 + (r+0.5)*sy, z = z0 + (d+0.5)*sz

输出（文件名与旧实现一致，方便论文脚本直接复用）
    centroid_results.csv    逐例
    centroid_summary.json   汇总（中位/IQR/P90/≤3、5、10 mm 占比）
"""
import csv
import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.ndimage import zoom

from ..preprocessing.resampling import compute_new_shape
from ..utilities import dicom as dicom_utils
from ..utilities.geometry import array_zoom_factor, centroid_from_mask, unpad_to
from ..utilities.logging_utils import log

PTV_INDEX = 1


# --------------------------------------------------------------------------- 还原
def restore_to_original_grid(mask: np.ndarray, target_shape, infer_spacing,
                             orig_spacing) -> np.ndarray:
    """推理网格 mask → 原始网格 bool mask。

    两步都不能少：
        1) ``unpad_to``：MONAI ``SpatialPadd`` 是**居中**补零，必须按 diff//2 裁回，
           否则整体偏移 (diff//2)*spacing 毫米；
        2) ``zoom`` order=0：把 3 mm 网格缩回原始 1~3 mm 网格。
    """
    mask = unpad_to(mask, target_shape)
    if np.allclose(np.asarray(infer_spacing, float), np.asarray(orig_spacing, float)):
        return mask
    zf = array_zoom_factor(infer_spacing, orig_spacing)
    return zoom(mask.astype(np.float32), zf, order=0) > 0.5


def extract_ptv(prob: Optional[np.ndarray], ptv: Optional[np.ndarray],
                pred: Optional[np.ndarray] = None):
    """取 PTV 二值 mask，优先级：ptv 键 > prob[1]>0.5 > argmax==1（与旧实现一致）。"""
    if ptv is not None:
        return np.asarray(ptv).astype(bool), "ptv-key"
    if prob is not None:
        p = np.asarray(prob)
        if p.ndim == 4 and p.shape[0] > PTV_INDEX:
            return (p[PTV_INDEX] > 0.5), "prob[1]>0.5"
    if pred is not None:
        return (np.asarray(pred) == PTV_INDEX), "argmax==1"
    raise ValueError("预测文件里既没有 ptv 也没有 prob/pred")


# --------------------------------------------------------------------------- 汇总
def _stat(a):
    a = np.asarray(a, dtype=float)
    return {
        "median": round(float(np.median(a)), 2),
        "iqr": [round(float(np.percentile(a, 25)), 2), round(float(np.percentile(a, 75)), 2)],
        "min": round(float(a.min()), 2),
        "max": round(float(a.max()), 2),
        "p90": round(float(np.percentile(a, 90)), 2),
        "mean_sd": [round(float(a.mean()), 2),
                    round(float(a.std(ddof=1) if a.size > 1 else 0.0), 2)],
    }


def _find_case_dir(centers: Sequence[str], case_id: str) -> Optional[str]:
    for root in centers or []:
        d = os.path.join(os.path.abspath(root), case_id)
        if os.path.isdir(d):
            return d
    return None


def run(predictions_dir: str,
        preprocess_dir: str,
        case_ids: Optional[Sequence[str]] = None,
        gt_center_source: str = "label",
        centers: Optional[Sequence[str]] = None,
        strict_geometry: bool = True,
        report_plan_metric: bool = True,
        out_dir: Optional[str] = None) -> dict:
    """逐例算质心误差并汇总。``preprocess_dir`` 指 ``nnUNet_preprocessed/<Dataset>/<data_id>``。"""
    out_dir = out_dir or os.path.dirname(os.path.abspath(predictions_dir))
    if not os.path.isdir(predictions_dir):
        raise FileNotFoundError("预测目录不存在：%s" % predictions_dir)
    ids = sorted(f[:-4] for f in os.listdir(predictions_dir) if f.endswith(".npz"))
    if case_ids:
        keep = set(case_ids)
        ids = [i for i in ids if i in keep]
    if not ids:
        raise RuntimeError("没有可评估的预测：%s" % predictions_dir)

    gt_source = str(gt_center_source).lower()
    if gt_source not in ("label", "dicom"):
        raise ValueError("gt_center_source 只能是 label 或 dicom")

    log.info("=== PTV 质心误差评估 ===")
    log.info("主指标 d_pred_gt = ||C_pred - C_GT||₂ (mm)，GT 来源=%s，共 %d 例",
             gt_source, len(ids))

    rows: List[dict] = []
    for cid in ids:
        pred_path = os.path.join(predictions_dir, cid + ".npz")
        src_path = os.path.join(preprocess_dir, cid + ".npz")
        if not os.path.isfile(src_path):
            rows.append({"case_id": cid, "error": "missing preprocessed npz"})
            log.error("%s 缺少预处理 npz，跳过", cid)
            continue
        with np.load(pred_path, allow_pickle=False) as z:
            pred = {k: z[k] for k in z.files}
        with np.load(src_path, allow_pickle=False) as z:
            src = {k: z[k] for k in z.files}

        ver = int(src["preprocess_version"]) if "preprocess_version" in src else 1
        if strict_geometry and ver < 2:
            raise RuntimeError(
                "%s 的数据集几何版本 v%d（应为 v2）：旧版重采样轴序错误，"
                "mm 距离不可信。请重新预处理。" % (cid, ver))

        orig_spacing = np.asarray(src["original_spacing"], dtype=np.float64)
        infer_spacing = np.asarray(src["spacing"], dtype=np.float64)
        origin = np.asarray(src["origin"], dtype=np.float64)
        target_shape = tuple(int(x) for x in np.asarray(src["source_shape"])) \
            if "source_shape" in src else tuple(int(x) for x in np.asarray(src["data"]).shape[1:])

        mask, how = extract_ptv(pred.get("prob"), pred.get("ptv"), pred.get("pred"))
        rec = {"case_id": cid, "pred_source": how, "geometry_version": ver}

        # TTA 置信度
        if "ptv_vote_fraction" in pred and int(pred.get("tta_flips", 0)) > 0:
            vf = restore_to_original_grid(np.asarray(pred["ptv_vote_fraction"]),
                                          target_shape, infer_spacing, orig_spacing)
            if mask.sum() > 0 and vf.size == mask.size:
                rec["tta_confidence"] = round(float(vf[mask].mean()), 4)
            rec["tta_flips"] = int(pred["tta_flips"])
            if "ckpt_epoch" in pred:
                rec["ckpt_epoch"] = int(pred["ckpt_epoch"])
            if "ckpt_val_dice" in pred:
                rec["ckpt_val_dice"] = round(float(pred["ckpt_val_dice"]), 4)

        mask_orig = restore_to_original_grid(mask, target_shape, infer_spacing, orig_spacing)
        # 体素数一律报**原始网格**上的（与旧 centroid_results.csv 同口径：
        # 3 mm 推理网格上约 4 万，原始 1.16 mm 网格上约 27 万，混着报会差 6~7 倍）
        rec["pred_voxels"] = int(np.count_nonzero(mask_orig))
        rec["pred_voxels_inference_grid"] = int(np.count_nonzero(mask))
        c_pred = centroid_from_mask(mask_orig, orig_spacing, origin)
        if c_pred is None:
            rec["error"] = "empty PTV prediction"
            rows.append(rec)
            log.warning("%s 预测 PTV 为空，无法算质心", cid)
            continue
        rec["pred_center"] = [round(float(x), 2) for x in c_pred]

        # ---- 真值 ----
        case_dir = _find_case_dir(centers, cid) if centers else None
        c_gt, gt_n, gt_tag = None, 0, ""
        if gt_source == "dicom" and case_dir:
            case = dicom_utils.load_case(case_dir, rois=["PTV"])
            m = case["labels"].get("PTV")
            if m is not None and int(m.sum()) > 0:
                c_gt = centroid_from_mask(m, case["spacing"], case["origin"])
                gt_n, gt_tag = int(m.sum()), "dicom"
        if c_gt is None:
            seg = src.get("seg")
            if seg is None:
                rec["error"] = "no seg in preprocessed npz"
                rows.append(rec)
                continue
            gt_mask = np.asarray(seg[PTV_INDEX] if np.asarray(seg).ndim == 4 else seg == PTV_INDEX)
            gt_orig = restore_to_original_grid(gt_mask.astype(bool), target_shape,
                                               infer_spacing, orig_spacing)
            gt_n, gt_tag = int(gt_orig.sum()), "label"
            if gt_n == 0:
                rec["error"] = "no valid ground-truth PTV (label empty)"
                rec["gt_source"] = gt_tag
                rows.append(rec)
                log.warning("%s 真实 PTV 为空，无法评估", cid)
                continue
            c_gt = centroid_from_mask(gt_orig, orig_spacing, origin)
        rec["gt_center"] = [round(float(x), 2) for x in c_gt]
        rec["gt_ptv_voxels"] = int(gt_n)
        rec["gt_source"] = gt_tag

        e = c_pred - c_gt
        rec["d_pred_gt"] = round(float(np.linalg.norm(e)), 2)
        rec["err_x"] = round(float(e[0]), 2)
        rec["err_y"] = round(float(e[1]), 2)
        rec["err_z"] = round(float(e[2]), 2)

        # ---- 计划等中心对照 ----
        if report_plan_metric:
            iso = None
            if "iso" in src:
                cand = np.asarray(src["iso"], dtype=float).ravel()
                if cand.size == 3 and np.isfinite(cand).all():
                    iso = cand
            if iso is not None:
                rec["plan_iso"] = [round(float(x), 2) for x in iso]
                rec["d_pred_plan"] = round(float(np.linalg.norm(c_pred - iso)), 2)
                rec["d_gt_plan"] = round(float(np.linalg.norm(c_gt - iso)), 2)

        rows.append(rec)
        log.info("%s d_pred_gt=%.2f mm (err %+.2f/%+.2f/%+.2f)  GT=%s",
                 cid, rec["d_pred_gt"], rec["err_x"], rec["err_y"], rec["err_z"], gt_tag)

    ok = [r for r in rows if "d_pred_gt" in r]
    summary = {
        "n_total": len(rows), "n_ok": len(ok),
        "metric": {"name": "d_pred_gt", "unit": "mm", "gt_center_source": gt_source,
                   "definition": "||C_pred - C_GT||₂，C 为 PTV 体素质心的患者物理坐标"},
    }
    if ok:
        d = np.array([r["d_pred_gt"] for r in ok], dtype=float)
        st = _stat(d)
        summary.update({
            "d_pred_gt_median": st["median"], "d_pred_gt_iqr": st["iqr"],
            "d_pred_gt_min": st["min"], "d_pred_gt_max": st["max"],
            "d_pred_gt_p90": st["p90"], "d_pred_gt_mean_sd": st["mean_sd"],
            "d_pred_gt_le3mm_pct": round(float((d <= 3).mean()) * 100, 1),
            "d_pred_gt_le5mm_pct": round(float((d <= 5).mean()) * 100, 1),
            "d_pred_gt_le10mm_pct": round(float((d <= 10).mean()) * 100, 1),
        })
        for k in ("err_x", "err_y", "err_z"):
            v = np.array([r[k] for r in ok], dtype=float)
            summary[k + "_mean_sd"] = [round(float(v.mean()), 2),
                                       round(float(v.std(ddof=1) if v.size > 1 else 0.0), 2)]
        conf = [r["tta_confidence"] for r in ok if r.get("tta_confidence") is not None]
        if conf:
            c = np.asarray(conf, dtype=float)
            summary["tta_confidence"] = {"n": int(c.size), "mean": round(float(c.mean()), 4),
                                         "median": round(float(np.median(c)), 4),
                                         "min": round(float(c.min()), 4),
                                         "note": "PTV 体素在镜像 TTA 中被判为 PTV 的平均比例"}
    if report_plan_metric:
        dp = [r["d_pred_plan"] for r in rows if r.get("d_pred_plan") is not None]
        dg = [r["d_gt_plan"] for r in rows if r.get("d_gt_plan") is not None]
        summary["plan_reference"] = {
            "note": "旧 d2 口径（预测 PTV 质心 ↔ 计划等中心），仅作对照",
            "n": len(dp),
            "d_pred_plan_median": round(float(np.median(dp)), 2) if dp else None,
            "d_gt_plan_median": round(float(np.median(dg)), 2) if dg else None,
        }

    cols = ["case_id", "pred_voxels", "pred_voxels_inference_grid", "pred_source", "pred_center",
            "gt_ptv_voxels", "gt_center", "gt_source", "d_pred_gt", "err_x", "err_y", "err_z",
            "tta_confidence", "tta_flips", "ckpt_epoch", "ckpt_val_dice", "plan_iso",
            "d_pred_plan", "d_gt_plan", "geometry_version", "error"]
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "centroid_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v)
                        for k, v in r.items()})
    json_path = os.path.join(out_dir, "centroid_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log.info("汇总：%s", json.dumps({k: v for k, v in summary.items()
                                 if k.startswith("d_pred_gt") or k.startswith("err_")},
                                ensure_ascii=False))
    log.info("结果 -> %s ; %s", csv_path, json_path)
    return summary
