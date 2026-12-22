# -*- coding: utf-8 -*-
"""
PTV 质心误差评估。

主指标（metric = d_pred_gt）
    C_pred    : 预测 PTV mask 的体素质心
    C_GT      : **真实（医师勾画）PTV** 的体素质心
    d_pred_gt = ||C_pred - C_GT||₂           单位 mm
    err_x/err_y/err_z = C_pred - C_GT        分轴带符号偏差
    → 衡量"网络预测的 PTV 中心离真实 PTV 中心有多远"，是分割几何精度的直接指标。

辅助指标（plan_reference，不参与主汇总口径，仅作对照/溯源）
    d_pred_plan = ||C_pred - C_plan||   旧 d2 口径：预测 vs 计划等中心
    d_gt_plan   = ||C_GT   - C_plan||   真实 PTV 中心与计划等中心的距离
    （后者说明"医师摆位中心 ≠ PTV 几何中心"，是前期研究已确认的事实）

坐标链（pred 与 GT 走完全相同的处理，系统误差相互抵消）：
    preprocess : 原网格 (spacing0=[sy0,sx0,sz0]) --重采样--> 推理网格 (spacing=target_spacing)
    predict    : 推理网格上预测，可能被 SpatialPadd 在末尾补零
    本脚本     : ① 裁掉补零 -> ② 按数组轴序 (z,y,x) 缩回原网格 -> ③ 算质心
    质心物理坐标：x=x0+(c+0.5)*sx0, y=y0+(r+0.5)*sy0, z=z0+(d+0.5)*sz0
    （x0,y0,z0 与 spacing0 取自 preprocess 存入的 *.npz）

GT 来源（cfg.gt_center_source）
    "label"（默认）: {case_id}_lbl.npy 的 PTV 通道（= 标注 mask 在推理网格上的离散化，
                     与预测同网格、同缩放，离散化偏差一致）
    "dicom"        : 回原始 RTSTRUCT 轮廓栅格化后在**原网格**上算质心（无重采样误差，
                     更接近"精确真值"，但需要 cfg.centers 可访问且较慢）

几何版本保护（cfg.strict_geometry）
    preprocess v1 的 _resample 轴序错误（z 被按 y 比例压缩、x 未重采样），物理坐标错，
    mm 距离不可信。strict_geometry=true 时遇到 v1/无版本号的数据集直接报错，
    避免把错误几何的 d_pred_gt 写进论文。

PTV 取值优先级：prediction.npz 里的 "ptv" 二值 mask > prob[1]>0.5 > argmax==1。
"""
import csv
import json
import os

import numpy as np
from scipy.ndimage import zoom

import dicom_io
from common import log, set_log_dir
from data_transforms import unpad_to
from preprocess import PREPROCESS_VERSION, array_zoom_factor

PTV_INDEX = 1  # roi_names 第 0 项是 PTV -> 通道 1


# --------------------------------------------------------------------------- #
# 病例定位与 mask 提取
# --------------------------------------------------------------------------- #
def _find_case_dir(cfg, case_id):
    for c in cfg.get("centers") or []:
        d = os.path.join(os.path.abspath(c["dir"]), case_id)
        if os.path.isdir(d):
            return d
    return None


def _extract_ptv(pred_npz):
    """从预测结果里取 PTV 二值 mask（推理网格，可能含 padding）。"""
    if "ptv" in pred_npz:
        return pred_npz["ptv"].astype(bool), "ptv-key"
    if "prob" in pred_npz:
        p = np.asarray(pred_npz["prob"])
        if p.ndim == 4 and p.shape[0] > PTV_INDEX:
            return (p[PTV_INDEX] > 0.5), "prob[1]>0.5"
    pred = np.asarray(pred_npz["pred"])
    return (pred == PTV_INDEX), "argmax==1"


def _extract_gt_ptv_label(lbl_path):
    """读 *_lbl.npy 的 PTV 通道（推理网格，未 padding）。"""
    if not os.path.exists(lbl_path):
        raise FileNotFoundError("缺少标注文件: %s" % lbl_path)
    lbl = np.load(lbl_path, mmap_mode="r")
    if lbl.ndim != 4 or lbl.shape[0] <= PTV_INDEX:
        raise ValueError("标注形状异常 %s（期望 (C,D,H,W)，C>%d）" % (lbl.shape, PTV_INDEX))
    return np.asarray(lbl[PTV_INDEX]).astype(bool)


def _crop_pad(mask, target_shape):
    """裁掉 SpatialPadd 在**两端居中**补的零，回到推理网格原始尺寸。

    注意：monai 的 SpatialPadd 不是"末尾补零"，而是居中补齐（前置 = diff//2）。
    早期版本按下标 0 开始裁，只要某一维小于 patch_size 就会整体偏移
    (diff//2)*spacing 毫米，d_pred_gt 随之带系统性偏差。
    """
    return unpad_to(mask, target_shape)


def _restore_to_original(mask, target_shape, infer_spacing, orig_spacing):
    """裁掉 padding 后，把推理网格 mask 缩回原网格（轴序 z,y,x）。"""
    mask = _crop_pad(mask, target_shape)
    if np.allclose(np.asarray(infer_spacing, float), np.asarray(orig_spacing, float)):
        return mask
    zf = array_zoom_factor(infer_spacing, orig_spacing)
    return zoom(mask.astype(np.float32), zf, order=0) > 0.5


# --------------------------------------------------------------------------- #
# 真值中心
# --------------------------------------------------------------------------- #
def _gt_center_label(ds_dir, cid, target_shape, infer_spacing, orig_spacing, origin):
    """标注 mask -> 质心（与预测走同一条还原链，离散化偏差一致）。"""
    m = _extract_gt_ptv_label(os.path.join(ds_dir, cid + "_lbl.npy"))
    n0 = int(m.sum())
    if n0 == 0:
        return None, 0, "label(empty)"
    m = _restore_to_original(m, target_shape, infer_spacing, orig_spacing)
    return dicom_io.centroid_from_mask(m, orig_spacing, origin), int(m.sum()), "label"


def _gt_center_dicom(case_dir):
    """回原始 RTSTRUCT 栅格化 PTV，在**原网格**上算质心（无重采样误差）。"""
    case = dicom_io.load_case(case_dir, rois=["PTV"])
    m = case["labels"].get("PTV")
    if m is None or float(m.sum()) == 0:
        return None, 0, "dicom(no PTV)"
    return (dicom_io.centroid_from_mask(m, case["spacing"], case["origin"]),
            int(m.sum()), "dicom")


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def _stat(a):
    a = np.asarray(a, dtype=float)
    return {
        "median": round(float(np.median(a)), 2),
        "iqr": [round(float(np.percentile(a, 25)), 2), round(float(np.percentile(a, 75)), 2)],
        "min": round(float(a.min()), 2),
        "max": round(float(a.max()), 2),
        "p90": round(float(np.percentile(a, 90)), 2),
        "mean_sd": [round(float(a.mean()), 2), round(float(a.std(ddof=1) if a.size > 1 else 0.0), 2)],
    }


def run(cfg):
    set_log_dir(cfg.workdir)
    pred_dir = os.path.join(cfg.workdir, "predictions")
    ds_dir = cfg.dataset_dir
    if not os.path.isdir(pred_dir):
        raise FileNotFoundError("预测结果目录不存在: %s\n请先运行 --stage predict" % pred_dir)

    # 有预测结果的病例（= 通过数据校验的外部测试集）
    ids = sorted(f[:-4] for f in os.listdir(pred_dir) if f.endswith(".npz"))
    if cfg.test_ids:
        ids = [i for i in ids if i in set(cfg.test_ids)]
    if not ids:
        raise RuntimeError("predictions 目录内没有可评估的病例: %s" % pred_dir)

    gt_source = str(cfg.get("gt_center_source", "label")).lower()
    if gt_source not in ("label", "dicom"):
        raise ValueError("gt_center_source 只能是 'label' 或 'dicom'，当前 %r" % gt_source)
    strict_geom = bool(cfg.get("strict_geometry", True))
    report_plan = bool(cfg.get("report_plan_metric", True))

    log.info("=== PTV 质心误差评估 ===")
    log.info("主指标: d_pred_gt = ||C_pred - C_GT||₂ (mm)，GT 来源=%s", gt_source)
    if report_plan:
        log.info("辅助指标: d_pred_plan / d_gt_plan（对比计划等中心，不进入主汇总）")

    rows = []
    for cid in ids:
        pred_path = os.path.join(pred_dir, cid + ".npz")
        src_path = os.path.join(ds_dir, cid + ".npz")
        if not os.path.exists(src_path):
            rows.append({"case_id": cid, "error": "missing source npz: %s" % src_path})
            log.error("%s 缺少预处理 npz，跳过", cid)
            continue
        pred = np.load(pred_path, allow_pickle=True)
        src = np.load(src_path, allow_pickle=True)

        # ---- 几何版本检查（v1 轴序错误 -> mm 距离不可信）----
        ver = int(src["preprocess_version"]) if "preprocess_version" in src else 1
        if ver < PREPROCESS_VERSION:
            msg = ("数据集几何版本 v%d < v%d（%s）：旧版 _resample 轴序错误，z/x 物理比例失真，"
                   "d_pred_gt 的 mm 值不可信。请把 overwrite 设为 true 重新运行 --stage preprocess。"
                   % (ver, PREPROCESS_VERSION, cid))
            if strict_geom:
                raise RuntimeError(msg)
            log.warning("%s", msg)

        orig_spacing = np.asarray(src["original_spacing"], dtype=np.float64)
        origin = np.asarray(src["origin"], dtype=np.float64)
        infer_spacing = np.asarray(src["spacing"], dtype=np.float64)
        # 未 pad 的推理网格尺寸。v2 版预处理 npz 只存几何（不含 image），
        # 直接用 shape 字段；旧数据集若带 image 则以其实际形状为准。
        if "image" in src:
            target_shape = tuple(np.asarray(src["image"]).shape)
        else:
            target_shape = tuple(int(v) for v in np.asarray(src["shape"]).reshape(-1))

        # ---- 预测中心 ----
        mask, how = _extract_ptv(pred)
        mask = _restore_to_original(mask, target_shape, infer_spacing, orig_spacing)
        c_pred = dicom_io.centroid_from_mask(mask, orig_spacing, origin)
        rec = {"case_id": cid, "pred_voxels": int(mask.sum()), "pred_source": how,
               "geometry_version": ver}
        # TTA 置信度：每个体素被"判为 PTV"的比例（多数投票前），取 PTV 内均值作为
        # 该例预测的稳定性代理；越接近 1 越确定，越接近 0.5 说明各次翻转分歧大。
        if "ptv_vote_fraction" in pred and "tta_flips" in pred and int(pred["tta_flips"]) > 0:
            vf = np.asarray(pred["ptv_vote_fraction"])
            vf = _restore_to_original(vf, target_shape, infer_spacing, orig_spacing)
            if mask.sum() > 0 and vf.size == mask.size:
                rec["tta_confidence"] = round(float(vf[mask].mean()), 4)
            rec["tta_flips"] = int(pred["tta_flips"])
            # 记录 ckpt 元信息，保证"评估的预测"与"权重"可追溯
            if "ckpt_epoch" in pred:
                rec["ckpt_epoch"] = int(pred["ckpt_epoch"])
            if "ckpt_val_dice" in pred:
                rec["ckpt_val_dice"] = round(float(pred["ckpt_val_dice"]), 4)
        if c_pred is None:
            rec["error"] = "empty PTV prediction"
            rows.append(rec)
            log.warning("%s 预测 PTV 为空，无法算质心", cid)
            continue
        rec["pred_center"] = [round(float(x), 2) for x in c_pred]

        # ---- 真实中心 ----
        case_dir = _find_case_dir(cfg, cid)
        if gt_source == "dicom":
            if not case_dir:
                log.warning("%s 找不到原始 DICOM 目录，GT 来源回退为 label", cid)
                c_gt, gt_n, gt_tag = _gt_center_label(ds_dir, cid, target_shape, infer_spacing,
                                                      orig_spacing, origin)
            else:
                c_gt, gt_n, gt_tag = _gt_center_dicom(case_dir)
        else:
            c_gt, gt_n, gt_tag = _gt_center_label(ds_dir, cid, target_shape, infer_spacing,
                                                  orig_spacing, origin)
        if c_gt is None:
            rec["error"] = "no valid ground-truth PTV (%s)" % gt_tag
            rec["gt_source"] = gt_tag
            rows.append(rec)
            log.warning("%s 真实 PTV 为空，无法评估", cid)
            continue
        rec["gt_center"] = [round(float(x), 2) for x in c_gt]
        rec["gt_ptv_voxels"] = int(gt_n)
        rec["gt_source"] = gt_tag

        # ---- 主指标：预测中心 vs 真实中心 ----
        e = c_pred - c_gt
        rec["d_pred_gt"] = round(float(np.linalg.norm(e)), 2)
        rec["err_x"] = round(float(e[0]), 2)
        rec["err_y"] = round(float(e[1]), 2)
        rec["err_z"] = round(float(e[2]), 2)

        # ---- 辅助指标：与计划等中心对照 ----
        if report_plan:
            iso, iso_tag = None, "none"
            if "iso" in src:
                cand = np.asarray(src["iso"], dtype=float).ravel()
                if cand.size == 3 and np.isfinite(cand).all():
                    iso, iso_tag = cand, "preprocess.npz"
            if iso is None and case_dir:
                iso, iso_tag = dicom_io.read_isocenter(case_dir)
            if iso is not None:
                rec["plan_iso"] = [round(float(x), 2) for x in iso]
                rec["iso_source"] = iso_tag
                rec["d_pred_plan"] = round(float(np.linalg.norm(c_pred - iso)), 2)
                rec["d_gt_plan"] = round(float(np.linalg.norm(c_gt - iso)), 2)

        rows.append(rec)
        log.info("%s d_pred_gt=%s mm (err x/y/z=%s/%s/%s)  GT来源=%s%s",
                 cid, rec.get("d_pred_gt"), rec.get("err_x"), rec.get("err_y"), rec.get("err_z"),
                 gt_tag, ("  参考 d_pred_plan=%s" % rec["d_pred_plan"]) if rec.get("d_pred_plan") else "")

    # ---- 汇总（主指标）----
    ok = [r for r in rows if "d_pred_gt" in r]
    summary = {
        "n_total": len(rows),
        "n_ok": len(ok),
        "metric": {
            "name": "d_pred_gt",
            "definition": "||C_pred - C_GT||_2，C 为 PTV 体素质心的患者物理坐标；"
                          "C_pred 来自预测 PTV mask，C_GT 来自医师勾画 PTV",
            "unit": "mm",
            "gt_center_source": gt_source,
            "preprocess_version": PREPROCESS_VERSION,
        },
    }
    if ok:
        d = np.array([r["d_pred_gt"] for r in ok], dtype=float)
        st = _stat(d)
        summary.update({
            "d_pred_gt_median": st["median"],
            "d_pred_gt_iqr": st["iqr"],
            "d_pred_gt_min": st["min"],
            "d_pred_gt_max": st["max"],
            "d_pred_gt_p90": st["p90"],
            "d_pred_gt_mean_sd": st["mean_sd"],
            "d_pred_gt_le3mm_pct": round(float((d <= 3).mean()) * 100, 1),
            "d_pred_gt_le5mm_pct": round(float((d <= 5).mean()) * 100, 1),
            "d_pred_gt_le10mm_pct": round(float((d <= 10).mean()) * 100, 1),
        })
        for ax, key in (("err_x", "err_x"), ("err_y", "err_y"), ("err_z", "err_z")):
            v = np.array([r[ax] for r in ok], dtype=float)
            summary[key + "_mean_sd"] = [round(float(v.mean()), 2),
                                         round(float(v.std(ddof=1) if v.size > 1 else 0.0), 2)]

        # TTA 置信度汇总（若本批预测启用了 TTA）
        conf = [r["tta_confidence"] for r in ok if r.get("tta_confidence") is not None]
        if conf:
            c = np.asarray(conf, dtype=float)
            summary["tta_confidence"] = {
                "n": int(c.size),
                "mean": round(float(c.mean()), 4),
                "median": round(float(np.median(c)), 4),
                "min": round(float(c.min()), 4),
                "note": "PTV 体素在 TTA 各次翻转中被多数判为 PTV 的平均比例，"
                        "越接近 1 预测越稳定；作为质心可靠性代理",
            }

    # ---- 汇总（辅助：计划等中心参照）----
    if report_plan:
        dp = [r["d_pred_plan"] for r in rows if r.get("d_pred_plan") is not None]
        dg = [r["d_gt_plan"] for r in rows if r.get("d_gt_plan") is not None]
        summary["plan_reference"] = {
            "note": "旧 d2 口径（预测 PTV 质心 ↔ 计划等中心）与真实 PTV 质心 ↔ 计划等中心，"
                    "仅作对照，不参与主指标统计",
            "n": len(dp),
            "d_pred_plan_median": round(float(np.median(dp)), 2) if dp else None,
            "d_gt_plan_median": round(float(np.median(dg)), 2) if dg else None,
        }

    out_csv = os.path.join(cfg.workdir, "centroid_results.csv")
    cols = ["case_id", "pred_voxels", "pred_source", "pred_center",
            "gt_ptv_voxels", "gt_center", "gt_source",
            "d_pred_gt", "err_x", "err_y", "err_z",
            "tta_confidence", "tta_flips", "ckpt_epoch", "ckpt_val_dice",
            "plan_iso", "iso_source", "d_pred_plan", "d_gt_plan",
            "geometry_version", "error"]
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v)
                        for k, v in r.items()})
    with open(os.path.join(cfg.workdir, "centroid_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log.info("质心误差汇总（主指标 d_pred_gt）: %s",
             json.dumps({k: v for k, v in summary.items() if k.startswith("d_pred_gt") or k.startswith("err_")},
                        ensure_ascii=False))
    log.info("结果 -> %s", out_csv)
    return summary
