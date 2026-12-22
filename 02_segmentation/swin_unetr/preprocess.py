# -*- coding: utf-8 -*-
"""
预处理：原始 DICOM -> 统一 npz 数据集。

对每个病例：
  * 读 CT 体素 + 全部结构 label（用自实现栅格化，兼容 Explicit/Implicit VR 异常）
  * 重采样到统一体素间距（cfg.target_spacing，默认 [3,3,3] mm）
  * 把 CT 体素 HU 值裁剪到 [cfg.window_min, cfg.window_max] 并归一到 [0,1]
  * 保存为 workdir/dataset/{case_id}.npz：
        image  : (1,D,H,W) float32，已在 [0,1]
        label  : (C,D,H,W) uint8  one-hot（第 0 通道为背景）
        spacing: 原始物理间距（供质心换算回物理坐标）
        origin : 原始原点
  * 汇总 case_id、所属中心、是否有 PTV 标签到 manifest.csv
"""
import csv
import json
import os

import numpy as np
from scipy.ndimage import zoom

import dicom_io
from common import log, set_log_dir


PREPROCESS_VERSION = 2
"""数据集几何版本。v2 修正了 _resample 的轴序 bug；v1（无该字段）的 z/x 比例是错的，
质心与 mm 距离不可信，必须重新 preprocess。"""


def array_zoom_factor(old_spacing, new_spacing):
    """由 spacing -> 数组各轴的缩放因子。

    spacing 的约定是 [sy, sx, sz]（PixelSpacing[0]=行/y, PixelSpacing[1]=列/x, 层距=z），
    而数组轴序是 (D, H, W) = (z, y, x)。必须换序成 [sz, sy, sx] 后再逐轴相除，
    否则会拿 y 的比例去缩放 z、且 x 完全不重采样（v1 的实际错误：164×512×512@
    [0.834,0.834,3.0] 被压成 46×142×512，z 被压 3.56 倍、x 物理尺寸放大 3.56 倍）。
    """
    old = np.asarray(old_spacing, dtype=np.float64)[[2, 0, 1]]
    new = np.asarray(new_spacing, dtype=np.float64)[[2, 0, 1]]
    return old / new


def _resample(arr, old_spacing, new_spacing, order):
    """按体素间距重采样（物理尺寸保持不变）。arr 可为 (D,H,W) 或 (C,D,H,W)。"""
    if np.allclose(np.asarray(old_spacing, float), np.asarray(new_spacing, float)):
        return arr
    zoom_f = array_zoom_factor(old_spacing, new_spacing)
    if arr.ndim == 4:
        # (C,D,H,W)：逐通道
        out = []
        for c in range(arr.shape[0]):
            out.append(zoom(arr[c], zoom_f, order=order))
        return np.stack(out, axis=0)
    return zoom(arr, zoom_f, order=order)


def _normalize(image, win_min, win_max):
    img = np.clip(image, win_min, win_max)
    img = (img - win_min) / max(1e-6, (win_max - win_min))
    return img.astype(np.float32)


def _process_case(case_dir, case_id, center, cfg):
    rois = list(cfg.roi_names)
    case = dicom_io.load_case(case_dir, rois=rois)

    img = case["image"]                       # (D,H,W) HU
    spacing = case["spacing"].astype(np.float64)
    old_spacing = spacing.copy()

    # 统一间距重采样
    tgt = np.array(cfg.target_spacing, dtype=np.float64)
    img_r = _resample(img, old_spacing, tgt, order=1)
    img_r = _normalize(img_r, cfg.window_min, cfg.window_max)
    # img_r 保持 (D,H,W)，不在此加通道维

    # 标签：one-hot，第 0 通道背景
    C = len(rois) + 1
    D, H, W = img_r.shape
    label = np.zeros((C, D, H, W), dtype=np.uint8)
    present = {}
    for i, name in enumerate(rois, start=1):
        if name not in case["labels"]:
            continue
        m = case["labels"][name]              # 原始网格 bool
        m_r = _resample(m.astype(np.uint8), old_spacing, tgt, order=0) > 0.5
        label[i][m_r] = 1
        present[name] = int(m_r.sum())
    # 背景通道 = 非任何结构
    fg = (label[1:].sum(axis=0) > 0)
    label[0] = (~fg).astype(np.uint8)

    # 分开保存 image 与 label：MONAI LoadImaged 对同一文件的多 key 会做通道拼接，
    # 因此训练读取走 *_img.npy / *_lbl.npy。.npz 保留几何元信息（原始 spacing/origin、
    # 计划等中心），供 centroid 阶段把预测 mask 换算回患者物理坐标。
    iso_arr = (np.asarray(case["iso"], dtype=np.float64)
               if case.get("iso") is not None else np.full(3, np.nan))
    np.savez_compressed(
        os.path.join(cfg.dataset_dir, case_id + ".npz"),
        image=img_r, label=label,
        spacing=tgt, origin=case["origin"],
        original_spacing=old_spacing,
        iso=iso_arr,
        preprocess_version=np.int32(PREPROCESS_VERSION),
    )
    np.save(os.path.join(cfg.dataset_dir, case_id + "_img.npy"), img_r)
    np.save(os.path.join(cfg.dataset_dir, case_id + "_lbl.npy"), label)
    return {
        "case_id": case_id, "center": center,
        "ptv_present": "PTV" in case["labels"],
        "voxel_count": {k: int(v) for k, v in present.items()},
        "iso": case["iso"].tolist() if case["iso"] is not None else None,
    }


def dataset_geometry_version(cfg):
    """读数据集里任一 npz 的 preprocess_version（无该字段视为 v1）。"""
    ds = cfg.dataset_dir
    try:
        for f in sorted(os.listdir(ds)):
            if f.endswith(".npz"):
                with np.load(os.path.join(ds, f), allow_pickle=True) as z:
                    return int(z["preprocess_version"]) if "preprocess_version" in z else 1
    except Exception:
        pass
    return 1


def run(cfg):
    set_log_dir(cfg.workdir)
    os.makedirs(cfg.dataset_dir, exist_ok=True)
    manifest = []

    centers = cfg.centers  # list of {name, dir}
    # 可选：只预处理指定病例（冒烟测试/断点续跑）。留空则处理整个中心目录。
    wanted = set(cfg.get("preprocess_cases") or [])
    for c in centers:
        base = os.path.abspath(c["dir"])
        if not os.path.isdir(base):
            log.warning("center dir missing, skip: %s", base)
            continue
        ids = sorted(os.listdir(base))
        if wanted:
            ids = [i for i in ids if i in wanted]
        for cid in ids:
            case_dir = os.path.join(base, cid)
            if not os.path.isdir(case_dir):
                continue
            out_path = os.path.join(cfg.dataset_dir, cid + ".npz")
            if os.path.exists(out_path) and not cfg.overwrite:
                log.info("skip existing %s", cid)
                continue
            try:
                rec = _process_case(case_dir, cid, c["name"], cfg)
                manifest.append(rec)
                log.info("%s OK ptv=%s vox=%s", cid, rec["ptv_present"], rec["voxel_count"].get("PTV"))
            except Exception as e:
                log.error("%s FAILED: %s", cid, e)
                manifest.append({"case_id": cid, "center": c["name"], "error": str(e)})

    with open(os.path.join(cfg.workdir, "manifest.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "center", "ptv_present", "voxel_count", "iso", "error"])
        w.writeheader()
        for r in manifest:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
                        for k, v in r.items()})
    ok = [r for r in manifest if "error" not in r]
    log.info("preprocess done: %d ok / %d total", len(ok), len(manifest))
