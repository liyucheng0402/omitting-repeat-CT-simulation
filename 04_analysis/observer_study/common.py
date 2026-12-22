# -*- coding: utf-8 -*-
"""观察者间变异研究 —— 公共函数。

设计口径：
- 观察者质心 = RTSTRUCT 轮廓的面积加权质心（与 TPS 的 Center of Volume 定义一致，已点校确认）
- 模型质心   = 3 mm 各向同性网格上的体素质心（论文 Methods 口径）
- ICC 采用 ICC(2,1)：双向随机效应、绝对一致性、单评分者
"""
import os
import sys
import csv
import math
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(PROJ, "3D_unet"))

C1_DIR = os.path.join(PROJ, "data_dcm", "center1_anony10ROI")
C2_DIR = os.path.join(PROJ, "data_dcm", "center2_anony_10ROI")
CENTROID_CSV = os.path.join(PROJ, "centroids_normalized.csv")


# ---------------------------------------------------------------- 病例元数据
def load_case_table():
    """center, case -> dict(x, y, z, vol_cc, model_err3d)"""
    out = {}
    with open(CENTROID_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                out[(r["center"], r["case"])] = dict(
                    x=float(r["PTV_x_mm"]), y=float(r["PTV_y_mm"]), z=float(r["PTV_z_mm"]),
                    vol_cc=float(r["PTV_vol_cc"]),
                    model_err3d=float(r["PTV_dist3d_mm"]) if r.get("PTV_dist3d_mm") else None,
                )
            except (KeyError, ValueError):
                continue
    return out


def case_dir(center, case):
    base = C1_DIR if center.lower().startswith("center1") else C2_DIR
    return os.path.join(base, case)


# ---------------------------------------------------------------- 质心计算
def _shoelace(x, y):
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def contour_centroid(contours):
    """RTSTRUCT 轮廓 -> 面积加权质心 (x, y, z) [mm]，与 TPS CoV 定义一致。

    返回 (centroid, n_slices, volume_mm3)；无可算轮廓时返回 (None, 0, 0.0)。
    """
    zs, areas, cxy = [], [], []
    for c in contours:
        pts = np.array(c.ContourData, dtype=float).reshape(-1, 3)
        if len(pts) < 3:
            continue
        x, y = pts[:, 0], pts[:, 1]
        a = _shoelace(x, y)
        if a <= 0:
            continue
        zs.append(float(pts[:, 2].mean()))
        areas.append(a)
        cxy.append([x.mean(), y.mean()])
    if not areas:
        return None, 0, 0.0
    zs = np.array(zs)
    areas = np.array(areas)
    cxy = np.array(cxy)
    w = areas / areas.sum()
    cen = np.array([(cxy[:, 0] * w).sum(), (cxy[:, 1] * w).sum(), (zs * w).sum()])
    dz = float(np.median(np.diff(np.sort(zs)))) if len(zs) > 1 else 3.0
    vol = float(areas.sum() * abs(dz))
    return cen, len(zs), vol


def read_roi_centroid(rs_path, roi_name="PTV"):
    """从 RTSTRUCT 文件读某 ROI 的面积加权质心。"""
    import pydicom
    from dicom_io import _roi_number, _roi_contours
    rs = pydicom.dcmread(rs_path, force=True)
    num = _roi_number(rs, roi_name)
    if num is None:
        # 退一步：允许模糊匹配（如 "PTV1"、"ptv_50Gy"）
        cands = [str(r.ROIName) for r in rs.StructureSetROISequence
                 if roi_name.upper() in str(r.ROIName).upper()]
        if not cands:
            raise KeyError("ROI %r 不存在；文件内 ROI = %s"
                           % (roi_name, [str(r.ROIName) for r in rs.StructureSetROISequence]))
        num = _roi_number(rs, cands[0])
    return contour_centroid(_roi_contours(rs, num))


# ---------------------------------------------------------------- 统计
def pairwise_distances(C):
    """C: (n_obs, n_case, 3) -> 所有观察者两两组合的 3D 距离 (n_pairs*n_case,) 与分量。"""
    n_obs = C.shape[0]
    d3, comp = [], []
    for i in range(n_obs):
        for j in range(i + 1, n_obs):
            v = C[i] - C[j]                       # (n_case, 3)
            d3.append(np.linalg.norm(v, axis=1))
            comp.append(v)
    return np.concatenate(d3), np.concatenate(comp, axis=0)


def icc_2_1(X):
    """ICC(2,1)：双向随机、绝对一致、单评分者。X: (n_subjects, k_raters)。"""
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    if n < 2 or k < 2:
        return float("nan")
    grand = X.mean()
    subj = X.mean(axis=1)
    rater = X.mean(axis=0)
    SSR = k * ((subj - grand) ** 2).sum()
    SSC = n * ((rater - grand) ** 2).sum()
    SST = ((X - grand) ** 2).sum()
    SSE = SST - SSR - SSC
    MSR = SSR / (n - 1)
    MSC = SSC / (k - 1)
    MSE = SSE / ((n - 1) * (k - 1))
    denom = MSR + (k - 1) * MSE + k * (MSC - MSE) / n
    return float((MSR - MSE) / denom) if denom > 0 else float("nan")


def bland_altman(diffs):
    """输入两两差值（一维）；返回 bias、SD、LoA 上下限。"""
    d = np.asarray(diffs, dtype=float)
    bias = float(d.mean())
    sd = float(d.std(ddof=1))
    return dict(bias=bias, sd=sd, loa_low=bias - 1.96 * sd, loa_high=bias + 1.96 * sd)


def boot_ci(x, stat=np.median, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    vals = [stat(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def boot_ci_cluster(values, groups, stat=np.median, n_boot=2000, seed=0):
    """整群 bootstrap（按病例重采样）：同一病例产生的多个配对数不独立，直接对配对重采样会低估 CI。"""
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        sub = np.concatenate([values[idx[g]] for g in pick])
        out.append(stat(sub))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def describe(x):
    x = np.asarray(x, dtype=float)
    lo, hi = boot_ci(x, np.median)
    return dict(n=int(len(x)), median=float(np.median(x)),
                mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else float("nan"),
                p25=float(np.percentile(x, 25)), p75=float(np.percentile(x, 75)),
                p90=float(np.percentile(x, 90)), p95=float(np.percentile(x, 95)),
                max=float(x.max()), median_ci=(lo, hi))


def set_cjk_font():
    """matplotlib 中文字体（缺失时自动退回英文标签由调用方处理）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]:
        if any(name == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None
