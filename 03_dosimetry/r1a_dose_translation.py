# -*- coding: utf-8 -*-
"""
R1a — 剂量栅格平移 (dose-grid translation) 最坏情况上界分析

科学问题：
  若等中心定在模型预测质心 c_pred，而靶区真实在医师质心 c_GT，
  在不重做计划（剂量网格不动）的最坏情况下，剂量学代价有多大？

方法（方向约定，2026-12 修正）：
  保持 RTDOSE 网格不动。若等中心设在预测质心 c_pred（真实质心为 c_GT），
  患者按该等中心摆位时，解剖相对固定剂量分布位移 -Delta = c_GT - c_pred。
  因此脚本将 PTV / OAR 掩膜整体平移 **-Delta** 后重算 DVH。
  官方 nnU-Net 的误差向量存于 NIfTI RAS；换算到 DICOM LPS 并取负后，
  掩膜实际平移向量为 (+err_x_RAS, +err_y_RAS, -err_z_RAS)（见 main）。

数据：
  - 队列：C2（center2_anony_10ROI，85 例）
  - 每例 5 个模型配置的质心误差向量（err_x/err_y/err_z = c_pred - c_GT，单位 mm）
  - RTDOSE 取 PLAN 总和（*Dose.dcm），非单野

输出：
  - 逐例逐模型 DVH 指标（平移前后）
  - 汇总：偏移幅值 vs ΔD95/ΔV95/ΔOAR 的回归曲线数据
"""
import os, glob, csv, json, sys, re
import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError
from matplotlib.path import Path

# ---------------------------------------------------------------- 配置
DATA = r"D:\LYC\Prediction_iso\data_dcm\center2_anony_10ROI"
# 只跑性能最优模型（官方 nnU-Net）；其余 4 个配置暂不跑
CENTROID_FILES = {
    "nnUNet(official)": r"D:\LYC\Prediction_iso\_official_nnunet\eval_official.csv",
}
OUT = r"D:\work\output\rpt_paper_材料与方法结果\stage3\r1a"

# DVH 指标
PTV_METRICS = ["D95", "D98", "D99", "D2", "Dmean", "Dmin", "Dmax", "V95"]
OAR_METRICS = {
    "Spinal Cord":      ["D0.1cc", "Dmax"],
    "Bladder":          ["V40", "V45", "Dmean"],
    "Rectum":           ["V40", "V45", "Dmean"],
    "Bag_Bowel":        ["V45", "Dmean"],
    "Femoral Head L":   ["Dmax"],
    "Femoral Head R":   ["Dmax"],
    "Bone_Pelvic":      ["V45", "Dmean"],
}

# ---------------------------------------------------------------- 工具函数
def read_modality(case_dir, modality):
    """按 Modality 找文件；center2 用 *Sets.dcm(RTSTRUCT)/*Dose.dcm/*VMAT.dcm"""
    for f in sorted(os.listdir(case_dir)):
        p = os.path.join(case_dir, f)
        if not os.path.isfile(p):
            continue
        try:
            ds = pydicom.dcmread(p, stop_before_pixels=True, force=True)
        except Exception:
            continue
        if getattr(ds, "Modality", None) == modality:
            return ds
    return None

def read_dose(case_dir):
    """读 RTDOSE（不 stop_before_pixels，需完整像素）；优先 PLAN 总和"""
    plan_file = beam_file = None
    for f in sorted(os.listdir(case_dir)):
        p = os.path.join(case_dir, f)
        if not os.path.isfile(p):
            continue
        try:
            ds = pydicom.dcmread(p, stop_before_pixels=True, force=True)
        except Exception:
            continue
        if getattr(ds, "Modality", None) != "RTDOSE":
            continue
        if getattr(ds, "DoseSummationType", None) == "PLAN":
            plan_file = p
        else:
            beam_file = p
    target = plan_file or beam_file
    if target is None:
        return None
    return pydicom.dcmread(target)

def read_prescription(case_dir):
    """从 RTPLAN 读处方剂量(Gy)；取 DoseReferenceSequence 中第一个 SITE/TARGET 的 TargetPrescriptionDose"""
    ds = read_modality(case_dir, "RTPLAN")
    if ds is None:
        return None
    for r in getattr(ds, "DoseReferenceSequence", []) or []:
        d = getattr(r, "TargetPrescriptionDose", None)
        if d is not None:
            try:
                return float(d)
            except (TypeError, ValueError):
                continue
    # 兜底：FractionGroupSequence 的 BeamDose 和
    try:
        fg = ds.FractionGroupSequence[0]
        return float(fg.NumberOfFractionsPlanned) * float(fg.ReferencedBeamSequence[0].BeamDose)
    except Exception:
        return None

def load_dose_grid(ds_dose):
    """返回 (dose数组Gy, origin, spacing, frame_z_offsets)"""
    arr = ds_dose.pixel_array.astype(np.float32) * float(ds_dose.DoseGridScaling)
    if arr.ndim == 2:
        arr = arr[np.newaxis]
    origin = np.array([float(v) for v in ds_dose.ImagePositionPatient], dtype=np.float64)
    spacing = np.array([float(ds_dose.PixelSpacing[0]), float(ds_dose.PixelSpacing[1])],
                       dtype=np.float64)
    offs = np.array([float(v) for v in ds_dose.GridFrameOffsetVector], dtype=np.float64)
    return arr, origin, spacing, offs

def roi_numbers(rs):
    return {int(r.ROINumber): r.ROIName for r in rs.StructureSetROISequence}

def rasterize(rs, roi_nums, origin, spacing, offs, shape):
    """把指定 ROI 的多边形栅格化到剂量网格 (z,y,x) 布尔掩膜，返回 dict name->mask"""
    names = roi_numbers(rs)
    zs = origin[2] + offs
    masks = {}
    for n in roi_nums:
        masks[n] = np.zeros(shape, dtype=bool)
    # 预计算每层网格坐标（列=x, 行=y）
    nz, ny, nx = shape
    # 对每个 contour 层处理
    for rc in rs.ROIContourSequence:
        num = int(rc.ReferencedROINumber)
        if num not in roi_nums:
            continue
        for c in (getattr(rc, "ContourSequence", None) or []):
            pts = np.array(c.ContourData, dtype=np.float64).reshape(-1, 3)
            if len(pts) < 3:
                continue
            z = pts[0, 2]
            zi = int(np.argmin(np.abs(zs - z)))
            if abs(zs[zi] - z) > 1.5:
                continue
            col = (pts[:, 0] - origin[0]) / spacing[0]
            row = (pts[:, 1] - origin[1]) / spacing[1]
            rr, cc = np.mgrid[0:ny, 0:nx]
            inside = Path(np.c_[col, row]).contains_points(
                np.c_[cc.ravel(), rr.ravel()]).reshape(ny, nx)
            masks[num][zi] |= inside
    return {names.get(n, str(n)): masks[n] for n in roi_nums}

def shift_mask(mask, delta_mm, spacing, offs):
    """按体素坐标平移 mask；delta_mm 为 [x,y,z]（mm）"""
    dx = delta_mm[0] / spacing[0]
    dy = delta_mm[1] / spacing[1]
    # z 向：offs 相邻差（层距）
    dz_spacing = np.median(np.diff(offs))
    dz = delta_mm[2] / dz_spacing
    from scipy.ndimage import shift
    # mask 形状 (z,y,x)；shift 顺序 (z,y,x)
    return shift(mask.astype(np.float32), shift=(dz, dy, dx), order=0, mode="constant", cval=0) > 0.5

def dvh_metrics(dose, mask, is_ptv, rx_dose=None):
    """mask: 布尔 (z,y,x)；返回指标 dict。rx_dose 为处方剂量(Gy)，用于 V95"""
    if mask.sum() < 20:
        return {k: np.nan for k in (PTV_METRICS if is_ptv else [])}
    v = np.sort(dose[mask])
    if is_ptv:
        vol = len(v)
        def dv(n): return v[min(vol - 1, int(round(n / 100.0 * vol)))]
        # V95 = 接受 >= 95% 处方剂量的体积占比（ICRU 口径，不是相对 Dmax）
        if rx_dose and rx_dose > 0:
            v95_frac = (v >= 0.95 * rx_dose).mean() * 100
        else:
            v95_frac = np.nan
        return {
            "D95": np.percentile(v, 5), "D98": np.percentile(v, 2),
            "D99": np.percentile(v, 1), "D2": np.percentile(v, 98),
            "Dmean": v.mean(), "Dmin": v.min(), "Dmax": v.max(),
            "V95": v95_frac,
        }
    return {}

def oar_metrics(dose, mask, name):
    if mask.sum() < 20:
        return {}
    v = np.sort(dose[mask]); vol = len(v)
    out = {}
    if "Dmax" in OAR_METRICS[name]:
        out["Dmax"] = v[-1]
    if "D0.1cc" in OAR_METRICS[name]:
        # 0.1 cc ≈ 0.1e3 mm3 / (3*3*3=27 mm3) ≈ 3.7 voxels
        k = max(1, int(round(0.1 * 1000 / 27)))
        out["D0.1cc"] = v[-k]
    if "Dmean" in OAR_METRICS[name]:
        out["Dmean"] = v.mean()
    for th in ("V40", "V45"):
        if th in OAR_METRICS[name]:
            out[th] = (v >= float(th[1:])).mean() * 100
    return out

# ---------------------------------------------------------------- 读取质心误差向量
def load_delta_map(csv_path):
    """返回 {case_id: (err_x, err_y, err_z)} 单位 mm；官方 csv 列名不同"""
    m = {}
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        for r in rd:
            cid = r.get("case_id") or r.get("case_id")
            if not cid:
                continue
            try:
                ex = float(r["err_x"]); ey = float(r["err_y"]); ez = float(r["err_z"])
            except (KeyError, ValueError):
                continue
            m[cid.strip()] = (ex, ey, ez)
    return m

# ---------------------------------------------------------------- 主流程
def main():
    os.makedirs(OUT, exist_ok=True)
    cases = sorted([d for d in os.listdir(DATA) if os.path.isdir(os.path.join(DATA, d))])

    # 逐模型逐例结果
    all_rows = []  # 汇总长表
    for model, cf in CENTROID_FILES.items():
        deltas = load_delta_map(cf)
        print(f"\n===== {model}: 有质心数据的病例 {len(deltas)}")
        model_rows = []
        for cid in cases:
            if cid not in deltas:
                continue
            ex, ey, ez = deltas[cid]
            # err_* are NIfTI RAS (official nnU-Net). DICOM LPS delta = (-ex, -ey, +ez);
            # anatomy shift relative to the fixed dose grid is -delta_LPS = (+ex, +ey, -ez).
            delta_lps = np.array([-ex, -ey, ez], dtype=np.float64)
            delta = -delta_lps  # anatomy displacement applied to masks (RAS: +ex, +ey, -ez)
            mag = float(np.linalg.norm(delta))
            cd = os.path.join(DATA, cid)

            ds_dose = read_dose(cd)
            ds_rs = read_modality(cd, "RTSTRUCT")
            if ds_dose is None or ds_rs is None:
                continue
            # 取 PLAN 总和剂量（SummationType==PLAN）
            dose, origin, spacing, offs = load_dose_grid(ds_dose)
            shape = dose.shape
            rx_dose = read_prescription(cd)

            nums = roi_numbers(ds_rs)  # {number: name}
            # PTV：编号 -> 名字
            ptv_num = [num for num, name in nums.items()
                       if name.upper() == "PTV" or ("PTV" in name.upper() and "CTV" not in name.upper())]
            if not ptv_num:
                continue
            ptv_num = ptv_num[0]
            ptv_name = nums[ptv_num]
            # OAR：名字 -> 编号
            oar_num = {name: num for num, name in nums.items() if name in OAR_METRICS}

            # 栅格化（原位置）；rasterize 返回 {name: mask}
            all_roi = [ptv_num] + list(oar_num.values())
            masks = rasterize(ds_rs, all_roi, origin, spacing, offs, shape)
            ptv_mask = masks[ptv_name]
            if ptv_mask.sum() < 20:
                continue

            # 原位置 DVH
            base_ptv = dvh_metrics(dose, ptv_mask, True, rx_dose)
            base_oar = {nm: oar_metrics(dose, masks[nm], nm) for nm in oar_num}

            # 平移后 DVH
            row = {
                "case_id": cid, "model": model,
                "err_x": ex, "err_y": ey, "err_z": ez, "mag": mag,
                "rx_dose": rx_dose,
            }
            for k, v in base_ptv.items():
                row[f"base_{k}"] = v
            # 平移 PTV
            ptv_sh = shift_mask(ptv_mask, delta, spacing, offs)
            sh_ptv = dvh_metrics(dose, ptv_sh, True, rx_dose)
            for k, v in sh_ptv.items():
                row[f"shift_{k}"] = v
                row[f"d_{k}"] = (v - base_ptv.get(k, np.nan)) if k in base_ptv else np.nan
            # 平移 OAR
            for nm in oar_num:
                m_sh = shift_mask(masks[nm], delta, spacing, offs)
                o_sh = oar_metrics(dose, m_sh, nm)
                o_b = base_oar[nm]
                for k in o_b:
                    row[f"{nm}_{k}"] = o_sh.get(k, np.nan)
                    row[f"{nm}_d{k}"] = (o_sh.get(k, np.nan) - o_b[k]) if k in o_sh else np.nan
            model_rows.append(row)

        # 写该模型 CSV
        fp = os.path.join(OUT, f"r1a_{model.replace('(','').replace(')','').replace(' ','_')}.csv")
        with open(fp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted(model_rows[0].keys()) if model_rows else [])
            w.writeheader(); w.writerows(model_rows)
        all_rows.extend(model_rows)
        print(f"  完成 {len(model_rows)} 例 -> {fp}")

    # 汇总 CSV
    if all_rows:
        fp = os.path.join(OUT, "r1a_all.csv")
        with open(fp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted(all_rows[0].keys()))
            w.writeheader(); w.writerows(all_rows)
        print(f"\n汇总 -> {fp}")

    # 打印关键摘要（按模型）
    print("\n" + "=" * 78)
    print("平移前后 PTV D95 变化（shift - base，单位 Gy；负值=剂量变差）")
    for model in CENTROID_FILES:
        rows = [r for r in all_rows if r["model"] == model]
        if not rows:
            continue
        d = np.array([r["d_D95"] for r in rows if not np.isnan(r.get("d_D95", np.nan))])
        d95_base = np.array([r["base_D95"] for r in rows if not np.isnan(r.get("base_D95", np.nan))])
        mag = np.array([r["mag"] for r in rows])
        print(f"\n{model}: n={len(d)}")
        print(f"  base D95  mean={np.nanmean(d95_base):.2f} Gy")
        print(f"  ΔD95      mean={np.nanmean(d):+.3f}  median={np.nanmedian(d):+.3f}  "
              f"P5={np.nanpercentile(d,5):+.3f}  P95={np.nanpercentile(d,95):+.3f}  "
              f"min={np.nanmin(d):+.3f}  max={np.nanmax(d):+.3f} Gy")
        # 按偏移幅值分层
        for lo, hi in [(0, 3), (3, 5), (5, 99)]:
            sel = d[(mag >= lo) & (mag < hi)]
            if len(sel):
                print(f"    |Δ| in [{lo},{hi})mm: n={len(sel)}  ΔD95 mean={np.nanmean(sel):+.3f} Gy")

if __name__ == "__main__":
    main()
