# -*- coding: utf-8 -*-
"""
batch_convert_and_centroid.py
================================================================================
批量 DICOM -> NIfTI 转换 + PTV 质心（等中心）提取
================================================================================

功能
----
1. 遍历两个中心（center1_anony10ROI / center2_anony_10ROI）的全部病例。
2. 逐例调用 01_dicom_rt_to_nifti.py 完成 CT / RTSTRUCT / RTDOSE / RTPLAN 转换。
3. 从 PTV mask 直接计算体素质心（作为治疗等中心候选），同时计算体积与
   三轴 extent（沿 R/L、A/P、S/I）。
4. 汇总每例结果到一张全量质控 CSV：病例、中心、ROI 状态、PTV 质心
   （物理坐标 mm）、体积 cc、三轴范围、转换耗时等。

关键约定
--------
* 等中心 = PTV 体素质心（物理坐标），**不读 RTPLAN 的 IsocenterPosition**。
* 中心2 的 Bm1.dcm 是 BEAM 型单射野剂量（中间产物），本脚本在剂量统计中
  排除它，只保留 PLAN 型（DoseSummationType=PLAN）的叠加剂量。
* 质心使用与转换脚本一致的 LPS 物理坐标；需要 RAS 时做 (x,y)->(-x,-y) 翻转。

运行方式
--------
    python batch_convert_and_centroid.py \
        --data-dir "D:/LYC/Prediction_iso/data_dcm" \
        --out-dir "D:/LYC/Prediction_iso/nifti_output" \
        --converter "D:/LYC/01_dicom_rt_to_nifti.py" \
        [--cases "ZJGYN_0001,ZJGYN_0002,GYN_0001"] \
        [--limit 20] \
        [--skip-existing]

依赖：pydicom numpy nibabel pandas（环境已具备）
"""

import os
import sys
import json
import time
import argparse
import subprocess
import glob
import traceback

import numpy as np
import pandas as pd
import nibabel as nib


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def get_python():
    """返回当前解释器，用于 subprocess 调用转换脚本。"""
    return sys.executable


def find_cases(data_dir):
    """扫描两中心目录，返回 [(center_name, case_id, case_dir), ...]。"""
    centers = [
        ("center1", os.path.join(data_dir, "center1_anony10ROI")),
        ("center2", os.path.join(data_dir, "center2_anony_10ROI")),
    ]
    out = []
    for cname, cdir in centers:
        if not os.path.isdir(cdir):
            print(f"[warn] 中心目录不存在: {cdir}")
            continue
        for case in sorted(os.listdir(cdir)):
            cpath = os.path.join(cdir, case)
            if os.path.isdir(cpath):
                out.append((cname, case, cpath))
    return out


def compute_ptv_centroid(mask_path):
    """
    从 PTV mask 计算体素质心（物理坐标 mm）、体积 cc、三轴 extent mm。
    返回 dict；mask 不存在或为空则返回 None。
    """
    if not os.path.exists(mask_path):
        return None
    img = nib.load(mask_path)
    data = img.get_fdata()
    aff = img.affine
    n_vox = int((data > 0.5).sum())
    if n_vox == 0:
        return None

    idx = np.argwhere(data > 0.5)              # (row, col, slice) = (j, i, k)
    voxel_centroid = idx.mean(axis=0)

    # 体素质心 -> 物理坐标（LPS）
    phys = aff @ np.array([*voxel_centroid, 1.0])
    centroid_lps = phys[:3]

    # 体素尺寸（取仿射三列欧氏长度，处理旋转/翻转）
    spacing = np.sqrt((aff[:3, :3] ** 2).sum(axis=0))

    # 体积 cc（体素体积 = |det(aff[:3,:3])|）
    voxel_volume_mm3 = abs(np.linalg.det(aff[:3, :3]))
    volume_cc = n_vox * voxel_volume_mm3 / 1000.0

    # 三轴 extent（物理坐标下沿每个体素轴的范围）
    phys_all = (aff @ np.hstack([idx, np.ones((len(idx), 1))]).T).T[:, :3]
    extent = {
        "extent_axis0_mm": float(np.ptp(phys_all[:, 0])),
        "extent_axis1_mm": float(np.ptp(phys_all[:, 1])),
        "extent_axis2_mm": float(np.ptp(phys_all[:, 2])),
    }

    return {
        "n_vox": n_vox,
        "centroid_x_mm": float(centroid_lps[0]),
        "centroid_y_mm": float(centroid_lps[1]),
        "centroid_z_mm": float(centroid_lps[2]),
        "volume_cc": float(volume_cc),
        "spacing": tuple(round(float(s), 4) for s in spacing),
        **extent,
    }


def read_report_json(report_dir):
    """读取转换报告 JSON，提取 ROI 状态与剂量信息。"""
    rp = os.path.join(report_dir, "conversion_report.json")
    if not os.path.exists(rp):
        return None
    with open(rp, encoding="utf-8") as f:
        return json.load(f)


def run_one(case, case_dir, out_dir, converter, overwrite, no_figures):
    """
    对单例运行转换脚本。返回 (status, elapsed_s, report_json)。
    """
    case_out = os.path.join(out_dir, case)
    # 若已完成且不覆盖，直接复用已有报告
    if not overwrite and os.path.exists(os.path.join(case_out, "reports", "conversion_report.json")):
        rep = read_report_json(os.path.join(case_out, "reports"))
        return "skipped", 0.0, rep

    t0 = time.time()
    cmd = [
        get_python(), converter,
        "--input", case_dir,
        "--output", case_out,
        "--log-level", "WARNING",
    ]
    if overwrite:
        cmd.append("--overwrite")
    if no_figures:
        cmd.append("--no-figures")

    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        elapsed = time.time() - t0
        rep = read_report_json(os.path.join(case_out, "reports"))
        if r.returncode != 0 or rep is None:
            return "error", elapsed, None
        return "ok", elapsed, rep
    except subprocess.TimeoutExpired:
        return "timeout", time.time() - t0, None
    except Exception as e:
        print(f"[error] {case}: {e}")
        return "error", time.time() - t0, None


def summarize_study(rep):
    """从报告 JSON 提取本研究的 ROI 状态与剂量统计。"""
    s = rep.get("summary", {})
    roi_ok = s.get("n_roi_ok", 0)
    roi_err = s.get("n_roi_error", 0)
    roi_empty = s.get("n_roi_empty", 0)
    roi_total = s.get("n_roi_total", 0)

    # 剂量：区分 PLAN / BEAM
    n_dose_plan = 0
    n_dose_beam = 0
    for study in rep.get("studies", []):
        for d in study.get("rtdose", []):
            summ = str(d.get("dose_summation", "")).upper()
            if summ == "BEAM":
                n_dose_beam += 1
            else:
                n_dose_plan += 1
    return {
        "roi_total": roi_total,
        "roi_ok": roi_ok,
        "roi_err": roi_err,
        "roi_empty": roi_empty,
        "n_dose_plan": n_dose_plan,
        "n_dose_beam": n_dose_beam,
    }


def main():
    ap = argparse.ArgumentParser(description="批量 DICOM 转换 + PTV 质心提取")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--converter", required=True)
    ap.add_argument("--cases", default="", help="逗号分隔的病例白名单（可选）")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 例（0=全部）")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    cases = find_cases(args.data_dir)
    if args.cases:
        white = set(x.strip() for x in args.cases.split(",") if x.strip())
        cases = [c for c in cases if c[1] in white]
    if args.limit > 0:
        cases = cases[: args.limit]

    print(f"共 {len(cases)} 例待处理")

    rows = []
    n_ok = n_err = n_skip = 0
    t_start = time.time()

    for i, (center, case, cdir) in enumerate(cases, 1):
        status, elapsed, rep = run_one(
            case, cdir, args.out_dir, args.converter,
            overwrite=args.overwrite, no_figures=args.no_figures,
        )
        row = {
            "center": center,
            "case": case,
            "status": status,
            "elapsed_s": round(elapsed, 1),
        }

        if status == "ok" or status == "skipped":
            summ = summarize_study(rep)
            row.update(summ)
            # PTV 质心
            ptv_path = os.path.join(
                args.out_dir, case, case, "RTSTRUCT", f"{case}_PTV.nii.gz"
            )
            c = compute_ptv_centroid(ptv_path)
            if c is not None:
                row.update({
                    "ptv_n_vox": c["n_vox"],
                    "ptv_centroid_x_mm": c["centroid_x_mm"],
                    "ptv_centroid_y_mm": c["centroid_y_mm"],
                    "ptv_centroid_z_mm": c["centroid_z_mm"],
                    "ptv_volume_cc": c["volume_cc"],
                    "ptv_spacing": c["spacing"],
                    "ptv_extent_x_mm": c["extent_axis0_mm"],
                    "ptv_extent_y_mm": c["extent_axis1_mm"],
                    "ptv_extent_z_mm": c["extent_axis2_mm"],
                })
            else:
                row["ptv_volume_cc"] = None
            if status == "ok":
                n_ok += 1
            else:
                n_skip += 1
        else:
            n_err += 1

        rows.append(row)
        print(f"[{i}/{len(cases)}] {center}/{case} -> {status} "
              f"({elapsed:.1f}s) PTV_vol={row.get('ptv_volume_cc')}")

    # 汇总写 CSV
    df = pd.DataFrame(rows)
    csv_path = os.path.join(args.out_dir, "batch_summary.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    total_t = time.time() - t_start
    print("\n" + "=" * 60)
    print(f"完成：共 {len(cases)} 例 | 成功 {n_ok} | 跳过 {n_skip} | 失败 {n_err}")
    print(f"总耗时 {total_t:.1f}s")
    print(f"汇总表：{csv_path}")
    if n_err:
        print("失败病例：")
        for r in rows:
            if r["status"] not in ("ok", "skipped"):
                print("  ", r["center"], r["case"], r["status"])


if __name__ == "__main__":
    main()
