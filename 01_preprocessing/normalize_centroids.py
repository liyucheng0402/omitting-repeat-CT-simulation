# -*- coding: utf-8 -*-
"""
normalize_centroids.py
================================================================================
坐标归一化：以 Body 质心为基准，产出跨中心可比的质心表
================================================================================

背景
----
中心1（GE）与中心2（Philips）的 DICOM 绝对坐标基准不同，尤其中心2 的
ImagePositionPatient 绝对 z 零点每次扫描都在漂移（-1511 ~ +56 mm）。
绝对坐标不能跨病例、跨中心直接比较。

方案
----
对每例计算 Body 质心（体素质心，物理坐标 mm），作为该例的局部基准；
然后计算每个目标结构质心相对 Body 质心的偏移向量 Δr = r_struct - r_body。
这个偏移量在解剖上是稳定、可比的，消除了扫描坐标系零点漂移。

输出
----
1. 质心表 CSV（每例一行）：绝对质心 + 相对 Body 偏移（x/y/z + 3D距离 + 各向异性）
2. 汇总统计：两中心的偏移分布对比

运行
----
    python normalize_centroids.py \
        --nifti-dir "D:/LYC/Prediction_iso/nifti_output" \
        --out "D:/LYC/Prediction_iso/centroids_normalized.csv"
"""

import os
import argparse
import glob

import numpy as np
import pandas as pd
import nibabel as nib


# 目标结构清单（与数据 10 结构一致）
STRUCTURES = [
    "PTV", "CTV", "Bladder", "Rectum", "Bag_Bowel",
    "Bone_Pelvic", "Femoral_Head_L", "Femoral_Head_R",
    "Spinal_Cord", "Body",
]


def load_centroid(mask_path):
    """读 mask，返回 (体素质心物理坐标 mm, 体积 cc, 体素数)；空 mask 返回 None。"""
    img = nib.load(mask_path)
    # 用 float32 + 惰性读取，避免每例累积 float64 大数组导致内存爆掉
    data = np.asarray(img.dataobj, dtype=np.float32)
    aff = img.affine
    # 用 nonzero 比 argwhere 快；每轴单独求均值，避免构造 (N,3) 大数组
    nz = np.nonzero(data > 0.5)
    n = len(nz[0])
    if n == 0:
        del data
        return None
    ijk = np.array([nz[0].mean(), nz[1].mean(), nz[2].mean()])
    centroid = aff[:3, :3] @ ijk + aff[:3, 3]
    voxel_vol = abs(np.linalg.det(aff[:3, :3]))
    vol_cc = n * voxel_vol / 1000.0
    del data, nz
    return centroid, vol_cc, n


def find_case_dirs(nifti_dir):
    """返回 [(center, case, rtstruct_dir)]，rtstruct_dir 含各结构 mask。"""
    out = []
    for case in sorted(os.listdir(nifti_dir)):
        # 病例目录：nifti_output/<case>/<case>/RTSTRUCT/
        inner = os.path.join(nifti_dir, case, case, "RTSTRUCT")
        if not os.path.isdir(inner):
            continue
        center = "center1" if case.startswith("ZJGYN") else "center2"
        out.append((center, case, inner))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nifti-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cases = find_case_dirs(args.nifti_dir)
    print(f"发现 {len(cases)} 例", flush=True)

    rows = []
    for i, (center, case, rt_dir) in enumerate(cases, 1):
        row = {"center": center, "case": case}

        # 1) 各结构绝对质心
        centroids = {}
        for s in STRUCTURES:
            p = os.path.join(rt_dir, f"{case}_{s}.nii.gz")
            if os.path.exists(p):
                r = load_centroid(p)
                if r is not None:
                    c, vol, n = r
                    centroids[s] = c
                    row[f"{s}_x_mm"] = c[0]
                    row[f"{s}_y_mm"] = c[1]
                    row[f"{s}_z_mm"] = c[2]
                    row[f"{s}_vol_cc"] = vol
                    row[f"{s}_n_vox"] = n
                else:
                    row[f"{s}_vol_cc"] = np.nan
            else:
                row[f"{s}_vol_cc"] = np.nan

        # 2) 以 Body 质心为基准的偏移
        if "Body" in centroids:
            b = centroids["Body"]
            row["body_x_mm"] = b[0]
            row["body_y_mm"] = b[1]
            row["body_z_mm"] = b[2]
            for s in STRUCTURES:
                if s == "Body" or s not in centroids:
                    continue
                d = centroids[s] - b
                row[f"{s}_dx_mm"] = d[0]
                row[f"{s}_dy_mm"] = d[1]
                row[f"{s}_dz_mm"] = d[2]
                # 3D 距离 + 各向异性
                row[f"{s}_dist3d_mm"] = float(np.linalg.norm(d))
                ad = np.abs(d)
                if ad.min() > 1e-6:
                    row[f"{s}_anis_idx"] = float(ad.max() / ad.min())
                else:
                    row[f"{s}_anis_idx"] = np.nan

        rows.append(row)
        if i % 20 == 0 or i == len(cases):
            print(f"  已处理 {i}/{len(cases)} 例", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")

    # 汇总统计
    print(f"\n质心表已写出：{args.out}（{len(df)} 行）")
    print("\n=== PTV 相对 Body 偏移（Δr）分布 ===")
    for c in ["center1", "center2"]:
        s = df[df.center == c]
        dz = s["PTV_dz_mm"]
        d3 = s["PTV_dist3d_mm"]
        print(f"  {c}: n={len(s)}, Δz 均值={dz.mean():.1f}±{dz.std():.1f} mm, "
              f"3D距离 中位={d3.median():.1f} mm, 范围=[{d3.min():.1f},{d3.max():.1f}]")

    print("\n=== 归一化后 z 漂移是否消除 ===")
    for c in ["center1", "center2"]:
        s = df[df.center == c]
        absz = s["PTV_z_mm"]
        relz = s["PTV_dz_mm"]
        print(f"  {c}: 绝对z std={absz.std():.1f} mm -> 相对Δz std={relz.std():.1f} mm")


if __name__ == "__main__":
    main()
