# -*- coding: utf-8 -*-
"""
check_iso_vs_centroid.py — 计划等中心与医师 PTV 质心的一致性核验

目的
----
论文一用「PTV 体素质心」作为等中心代理。本脚本在**原始 DICOM 网格**上
（不重采样、不依赖 centroids_normalized.csv）直接由 RTSTRUCT 轮廓栅格化出
PTV mask，算体素质心，与 RTPLAN 的 IsocenterPosition 比对，量化代理的偏差。

输出
----
  iso_vs_centroid.csv   逐例：iso / centroid / Δx,Δy,Δz / |Δ|
  控制台汇总            每中心 |Δ| 与分轴的中位、IQR、P90、最大值

用法
----
  python check_iso_vs_centroid.py                     # 两个中心全队列
  python check_iso_vs_centroid.py --limit 20          # 每中心只跑 20 例（快）
  python check_iso_vs_centroid.py --centers C2        # 只跑 C2

注意
----
  * 坐标口径：全部为 DICOM LPS（mm）。若与 NIfTI(RAS) 结果比对，x/y 需取反。
  * 质心定义：体素质心 C = (1/N)·Σ x_i，与论文 Methods 一致。
  * 若某例 Δz 异常大（>50 mm），先确认该例 RTSTRUCT 里是否有多套 PTV 轮廓。
"""
import os
import sys
import csv
import argparse

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "3D_unet"))
from dicom_io import load_case  # noqa: E402

CENTERS = {
    "C1": r"D:\LYC\Prediction_iso\data_dcm\center1_anony10ROI",
    "C2": r"D:\LYC\Prediction_iso\data_dcm\center2_anony_10ROI",
}


def physical_centroid(mask, origin, spacing):
    """体素质心 → DICOM LPS 物理坐标 (mm)。spacing = [sy, sx, sz]。"""
    idx = np.argwhere(mask)
    if idx.size == 0:
        return None
    sy, sx, sz = spacing
    x = origin[0] + idx[:, 2].mean() * sx
    y = origin[1] + idx[:, 1].mean() * sy
    z = origin[2] + idx[:, 0].mean() * sz
    return np.array([x, y, z], dtype=np.float64)


def run(center_keys, limit, roi):
    rows = []
    for key in center_keys:
        root = CENTERS[key]
        if not os.path.isdir(root):
            print(f"[WARN] 目录不存在，跳过 {key}: {root}")
            continue
        cases = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        if limit:
            cases = cases[:limit]
        print(f"== {key}  {root}  待处理 {len(cases)} 例")
        for c in cases:
            try:
                d = load_case(os.path.join(root, c), rois=[roi])
            except Exception as e:                                   # noqa: BLE001
                print(f"   [skip] {c}: {e}")
                continue
            lab = d["labels"].get(roi)
            if lab is None or d["iso"] is None:
                print(f"   [skip] {c}: 缺 {roi} 或 RTPLAN")
                continue
            cen = physical_centroid(lab, d["origin"], d["spacing"])
            if cen is None:
                print(f"   [skip] {c}: 空 mask")
                continue
            iso = np.asarray(d["iso"], dtype=np.float64)
            dx, dy, dz = iso - cen
            rows.append(dict(center=key, case=c, nvox=int(lab.sum()),
                             iso_x=iso[0], iso_y=iso[1], iso_z=iso[2],
                             cen_x=cen[0], cen_y=cen[1], cen_z=cen[2],
                             dx=dx, dy=dy, dz=dz, dist=float(np.linalg.norm([dx, dy, dz]))))

    if not rows:
        print("[ERROR] 无可用样本")
        return 1

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "iso_vs_centroid.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

    print("\n" + "-" * 78)
    print(f"{'中心':<5}{'n':>4}{'|Δ|中位':>10}{'IQR':>18}{'P90':>9}{'max':>9}"
          f"{'Δx中位(SD)':>14}{'Δy中位(SD)':>14}{'Δz中位(SD)':>16}")
    print("-" * 78)
    for key in center_keys:
        sub = [r for r in rows if r["center"] == key]
        if not sub:
            continue
        dist = np.array([r["dist"] for r in sub])
        A = np.array([[r["dx"], r["dy"], r["dz"]] for r in sub])
        med = [float(np.median(A[:, i])) for i in range(3)]
        sd = [float(A[:, i].std(ddof=1)) if len(A) > 1 else 0.0 for i in range(3)]
        print(f"{key:<5}{len(sub):>4}{np.median(dist):>10.2f}"
              f"{f'{np.percentile(dist,25):.1f}-{np.percentile(dist,75):.1f}':>18}"
              f"{np.percentile(dist,90):>9.2f}{dist.max():>9.2f}"
              f"{f'{med[0]:.1f}({sd[0]:.1f})':>14}{f'{med[1]:.1f}({sd[1]:.1f})':>14}"
              f"{f'{med[2]:.1f}({sd[2]:.1f})':>16}")
    print("-" * 78)
    print(f"逐例结果 → {out}")

    allz = np.array([r["dz"] for r in rows])
    print(f"\n全部 {len(rows)} 例：Δz 中位 {np.median(allz):.2f} mm，SD {allz.std(ddof=1):.2f} mm，"
          f"范围 {allz.min():.2f} ~ {allz.max():.2f} mm")
    print("对照：论文中模型 z 向质心误差 SD = 7.81 mm（C2，3D U-Net）")
    return 0


def main():
    ap = argparse.ArgumentParser(description="RTPLAN 等中心 vs 医师 PTV 质心 一致性核验")
    ap.add_argument("--centers", nargs="+", default=list(CENTERS), choices=list(CENTERS))
    ap.add_argument("--limit", type=int, default=0, help="每中心最多处理例数（0=全部）")
    ap.add_argument("--roi", default="PTV", help="参与比较的结构名，默认 PTV")
    a = ap.parse_args()
    return run(a.centers, a.limit, a.roi)


if __name__ == "__main__":
    raise SystemExit(main())
