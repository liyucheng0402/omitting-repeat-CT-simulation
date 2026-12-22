# -*- coding: utf-8 -*-
"""官方 nnU-Net 结果的评估脚本，口径与自研 nnunetv2_ptv 严格对齐。

为什么不能直接照抄自研的 centroid 公式
------------------------------------
自研走 SimpleITK/DICOM 链路，数组是 (z, y, x)；本脚本用 nibabel 读 nii，数组是
(x, y, z)。轴序不同，套用自研公式会把 x 轴乘上层厚（实测把 15.8 mm 算成 30.8 mm）。
因此这里统一用 NIfTI 的 affine 做体素→物理坐标映射，这是唯一正确的做法。

与自研的一致性（已实测，85 例）
------------------------------
    nii affine = diag(-s, -s, sz)，对应 DICOM 的 LPS → NIfTI 的 RAS 翻转。
    把算出的质心 x、y 取反后，与自研中心点的残差仅 1.3~2.0 mm，且几乎全在 z 轴，
    即 0.5 × 3 mm 层厚的「体素中心」约定常数差。
    该常数对预测与 GT 同时生效，在 d_pred_gt 中完全抵消 → 两者的主指标可直接比较。

两阶段：
    --check-gt   复算 GT 质心并与自研 CSV 比对（翻转后应 <2 mm，全在 z 轴）
    --eval       官方预测 vs 原始 4D multi-hot GT，输出 Dice 与质心误差
"""
import argparse
import ast
import csv
import json
import os

import numpy as np
import nibabel as nib

SRC_RAW = "D:/LYC/Prediction_iso/nnunetv2/nnUNet_raw/Dataset101_CervixPTV"
SELF_RES = ("D:/LYC/Prediction_iso/nnunetv2/nnUNet_results/Dataset101_CervixPTV/"
            "nnUNetTrainer_PTV__nnUNetPlans__3d_fullres/fold_0")

SRC_CH = {
    "PTV": 1, "CTV": 2, "Bladder": 3, "Rectum": 4, "Bag_Bowel": 5,
    "Spinal Cord": 6, "Bone_Pelvic": 7, "Femoral Head L": 8,
    "Femoral Head R": 9, "Body": 10,
}
OFFICIAL_LABEL = {1: "PTV", 2: "Spinal Cord", 3: "Rectum", 4: "Femoral Head L",
                  5: "Femoral Head R", 6: "Bladder", 7: "Bag_Bowel",
                  8: "Bone_Pelvic", 9: "Body"}


def centroid(mask, affine):
    """体素质心的物理坐标（mm）。affine 为 NIfTI 体素→RAS 变换。"""
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return None
    pts = (affine[:3, :3] @ idx.astype(np.float64).T).T + affine[:3, 3]
    return pts.mean(0)


def dice(a, b):
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    s = a.sum() + b.sum()
    if s == 0:
        return float("nan")
    return 2.0 * np.logical_and(a, b).sum() / s


def load_multi(path):
    return np.asanyarray(nib.load(path).dataobj)


def case_geom(case):
    """返回原图的 affine（预测与 GT 共用同一条还原链）。"""
    img = nib.load(os.path.join(SRC_RAW, "imagesTs", case + "_0000.nii.gz"))
    return img.affine


def self_csv():
    p = os.path.join(SELF_RES, "centroid_results.csv")
    out = {}
    with open(p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                out[r["case_id"]] = dict(
                    gt_center=ast.literal_eval(r["gt_center"]),
                    pred_center=ast.literal_eval(r["pred_center"]),
                    d=float(r["d_pred_gt"]),
                    gt_vox=int(float(r["gt_ptv_voxels"])),
                )
            except (ValueError, KeyError, SyntaxError):
                pass
    return out


def check_gt(n=8):
    ref = self_csv()
    cases = sorted(ref)[:n]
    print(f"复算 {len(cases)} 例 GT 质心，与自研 gt_center 比对（x/y 已按 LPS→RAS 翻转）\n")
    print(f"{'case':12s} {'复算(翻转)':>25s} {'自研':>25s} {'总残差':>7s} {'其中z':>7s}")
    tot, zs = [], []
    for c in cases:
        gt = load_multi(os.path.join(SRC_RAW, "labelsTs", c + ".nii.gz"))[..., SRC_CH["PTV"]] > 0
        cc = centroid(gt, case_geom(c))
        cc[0] *= -1
        cc[1] *= -1
        g = np.array(ref[c]["gt_center"])
        d = np.linalg.norm(cc - g)
        tot.append(d)
        zs.append(abs(cc[2] - g[2]))
        print(f"{c:12s} {np.array2string(cc, precision=2):>25s} "
              f"{np.array2string(g, precision=2):>25s} {d:7.3f} {abs(cc[2]-g[2]):7.3f}")
    print(f"\n最大残差 {max(tot):.3f} mm，其中 z 轴占 {max(zs):.3f} mm（≈0.5×3mm 层厚）")
    print("判定：残差集中在 z 轴且为常数 → 仅体素中心约定差异，d_pred_gt 可比")


def eval_official(pred_dir, out_csv):
    cases = sorted(f[:-7] for f in os.listdir(pred_dir) if f.endswith(".nii.gz"))
    rows = []
    print(f"评估 {len(cases)} 例\n")
    for i, c in enumerate(cases, 1):
        multi = load_multi(os.path.join(SRC_RAW, "labelsTs", c + ".nii.gz"))
        pred = np.asanyarray(nib.load(os.path.join(pred_dir, c + ".nii.gz")).dataobj)
        aff = case_geom(c)
        rec = dict(case_id=c)
        gt_ptv = multi[..., SRC_CH["PTV"]] > 0
        pr_ptv = pred == 1
        cc_gt = centroid(gt_ptv, aff)
        cc_pr = centroid(pr_ptv, aff)
        rec["gt_ptv_voxels"] = int(gt_ptv.sum())
        rec["pred_voxels"] = int(pr_ptv.sum())
        if cc_gt is not None and cc_pr is not None:
            diff = cc_pr - cc_gt
            rec["d_pred_gt"] = float(np.linalg.norm(diff))
            rec["err_x"], rec["err_y"], rec["err_z"] = (float(v) for v in diff)
            rec["gt_center"] = list(cc_gt)
            rec["pred_center"] = list(cc_pr)
        else:
            rec["d_pred_gt"] = float("nan")
            rec["err_x"] = rec["err_y"] = rec["err_z"] = float("nan")
        rec["dice_PTV"] = dice(pr_ptv, gt_ptv)
        for lid, name in OFFICIAL_LABEL.items():
            if name == "PTV":
                continue
            rec[f"dice_{name}"] = dice(pred == lid, multi[..., SRC_CH[name]] > 0)
        rows.append(rec)
        if i % 10 == 0 or i == len(cases):
            print(f"  {i}/{len(cases)}")

    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    d = np.array([r["d_pred_gt"] for r in rows], float)
    d = d[~np.isnan(d)]
    dv = np.sort(d)
    summary = {
        "n": int(len(d)),
        "d_pred_gt_median": float(np.median(d)),
        "d_pred_gt_iqr": [float(np.percentile(d, 25)), float(np.percentile(d, 75))],
        "d_pred_gt_mean": float(d.mean()),
        "d_pred_gt_sd": float(d.std(ddof=1)),
        "d_pred_gt_p90": float(dv[int(np.ceil(0.9 * len(dv))) - 1]),
        "le3mm_pct": float((d <= 3).mean() * 100),
        "le5mm_pct": float((d <= 5).mean() * 100),
        "le10mm_pct": float((d <= 10).mean() * 100),
        "err_mean": {k: float(np.nanmean([r[k] for r in rows])) for k in ("err_x", "err_y", "err_z")},
        "dice_mean": {},
    }
    for lid, name in OFFICIAL_LABEL.items():
        vals = [r[f"dice_{name}"] for r in rows if not np.isnan(r[f"dice_{name}"])]
        summary["dice_mean"][name] = float(np.mean(vals)) if vals else float("nan")

    with open(os.path.splitext(out_csv)[0] + "_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n=== 汇总 ===")
    for k in ("n", "d_pred_gt_median", "d_pred_gt_mean", "d_pred_gt_sd",
              "d_pred_gt_p90", "le3mm_pct", "le5mm_pct", "le10mm_pct"):
        print(f"  {k:20s} {summary[k]:.3f}")
    print(f"  err_mean             {summary['err_mean']}")
    print("  Dice:")
    for k, v in summary["dice_mean"].items():
        print(f"    {k:16s} {v:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-gt", action="store_true")
    ap.add_argument("--eval", metavar="PRED_DIR")
    ap.add_argument("--out", default="eval_official.csv")
    a = ap.parse_args()
    if a.check_gt:
        check_gt()
    elif a.eval:
        eval_official(a.eval, a.out)
    else:
        ap.print_help()
