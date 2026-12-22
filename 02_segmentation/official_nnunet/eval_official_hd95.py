# -*- coding: utf-8 -*-
"""给官方 nnU-Net 补算边界指标（HD95 / ASD），口径与自研 test_metrics_summary 一致。

为什么需要：eval_official.py 只算 Dice 与质心。Dice 对"多分一块/形态发散"不敏感
（z96 的膀胱就是这么被藏住的），要判断边界质量必须看 HD95。

坐标：nii affine = diag(-s, -s, sz)，spacing 取 |affine 对角|，SimpleITK 用 LPS 方向的
物理距离，与自研 SimpleITK 链路一致（自研内部也是物理 mm）。
"""
import csv
import json
import os

import nibabel as nib
import numpy as np
import SimpleITK as sitk

SRC_RAW = "D:/LYC/Prediction_iso/nnunetv2/nnUNet_raw/Dataset101_CervixPTV"
PRED_DIR = "D:/LYC/Prediction_iso/_official_nnunet/pred_official_Dataset102"
OUT_CSV = "D:/LYC/Prediction_iso/_official_nnunet/eval_official_hd95.csv"

SRC_CH = {
    "PTV": 1, "CTV": 2, "Bladder": 3, "Rectum": 4, "Bag_Bowel": 5,
    "Spinal Cord": 6, "Bone_Pelvic": 7, "Femoral Head L": 8,
    "Femoral Head R": 9, "Body": 10,
}
OFFICIAL_LABEL = {1: "PTV", 2: "Spinal Cord", 3: "Rectum", 4: "Femoral Head L",
                  5: "Femoral Head R", 6: "Bladder", 7: "Bag_Bowel",
                  8: "Bone_Pelvic", 9: "Body"}


def to_sitk(mask, spacing):
    img = sitk.GetImageFromArray(mask.astype(np.uint8))
    img.SetSpacing(tuple(float(s) for s in spacing))
    return img


def surf_stats(a, b, spacing):
    """返回 (hd95, asd)；任一为空则 (nan, nan)。"""
    if a.sum() == 0 or b.sum() == 0:
        return float("nan"), float("nan")
    ia, ib = to_sitk(a, spacing), to_sitk(b, spacing)
    hd = sitk.HausdorffDistanceImageFilter()
    hd.Execute(ia, ib)
    hd95 = float(hd.GetHausdorffDistance())
    # SimpleITK 没有直接给 HD95，用表面距离分布算 95 分位（双向合并）
    sa = sitk.LabelContour(ia, False)
    sb = sitk.LabelContour(ib, False)
    da = sitk.SignedMaurerDistanceMap(ia, squaredDistance=False, useImageSpacing=True)
    db = sitk.SignedMaurerDistanceMap(ib, squaredDistance=False, useImageSpacing=True)
    a_edge = sitk.GetArrayViewFromImage(sa) > 0
    b_edge = sitk.GetArrayViewFromImage(sb) > 0
    arr_a, arr_b = sitk.GetArrayViewFromImage(da), sitk.GetArrayViewFromImage(db)
    d_ab = np.abs(arr_b[a_edge])
    d_ba = np.abs(arr_a[b_edge])
    both = np.concatenate([d_ab, d_ba])
    hd95 = float(np.percentile(both, 95))
    asd = float(both.mean())
    return hd95, asd


def main():
    cases = sorted(f[:-7] for f in os.listdir(PRED_DIR) if f.endswith(".nii.gz"))
    rows = []
    print("评估 %d 例" % len(cases))
    for i, c in enumerate(cases, 1):
        multi = np.asanyarray(nib.load(os.path.join(SRC_RAW, "labelsTs", c + ".nii.gz")).dataobj)
        pred = np.asanyarray(nib.load(os.path.join(PRED_DIR, c + ".nii.gz")).dataobj)
        aff = nib.load(os.path.join(SRC_RAW, "imagesTs", c + "_0000.nii.gz")).affine
        spacing = np.abs(np.diag(aff[:3, :3]))
        for lid, name in OFFICIAL_LABEL.items():
            gt = multi[..., SRC_CH[name]] > 0
            pr = pred == lid
            hd95, asd = surf_stats(pr, gt, spacing)
            inter = np.logical_and(pr, gt).sum()
            s = pr.sum() + gt.sum()
            d = (2.0 * inter / s) if s > 0 else float("nan")
            rows.append(dict(case_id=c, roi=name, dice=float(d),
                             hd95_mm=hd95, asd_mm=asd,
                             pred_voxels=int(pr.sum()), gt_voxels=int(gt.sum()),
                             keep_ratio=float(gt.sum() / max(1, int(multi[..., SRC_CH[name]].sum())))))
        if i % 5 == 0 or i == len(cases):
            print("  %d/%d" % (i, len(cases)), flush=True)

    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n=== 汇总（85 例） ===")
    summ = {}
    for name in [v for _, v in OFFICIAL_LABEL.items()]:
        sub = [r for r in rows if r["roi"] == name]
        dd = np.array([r["dice"] for r in sub], float)
        hh = np.array([r["hd95_mm"] for r in sub], float)
        aa = np.array([r["asd_mm"] for r in sub], float)
        m = ~np.isnan(hh)
        summ[name] = dict(dice_mean=float(np.nanmean(dd)),
                          dice_median=float(np.nanmedian(dd)),
                          hd95_mean_mm=float(np.nanmean(hh)),
                          hd95_median_mm=float(np.nanmedian(hh)),
                          asd_mean_mm=float(np.nanmean(aa)),
                          n_hd95_valid=int(m.sum()))
        print("  %-16s dice %.4f  hd95 %.2f  asd %.2f" %
              (name, summ[name]["dice_mean"], summ[name]["hd95_mean_mm"], summ[name]["asd_mean_mm"]))
    with open(os.path.splitext(OUT_CSV)[0] + "_summary.json", "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=2, ensure_ascii=False)
    print("\n写出 %s" % OUT_CSV)


if __name__ == "__main__":
    main()
