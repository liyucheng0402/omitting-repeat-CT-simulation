# -*- coding: utf-8 -*-
import json, os
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon

os.chdir(r"D:/LYC/Prediction_iso/_exp_977")

rows = []
def add(name, p):
    d = json.load(open(p, encoding="utf-8"))
    rows.append(dict(
        model=name, n=d["n_ok"], median=d["d_pred_gt_median"],
        iqr="[%.2f, %.2f]" % tuple(d["d_pred_gt_iqr"]),
        mean_sd="%.2f ± %.2f" % tuple(d["d_pred_gt_mean_sd"]),
        p90=d["d_pred_gt_p90"], mx=d["d_pred_gt_max"],
        le3=d["d_pred_gt_le3mm_pct"], le5=d["d_pred_gt_le5mm_pct"],
        le10=d["d_pred_gt_le10mm_pct"],
        err_x="%.2f ± %.2f" % tuple(d["err_x_mean_sd"]),
        err_y="%.2f ± %.2f" % tuple(d["err_y_mean_sd"]),
        err_z="%.2f ± %.2f" % tuple(d["err_z_mean_sd"]),
    ))

add("UNet 3mm", r"D:/LYC/Prediction_iso/3D_unet/configs/workdir/centroid_summary.json")
add("Swin 3mm", r"D:/LYC/Prediction_iso/Swin_UNETR/configs/workdir/centroid_summary.json")
add("UNet 0.977", "workdir_unet/centroid_summary.json")
add("Swin 0.977 w7", "workdir_swin/centroid_summary.json")
add("Swin 0.977 isoW", "workdir_swin_isoW/centroid_summary.json")
add("Swin 0.977 z96", "workdir_swin_z96/centroid_summary.json")

df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
print(df.to_string(index=False))
print()

z = pd.read_csv("workdir_swin_z96/centroid_results.csv")
w = pd.read_csv("workdir_swin/centroid_results.csv")
m = z[["case_id", "d_pred_gt", "ckpt_epoch"]].merge(
    w[["case_id", "d_pred_gt"]], on="case_id", suffixes=("_z", "_w"))
m["diff"] = m["d_pred_gt_z"] - m["d_pred_gt_w"]
st, p = wilcoxon(m["diff"])
print("配对 n=%d  z96 中位 %.2f  w7 中位 %.2f  中位差 %+.2f"
      % (len(m), m["d_pred_gt_z"].median(), m["d_pred_gt_w"].median(), m["diff"].median()))
print("更差 %d 例 / 更好 %d 例 / 持平 %d 例 ; Wilcoxon p=%.4f"
      % ((m["diff"] > 0).sum(), (m["diff"] < 0).sum(), (m["diff"] == 0).sum(), p))
print("平均差 %+.2f mm (±%.2f)" % (m["diff"].mean(), m["diff"].std(ddof=1)))
print("ckpt_epoch:", z["ckpt_epoch"].unique())
print()

# 最差 5 例
print("z96 质心最差 5 例：")
print(z.nlargest(5, "d_pred_gt")[["case_id", "d_pred_gt", "err_x", "err_y", "err_z"]].to_string(index=False))
print()
# 大误差病例计数
for thr in (10, 15, 20):
    print("d_pred_gt > %2d mm : z96 %d 例 / w7 %d 例"
          % (thr, (z.d_pred_gt > thr).sum(), (w.d_pred_gt > thr).sum()))
