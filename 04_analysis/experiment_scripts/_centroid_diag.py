# -*- coding: utf-8 -*-
import numpy as np, glob, os
import pandas as pd

os.chdir(r"D:/LYC/Prediction_iso/_exp_977")

# 1) 从 npz 确认实际权重轮次
eps, dices = set(), set()
for f in glob.glob("workdir_swin_z96/predictions/*.npz"):
    d = np.load(f, allow_pickle=True)
    eps.add(int(d["ckpt_epoch"])); dices.add(round(float(d["ckpt_val_dice"]), 4))
print("z96 predictions ckpt_epoch =", eps, " val_dice =", dices)

# 2) 四个 z 向大误差病例是否与 w7 同例
z = pd.read_csv("workdir_swin_z96/centroid_results.csv")
w = pd.read_csv("workdir_swin/centroid_results.csv")
big_z = set(z[z.d_pred_gt > 15].case_id)
big_w = set(w[w.d_pred_gt > 15].case_id)
print("z96 >15mm:", sorted(big_z))
print("w7  >15mm:", sorted(big_w))
print("交集:", sorted(big_z & big_w), " 仅 z96:", sorted(big_z - big_w), " 仅 w7:", sorted(big_w - big_z))

# 3) PTV 体积比（pred/gt）对比，看质心偏移是否来自系统性放大
mz = z[["case_id", "pred_voxels", "gt_ptv_voxels", "d_pred_gt", "err_z"]].copy()
mz["ratio"] = mz.pred_voxels / mz.gt_ptv_voxels
mw = w[["case_id", "pred_voxels", "gt_ptv_voxels", "d_pred_gt"]].copy()
mw["ratio"] = mw.pred_voxels / mw.gt_ptv_voxels
print("\nPTV 体积比 pred/gt  中位: z96 %.3f   w7 %.3f" % (mz.ratio.median(), mw.ratio.median()))
print("PTV 体积比 均值: z96 %.3f   w7 %.3f" % (mz.ratio.mean(), mw.ratio.mean()))

m = mz.merge(mw[["case_id", "ratio", "d_pred_gt"]], on="case_id", suffixes=("", "_w"))
m["dr"] = m.ratio - m.ratio_w
print("\n体积比变化 vs 质心误差变化 相关 r = %.3f"
      % np.corrcoef(m.dr, m.d_pred_gt - m.d_pred_gt_w)[0, 1])
print("逐例: |Δ体积比|>0.05 的例数 %d/%d" % ((m.dr.abs() > 0.05).sum(), len(m)))
