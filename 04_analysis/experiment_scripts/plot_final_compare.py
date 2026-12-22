import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

for f in ["Microsoft YaHei", "SimHei"]:
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [f]
        break
plt.rcParams["axes.unicode_minus"] = False

BASE = r"D:/LYC/Prediction_iso/_exp_977/"
ROIS = ["PTV", "CTV", "Bladder", "Rectum", "Bag_Bowel", "Spinal Cord",
        "Bone_Pelvic", "Femoral Head L", "Femoral Head R", "Body"]
SHORT = ["PTV", "CTV", "Bladder", "Rectum", "Bag_Bowel", "Cord", "Bone",
         "FH_L", "FH_R", "Body"]


def roi_dice(wd):
    d = json.load(open(os.path.join(BASE, wd, "test_metrics_summary.json"), encoding="utf-8"))
    pr = d["per_roi"]
    out = [pr[r]["dice_mean"] for r in ROIS]
    return out, d


def fixed_fh(wd):
    p = os.path.join(BASE, wd, "side_fh_results.csv")
    if not os.path.exists(p):
        return None, None
    s = pd.read_csv(p)
    return (s[s.roi == "Femoral Head L"].dice_fix.mean(),
            s[s.roi == "Femoral Head R"].dice_fix.mean())


z, zd = roi_dice("workdir_swin_z96")
w, wd_ = roi_dice("workdir_swin")
i, id_ = roi_dice("workdir_swin_isoW")

# 侧别约束后口径统一（3mm 历史值本身已约束）
for arr, wdd in ((z, "workdir_swin_z96"), (w, "workdir_swin"), (i, "workdir_swin_isoW")):
    L, R = fixed_fh(wdd)
    if L is not None:
        arr[7], arr[8] = L, R

# Swin 3mm 历史值（final_comparison_5way.csv，已含约束后 FH）
c3 = pd.read_csv(os.path.join(BASE, "final_comparison_5way.csv"), encoding="utf-8-sig")
row = c3[c3.model == "Swin 3mm"].iloc[0]
s3 = [row["PTV"], row["CTV"], row["Bladder"], row["Rectum"], row["Bag_Bowel"],
      row["Spinal_Cord"], row["Bone_Pelvic"], row["Femoral_Head_L"],
      row["Femoral_Head_R"], row["Body"]]

fig, ax = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.55, 1]})
fig.subplots_adjust(top=0.82)

x = np.arange(len(SHORT))
wdt = 0.26
ax[0].bar(x - wdt, s3, wdt, label="Swin 3mm（历史基线）", color="#b8bdc4")
ax[0].bar(x, w, wdt, label="w7 @ z64", color="#2f7ed8")
ax[0].bar(x + wdt, z, wdt, label="z96 @ z96", color="#e8543f")
ax[0].set_xticks(x)
ax[0].set_xticklabels(SHORT, rotation=35, ha="right", fontsize=9)
ax[0].set_ylabel("测试集 Dice（85 例 C2）")
ax[0].set_ylim(0.55, 1.0)
ax[0].set_title("测试集 11 通道 Dice：z96 仅在 CTV / Bag_Bowel 上略胜 w7", fontsize=11)
ax[0].legend(fontsize=9, loc="upper left", framealpha=0.92)
ax[0].grid(axis="y", alpha=0.25)

diff = np.array(z) - np.array(w)
colors = ["#2f9e44" if v > 0 else "#c0392b" for v in diff]
ax[1].barh(range(len(SHORT)), diff, color=colors, height=0.62)
ax[1].set_yticks(range(len(SHORT)))
ax[1].set_yticklabels(SHORT, fontsize=9)
ax[1].invert_yaxis()
ax[1].axvline(0, color="#444", lw=1)
ax[1].set_xlabel("z96 − w7（Dice 差值）")
ax[1].set_title("相对基线 w7 的增减：8 通道退步 / 2 通道进步", fontsize=11)
ax[1].grid(axis="x", alpha=0.25)
ax[1].set_xlim(min(diff) - 0.013, max(diff) + 0.013)
for k, v in enumerate(diff):
    ax[1].text(v + (0.0018 if v > 0 else -0.0018), k, "%+.3f" % v,
               va="center", ha="left" if v > 0 else "right", fontsize=8)

fig.suptitle("z 视野 64→96 最终结论：验证集与测试集双双未超越基线，膀胱出现系统性过度分割",
             fontsize=12.5, fontweight="bold")
out = os.path.join(BASE, "logs", "z96_final_compare.png")
fig.savefig(out, dpi=135, bbox_inches="tight")
print("saved", out)
print("z96 overall(fixed) %.4f | w7 %.4f | isoW %.4f" % (
    np.mean(z), np.mean(w), np.mean(i)))
