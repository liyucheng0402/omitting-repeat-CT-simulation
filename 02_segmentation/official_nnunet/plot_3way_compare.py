# -*- coding: utf-8 -*-
"""三方对比图：①PTV 质心误差箱线+散点 ②质心误差 ECDF ③逐结构 Dice。

数据来源（全部 D:\\LYC\\Prediction_iso 下）：
  3D U-Net 3mm   : 3D_unet/configs/workdir/{centroid_results.csv, test_metrics_summary.json}
  Swin UNETR 3mm : Swin_UNETR/configs/workdir/{centroid_results.csv, test_metrics_summary.json}
  官方 nnU-Net   : _official_nnunet/{eval_official.csv, eval_official_hd95_summary.json}
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = "D:/LYC/Prediction_iso"
OUT = os.path.join(ROOT, "_official_nnunet", "fig_3way_compare.png")

C_UNET, C_SWIN, C_OFF = "#4C78A8", "#E4794B", "#2E7D5B"


def cen(p):
    d = pd.read_csv(p, encoding="utf-8-sig")
    return d["d_pred_gt"].astype(float).values


def main():
    cu = cen(os.path.join(ROOT, "3D_unet/configs/workdir/centroid_results.csv"))
    cs = cen(os.path.join(ROOT, "Swin_UNETR/configs/workdir/centroid_results.csv"))
    co = pd.read_csv(os.path.join(ROOT, "_official_nnunet/eval_official.csv"), encoding="utf-8-sig")["d_pred_gt"].astype(float).values

    fig = plt.figure(figsize=(15.5, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.55], wspace=0.28)

    # ① 箱线 + 散点
    ax = fig.add_subplot(gs[0, 0])
    data = [cu, cs, co]
    labels = ["3D U-Net\n(3mm)", "Swin UNETR\n(3mm)", "官方 nnU-Net\n(0.977 面内)"]
    colors = [C_UNET, C_SWIN, C_OFF]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                    medianprops=dict(color="black", lw=1.6))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.28)
        patch.set_edgecolor(c)
    rng = np.random.default_rng(0)
    for i, (d, c) in enumerate(zip(data, colors), start=1):
        ax.scatter(i + rng.normal(0, 0.055, len(d)), d, s=11, color=c, alpha=0.55, lw=0)
        ax.hlines(np.median(d), i - 0.3, i + 0.3, color=c, lw=2.4)
        ax.text(i, 32.6, "%.2f" % np.median(d), ha="center", fontsize=11,
                color=c, fontweight="bold")
    ax.set_xticks(range(1, 4))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("PTV 质心误差 d_pred_gt (mm)", fontsize=10.5)
    ax.set_title("① 主终点：质心误差分布（n=85）", fontsize=11.5, pad=8)
    ax.set_ylim(0, 35)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.axhline(3, color="#999", lw=0.9, ls="--")
    ax.text(1.015, 3, "3 mm", transform=ax.get_yaxis_transform(), fontsize=8.5,
            color="#777", va="center", ha="left", clip_on=False)

    # ② ECDF
    ax = fig.add_subplot(gs[0, 1])
    for d, c, lab in zip(data, colors, ["3D U-Net", "Swin UNETR", "官方 nnU-Net"]):
        x = np.sort(d)
        y = np.arange(1, len(x) + 1) / len(x) * 100
        ax.step(np.r_[0, x], np.r_[0, y], where="post", color=c, lw=2, label=lab)
    for t in (3, 5, 10):
        ax.axvline(t, color="#bbb", lw=0.8, ls=":")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 101)
    ax.set_xlabel("质心误差 (mm)", fontsize=10.5)
    ax.set_ylabel("累计占比 (%)", fontsize=10.5)
    ax.set_title("② 误差累计分布", fontsize=11.5, pad=8)
    ax.legend(fontsize=9, loc="lower right", frameon=False)
    ax.grid(alpha=0.25, ls=":")

    # ③ 逐结构 Dice
    su = json.load(open(os.path.join(ROOT, "3D_unet/configs/workdir/test_metrics_summary.json"), encoding="utf-8"))["per_roi"]
    ss = json.load(open(os.path.join(ROOT, "Swin_UNETR/configs/workdir/test_metrics_summary.json"), encoding="utf-8"))["per_roi"]
    so = json.load(open(os.path.join(ROOT, "_official_nnunet/eval_official_hd95_summary.json"), encoding="utf-8"))
    rois = ["PTV", "CTV", "Bladder", "Rectum", "Bag_Bowel", "Spinal Cord",
            "Bone_Pelvic", "Femoral Head L", "Femoral Head R", "Body"]
    short = ["PTV", "CTV", "膀胱", "直肠", "肠袋", "脊髓", "骨盆骨", "股骨头L", "股骨头R", "体表"]
    xu = [su[r]["dice_mean"] for r in rois]
    xs = [ss[r]["dice_mean"] for r in rois]
    xo = [so[r]["dice_mean"] if r in so else np.nan for r in rois]

    ax = fig.add_subplot(gs[0, 2])
    x = np.arange(len(rois))
    w = 0.27
    ax.bar(x - w, xu, w, color=C_UNET, alpha=0.85, label="3D U-Net (3mm)")
    ax.bar(x, xs, w, color=C_SWIN, alpha=0.85, label="Swin UNETR (3mm)")
    ax.bar(x + w, [0 if np.isnan(v) else v for v in xo], w, color=C_OFF, alpha=0.85,
           label="官方 nnU-Net")
    for i, v in enumerate(xo):
        if np.isnan(v):
            ax.text(x[i] + w, 0.03, "无此类", rotation=90, ha="center", va="bottom",
                    fontsize=8, color="#2E7D5B")
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=38, ha="right", fontsize=9.5)
    ax.set_ylim(0, 1.18)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Dice (测试集 C2, n=85)", fontsize=10.5)
    ax.set_title("③ 逐结构 Dice（官方缺 CTV，OAR 口径不同不可直比）", fontsize=11.5, pad=8)
    ax.legend(fontsize=8.6, loc="upper center", bbox_to_anchor=(0.5, 1.0),
              ncol=3, frameon=False, columnspacing=1.0, handlelength=1.2)
    ax.grid(axis="y", alpha=0.25, ls=":")

    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print("saved", OUT)


if __name__ == "__main__":
    main()
