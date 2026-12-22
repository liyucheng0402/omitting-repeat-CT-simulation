# -*- coding: utf-8 -*-
"""04 | 论文级图表（matplotlib，依据 academic-plotting Workflow 2）。

规范
----
* 字体：英文/数字 Times New Roman，中文 SimSun（font fallback，matplotlib>=3.6）
* 尺寸：双栏 6.75 in、单栏 3.25 in（ICML/期刊常用比）
* 输出：PDF（矢量）+ PNG（300 dpi）
* 配色：Okabe-Ito 色盲安全；本方法用强调色，参考方法用中性灰
* 每张图只表达一个论点，图注写在报告里，不塞进图内
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy import stats as sps

import data as D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- 全局样式
plt.rcParams.update({
    "font.family": ["Times New Roman", "SimSun"],   # 列表 = 逐字 fallback（mpl>=3.6）
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "axes.titleweight": "bold",
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.15,
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.6,
    "lines.markersize": 4,
    "axes.unicode_minus": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})

# Okabe-Ito（色盲安全）+ 中性灰
C = {"3D U-Net": "#0072B2", "Swin UNETR": "#009E73", "nnUNet(自研)": "#E69F00",
     "官方 nnU-Net": "#666666", "医师间": "#D55E00"}
LAB = {"3D U-Net": "3D U-Net（自研）", "Swin UNETR": "Swin UNETR",
       "nnUNet(自研)": "nnU-Net（自研）", "官方 nnU-Net": "nnU-Net（官方）",
       "医师间": "4 位医师"}
MODELS = ["3D U-Net", "Swin UNETR", "nnUNet(自研)", "官方 nnU-Net"]
W2, H2 = 6.75, 2.75          # 双栏
W1, H1 = 3.25, 2.60          # 单栏


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, "%s.%s" % (name, ext)), dpi=300)
    plt.close(fig)
    print("  saved", name)


def jitter(n, width=0.09, seed=7):
    return np.random.default_rng(seed).uniform(-width, width, n)


# ============================================================ 图 1 累计分布
def fig_cdf(cent, mat, pw):
    fig, ax = plt.subplots(figsize=(W2, H2))
    xmax = 16
    for m in MODELS:
        v = np.sort(mat[m].values)
        y = np.arange(1, len(v) + 1) / len(v) * 100
        ls = "--" if m == "官方 nnU-Net" else "-"
        ax.step(np.r_[0, v, xmax], np.r_[0, y, 100], where="post",
                color=C[m], ls=ls, lw=1.7 if m != "官方 nnU-Net" else 1.4,
                label="%s（≤5 mm %.0f%%）" % (LAB[m], 100 * (v <= 5).mean()), zorder=3)

    v = np.sort(pw["d3"].values)
    y = np.arange(1, len(v) + 1) / len(v) * 100
    ax.step(np.r_[0, v, xmax], np.r_[0, y, 100], where="post",
            color=C["医师间"], lw=2.2,
            label="%s（≤5 mm %.0f%%）" % (LAB["医师间"], 100 * (v <= 5).mean()), zorder=4)

    ax.axvline(5, color="#B00020", lw=1.1, ls=":", zorder=2)
    ax.text(5.15, 6, "5 mm 阈值", color="#B00020", fontsize=8, rotation=90, va="bottom")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 100)
    ax.set_xlabel("质心定位误差 (mm)")
    ax.set_ylabel("累计比例 (%)")
    ax.xaxis.set_major_locator(MaxNLocator(8))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.legend(loc="lower right", handlelength=1.6, borderaxespad=0.4)
    ax.text(0.02, 0.96, "a", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
    save(fig, "fig1_cdf")


# ============================================================ 图 2 分布对比
def fig_dist(mat, pw):
    fig, ax = plt.subplots(figsize=(W1 + 1.1, H1))
    groups = MODELS + ["医师间"]
    data = [mat[m].values for m in MODELS] + [pw["d3"].values]
    bp = ax.boxplot(data, vert=True, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.2),
                    whiskerprops=dict(lw=0.9), capprops=dict(lw=0.9),
                    boxprops=dict(lw=0.9))
    for patch, g in zip(bp["boxes"], groups):
        patch.set_facecolor(C[g]); patch.set_alpha(0.28); patch.set_edgecolor(C[g])
    for i, (g, v) in enumerate(zip(groups, data)):
        ax.scatter(np.full(len(v), i + 1) + jitter(len(v), 0.14, seed=i),
                   v, s=5, color=C[g], alpha=0.55, linewidths=0, zorder=3)
    ax.axhline(5, color="#B00020", lw=1.0, ls=":")
    ax.set_xticks(range(1, len(groups) + 1))
    ax.set_xticklabels(["3D\nU-Net", "Swin\nUNETR", "nnU-Net\n(自研)", "nnU-Net\n(官方)", "医师间"],
                       fontsize=7.5)
    ax.set_ylabel("质心定位误差 (mm)")
    ax.set_ylim(0, 20)
    ax.text(0.02, 0.96, "b", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
    save(fig, "fig2_distribution")


# ============================================================ 图 3 分轴误差
def fig_axis(cent, common):
    fig, ax = plt.subplots(figsize=(W2, H2))
    axes_names = ["err_x", "err_y", "err_z"]
    axis_lab = ["左右 (x)", "腹背 (y)", "头脚 (z)"]
    offs = np.linspace(-0.27, 0.27, len(MODELS))
    width = 0.19
    for k, m in enumerate(MODELS):
        df = cent[m].set_index(cent[m]["case_id"].astype(str).str.strip()).reindex(common)
        data = [np.abs(df[a].values) for a in axes_names]
        pos = np.arange(3) + offs[k]
        bp = ax.boxplot(data, positions=pos, widths=width, patch_artist=True,
                        showfliers=False, medianprops=dict(color="black", lw=1.1),
                        whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                        boxprops=dict(lw=0.8))
        for patch in bp["boxes"]:
            patch.set_facecolor(C[m]); patch.set_alpha(0.30); patch.set_edgecolor(C[m])
        ax.plot([], [], color=C[m], lw=6, alpha=0.45, label=LAB[m])
    ax.set_xticks(range(3))
    ax.set_xticklabels(axis_lab)
    ax.set_ylabel("绝对误差 (mm)")
    ax.set_ylim(0, 15)
    ax.legend(ncol=2, loc="upper left", handlelength=1.1, columnspacing=0.9,
              handletextpad=0.4, bbox_to_anchor=(0.055, 1.02))
    # 右下角标注 z 占比
    ax.text(0.985, 0.62, "z 轴占三维平方误差 89–90%\n（四个模型高度一致）",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color="#444")
    ax.text(0.02, 0.96, "c", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
    save(fig, "fig3_axis")


# ============================================================ 图 4 观察者
def fig_observer(pw):
    fig, axes = plt.subplots(1, 2, figsize=(W2, H2), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axes[0]
    v = pw["d3"].values
    ax.hist(v, bins=np.arange(0, 9.5, 0.5), color=C["医师间"], alpha=0.55,
            edgecolor="white", linewidth=0.6)
    ax.axvline(5, color="#B00020", lw=1.1, ls=":")
    ax.axvline(np.median(v), color="#222", lw=1.0, ls="--")
    ax.text(np.median(v) + 0.12, ax.get_ylim()[1] * 0.92, "中位 %.2f" % np.median(v),
            fontsize=7.5, color="#222")
    ax.text(5.12, ax.get_ylim()[1] * 0.62, "5 mm", fontsize=7.5, color="#B00020", rotation=90)
    ax.set_xlabel("两位医师质心距离 (mm)")
    ax.set_ylabel("配对例数")
    ax.text(0.02, 0.96, "a", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")

    ax = axes[1]
    data = [pw["d" + a].abs().values for a in "xyz"]
    bp = ax.boxplot(data, vert=True, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.1),
                    whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8), boxprops=dict(lw=0.8))
    for patch in bp["boxes"]:
        patch.set_facecolor(C["医师间"]); patch.set_alpha(0.25); patch.set_edgecolor(C["医师间"])
    for i, v in enumerate(data):
        ax.scatter(np.full(len(v), i + 1) + jitter(len(v), 0.13, seed=20 + i), v,
                   s=4, color=C["医师间"], alpha=0.45, linewidths=0)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["左右 (x)", "腹背 (y)", "头脚 (z)"])
    ax.set_ylabel("|两人差| (mm)")
    ax.set_ylim(0, 8.5)
    ax.text(0.02, 0.96, "b", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
    save(fig, "fig4_observer")


# ============================================================ 图 5 剂量代价
def fig_dose():
    df = D.load_dose(verbose=False)
    mag, d95 = df["mag"].values, df["d_D95"].values
    fig, axes = plt.subplots(1, 2, figsize=(W2, H2), gridspec_kw=dict(width_ratios=[1.25, 1]))

    # ---- 左：逐例散点 + 分带中位 ----
    ax = axes[0]
    ax.scatter(mag, d95, s=16, facecolor="none", edgecolor=C["3D U-Net"],
               linewidth=0.9, alpha=0.85, zorder=3, label="逐例（85 例）")
    edges = [0, 2, 3, 4, 5, 6, 8, 10, 1e9]
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (mag >= lo) & (mag < hi)
        if sel.sum() >= 2:
            xs.append(float(np.median(mag[sel])))
            ys.append(float(np.median(d95[sel])))
    ax.plot(xs, ys, color="#D55E00", marker="s", ms=5, lw=1.6, label="分带中位", zorder=4)
    ax.axvline(5, color="#B00020", lw=1.1, ls=":", zorder=2)
    ax.axhline(-1, color="#777", lw=0.9, ls="--", zorder=2)
    ax.text(21.5, -2.2, "−1 Gy", fontsize=7, color="#777", ha="center")
    ax.set_xscale("log")
    ax.set_xlim(1, 32)
    ax.set_ylim(-28, 4)
    ax.set_xticks([1, 2, 3, 5, 10, 20, 30])
    ax.set_xticklabels(["1", "2", "3", "5", "10", "20", "30"])
    ax.set_xlabel("质心误差 (mm，对数轴)")
    ax.set_ylabel("ΔD95 (Gy)")
    ax.legend(loc="lower left", handlelength=1.4)
    ax.text(0.02, 0.96, "a", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")

    # ---- 右：阈值扫描，漏放 vs 过度复位 ----
    ax = axes[1]
    ts = np.arange(2.0, 10.01, 0.05)
    fail = d95 <= -1.0
    fn = np.array([((mag <= t) & fail).sum() for t in ts])        # 漏放：失败却判免复位
    fp = np.array([((mag > t) & ~fail).sum() for t in ts])        # 过度复位：可行却复位
    ax.plot(ts, fn, color="#0072B2", lw=1.5, label="漏放（未提示复位）")
    ax.plot(ts, fp, color="#E69F00", lw=1.5, label="过度复位")
    ax.plot(ts, fn + fp, color="#B00020", lw=1.9, label="合计误判")
    tot = fn + fp
    k = int(np.argmin(tot))
    # 与最小值相差不超过 1 例的连续区间 —— 说明最优不是唯一一点，而是一段
    ok = ts[tot <= tot[k] + 1]
    ax.axvspan(ok.min(), ok.max(), color="#B00020", alpha=0.10, lw=0)
    ax.axvline(ok.min(), color="#B00020", lw=0.8, ls=":")
    ax.axvline(ok.max(), color="#B00020", lw=0.8, ls=":")
    ax.annotate("误判最少的区间\n%.1f–%.1f mm（%d–%d 例）"
                % (ok.min(), ok.max(), tot[k], tot[k] + 1),
                xy=((ok.min() + ok.max()) / 2, tot[k]), xytext=(6.6, 30),
                fontsize=7.5, color="#B00020", ha="center",
                arrowprops=dict(arrowstyle="->", lw=0.8, color="#B00020",
                                connectionstyle="arc3,rad=0.15"))
    ax.set_xlim(2, 10)
    ax.set_ylim(0, None)
    ax.set_xlabel("免复位判据：质心误差阈值 (mm)")
    ax.set_ylabel("被误判的病例数")
    ax.legend(loc="upper center", handlelength=1.8, ncol=1, fontsize=7)
    ax.text(0.02, 0.96, "b", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
    save(fig, "fig5_dose")


# ============================================================ 图 6 层厚/网格
def fig_thickness():
    th = D.load_thickness(verbose=False)
    g5 = th.loc[th["center"] == "C1_5mm"]
    g3 = th.loc[th["center"] == "C2_3mm"]
    fig, axes = plt.subplots(1, 2, figsize=(W2, H2), gridspec_kw=dict(width_ratios=[1, 1]))

    ax = axes[0]
    data = [g5["d3"].values, g3["d3"].values]
    bp = ax.boxplot(data, vert=True, widths=0.45, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.1),
                    whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8), boxprops=dict(lw=0.8))
    cols = ["#E69F00", "#0072B2"]
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.28); patch.set_edgecolor(c)
    for i, (v, c) in enumerate(zip(data, cols)):
        ax.scatter(np.full(len(v), i + 1) + jitter(len(v), 0.12, seed=31 + i), v,
                   s=10, color=c, alpha=0.7, linewidths=0)
    ax.axhline(5, color="#B00020", lw=1.0, ls=":")
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["C1\n扫描 5 mm（n=20）", "C2\n扫描 3 mm（n=85）"])
    ax.set_ylabel("质心误差 (mm)")
    ax.set_ylim(0, 22)
    ax.text(0.02, 0.96, "a", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
    ax.text(0.06, 0.88, "中位 4.37 vs 4.79 mm\np = .651（无差异）", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.5, color="#444")

    ax = axes[1]
    z5 = np.abs(g5["err_z"].values) / 5.0
    z3 = np.abs(g3["err_z"].values) / 3.0
    data = [z5, z3]
    bp = ax.boxplot(data, vert=True, widths=0.45, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.1),
                    whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8), boxprops=dict(lw=0.8))
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.28); patch.set_edgecolor(c)
    for i, (v, c) in enumerate(zip(data, cols)):
        ax.scatter(np.full(len(v), i + 1) + jitter(len(v), 0.12, seed=41 + i), v,
                   s=10, color=c, alpha=0.7, linewidths=0)
    for x, v in zip([1, 2], data):
        ax.hlines(np.median(v), x - 0.22, x + 0.22, color="black", lw=1.4)
    ax.axhline(0.5, color="#B00020", lw=1.0, ls=":")
    ax.text(1.06, 0.55, "半个体素", fontsize=7, color="#B00020", ha="left", va="bottom")
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["C1\n|Δz|/5 mm", "C2\n|Δz|/3 mm"])
    ax.set_ylabel("头脚误差（体素数）")
    ax.set_ylim(0, 3)
    ax.set_xlim(0.5, 2.5)
    ax.text(0.02, 0.96, "b", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
    ax.text(0.06, 0.88, "推理网格统一 3 mm\n两组绝对值接近", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.5, color="#444")
    save(fig, "fig6_thickness")


def main():
    cent = D.load_centroids(verbose=False)
    common = sorted(set.intersection(*[set(d["case_id"].astype(str).str.strip())
                                       for d in cent.values()]))
    mat = D.centroid_matrix(cent, common)
    pw, _ = D.load_observer(verbose=False)

    print("生成图表 ->", OUT)
    fig_cdf(cent, mat, pw)
    fig_dist(mat, pw)
    fig_axis(cent, common)
    fig_observer(pw)
    fig_dose()
    fig_thickness()
    print("完成，共 6 张（各含 PDF 与 300dpi PNG）。")


if __name__ == "__main__":
    main()
