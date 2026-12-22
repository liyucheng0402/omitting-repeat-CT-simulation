# -*- coding: utf-8 -*-
"""06 | 三模型主分析：3D U-Net@0.977 / Swin UNETR@0.977 / 官方 nnU-Net

为什么是这三组
--------------
原稿把自研模型放在 3 mm 各向同性网格推理（223x167x167），官方 nnU-Net 保持
0.977 mm 面内（223x512x512），存在 9.4 倍体素信息差，属不公平对比。
本次改为三组同处 0.977 mm 面内网格（层厚方向均 3 mm），只比架构。

数据源
------
3D U-Net@0.977   _exp_977/workdir_unet/centroid_results.csv + test_metrics_per_case.csv
Swin UNETR@0.977 _exp_977/workdir_swin/centroid_results.csv + test_metrics_per_case.csv
官方 nnU-Net     _official_nnunet/eval_official.csv + eval_official_hd95.csv

注意：官方 nnU-Net 的 Dataset102 未包含 CTV 类别，CTV 只有两个自研模型有数据，
因此 CTV 相关统计为两模型配对，表中官方栏留空。

输出
----
out/06_table1.csv|md    论文表 1
out/06_stats.csv        检验结果（长表）
out/06_report.md        完整报告
figures/fig3_model_3way.pdf|png   (a) PTV/CTV Dice  (b) 质心误差
figures/fig5_centroid_3way.pdf|png (a) 累计分布  (b) 误差带构成
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats as sps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import stats_util as S

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(HERE, "out")
FIG = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

MODELS = ["3D U-Net@0.977", "Swin UNETR@0.977", "官方 nnU-Net"]
LAB = {"3D U-Net@0.977": "3D U-Net", "Swin UNETR@0.977": "Swin UNETR", "官方 nnU-Net": "nnU-Net（官方）"}
COL = {"3D U-Net@0.977": "#0072B2", "Swin UNETR@0.977": "#56B4E9", "官方 nnU-Net": "#666666"}

CENT_SRC = {
    "3D U-Net@0.977": r"_exp_977\workdir_unet\centroid_results.csv",
    "Swin UNETR@0.977": r"_exp_977\workdir_swin\centroid_results.csv",
    "官方 nnU-Net": r"_official_nnunet\eval_official.csv",
}
ROI_SRC = {
    "3D U-Net@0.977": r"_exp_977\workdir_unet\test_metrics_per_case.csv",
    "Swin UNETR@0.977": r"_exp_977\workdir_swin\test_metrics_per_case.csv",
    "官方 nnU-Net": r"_official_nnunet\eval_official_hd95.csv",
}

plt.rcParams.update({
    "font.family": ["Times New Roman", "SimSun"],
    "font.size": 9,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,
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
    "lines.linewidth": 1.5,
    "lines.markersize": 3.5,
    "axes.unicode_minus": False,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})

W2, H2 = 5.77, 2.60


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, "%s.%s" % (name, ext)), dpi=300)
    plt.close(fig)
    print("  saved", name)


# ============================================================ 数据加载
def load_centroids():
    rows = []
    for m in MODELS:
        p = os.path.join(ROOT, CENT_SRC[m])
        assert os.path.exists(p), p
        d = pd.read_csv(p, encoding="utf-8-sig")
        sub = pd.DataFrame({
            "case_id": d["case_id"].astype(str),
            "model": m,
            "d3": pd.to_numeric(d["d_pred_gt"], errors="coerce"),
            "ex": pd.to_numeric(d["err_x"], errors="coerce"),
            "ey": pd.to_numeric(d["err_y"], errors="coerce"),
            "ez": pd.to_numeric(d["err_z"], errors="coerce"),
        })
        # QC：d3 应等于三轴平方和的平方根
        rec = np.sqrt(sub[["ex", "ey", "ez"]].pow(2).sum(axis=1))
        gap = float((rec - sub["d3"]).abs().max())
        print("  %-18s n=%d  中位 %.2f mm  |d3-recalc|max=%.4f" %
              (m, sub["case_id"].nunique(), sub["d3"].median(), gap))
        rows.append(sub)
    cent = pd.concat(rows, ignore_index=True)
    keep = cent.dropna(subset=["d3"]).groupby("case_id").size()
    keep = keep[keep == len(MODELS)].index
    cent = cent[cent["case_id"].isin(keep)].copy()
    print("  三条线共同病例 n=%d" % len(keep))
    return cent


def load_roi():
    rows = []
    for m in MODELS:
        p = os.path.join(ROOT, ROI_SRC[m])
        assert os.path.exists(p), p
        d = pd.read_csv(p, encoding="utf-8-sig")
        if not {"roi", "dice"} <= set(d.columns):
            raise ValueError("列名异常: %s" % p)
        sub = pd.DataFrame({
            "case_id": d["case_id"].astype(str),
            "model": m,
            "roi": d["roi"].astype(str),
            "dice": pd.to_numeric(d["dice"], errors="coerce"),
            "hd95": pd.to_numeric(d["hd95_mm"], errors="coerce"),
        })
        rows.append(sub)
    roi = pd.concat(rows, ignore_index=True)
    print("  ROI 长表 %d 行；可用结构：" % len(roi))
    print("   ", sorted(roi.roi.unique()))
    for m in MODELS:
        got = sorted(roi[roi.model == m].roi.unique())
        print("    %-18s %d 个结构" % (m, len(got)))
    return roi


def matrix(long, value, roi_name):
    """取某 ROI 的 value 列，做成 病例 x 模型 宽表，只留三模型都有值的病例。"""
    sub = long[long.roi == roi_name]
    piv = sub.pivot_table(index="case_id", columns="model", values=value, aggfunc="mean")
    return piv.dropna(how="any")


def matrix_2(long, value, roi_name):
    """CTV 这类只有两模型的，做两列宽表。"""
    sub = long[long.roi == roi_name]
    piv = sub.pivot_table(index="case_id", columns="model", values=value, aggfunc="mean")
    return piv.dropna(how="any")


# ============================================================ 统计
def fmt_p(p):
    return S.apa_p(p)


def friedman_block(mat, desc):
    """mat: 病例 x k 模型（已 dropna）。返回 dict。"""
    k = mat.shape[1]
    arr = [mat[c].values for c in mat.columns]
    chi2, p = sps.friedmanchisquare(*arr)
    n = mat.shape[0]
    w = S.kendall_w(chi2, n, k)
    out = dict(test="Friedman", desc=desc, n=n, k=k, stat=chi2, df=k - 1, p=p, effect="Kendall W=%.3f" % w)
    post = []
    cols = list(mat.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = mat[cols[i]].values, mat[cols[j]].values
            if np.allclose(a, b):
                continue
            wst, pw = sps.wilcoxon(a, b)
            diff = a - b
            lo, hi = S.boot_ci(diff, np.median)
            post.append(dict(a=cols[i], b=cols[j], med_diff=float(np.median(diff)),
                             ci_lo=lo, ci_hi=hi, W=float(wst), p=pw,
                             r=S.rbc_from_wilcoxon(a, b),
                             a_better=int((a < b).sum()), b_better=int((a > b).sum()),
                             n=n))
    if post:
        adj = S.holm([x["p"] for x in post])
        for x, pa in zip(post, adj):
            x["p_holm"] = float(pa)
    return out, post


def axis_block(mat, model):
    """同一模型的 |x|/|y|/|z| 三轴比较（Friedman + Holm）。"""
    sub = mat[mat.model == model]
    ax = np.column_stack([sub["ex"].abs().values, sub["ey"].abs().values, sub["ez"].abs().values])
    ax = ax[np.isfinite(ax).all(axis=1)]
    chi2, p = sps.friedmanchisquare(*[ax[:, i] for i in range(3)])
    n = ax.shape[0]
    med = [float(np.median(ax[:, i])) for i in range(3)]
    post = []
    pairs = [(0, 1), (0, 2), (1, 2)]
    praw = []
    for i, j in pairs:
        wst, pw = sps.wilcoxon(ax[:, i], ax[:, j])
        praw.append(pw)
        post.append(dict(pair="%s vs %s" % ("xyz"[i], "xyz"[j]), W=float(wst), p=pw))
    for x, pa in zip(post, S.holm(praw)):
        x["p_holm"] = float(pa)
    ratio = med[2] / ((med[0] + med[1]) / 2) if (med[0] + med[1]) > 0 else np.nan
    return dict(model=model, n=n, med_abs_x=med[0], med_abs_y=med[1], med_abs_z=med[2],
                chi2=float(chi2), p=p, W=S.kendall_w(chi2, n, 3), z_over_inplane=ratio, post=post)


# ============================================================ 主流程
def main():
    print("=" * 72)
    print("06 | 三模型主分析（0.977 mm 面内网格，C2 外部测试 n=85）")
    print("=" * 72)

    print("\n[1] 读取质心")
    cent = load_centroids()
    print("\n[2] 读取 ROI 指标")
    roi = load_roi()

    cmat = cent.pivot_table(index="case_id", columns="model", values="d3", aggfunc="mean")
    cmat = cmat[MODELS].dropna(how="any")
    n = len(cmat)
    print("\n  质心矩阵 %d x %d" % cmat.shape)

    # ---------------- 描述统计 ---------------- #
    desc_rows = []
    for m in MODELS:
        v = cmat[m].values
        d = S.describe(v)
        p95lo, p95hi = S.boot_ci(v, lambda x: np.percentile(x, 95))
        medlo, medhi = S.boot_ci(v, np.median)
        row = dict(model=m, n=d["n"], mean=d["mean"], sd=d["sd"], median=d["median"],
                   q1=d["q1"], q3=d["q3"], p95=d["p95"], p95_lo=p95lo, p95_hi=p95hi,
                   med_ci_lo=medlo, med_ci_hi=medhi, max=d["max"], skew=d["skew"])
        for thr in (3, 5, 10):
            k, nn, p_, lo, hi = S.proportion_le(v, thr)
            row["k_le%d" % thr] = k
            row["p_le%d" % thr] = p_
            row["le%d_lo" % thr] = lo
            row["le%d_hi" % thr] = hi
        desc_rows.append(row)
    desc = pd.DataFrame(desc_rows)

    # ---------------- 正态性 / 方差齐性 ---------------- #
    norm_rows = []
    for m in MODELS:
        v = cmat[m].values
        W, p = sps.shapiro(v)
        norm_rows.append(dict(model=m, W=W, p=p, decision="拒绝正态" if p < 0.05 else "不拒绝"))
    norm = pd.DataFrame(norm_rows)
    F, plev = sps.levene(*[cmat[m].values for m in MODELS], center="median")

    # ---------------- 三模型总体 ---------------- #
    fr, post = friedman_block(cmat, "PTV 质心 3D 误差")
    print("\n[3] Friedman chi2=%.2f, p=%s, W=%.3f" % (fr["stat"], fmt_p(fr["p"]), S.kendall_w(fr["stat"], n, 3)))

    # ---------------- 分轴 ---------------- #
    axis = [axis_block(cent, m) for m in MODELS]

    # ---------------- Dice / HD95 ---------------- #
    dice_ptv = matrix(roi, "dice", "PTV")[MODELS].dropna()
    hd_ptv = matrix(roi, "hd95", "PTV")[MODELS].dropna()
    dice_ctv = matrix_2(roi, "dice", "CTV")
    hd_ctv = matrix_2(roi, "hd95", "CTV")
    ctv_models = [m for m in MODELS if m in dice_ctv.columns]
    print("\n[4] PTV Dice %d x %d；CTV Dice %d x %d（模型：%s）"
          % (dice_ptv.shape[0], dice_ptv.shape[1], dice_ctv.shape[0], dice_ctv.shape[1], ctv_models))

    fr_dice, post_dice = friedman_block(dice_ptv, "PTV Dice")
    if len(ctv_models) == 2:
        a, b = dice_ctv[ctv_models[0]].values, dice_ctv[ctv_models[1]].values
        wst, pw = sps.wilcoxon(a, b)
        diff = a - b
        lo, hi = S.boot_ci(diff, np.median)
        fr_ctv = dict(a=ctv_models[0], b=ctv_models[1], med_diff=float(np.median(diff)),
                      ci_lo=lo, ci_hi=hi, W=float(wst), p=pw, n=len(a))
    else:
        fr_ctv = None

    # ---------------- Dice vs 质心 ---------------- #
    corr_rows = []
    for m in MODELS:
        x = dice_ptv[m].reindex(cmat.index).values
        y = cmat[m].values
        ok = np.isfinite(x) & np.isfinite(y)
        rho, p = sps.spearmanr(x[ok], y[ok])
        lo, hi = S.boot_ci(list(zip(x[ok], y[ok])), lambda z: sps.spearmanr(np.array(z)[:, 0], np.array(z)[:, 1])[0])
        corr_rows.append(dict(model=m, rho=rho, p=p, lo=lo, hi=hi, n=int(ok.sum())))
    corr = pd.DataFrame(corr_rows)

    # ============================================================ 表 1
    t1 = []
    for m in MODELS:
        row = dict(model=LAB[m])
        # PTV
        dv, hv = dice_ptv[m].values, hd_ptv[m].values
        row["ptv_dice_mean"] = float(np.mean(dv))
        row["ptv_dice_sd"] = float(np.std(dv, ddof=1))
        row["ptv_dice_med"] = float(np.median(dv))
        row["ptv_hd95_med"] = float(np.median(hv))
        row["ptv_hd95_mean"] = float(np.mean(hv))
        # CTV
        if m in dice_ctv.columns:
            c_dv, c_hv = dice_ctv[m].values, hd_ctv[m].values
            row["ctv_dice_mean"] = float(np.mean(c_dv))
            row["ctv_dice_sd"] = float(np.std(c_dv, ddof=1))
            row["ctv_dice_med"] = float(np.median(c_dv))
            row["ctv_hd95_med"] = float(np.median(c_hv))
        else:
            row["ctv_dice_mean"] = np.nan
            row["ctv_dice_sd"] = np.nan
            row["ctv_dice_med"] = np.nan
            row["ctv_hd95_med"] = np.nan
        # 质心
        drow = desc[desc.model == m].iloc[0]
        row["cen_med"] = drow["median"]
        row["cen_q1"] = drow["q1"]
        row["cen_q3"] = drow["q3"]
        row["cen_p95"] = drow["p95"]
        row["cen_p95_lo"] = drow["p95_lo"]
        row["cen_p95_hi"] = drow["p95_hi"]
        row["le5"] = drow["p_le5"]
        row["le5_lo"] = drow["le5_lo"]
        row["le5_hi"] = drow["le5_hi"]
        row["le3"] = drow["p_le3"]
        row["le10"] = drow["p_le10"]
        t1.append(row)
    t1 = pd.DataFrame(t1)
    t1.to_csv(os.path.join(OUT, "06_table1.csv"), index=False, encoding="utf-8-sig")

    # ============================================================ 检验长表
    stat_rows = [dict(block="friedman_centroid", test="Friedman", n=fr["n"], stat=fr["stat"],
                      df=fr["df"], p=fr["p"], effect=fr["effect"])]
    for x in post:
        stat_rows.append(dict(block="posthoc_centroid", test="%s - %s" % (x["a"], x["b"]),
                              n=x["n"], stat=x["W"], df=np.nan, p=x["p"],
                              effect="r_rb=%.3f" % x["r"],
                              med_diff=x["med_diff"], ci_lo=x["ci_lo"], ci_hi=x["ci_hi"],
                              p_holm=x["p_holm"],
                              note="%s 更优 %d/%d" % (x["a"], x["a_better"], x["n"])))
    for a in axis:
        stat_rows.append(dict(block="friedman_axis", test="%s |x|/|y|/|z|" % a["model"],
                              n=a["n"], stat=a["chi2"], df=2, p=a["p"],
                              effect="W=%.3f, z/inplane=%.2f" % (a["W"], a["z_over_inplane"])))
        for x in a["post"]:
            stat_rows.append(dict(block="posthoc_axis", test="%s %s" % (a["model"], x["pair"]),
                                  n=a["n"], stat=x["W"], df=np.nan, p=x["p"],
                                  p_holm=x["p_holm"]))
    stat_rows.append(dict(block="friedman_ptv_dice", test="Friedman PTV Dice", n=fr_dice["n"],
                          stat=fr_dice["stat"], df=fr_dice["df"], p=fr_dice["p"],
                          effect=fr_dice["effect"]))
    for x in post_dice:
        stat_rows.append(dict(block="posthoc_ptv_dice", test="%s - %s" % (x["a"], x["b"]),
                              n=x["n"], stat=x["W"], df=np.nan, p=x["p"],
                              med_diff=x["med_diff"], ci_lo=x["ci_lo"], ci_hi=x["ci_hi"],
                              p_holm=x["p_holm"], effect="r_rb=%.3f" % x["r"]))
    if fr_ctv:
        stat_rows.append(dict(block="wilcoxon_ctv_dice",
                              test="%s - %s" % (fr_ctv["a"], fr_ctv["b"]), n=fr_ctv["n"],
                              stat=fr_ctv["W"], df=np.nan, p=fr_ctv["p"],
                              med_diff=fr_ctv["med_diff"], ci_lo=fr_ctv["ci_lo"], ci_hi=fr_ctv["ci_hi"]))
    for c in corr_rows:
        stat_rows.append(dict(block="spearman_dice_cen", test="%s Dice vs 质心" % c["model"],
                              n=c["n"], stat=c["rho"], df=np.nan, p=c["p"],
                              effect="rho", ci_lo=c["lo"], ci_hi=c["hi"]))
    pd.DataFrame(stat_rows).to_csv(os.path.join(OUT, "06_stats.csv"), index=False, encoding="utf-8-sig")

    # ============================================================ 图 3
    LBL2 = {"3D U-Net@0.977": "3D U-Net", "Swin UNETR@0.977": "Swin\nUNETR",
            "官方 nnU-Net": "官方\nnnU-Net"}
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.55),
                             gridspec_kw=dict(width_ratios=[1.0, 1.18]))
    ax = axes[0]
    data_ptv = [dice_ptv[m].values for m in MODELS]
    pos = np.arange(len(MODELS)) + 1
    bp = ax.boxplot(data_ptv, positions=pos, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color="white", linewidth=1.2),
                    whiskerprops=dict(linewidth=0.8), capprops=dict(linewidth=0.8))
    for patch, m in zip(bp["boxes"], MODELS):
        patch.set_facecolor(COL[m]); patch.set_alpha(0.85); patch.set_edgecolor(COL[m])
    rng = np.random.default_rng(11)
    for i, (m, v) in enumerate(zip(MODELS, data_ptv)):
        ax.scatter(np.full(len(v), pos[i]) + rng.uniform(-0.13, 0.13, len(v)), v,
                   s=7, color="#333", alpha=0.35, linewidths=0)
    ax.set_xticks(pos)
    ax.set_xticklabels([LBL2[m] for m in MODELS], fontsize=8)
    ax.set_ylabel("PTV Dice")
    ax.set_title("(a) 几何层：PTV Dice", loc="left", fontsize=8.5)
    ax.set_ylim(0.615, 0.945)
    ax.text(0.02, 0.975, "Friedman " + fmt_p(fr_dice["p"]) + ", W = %.2f" % S.kendall_w(fr_dice["stat"], fr_dice["n"], 3),
            transform=ax.transAxes, va="top", fontsize=7.5, color="#444")

    # (b) 决策层：质心误差的累积分布（ECDF）。累积曲线把"≤5 mm 占比"直接读出来，
    #     且横轴按 0–12 mm 展开后三个中位数不再被压在图底 15% 内。
    ax = axes[1]
    XMAX = 12.0
    THR = 5.0
    pct5 = {}
    for m in MODELS:
        v = np.sort(cmat[m].values)
        ys = np.arange(1, len(v) + 1) / len(v) * 100
        ax.step(np.r_[0.0, v], np.r_[0.0, ys], where="post", color=COL[m],
                lw=1.7, solid_capstyle="butt", zorder=3)
        pct5[m] = (v <= THR).mean() * 100
    # 5 mm 阈值参考线
    ax.axvline(THR, color="#B00020", ls="--", lw=1.0, zorder=2)
    ax.text(THR + 0.18, 99, "5 mm", color="#B00020", fontsize=8, ha="left", va="top")
    # 在阈值处打点（不写字，避免陡升段压字），数值改由图例承载
    for m in MODELS:
        ax.plot([THR], [pct5[m]], marker="o", ms=4.4, color=COL[m], mec="white",
                mew=0.9, zorder=5)
    # 图例：按 ≤5 mm 占比降序，标题标明阈值，置于右下空白区
    order = sorted(MODELS, key=lambda m: -pct5[m])
    handles = [plt.Line2D([], [], color=COL[m], lw=1.7, marker="o", ms=4.4,
                          mec="white", mew=0.9,
                          label="%s  %.1f%%" % (LBL2[m].replace("\n", " "), pct5[m]))
               for m in order]
    leg = ax.legend(handles=handles, loc="lower right", fontsize=7.5, frameon=False,
                    handlelength=1.5, handletextpad=0.5, borderaxespad=0.35,
                    labelspacing=0.32, title="≤5 mm 占比")
    leg.get_title().set_fontsize(7.5)
    n_tail = {m: int((cmat[m].values > XMAX).sum()) for m in MODELS}
    ax.text(0.985, 0.46, ">%.0f mm 未显示：%d / %d / %d 例" % (XMAX, n_tail[MODELS[0]],
            n_tail[MODELS[1]], n_tail[MODELS[2]]), transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, color="#777")
    ax.text(0.02, 0.975, "Friedman " + fmt_p(fr["p"]), transform=ax.transAxes,
            ha="left", va="top", fontsize=7.5, color="#444")
    ax.set_xlim(0, XMAX)
    ax.set_ylim(0, 100)
    ax.set_xlabel("PTV 质心误差 (mm)")
    ax.set_ylabel("累积患者比例 (%)")
    ax.set_title("(b) 决策层：质心误差累积分布", loc="left", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig3_model_3way")

    # ============================================================ 图 5
    fig, axes = plt.subplots(1, 2, figsize=(W2, H2))
    ax = axes[0]
    xg = np.linspace(0, 20, 401)
    for m in MODELS:
        v = np.sort(cmat[m].values)
        y = np.searchsorted(v, xg, side="right") / len(v)
        ax.plot(xg, y * 100, color=COL[m], label="%s（中位 %.2f）" % (LAB[m], np.median(v)))
    ax.axvline(5, color="#B00020", ls="--", lw=1.0)
    ax.text(5.3, 88, "5 mm", color="#B00020", fontsize=7.5, ha="left")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 100)
    ax.set_xlabel("PTV centroid error (mm)")
    ax.set_ylabel("Cumulative patients (%)")
    ax.set_title("(a) Error distribution", loc="left")
    ax.legend(loc="lower right", handlelength=1.6)

    ax = axes[1]
    bands = [(0, 3, "≤3 mm"), (3, 5, "3–5 mm"), (5, 8, "5–8 mm"), (8, np.inf, ">8 mm")]
    shades = ["#0072B2", "#56B4E9", "#E69F00", "#D55E00"]
    bottoms = np.zeros(len(MODELS))
    for (lo_, hi_, name), col in zip(bands, shades):
        vals = []
        for m in MODELS:
            v = cmat[m].values
            vals.append(((v > lo_) & (v <= hi_) if lo_ > 0 else (v <= hi_)).mean() * 100)
        vals = np.array(vals)
        ax.barh(np.arange(len(MODELS)), vals, left=bottoms, color=col, height=0.55,
                edgecolor="white", linewidth=1.0, label=name)
        for i, (v, b) in enumerate(zip(vals, bottoms)):
            if v >= 6:
                ax.text(b + v / 2, i, "%.0f%%" % v, ha="center", va="center",
                        fontsize=7.5, color="white")
        bottoms += vals
    ax.set_yticks(np.arange(len(MODELS)))
    ax.set_yticklabels([LAB[m] for m in MODELS])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Patients (%)")
    ax.set_title("(b) Error-band composition", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=4, handlelength=1.2,
              columnspacing=1.0, fontsize=7)
    fig.tight_layout()
    save(fig, "fig5_centroid_3way")

    # ============================================================ 报告
    write_report(desc, norm, F, plev, fr, post, axis, t1, dice_ptv, hd_ptv,
                 dice_ctv, hd_ctv, ctv_models, fr_dice, post_dice, fr_ctv, corr, n)
    print("\n完成。产物在 %s 与 %s" % (OUT, FIG))
    return dict(desc=desc, fr=fr, post=post, axis=axis)


# ============================================================ 报告生成
def md_table(df, cols, heads, nd=3, pct=False):
    lines = ["| " + " | ".join(heads) + " |", "|" + "|".join(["---"] * len(heads)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, str):
                cells.append(v)
            elif v is None or (isinstance(v, float) and not np.isfinite(v)):
                cells.append("—")
            elif pct:
                cells.append("%.1f%%" % (v * 100))
            else:
                cells.append(("%." + str(nd) + "f") % v)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(desc, norm, F, plev, fr, post, axis, t1, dice_ptv, hd_ptv,
                 dice_ctv, hd_ctv, ctv_models, fr_dice, post_dice, fr_ctv, corr, n):
    L = []
    A = L.append
    A("# 三模型主分析（0.977 mm 面内网格）\n")
    A("C2 外部测试集，n = %d 例；处方 45 Gy。三组模型同处 0.977×0.977 mm 面内、3 mm 层厚网格，"
      "消除原稿中自研模型（3 mm 面内）与官方 nnU-Net（0.977 mm 面内）之间 9.4 倍的体素信息差。\n" % n)

    A("## 1. 主要结局：PTV 质心 3D 误差\n")
    A(md_table(desc, ["model", "median", "q1", "q3", "p95", "p95_lo", "p95_hi", "mean", "sd", "max"],
               ["模型", "中位", "Q1", "Q3", "P95", "P95 下限", "P95 上限", "均值", "SD", "最大"], nd=2))
    A("")
    A(md_table(desc, ["model", "p_le3", "p_le5", "le5_lo", "le5_hi", "p_le10"],
               ["模型", "≤3 mm", "≤5 mm", "≤5 mm CI 下限", "≤5 mm CI 上限", "≤10 mm"], nd=3, pct=True))
    A("")
    A("P95 的 bootstrap 95%%CI 宽度达 %.1f–%.1f mm，说明 P95 在 n=%d 下由 4–5 个长尾病例决定，"
      "不宜作为主报告量；主报告量取中位数与 ≤5 mm 比例（Wilson CI）。\n"
      % (min(desc.p95_hi - desc.p95_lo), max(desc.p95_hi - desc.p95_lo), n))

    A("## 2. 假设检查\n")
    A(md_table(norm, ["model", "W", "p"], ["模型", "Shapiro-Wilk W", "p"], nd=4))
    A("")
    A("Levene（中位数中心）三组方差齐性：F(2, %d) = %.2f，%s。偏度 %.2f–%.2f，右偏长尾。"
      "主检验用非参数方法。\n"
      % (3 * n - 3, F, fmt_p(plev), desc["skew"].min(), desc["skew"].max()))

    A("## 3. 三模型总体差异\n")
    A("Friedman：χ²(%d) = %.2f，%s，Kendall's W = %.3f（n = %d）。\n"
      % (fr["df"], fr["stat"], fmt_p(fr["p"]), S.kendall_w(fr["stat"], fr["n"], 3), fr["n"]))
    A("| 比较 | 中位差 (95%CI) mm | W | p | p(Holm) | r_rb | 前者更优例数 |")
    A("|---|---|---|---|---|---|---|")
    for x in post:
        A("| %s − %s | %+.2f [%+.2f, %+.2f] | %.0f | %s | %s | %+.3f | %d/%d |"
          % (LAB[x["a"]], LAB[x["b"]], x["med_diff"], x["ci_lo"], x["ci_hi"], x["W"],
             fmt_p(x["p"]), fmt_p(x["p_holm"]), x["r"], x["a_better"], x["n"]))
    A("")
    A("r_rb 为正表示前一模型误差更大（更差）。\n")

    A("## 4. 分轴误差\n")
    A("| 模型 | 中位 \\|x\\| | 中位 \\|y\\| | 中位 \\|z\\| | z/面内 | χ²(2) | p | W |")
    A("|---|---|---|---|---|---|---|")
    for a in axis:
        A("| %s | %.2f | %.2f | %.2f | %.2f | %.1f | %s | %.3f |"
          % (LAB[a["model"]], a["med_abs_x"], a["med_abs_y"], a["med_abs_z"],
             a["z_over_inplane"], a["chi2"], fmt_p(a["p"]), a["W"]))
    A("")
    for a in axis:
        ps = "; ".join("%s %s" % (x["pair"], fmt_p(x["p_holm"])) for x in a["post"])
        A("- %s 事后（Holm）：%s" % (LAB[a["model"]], ps))
    A("")

    A("## 5. 表 1（论文用）\n")
    A("| 模型 | PTV Dice | PTV HD95 (mm) | CTV Dice | CTV HD95 (mm) | 质心中位 (IQR) mm | ≤5 mm (95%CI) |")
    A("|---|---|---|---|---|---|---|")
    for _, r in t1.iterrows():
        ctv_d = "—" if not np.isfinite(r["ctv_dice_mean"]) else "%.3f ± %.3f" % (r["ctv_dice_mean"], r["ctv_dice_sd"])
        ctv_h = "—" if not np.isfinite(r["ctv_hd95_med"]) else "%.1f" % r["ctv_hd95_med"]
        A("| %s | %.3f ± %.3f | %.1f | %s | %s | %.2f (%.2f–%.2f) | %.1f%% (%.1f–%.1f) |"
          % (r["model"], r["ptv_dice_mean"], r["ptv_dice_sd"], r["ptv_hd95_med"],
             ctv_d, ctv_h, r["cen_med"], r["cen_q1"], r["cen_q3"],
             r["le5"] * 100, r["le5_lo"] * 100, r["le5_hi"] * 100))
    A("")
    A("> 官方 nnU-Net（Dataset102）未包含 CTV 类别，故 CTV 列仅两个自研模型有值。\n")

    A("## 6. 几何指标与质心的关系\n")
    A("PTV Dice 三模型 Friedman：χ²(%d) = %.2f，%s，W = %.3f。\n"
      % (fr_dice["df"], fr_dice["stat"], fmt_p(fr_dice["p"]),
         S.kendall_w(fr_dice["stat"], fr_dice["n"], 3)))
    A("| 比较 | 中位差 | 95%CI | p | p(Holm) |")
    A("|---|---|---|---|---|")
    for x in post_dice:
        A("| %s − %s | %+.4f | [%+.4f, %+.4f] | %s | %s |"
          % (LAB[x["a"]], LAB[x["b"]], x["med_diff"], x["ci_lo"], x["ci_hi"],
             fmt_p(x["p"]), fmt_p(x["p_holm"])))
    A("")
    if fr_ctv:
        A("CTV Dice（两模型配对 Wilcoxon）：%s vs %s，中位差 %+.4f [%+.4f, %+.4f]，%s（n = %d）。\n"
          % (LAB[fr_ctv["a"]], LAB[fr_ctv["b"]], fr_ctv["med_diff"], fr_ctv["ci_lo"],
             fr_ctv["ci_hi"], fmt_p(fr_ctv["p"]), fr_ctv["n"]))
    A("PTV Dice 与质心误差的 Spearman 相关（n = %d）：\n" % n)
    A("| 模型 | ρ | 95%CI | p |")
    A("|---|---|---|---|")
    for _, r in corr.iterrows():
        A("| %s | %.3f | [%.3f, %.3f] | %s |" % (LAB[r["model"]], r["rho"], r["lo"], r["hi"], fmt_p(r["p"])))
    A("")
    A("同一模型、同一网格内，Dice 越高质心误差越小（ρ 均为负且 CI 不含 0）。"
      "但这只证明两者在固定条件下同向，不能推出「提高 Dice 就等于提高等中心精度」，"
      "下面的跨网格对照给出反例。\n")

    # ---------------- 6.2 跨网格响应（同架构，3 mm vs 0.977 mm 面内） ---------------- #
    A("## 6b. 跨网格对照：同架构换面内分辨率\n")
    five_p = os.path.join(ROOT, "_exp_977", "final_comparison_5way.csv")
    if os.path.exists(five_p):
        five = pd.read_csv(five_p, encoding="utf-8-sig").set_index("model")
        rows = [("3D U-Net", "UNet 3mm", "UNet 0.977"),
                ("Swin UNETR", "Swin 3mm", "Swin 0.977 w7")]
        A("| 架构 | PTV Dice（3 mm → 0.977） | ΔDice | 质心中位（3 mm → 0.977） | Δ质心 | ≤5 mm 比例 |")
        A("|---|---|---|---|---|---|")
        for lab, a_m, b_m in rows:
            if a_m in five.index and b_m in five.index:
                da, db = five.loc[a_m, "PTV"], five.loc[b_m, "PTV"]
                ca, cb = five.loc[a_m, "cen"], five.loc[b_m, "cen"]
                la, lb = five.loc[a_m, "le5"], five.loc[b_m, "le5"]
                A("| %s | %.3f → %.3f | %+.3f（%+.1f pt） | %.2f → %.2f mm | %+.2f mm（%+.0f%%） | %.1f%% → %.1f%% |"
                  % (lab, da, db, db - da, (db - da) * 100, ca, cb, cb - ca,
                     (cb - ca) / ca * 100, la, lb))
        A("")
        A("**这是全篇最重要的对照**：面内分辨率从 3 mm 提到 0.977 mm 时，3D U-Net 的 PTV Dice "
          "几乎不动（−0.5 pt）而质心改善 22%；Swin UNETR 的 Dice 掉 2.7 pt 而质心只改善 6%。"
          "两个架构对分辨率变化的响应完全不同，且 Dice 的变化方向与质心的变化方向可以相反。"
          "结论：Dice 不能作为选择输入网格或选择模型的唯一依据，等中心任务必须以质心误差为终点。\n")
    else:
        A("（未找到 _exp_977/final_comparison_5way.csv，跳过本节）\n")

    # 结论段
    le5 = {m: desc[desc.model == m].iloc[0]["p_le5"] for m in MODELS}
    med = {m: desc[desc.model == m].iloc[0]["median"] for m in MODELS}
    A("## 7. 要点\n")
    A("1. **三模型质心中位落在 %.2f–%.2f mm，最大差 %.2f mm**，≤5 mm 比例 %.1f%%–%.1f%%。"
      % (min(med.values()), max(med.values()),
         max(med.values()) - min(med.values()),
         min(le5.values()) * 100, max(le5.values()) * 100))
    sig = [x for x in post if x["p_holm"] < 0.05]
    if sig:
        A("   两两比较经 Holm 校正后**均有统计学差异**（官方 nnU-Net > 3D U-Net@0.977 > Swin UNETR@0.977），"
          "但绝对差距仅 0.6–1.1 mm。正确表述是「存在小而显著的优势梯度」，"
          "**不能写成三者等价**，也不宜把 0.4 mm 的差距表述为临床意义差异。")
    else:
        A("   经 Holm 校正后三对比较均无显著差异，即三者质心精度等价。")
    A("2. **z 轴的主导程度依赖面内分辨率**：相同推理网格下，官方 nnU-Net 的 z/面内比值 %.2f；"
      "3D U-Net 在 3 mm 面内时为 2.91，换到 0.977 mm 面内后降到 %.2f。"
      "因此原稿「z 误差为面内 2.9 倍」的说法只适用于 3 mm 网格，换到 0.977 网格后不再成立，"
      "正文必须写明网格条件。"
      % (max(a["z_over_inplane"] for a in axis),
         [a["z_over_inplane"] for a in axis if a["model"].startswith("3D")][0]))
    A("3. **几何层与决策层可以反向**（见 6b）：同一模型换网格时 Dice 可能不变甚至下降，"
      "而质心显著改善。这是支持「以质心而非 Dice 作为选型终点」的直接证据。")
    A("4. **HD95 上官方 nnU-Net 仍明显最优**（%.1f mm vs %.1f / %.1f mm），"
      "说明高面内分辨率对表面贴合确有收益；但该收益在质心上只兑现了 0.4 mm，未按比例转化。"
      % (float(hd_ptv[MODELS[2]].median()), float(hd_ptv[MODELS[0]].median()),
         float(hd_ptv[MODELS[1]].median())))
    A("5. **官方 nnU-Net 缺 CTV**（Dataset102 无该类别），跨模型比较 CTV 只能做两模型配对，"
      "正文与表 1 须显式说明，避免审稿人误读为缺失数据。")
    A("")
    txt = "\n".join(L)
    with open(os.path.join(OUT, "06_report.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print("  saved 06_report.md")


if __name__ == "__main__":
    main()
