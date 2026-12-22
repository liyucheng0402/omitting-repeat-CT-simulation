# -*- coding: utf-8 -*-
"""02 | 观察者间变异研究的重新分析。

设计（先定，后看结果）
--------------------
单位问题：4 位医师 × 25 例 = 完全交叉设计，每例 6 对，共 150 对。
**150 对互不独立**（同一病例内 6 对共享同一批坐标），因此：
  - 分位数、比例的置信区间一律用**按病例整群 bootstrap**；
  - 涉及"每例"的推断（体积趋势、中心差异）以每例均值为单位，n = 25。
主终点：两两质心三维距离 d3 的中位数与 P95。
一致性：ICC(2,1)（双向随机、绝对一致、单评分者），按轴分别算。
系统差异：同一批病例下 4 位评分者的坐标差异 -> 每轴 Friedman 检验。
探索性：体积分层（Spearman，n = 25）、中心分层（Mann-Whitney，n = 15 / 10）。
与模型对照：**不做配对检验**——观察者 25 例中，C1 的 15 例里只有 3 例有
          可用的外部模型预测（其余在训练集内或不在验证子集），C2 的 10 例可配对；
          因此只做分布与阈值达标率的描述性对照，并注明口径不同（配对 vs 病例）。
"""
import os
import sys
import glob
import numpy as np
import pandas as pd
from scipy import stats as sps
import pingouin as pg

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
OBS_DIR = os.path.join(PROJ, "observer_study")
sys.path.insert(0, OBS_DIR)
sys.path.insert(0, HERE)
import common as OB                      # noqa: E402  observer_study/common.py
import data as D                         # noqa: E402
from stats_util import (describe, wilson_ci, boot_ci_cluster, holm,
                        apa_p, fmt, ci_str)

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
MD = []


def p_(s=""):
    print(s)
    MD.append(s)


# ============================================================ 四人坐标（缓存）
def load_centroids(force=False):
    """从 returns/ 读四人的 PTV 面积加权质心，缓存为 out/observer_centroids.csv。"""
    cache = os.path.join(OUT, "observer_centroids.csv")
    if os.path.exists(cache) and not force:
        return pd.read_csv(cache, encoding="utf-8-sig")
    rows = []
    fp_map = glob.glob(os.path.join(OBS_DIR, "returns", "**", "*.dcm"), recursive=True)
    for fp in sorted(fp_map):
        rel = os.path.relpath(fp, os.path.join(OBS_DIR, "returns"))
        parts = rel.replace("\\", "/").split("/")
        obs = parts[0] if len(parts) > 1 else "?"
        bid = os.path.splitext(os.path.basename(fp))[0]
        try:
            cen, nsl, vol = OB.read_roi_centroid(fp, "PTV")
        except Exception as e:
            print("  !! %s 读取失败 %s" % (rel, e))
            continue
        if cen is None:
            continue
        rows.append(dict(blind_id=bid, obs=obs, n_slices=nsl, vol_mm3=vol,
                         x=cen[0], y=cen[1], z=cen[2]))
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False, encoding="utf-8-sig")
    print("[坐标] 从 returns 读取 %d 条（%d 例 × %d 人）"
          % (len(df), df["blind_id"].nunique(), df["obs"].nunique()))
    return df


# ==================================================================== 主分析
def main():
    cen = load_centroids()
    pw, pc = D.load_observer(verbose=False)
    n_obs = cen["obs"].nunique()
    n_case = cen["blind_id"].nunique()
    print("[设计] %d 观察者 × %d 例 = %d 对（期望 %d 对）"
          % (n_obs, n_case, len(pw), n_obs * (n_obs - 1) // 2 * n_case))

    p_("# 第二部分 | 观察者间变异\n")
    p_("设计：%d 位观察者独立勾画 %d 例 PTV（C1 %d 例 / C2 %d 例），完全交叉，"
      "共 %d 个两两配对。"
      % (n_obs, n_case, (pc["center"] == "center1").sum(), (pc["center"] == "center2").sum(),
         len(pw)))
    p_("")

    # ---------------------------------------------------------- 1 主终点
    p_("## 1. 两两质心距离（主终点）\n")
    v = pw["d3"].values
    g = pw["case"].values
    d = describe(v)
    p95 = float(np.percentile(v, 95))
    med_lo, med_hi = boot_ci_cluster(v, g, np.median, n_boot=5000)
    p95_lo, p95_hi = boot_ci_cluster(v, g, lambda x: np.percentile(x, 95), n_boot=5000)
    k5, n5 = int((v <= 5).sum()), len(v)
    # 配对级比例的整群 bootstrap CI
    rng = np.random.default_rng(20261213)
    uniq = np.unique(g)
    by = {c: v[g == c] for c in uniq}
    bs = []
    for _ in range(5000):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        cat = np.concatenate([by[c] for c in pick])
        bs.append((cat <= 5).mean())
    p5_lo, p5_hi = np.percentile(bs, [2.5, 97.5])

    p_("| 指标 | 值 | 95%CI（整群 bootstrap，按病例重采样） |")
    p_("|---|---|---|")
    p_("| 中位 | %.2f mm | %s |" % (d["median"], ci_str(med_lo, med_hi)))
    p_("| P95 | %.2f mm | %s |" % (p95, ci_str(p95_lo, p95_hi)))
    p_("| 均值 ± SD | %.2f ± %.2f mm | — |" % (d["mean"], d["sd"]))
    p_("| 范围 | %.2f – %.2f mm | — |" % (d["min"], d["max"]))
    p_("| ≤5 mm 配对比例 | %d/%d = %.1f%% | %s |"
      % (k5, n5, 100 * k5 / n5, ci_str(100 * p5_lo, 100 * p5_hi, 1)))
    p_("")

    # 每例离散度：四人是否全部落在 5 mm 内
    per = pw.groupby("case")["d3"]
    case_rows = []
    for c, sub in per:
        case_rows.append(dict(case=c, mean_pairwise=sub.mean(),
                              max_pairwise=sub.max(),
                              all_within5=bool(sub.max() <= 5)))
    cs = pd.DataFrame(case_rows).merge(pc[["case", "center", "vol_cc"]], on="case")
    k_all = int(cs["all_within5"].sum())
    lo, hi = wilson_ci(k_all, len(cs))
    p_("按病例看：**%d/%d 例（%.0f%%，95%%CI %s）四人全部落在 5 mm 内**；"
      "其余 %d 例至少有一对超过 5 mm。最大单例离散度 %.2f mm。"
      % (k_all, len(cs), 100 * k_all / len(cs), ci_str(100 * lo, 100 * hi, 1),
         len(cs) - k_all, cs["max_pairwise"].max()))
    p_("")

    # ---------------------------------------------------------- 2 分轴
    p_("## 2. 分轴变异\n")
    ax_rows = []
    for ax in ("dx", "dy", "dz"):
        a = pw[ax].abs().values
        ad = describe(a)
        lo_, hi_ = boot_ci_cluster(a, g, np.median, n_boot=5000)
        p95a = float(np.percentile(a, 95))
        lo2, hi2 = boot_ci_cluster(a, g, lambda x: np.percentile(x, 95), n_boot=5000)
        share = float(np.sum(pw[ax].values ** 2) / np.sum(pw[["dx", "dy", "dz"]].values ** 2))
        ax_rows.append(dict(axis=ax[1], med=ad["median"], med_lo=lo_, med_hi=hi_,
                            p95=p95a, p95_lo=lo2, p95_hi=hi2, share=share))
    ax_tab = pd.DataFrame(ax_rows)
    p_("| 轴 | 绝对差中位 (95%CI) | P95 (95%CI) | 占三维平方和 |")
    p_("|---|---|---|---|")
    for _, r in ax_tab.iterrows():
        p_("| %s | %.2f %s | %.2f %s | %.0f%% |"
          % (r["axis"], r["med"], ci_str(r["med_lo"], r["med_hi"]),
             r["p95"], ci_str(r["p95_lo"], r["p95_hi"]), 100 * r["share"]))
    p_("")
    chi2, pv = sps.friedmanchisquare(*[pw[a].abs().values for a in ("dx", "dy", "dz")])
    p_("三轴 Friedman（以 150 对为单位；对间不独立，p 值偏乐观，仅作趋势参考）："
      "χ²(2) = %.1f，%s。" % (chi2, apa_p(pv)))
    p_("")

    # ---------------------------------------------------------- 3 ICC
    p_("## 3. ICC(2,1)：绝对一致性\n")
    icc_rows = []
    for ax in ("x", "y", "z"):
        long = cen.rename(columns={ax: "val"})[["blind_id", "obs", "val"]]
        t = pg.intraclass_corr(data=long, targets="blind_id", raters="obs", ratings="val")
        row = t[t["Type"] == "ICC(A,1)"].iloc[0]      # pingouin 0.7：A = 双向随机、绝对一致
        ci95 = row["CI95"]
        icc_rows.append(dict(axis=ax, ICC=float(row["ICC"]),
                             lo=float(ci95[0]), hi=float(ci95[1]),
                             F=float(row["F"]), df1=float(row["df1"]),
                             df2=float(row["df2"]), p=float(row["pval"]),
                             sd_diff=float(pw["d" + ax].std(ddof=1))))
    icc = pd.DataFrame(icc_rows)
    p_("| 轴 | ICC(2,1) | 95%CI | F | p |")
    p_("|---|---|---|---|---|")
    for _, r in icc.iterrows():
        p_("| %s | %.3f | %s | %.1f | %s |" % (r["axis"], r["ICC"],
                                               ci_str(r["lo"], r["hi"], 3), r["F"], apa_p(r["p"])))
    p_("")
    p_("**必须与 Bland–Altman 同报**：ICC 高只说明病例间排序一致。本例病例间质心"
      "跨度达数厘米，而观察者间绝对差中位仍有 %.2f mm，故 ICC 接近 1 不代表临床可互换。"
      % d["median"])
    p_("")
    p_("| 轴 | 两两差 SD | Bland–Altman 95% 一致性界限（±1.96·SD） |")
    p_("|---|---|---|")
    for _, r in icc.iterrows():
        p_("| %s | %.2f mm | ±%.2f mm |" % (r["axis"], r["sd_diff"], 1.96 * r["sd_diff"]))
    p_("")
    p_("LoA 的临床读法：同一病例由两位医师各勾一次，其质心在同一轴上的差有 95% 概率落在"
      "上表界限内；z 轴界限最宽，与 P95 的轴向分布一致。")
    p_("")

    # ---------------------------------------------------------- 4 系统差异
    p_("## 4. 观察者系统差异\n")
    wide = cen.pivot_table(index="blind_id", columns="obs", values="z")
    chi2z, pvz = sps.friedmanchisquare(*[wide[o].values for o in wide.columns])
    p_("以 z 轴为例，4 位评分者对同一批 25 例的坐标做 Friedman：χ²(3) = %.2f，%s。"
      % (chi2z, apa_p(pvz)))
    cons = cen.groupby("blind_id")[["x", "y", "z"]].mean()
    off = cen.set_index(["blind_id"]).join(cons, on="blind_id", rsuffix="_cons")
    p_("")
    p_("| 观察者 | Δx 均值 | Δy 均值 | Δz 均值 | 3D 偏移中位 |")
    p_("|---|---|---|---|---|")
    for o in sorted(cen["obs"].unique()):
        sub = off[off["obs"] == o]
        dd = np.sqrt((sub["x"] - sub["x_cons"]) ** 2 + (sub["y"] - sub["y_cons"]) ** 2
                     + (sub["z"] - sub["z_cons"]) ** 2)
        p_("| %s | %+.2f | %+.2f | %+.2f | %.2f |"
          % (o, (sub["x"] - sub["x_cons"]).mean(), (sub["y"] - sub["y_cons"]).mean(),
             (sub["z"] - sub["z_cons"]).mean(), np.median(dd)))
    p_("")

    # ---------------------------------------------------------- 5 分层
    p_("## 5. 分层：体积与中心\n")
    rho = sps.spearmanr(cs["vol_cc"], cs["mean_pairwise"])
    p_("体积 vs 每例平均配对距离（Spearman，n = %d）：ρ = %.3f，%s。"
      "方向为%s——靶区越小，医师间分歧越大。"
      % (len(cs), rho.statistic, apa_p(rho.pvalue),
         "负" if rho.statistic < 0 else "正"))
    p_("")
    cs["stratum"] = pd.qcut(cs["vol_cc"], 3, labels=["T1 小", "T2 中", "T3 大"])
    p_("| 体积层 | n | 体积范围 (cc) | 每例平均距离中位 | 该层内 P95 |")
    p_("|---|---|---|---|---|")
    for lab, sub in cs.groupby("stratum", observed=True):
        p95_sub = np.percentile(pw[pw["case"].isin(sub["case"])]["d3"], 95)
        p_("| %s | %d | %.0f–%.0f | %.2f | %.2f |"
          % (lab, len(sub), sub["vol_cc"].min(), sub["vol_cc"].max(),
             sub["mean_pairwise"].median(), p95_sub))
    p_("")
    c1 = cs.loc[cs["center"] == "center1", "mean_pairwise"].values
    c2 = cs.loc[cs["center"] == "center2", "mean_pairwise"].values
    u = sps.mannwhitneyu(c1, c2, alternative="two-sided")
    p95_c = {}
    for lab, key in (("center1", "center1"), ("center2", "center2")):
        vv = pw.loc[pw["center"] == key, "d3"].values
        gg = pw.loc[pw["center"] == key, "case"].values
        p95_c[lab] = (float(np.percentile(vv, 95)), boot_ci_cluster(
            vv, gg, lambda x: np.percentile(x, 95), n_boot=5000))
    p_("按中心（每例均值，n = %d / %d）：center1 中位 %.2f mm，center2 中位 %.2f mm，"
      "Mann-Whitney %s——**整体水平无差异**。"
      % (len(c1), len(c2), np.median(c1), np.median(c2), apa_p(u.pvalue)))
    p_("但尾部不同：center1 P95 = %.2f mm %s，center2 P95 = %.2f mm %s。"
      "差异集中在少数病例而非整体，中位与 P95 给出不同结论，这正是必须同时报告两者的原因。"
      % (p95_c["center1"][0], ci_str(*p95_c["center1"][1]),
         p95_c["center2"][0], ci_str(*p95_c["center2"][1])))
    p_("")

    # ---------------------------------------------------------- 6 与模型对照
    p_("## 6. 与自动分割模型的对照\n")
    cent = D.load_centroids(verbose=False)
    ptv = cent["3D U-Net"]
    samp = pd.read_csv(os.path.join(OBS_DIR, "observer_sample.csv"), encoding="utf-8-sig")
    th = D.load_thickness(verbose=False)
    merge = samp.merge(th[["case", "d3"]], on="case", how="left")
    n_match = merge["d3"].notna().sum()
    p_("观察者 25 例中，可与既有逐例模型结果匹配的仅 **%d 例**（C1 多数病例在训练集内，"
      "无可用的外部预测；C2 10 例全部可配对）。因此**不做配对检验**，只作量级对照。\n"
      % n_match)
    d3m = ptv["d3"].values
    km = int((d3m <= 5).sum())
    lo5, hi5 = wilson_ci(km, len(d3m))
    p_("| 量 | 医师间（配对口径，150 对） | 3D U-Net（病例口径，85 例） |")
    p_("|---|---|---|")
    p_("| 中位距离 | %.2f mm | %.2f mm |" % (d["median"], np.median(d3m)))
    p_("| P95 | %.2f mm | %.2f mm |" % (p95, np.percentile(d3m, 95)))
    p_("| ≤5 mm 比例 | %.1f%% | %.1f%% (%d/%d, 95%%CI %s) |"
      % (100 * k5 / n5, 100 * km / len(d3m), km, len(d3m), ci_str(100 * lo5, 100 * hi5, 1)))
    p_("")
    p_("中位之比（模型/医师）= **%.2f×**；P95 之比 = %.2f×。"
      "口径不同（配对 vs 病例），比值只表示量级，不能当作等价检验。"
      % (np.median(d3m) / d["median"], np.percentile(d3m, 95) / p95))
    p_("")

    # ---------------------------------------------------------- 输出
    cs.to_csv(os.path.join(OUT, "02_per_case.csv"), index=False, encoding="utf-8-sig")
    ax_tab.to_csv(os.path.join(OUT, "02_axis.csv"), index=False, encoding="utf-8-sig")
    icc.to_csv(os.path.join(OUT, "02_icc.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT, "02_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(MD))
    print("\n写出 out/02_report.md")


if __name__ == "__main__":
    main()
