# -*- coding: utf-8 -*-
"""01 | 模型定位精度与分割质量的重新分析。

设计（先定，后看结果）
--------------------
主终点      : PTV 质心三维误差 d3（mm），85 例外部测试集，四模型完全配对。
主检验      : 4 个相关样本 -> Friedman 检验；事后 6 对 -> Wilcoxon 符号秩 + Holm 校正。
主效应量    : Kendall's W（全局）、秩二列相关 r_rb（每对）、中位差 + 配对 bootstrap 95%CI。
次终点      : 分轴 |err_x|/|err_y|/|err_z|，同病例内三轴相关 -> 每个模型单独 Friedman。
探索性      : 层厚（C1 5mm 验证集 20 例 vs C2 3mm 外部 85 例，独立样本，混杂不可排除）。
分割质量    : 9 个共同 ROI 的 Dice/HD95，每 ROI 内 4 模型 Friedman + 事后 Holm。
关联        : PTV Dice 与 d3 的 Spearman（检验"分割好是否定位准"）。

为什么主检验用非参数：d3 右偏严重（偏度 > 1.5），且存在 27–36 mm 的长尾病例；
配对 t 仅作敏感性参考，不用于结论。
"""
import os
import numpy as np
import pandas as pd
from scipy import stats as sps
import pingouin as pg

import data as D
from stats_util import (describe, proportion_le, boot_ci, holm, kendall_w,
                        rbc_from_wilcoxon, rbc_from_mwu, apa_p, fmt, ci_str)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)

MODELS = ["3D U-Net", "Swin UNETR", "nnUNet(自研)", "官方 nnU-Net"]
MD = []          # 报告片段累积


def p_(s=""):
    print(s)
    MD.append(s)


def paired_boot_med_ci(a, b, n_boot=5000, seed=20261213):
    """配对 bootstrap：按病例重采样，给中位差的 95%CI。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    dif = np.median(a[idx] - b[idx], axis=1)
    return float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))


# ==================================================================== 1 描述
def part_descriptive(mat):
    p_("## 1. 质心定位精度：描述统计（C2 外部测试集，n = 85）\n")
    rows = []
    for m in MODELS:
        v = mat[m].values
        d = describe(v)
        d["model"] = m
        for thr in (3, 5, 10):
            k, n, pr, lo, hi = proportion_le(v, thr)
            d["le%d_k" % thr] = k
            d["le%d_pct" % thr] = 100 * pr
            d["le%d_lo" % thr] = 100 * lo
            d["le%d_hi" % thr] = 100 * hi
        rows.append(d)
    desc = pd.DataFrame(rows)

    # P95 的 bootstrap CI（分位数统计量，普通 bootstrap 即可，病例独立）
    for i, m in enumerate(MODELS):
        v = mat[m].values
        lo, hi = boot_ci(v, lambda x: np.percentile(x, 95), n_boot=5000)
        desc.loc[i, "p95_lo"], desc.loc[i, "p95_hi"] = lo, hi

    desc.to_csv(os.path.join(OUT, "01_centroid_descriptive.csv"), index=False, encoding="utf-8-sig")

    p_("| 模型 | 中位 | IQR | P95 (95%CI) | 均值±SD | 偏度 | ≤3 mm | ≤5 mm | ≤10 mm |")
    p_("|---|---|---|---|---|---|---|---|---|")
    for _, r in desc.iterrows():
        p_("| %s | %.2f | %.2f–%.2f | %.2f %s | %.2f±%.2f | %.2f | %.1f%% | %.1f%% | %.1f%% |"
           % (r["model"], r["median"], r["q1"], r["q3"], r["p95"],
              "(" + ci_str(r["p95_lo"], r["p95_hi"]) + ")", r["mean"], r["sd"], r["skew"],
              r["le3_pct"], r["le5_pct"], r["le10_pct"]))
    p_("")
    p_("**P95 在 n = 85 下并不稳定**：四个模型 P95 的 bootstrap 95%CI 宽度达 11–19 mm"
      "（如 3D U-Net 的 14.33 mm，CI 10.61–29.59）。原因是 P95 落在第 81 个次序统计量附近，"
      "只由 4–5 个长尾病例决定，去掉一例就会明显移动。")
    p_("")
    p_("因此本报告的主报告量是**中位数 + 阈值达标率（≤5 mm 比例，附 Wilson CI）**；"
      "P95 只作尾部描述，必须带 CI，且不宜单独用来下结论或与另一组的 P95 做点值比较。")
    p_("")
    return desc


# ============================================================== 2 假设检查
def part_assumptions(mat):
    p_("## 2. 假设检查\n")
    p_("| 模型 | Shapiro-Wilk W | p | 结论 |")
    p_("|---|---|---|---|")
    for m in MODELS:
        v = mat[m].values
        w, pv = sps.shapiro(v)
        p_("| %s | %.4f | %s | %s |" % (m, w, apa_p(pv),
                                    "拒绝正态（右偏）" if pv < 0.05 else "不拒绝正态"))
    lev = sps.levene(*[mat[m].values for m in MODELS], center="median")
    p_("")
    p_("Levene（Brown-Forsythe，中位数中心）检验四组方差齐性：F(%d, %d) = %.2f，%s。"
      % (len(MODELS) - 1, len(mat) - len(MODELS), lev.statistic, apa_p(lev.pvalue)))
    p_("")
    p_("偏度均在 %.2f–%.2f，且最大值 %.1f mm 远超中位数，属典型右偏长尾。"
      "结论：主检验采用非参数方法（Friedman + Wilcoxon），配对 t 仅作敏感性参考；"
      "报告以中位数与分位数为准，均值±SD 只用于与既有文献对照。"
      % (mat.skew().min(), mat.skew().max(), mat.values.max()))
    p_("")


# ================================================== 3 四模型全局 + 事后比较
def part_friedman(mat):
    p_("## 3. 四模型总体差异（Friedman 检验 + Holm 事后）\n")
    cols = [mat[m].values for m in MODELS]
    chi2, pv = sps.friedmanchisquare(*cols)
    n, k = mat.shape
    W = kendall_w(chi2, n, k)
    p_("Friedman：χ²(%d) = %.2f，%s，Kendall's W = %.3f（小-中等效应，说明四模型的病例内排序部分一致但不完全）。"
      % (k - 1, chi2, apa_p(pv), W))
    p_("")

    pairs = [(a, b) for i, a in enumerate(MODELS) for b in MODELS[i + 1:]]
    rows = []
    for a, b in pairs:
        x, y = mat[a].values, mat[b].values
        r = pg.wilcoxon(x, y, alternative="two-sided")
        stat = float(r["W_val"].values[0])
        pw = float(r["p_val"].values[0])
        rbc = rbc_from_wilcoxon(x, y)
        tt = sps.ttest_rel(x, y)
        dz = float(np.mean(x - y) / np.std(x - y, ddof=1))
        lo, hi = paired_boot_med_ci(x, y)
        rows.append(dict(pair="%s − %s" % (a, b), n=n,
                         med_diff=float(np.median(x - y)), med_lo=lo, med_hi=hi,
                         mean_diff=float(np.mean(x - y)),
                         W=stat, p=pw, rbc=rbc, p_t=float(tt.pvalue), dz=dz,
                         n_a_better=int((x < y).sum()), n_b_better=int((y < x).sum())))
    tests = pd.DataFrame(rows)
    tests["p_holm"] = holm(tests["p"].values)
    tests.to_csv(os.path.join(OUT, "01_centroid_posthoc.csv"), index=False, encoding="utf-8-sig")

    p_("| 比较 | 中位差 (95%CI) | W | p | p(Holm) | r_rb | 前者更优例数 |")
    p_("|---|---|---|---|---|---|---|")
    for _, r in tests.iterrows():
        p_("| %s | %+.2f %s | %.0f | %s | %s | %+.3f | %d/%d |"
           % (r["pair"], r["med_diff"], ci_str(r["med_lo"], r["med_hi"]),
              r["W"], apa_p(r["p"]), apa_p(r["p_holm"]), r["rbc"],
              r["n_a_better"], n))
    p_("")
    p_("注：r_rb 为配对秩二列相关（正 = 前一个模型误差更大、更差；负 = 前一个更优）。按 Cohen 惯例 |r|≈.1/.3/.5 为小/中/大。")
    p_("")
    return tests, W


# ====================================================== 4 分轴误差（每模型内）
def part_axis(cent, common):
    p_("## 4. 分轴误差：同病例三轴比较\n")
    rows = []
    for m in MODELS:
        df = cent[m].set_index(cent[m]["case_id"].astype(str).str.strip()).reindex(common)
        ax = [np.abs(df["err_" + a].values) for a in "xyz"]
        chi2, pv = sps.friedmanchisquare(*ax)
        W = kendall_w(chi2, len(common), 3)
        rec = dict(model=m, chi2=chi2, p=pv, W=W,
                   med_x=float(np.median(ax[0])), med_y=float(np.median(ax[1])),
                   med_z=float(np.median(ax[2])),
                   p95_x=float(np.percentile(ax[0], 95)), p95_y=float(np.percentile(ax[1], 95)),
                   p95_z=float(np.percentile(ax[2], 95)),
                   z_share_of_3d=float(np.sum(ax[2] ** 2) / np.sum(ax[0] ** 2 + ax[1] ** 2 + ax[2] ** 2)))
        # 事后：z vs x、z vs y、x vs y，Holm
        ps, lbls = [], []
        for i, j, l in [(2, 0, "z−x"), (2, 1, "z−y"), (1, 0, "y−x")]:
            w = pg.wilcoxon(ax[i], ax[j])
            ps.append(float(w["p_val"].values[0])); lbls.append(l)
        adj = holm(ps)
        for l, q, qa in zip(lbls, ps, adj):
            rec["p_" + l] = q
            rec["ph_" + l] = qa
        rows.append(rec)
    ax_tab = pd.DataFrame(rows)
    ax_tab.to_csv(os.path.join(OUT, "01_axis_tests.csv"), index=False, encoding="utf-8-sig")

    p_("| 模型 | 中位 \\|x\\| | 中位 \\|y\\| | 中位 \\|z\\| | χ²(2) | p | Kendall's W | z 占三维平方误差 |")
    p_("|---|---|---|---|---|---|---|---|")
    for _, r in ax_tab.iterrows():
        p_("| %s | %.2f | %.2f | %.2f | %.1f | %s | %.3f | %.0f%% |"
           % (r["model"], r["med_x"], r["med_y"], r["med_z"], r["chi2"], apa_p(r["p"]),
              r["W"], 100 * r["z_share_of_3d"]))
    p_("")
    p_("事后（Holm）z vs x、z vs y 的 p 值：")
    for _, r in ax_tab.iterrows():
        p_("- %s：z−x %s，z−y %s，y−x %s"
           % (r["model"], apa_p(r["ph_z−x"]), apa_p(r["ph_z−y"]), apa_p(r["ph_y−x"])))
    p_("")
    return ax_tab


# ============================================================== 5 层厚泛化
def part_thickness():
    th = D.load_thickness(verbose=False)
    a = th.loc[th["center"] == "C1_5mm", "d3"].values
    b = th.loc[th["center"] == "C2_3mm", "d3"].values
    u = sps.mannwhitneyu(a, b, alternative="two-sided")
    rbc = rbc_from_mwu(u.statistic, len(a), len(b))
    # 分轴按层厚归一化：z 误差 / 层厚
    z5 = np.abs(th.loc[th["center"] == "C1_5mm", "err_z"].values) / 5.0
    z3 = np.abs(th.loc[th["center"] == "C2_3mm", "err_z"].values) / 3.0
    u2 = sps.mannwhitneyu(z5, z3, alternative="two-sided")
    z5_abs = float(np.median(np.abs(th.loc[th["center"] == "C1_5mm", "err_z"].values)))
    z3_abs = float(np.median(np.abs(th.loc[th["center"] == "C2_3mm", "err_z"].values)))

    p_("## 5. 层厚泛化（探索性）\n")
    p_("两组为**独立样本且来自不同中心**：C1 为内部验证集 20 例（层厚 5 mm，未参与训练），"
      "C2 为外部测试集 85 例（层厚 3 mm）。因此本比较反映的是"
      "「层厚 + 中心/病例构成」的合成差异，不能单独归因于层厚。\n")
    p_("| 组 | n | 中位 | IQR | P95 | ≤5 mm |")
    p_("|---|---|---|---|---|---|")
    for lab, v in (("C1 · 5 mm", a), ("C2 · 3 mm", b)):
        d = describe(v)
        k, n_, pr, lo, hi = proportion_le(v, 5)
        p_("| %s | %d | %.2f | %.2f–%.2f | %.2f | %.1f%% %s |"
           % (lab, d["n"], d["median"], d["q1"], d["q3"], d["p95"], 100 * pr,
              "(" + ci_str(100 * lo, 100 * hi) + ")"))
    p_("")
    p_("Mann-Whitney U = %.0f，%s，秩二列相关 r_rb = %+.3f（正 = 5 mm 组误差更大）。"
      % (u.statistic, apa_p(u.pvalue), rbc))
    p_("")
    p_("**这个比较给出的是反直觉的结果，必须照实处理。** 若 z 方向误差真由扫描层厚决定，"
      "5 mm 组的 |err_z| 应约为 3 mm 组的 1.67 倍（5/3）。实测：5 mm 组 %.2f mm、"
      "3 mm 组 %.2f mm，比值 %.2f，几乎相同；按层厚归一后为 %.2f 层 vs %.2f 层（%s）。"
      % (z5_abs, z3_abs, z5_abs / z3_abs if z3_abs else np.nan,
         np.median(z5), np.median(z3), apa_p(u2.pvalue)))
    p_("")
    p_("两种解释同时成立，本数据分不开，这一点必须写清楚：")
    p_("")
    p_("1. **推理网格解释**。所有病例在推前统一重采样到 3×3×3 mm 各向同性网格"
      "（`config.target_spacing`），两组进入网络时 z 间距相同。质心是体积分型量，"
      "线性插值不改变其位置（保持一阶矩），因此原始层厚 5 mm 与 3 mm 在质心上"
      "本来就不该产生 1.67 倍的差别——这与实测一致，也与论文自身观察到的"
      "「Dice 从 0.861 降到 0.808、质心只从 4.37 到 4.79」一致：层厚影响边界细节，"
      "不影响积分型中心。")
    p_("2. **混杂抵消解释**。C1 是内部验证集（同中心、同设备、同分布，误差天然偏小），"
      "而 5 mm 层厚使误差偏大；两个方向相反的效应叠加，可能互相抵消，"
      "使「层厚效应」在本设计中无法被单独估计。")
    p_("")
    p_("**对论文的含义（重要）**：现有表述「即使重采样至 3 mm 各向同性，"
      "原始 CT 层厚仍主导 z 轴误差」（Results/Discussion/结论 2 均有）"
      "在因果上未被本研究检验——因为 z 误差 2.9 倍于面内，既可归因于扫描层厚，"
      "也可归因于推理网格 z 间距与 z 方向的目标尺度，二者在当前设计下共线。"
      "建议改写为「z 方向误差显著大于面内（2.9 倍），其来源为 z 方向分辨率"
      "（扫描层厚与推理网格共同作用），本研究无法分离二者」。"
      "若要分离，需在同一中心内做多层厚重建（同一批患者重建 1/3/5 mm），这是唯一干净的方案。")
    p_("")
    return dict(u=u, rbc=rbc, a=a, b=b, z_norm_p=u2.pvalue,
                z5_abs=z5_abs, z3_abs=z3_abs)


# ============================================================== 6 分割质量
def part_segmentation():
    long = D.load_dice(verbose=False)
    rois = [r for r in D.ROIS if r != "Body"]     # 官方 nnU-Net 无 Body
    p_("## 6. 分割质量（Dice / HD95，9 个共同 ROI）\n")
    rows, tests = [], []
    for roi in rois:
        sub = long[long["roi"] == roi]
        wide = sub.pivot_table(index="case_id", columns="model", values="dice")
        wide = wide.dropna()
        if wide.shape[0] < 10 or wide.shape[1] < 4:
            continue
        cols = [wide[m].values for m in MODELS]
        chi2, pv = sps.friedmanchisquare(*cols)
        rec = dict(roi=roi, n=len(wide), chi2=chi2, p=pv, W=kendall_w(chi2, len(wide), 4))
        for m in MODELS:
            rec["dice_" + m] = float(np.median(wide[m].values))
        # HD95 同步
        wideh = sub.pivot_table(index="case_id", columns="model", values="hd95_mm").dropna()
        rec["hd95_PTV" if roi == "PTV" else "hd95_" + roi] = float(np.median(wideh["3D U-Net"])) \
            if "3D U-Net" in wideh else np.nan
        rows.append(rec)
        for i, a in enumerate(MODELS):
            for b in MODELS[i + 1:]:
                pair = wide[[a, b]].dropna()
                if len(pair) < 10:
                    continue
                w = pg.wilcoxon(pair[a].values, pair[b].values)
                tests.append(dict(roi=roi, pair="%s − %s" % (a, b), n=len(pair),
                                  med_diff=float(np.median(pair[a].values - pair[b].values)),
                                  p=float(w["p_val"].values[0]),
                                  rbc=rbc_from_wilcoxon(pair[a].values, pair[b].values)))
    seg = pd.DataFrame(rows)
    segt = pd.DataFrame(tests)
    if len(segt):
        segt["p_holm"] = holm(segt["p"].values)
        segt.to_csv(os.path.join(OUT, "01_seg_posthoc.csv"), index=False, encoding="utf-8-sig")
    seg.to_csv(os.path.join(OUT, "01_seg_friedman.csv"), index=False, encoding="utf-8-sig")

    p_("| ROI | n | 3D U-Net | Swin | nnUNet(自研) | 官方 | χ²(3) | p | W |")
    p_("|---|---|---|---|---|---|---|---|---|")
    for _, r in seg.iterrows():
        p_("| %s | %d | %.3f | %.3f | %.3f | %.3f | %.1f | %s | %.3f |"
           % (r["roi"], r["n"], r["dice_3D U-Net"], r["dice_Swin UNETR"],
              r["dice_nnUNet(自研)"], r["dice_官方 nnU-Net"], r["chi2"], apa_p(r["p"]), r["W"]))
    p_("")
    p_("表中为 Dice 中位数。PTV 上四模型差异%s（%s）。"
      % ("显著" if seg.loc[seg.roi == "PTV", "p"].values[0] < 0.05 else "不显著",
         apa_p(seg.loc[seg.roi == "PTV", "p"].values[0])))
    p_("")
    p_("> **口径警告（必须先解决再写进论文）**：官方 nnU-Net 的 OAR Dice 明显低于三个自研模型"
      "（如膀胱 0.690 vs 0.909、直肠 0.610 vs 0.761），而 PTV 上反而更高（0.841 vs 0.811）。"
      "PTV 更准却 OAR 更差，这不符合「同一模型同一训练数据」的预期，最可能是"
      "Dataset102 的标签映射与自研 10-ROI 定义不一致（部分结构未匹配或映射错位）。"
      "在核对标签映射之前，**官方 nnU-Net 的 OAR Dice 不能用于论文对比**；"
      "PTV 的质心与 Dice 结论不受此影响（PTV 定义无歧义）。")
    p_("")

    # PTV Dice 与质心误差的相关
    p_("**PTV Dice 与质心误差的关联（Spearman，n = 85）**\n")
    p_("| 模型 | ρ | p | 95%CI |")
    p_("|---|---|---|---|")
    cent = D.load_centroids(verbose=False)
    ptv = long[(long["roi"] == "PTV")]
    for m in MODELS:
        dm = ptv[ptv["model"] == m][["case_id", "dice"]]
        dd = cent[m][["case_id", "d3"]]
        j = pd.merge(dm, dd, on="case_id").dropna()
        if len(j) < 10:
            continue
        r = pg.corr(j["dice"].values, j["d3"].values, method="spearman")
        ci = r["CI95"].values[0]
        p_("| %s | %.3f | %s | %s |" % (m, r["r"].values[0],
                                        apa_p(float(r["p_val"].values[0])),
                                        ci_str(float(ci[0]), float(ci[1]))))
    p_("")
    return seg, segt


# ====================================================================== main
def main():
    cent = D.load_centroids(verbose=False)
    common = sorted(set.intersection(*[set(d["case_id"].astype(str).str.strip())
                                       for d in cent.values()]))
    mat = D.centroid_matrix(cent, common)
    print("配对矩阵 %d × %d" % mat.shape)

    p_("# 第一部分 | 模型定位精度与分割质量\n")
    desc = part_descriptive(mat)
    part_assumptions(mat)
    tests, W = part_friedman(mat)
    ax = part_axis(cent, common)
    th = part_thickness()
    seg, segt = part_segmentation()

    with open(os.path.join(OUT, "01_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(MD))
    print("\n写出 out/01_report.md")


if __name__ == "__main__":
    main()
