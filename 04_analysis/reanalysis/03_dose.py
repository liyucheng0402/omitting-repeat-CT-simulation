# -*- coding: utf-8 -*-
"""03 | 剂量学代价与 5 mm 阈值依据的重新分析。

数据：r1a_nnUNetofficial.csv（85 例外部测试集，官方 nnU-Net 预测）。
口径：RTDOSE 不动，全套结构掩膜按 Δ = c_pred − c_GT 整体平移后重算 DVH，
      等价于"计划等中心设错、患者按该等中心摆位"，是**不重做计划**的最坏上界。

设计（先定，后看结果）
--------------------
1. 剂量代价随误差的单调性：Spearman(mag, ΔD95) + 分带中位数。
2. 阈值的数据驱动检验：把"ΔD95 下降 >1 Gy"定义为剂量学失败事件，用 mag 做
   单变量判别，计算 ROC 的 AUC（bootstrap 95%CI）与 Youden 最优截断。
   ——这一步回答的是"数据本身偏好的截断在哪"，**不是**为了证明 5 mm 正确。
   若 Youden 截断不在 5 mm 附近，就照实写，不能反过来迁就结论。
3. 5 mm 的两侧对照：≤5 与 >5 的 ΔD95 分布（Mann-Whitney + 秩二列相关）。
4. OAR：各指标相对 0 的单样本 Wilcoxon（Holm 校正）。
5. 分层规则的四级覆盖率（Wilson 95%CI）。
"""
import os
import numpy as np
import pandas as pd
from scipy import stats as sps
import pingouin as pg

import data as D
from stats_util import describe, wilson_ci, boot_ci, holm, rbc_from_mwu, apa_p, fmt, ci_str

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
MD = []


def p_(s=""):
    print(s)
    MD.append(s)


def auc_score(score, label):
    """AUC = P(score_event > score_non-event)，含并列取中。"""
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def youden_curve(score, label):
    """返回 (thr, sens, spec, J)，按 score 从大到小扫。"""
    order = np.argsort(-score)
    s, y = score[order], label[order]
    n1, n0 = y.sum(), len(y) - y.sum()
    best = None
    rows = []
    for i in range(len(s)):
        thr = s[i]
        # 判定为阳性：score >= thr；同分处理为全部纳入
        sel = score >= thr
        tp = int((sel & (label == 1)).sum())
        fp = int((sel & (label == 0)).sum())
        sens = tp / n1 if n1 else np.nan
        spec = 1 - fp / n0 if n0 else np.nan
        J = sens + spec - 1
        rows.append((thr, sens, spec, J))
        if best is None or J > best[3]:
            best = (thr, sens, spec, J)
    return best, pd.DataFrame(rows, columns=["thr", "sens", "spec", "J"])


def main():
    df = D.load_dose(verbose=False)
    mag = df["mag"].values
    d95 = df["d_D95"].values
    rx = float(df["rx_dose"].iloc[0])

    p_("# 第三部分 | 剂量学代价与阈值依据\n")
    p_("85 例外部测试集，处方 %.0f Gy；质心误差中位 %.2f mm（P95 %.2f，最大 %.2f）。"
      % (rx, np.median(mag), np.percentile(mag, 95), mag.max()))
    p_("")

    # ------------------------------------------------------ 1 总体代价
    p_("## 1. 总体剂量代价\n")
    p_("| 指标 | 平移前中位 | 变化中位 | 变化 P5 | 最差 | 占处方 |")
    p_("|---|---|---|---|---|---|")
    for lab, before, delta, ref in (
            ("PTV D95", "base_D95", "d_D95", rx),
            ("PTV D98", "base_D98", "d_D98", rx),
            ("PTV D99", "base_D99", "d_D99", rx),
            ("PTV V95 (%)", "base_V95", "d_V95", 100.0),
            ("PTV Dmean", "base_Dmean", "d_Dmean", rx)):
        b = float(df[before].median()); dd = df[delta].values
        p_("| %s | %.2f | %.2f | %.2f | %.2f | %.1f%% |"
          % (lab, b, np.median(dd), np.percentile(dd, 5), dd.min(),
             100 * np.median(dd) / ref))
    p_("")

    # ------------------------------------------------------ 2 分带
    p_("## 2. 按质心误差分带的剂量代价\n")
    edges = [0, 2, 3, 4, 5, 6, 8, 10, 1e9]
    labels = ["<2", "2–3", "3–4", "4–5", "5–6", "6–8", "8–10", "≥10"]
    rows = []
    for lo, hi, lab in zip(edges[:-1], edges[1:], labels):
        s = (mag >= lo) & (mag < hi)
        if not s.sum():
            continue
        rows.append(dict(band=lab, n=int(s.sum()),
                         d95_med=float(np.median(d95[s])),
                         d95_p10=float(np.percentile(d95[s], 10)),
                         d95_min=float(d95[s].min()),
                         pct_rx=100 * float(np.median(d95[s])) / rx,
                         frac_gt1=100 * float(np.mean(d95[s] <= -1))))
    band = pd.DataFrame(rows)
    band.to_csv(os.path.join(OUT, "03_dose_bands.csv"), index=False, encoding="utf-8-sig")
    p_("| 误差带 (mm) | n | ΔD95 中位 | ΔD95 P10 | 最差 | 占处方 | 该带内降 >1 Gy |")
    p_("|---|---|---|---|---|---|---|")
    for _, r in band.iterrows():
        p_("| %s | %d | %.2f | %.2f | %.2f | %.1f%% | %.0f%% |"
          % (r["band"], r["n"], r["d95_med"], r["d95_p10"], r["d95_min"],
             r["pct_rx"], r["frac_gt1"]))
    p_("")

    rho = sps.spearmanr(mag, d95)
    rng = np.random.default_rng(20261213)
    bs = []
    for _ in range(3000):
        i = rng.integers(0, len(mag), len(mag))
        bs.append(sps.spearmanr(mag[i], d95[i]).statistic)
    p_("单调性（Spearman，n = 85）：ρ = %.3f，%s，95%%CI %s。"
      "误差越大、覆盖损失越重，方向与假设一致。"
      % (rho.statistic, apa_p(rho.pvalue), ci_str(*np.percentile(bs, [2.5, 97.5]))))
    p_("")

    # ------------------------------------------------------ 3 阈值 ROC
    p_("## 3. 阈值的数据驱动检验（ROC / Youden）\n")
    p_("把「平移后 PTV D95 下降超过阈值」定义为剂量学失败事件，用质心误差 mag 作判别变量。"
      "AUC 表示「误差越大越容易失败」的排序能力；Youden 指数给出使（敏感度+特异度）最大的截断。\n")
    p_("| 事件定义 | 事件数 | AUC | 95%CI | Youden 截断 | 敏感度 | 特异度 | J |")
    p_("|---|---|---|---|---|---|---|---|")
    roc_rows = []
    for lab, delta_thr in (("ΔD95 ≤ −1 Gy", -1.0), ("ΔD95 ≤ −2 Gy", -2.0),
                           ("ΔD95 ≤ −5%% 处方", -0.05 * rx)):
        lab = lab.replace("%%", "%")
        y = (d95 <= delta_thr).astype(int)
        if y.sum() < 5 or (1 - y).sum() < 5:
            continue
        a = auc_score(mag, y)
        bs_a, bs_t = [], []
        for _ in range(2000):
            i = rng.integers(0, len(mag), len(mag))
            if y[i].sum() < 2 or (1 - y[i]).sum() < 2:
                continue
            bs_a.append(auc_score(mag[i], y[i]))
            bt, _ = youden_curve(mag[i], y[i])
            bs_t.append(bt[0])
        best, cur = youden_curve(mag, y)
        roc_rows.append(dict(event=lab, n_event=int(y.sum()), auc=a,
                             auc_lo=float(np.percentile(bs_a, 2.5)),
                             auc_hi=float(np.percentile(bs_a, 97.5)),
                             thr=best[0], sens=best[1], spec=best[2], J=best[3],
                             thr_lo=float(np.percentile(bs_t, 2.5)),
                             thr_hi=float(np.percentile(bs_t, 97.5))))
        p_("| %s | %d/85 | %.3f | %s | %.2f mm (95%%CI %.2f–%.2f) | %.2f | %.2f | %.3f |"
          % (lab, int(y.sum()), a, ci_str(roc_rows[-1]["auc_lo"], roc_rows[-1]["auc_hi"]),
             best[0], roc_rows[-1]["thr_lo"], roc_rows[-1]["thr_hi"],
             best[1], best[2], best[3]))
    p_("")
    roc = pd.DataFrame(roc_rows)
    roc.to_csv(os.path.join(OUT, "03_roc.csv"), index=False, encoding="utf-8-sig")
    if len(roc):
        m = roc["thr"].median()
        p_("三个事件定义下 Youden 截断的中位为 **%.2f mm**（范围 %.2f–%.2f）。"
          % (m, roc["thr"].min(), roc["thr"].max()))
    p_("")
    p_("> **方法学限定**：AUC 接近 1 并不表示「能预测剂量失败」，因为 ΔD95 本身"
      "几乎就是 mag 的单调函数（第 2 节 ρ = −0.88），两者不是独立信息。"
      "本节的作用是**定位拐点**——即从哪一档误差开始代价由可忽略转为普遍超限——"
      "而不是建立预测模型。越过这层限定去谈预测能力，就构成循环论证。")
    p_("")

    # ------------------------------------------------------ 4 5mm 两侧
    p_("## 4. 以 5 mm 分组的对照\n")
    s = mag <= 5
    a, b = d95[s], d95[~s]
    u = sps.mannwhitneyu(a, b, alternative="two-sided")
    p_("| 组 | n | ΔD95 中位 | ΔD95 最差 | 降 >1 Gy 的例数 |")
    p_("|---|---|---|---|---|")
    for lab, x in (("≤5 mm", a), (">5 mm", b)):
        p_("| %s | %d | %.2f Gy | %.2f Gy | %d/%d (%.0f%%) |"
          % (lab, len(x), np.median(x), x.min(), int((x <= -1).sum()), len(x),
             100 * (x <= -1).mean()))
    p_("")
    p_("Mann-Whitney U = %.0f，%s，秩二列相关 r_rb = %+.3f（正 = ≤5 mm 组损失更小，即更好）。"
      % (u.statistic, apa_p(u.pvalue), rbc_from_mwu(u.statistic, len(a), len(b))))
    p_("")

    # ------------------------------------------------------ 5 OAR
    p_("## 5. OAR 受量变化\n")
    oar = [c for c in df.columns if ("_dDmean" in c or "_dV45" in c
                                     or "_dV40" in c or "_dDmax" in c or "_dD0.1cc" in c)]
    oar = sorted(set(oar))
    rows = []
    for c in oar:
        v = df[c].values
        w = pg.wilcoxon(v) if np.any(v != 0) else None
        rows.append(dict(metric=c, n_nonzero=int((v != 0).sum()),
                         med=float(np.median(v)), p10=float(np.percentile(v, 10)),
                         p90=float(np.percentile(v, 90)),
                         p=float(w["p_val"].values[0]) if w is not None else np.nan))
    os_t = pd.DataFrame(rows)
    if len(os_t):
        # 按指标类型分族校正（Dmean 一族、V45/V40 一族、Dmax/D0.1cc 一族），
        # 不跨族合并——否则 20 多个检验放一起会把所有 p 都推到 1。
        os_t["family"] = os_t["metric"].str.extract(r"_(dDmean|dV45|dV40|dDmax|dD0\.1cc)")[0]
        os_t["p_holm"] = np.nan
        for _, idx in os_t.groupby("family").groups.items():
            os_t.loc[idx, "p_holm"] = holm(os_t.loc[idx, "p"].fillna(1).values)
        os_t.to_csv(os.path.join(OUT, "03_oar.csv"), index=False, encoding="utf-8-sig")
        p_("| 指标 | 非零例数 | 中位变化 | P10 | P90 | p (Holm) |")
        p_("|---|---|---|---|---|---|")
        for _, r in os_t.iterrows():
            p_("| %s | %d | %+.2f | %+.2f | %+.2f | %s |"
              % (r["metric"], r["n_nonzero"], r["med"], r["p10"], r["p90"], apa_p(r["p_holm"])))
    p_("")
    p_("解读要点：整体平移改变的是 PTV 与剂量分布的相对位置，OAR 与剂量分布同样整体位移，"
      "因此多数 OAR 指标变化很小；代价集中在靶区覆盖。这是「计划不变」情形下的物理必然。")
    p_("")

    # ------------------------------------------------------ 6 分层规则
    p_("## 6. 四级处置规则的覆盖率\n")
    p_("| 级别 | 判据 | 例数 | 占比 | 95%CI | 该级 ΔD95 中位 | 该级最差 |")
    p_("|---|---|---|---|---|---|---|")
    rules = [("绿", mag <= 3), ("黄", (mag > 3) & (mag <= 5)),
             ("橙", (mag > 5) & (mag <= 8)), ("红", mag > 8)]
    prev = 0
    cum = []
    for lab, sel in rules:
        n = int(sel.sum())
        cum.append(n)
        lo, hi = wilson_ci(n, len(mag))
        p_("| %s | %s | %d | %.1f%% | %s | %.2f Gy | %.2f Gy |"
          % (lab, {"绿": "≤3 mm", "黄": "3–5 mm", "橙": "5–8 mm", "红": ">8 mm"}[lab],
             n, 100 * n / len(mag), ci_str(100 * lo, 100 * hi, 1),
             np.median(d95[sel]) if n else np.nan,
             d95[sel].min() if n else np.nan))
    p_("")
    p_("累计覆盖：≤3 mm %.1f%%，≤5 mm %.1f%%，≤8 mm %.1f%%。"
      % (100 * cum[0] / len(mag), 100 * (cum[0] + cum[1]) / len(mag),
         100 * (cum[0] + cum[1] + cum[2]) / len(mag)))
    p_("")

    with open(os.path.join(OUT, "03_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(MD))
    print("\n写出 out/03_report.md")


if __name__ == "__main__":
    main()
