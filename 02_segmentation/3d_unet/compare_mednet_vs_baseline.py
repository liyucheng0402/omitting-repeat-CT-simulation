# -*- coding: utf-8 -*-
"""
MedicalNet R18-UNet vs 原基线（MONAI UNet）—— 逐病例配对统计。

输入（两个 workdir，同 85 例 C2，同评估口径）：
    基线     configs/workdir/{centroid_results.csv, test_metrics_per_case.csv}
    本实验   configs/workdir_mednet/{同名列}

输出：
    终端摘要 + compare_mednet.csv（逐结构 Δ/p/CI）+ compare_mednet.md

口径与 _compare_3models/compute_stats.py 保持一致：
    逐例配对；Δ 的 95%CI 用配对 t；p 同时给配对 t 与 Wilcoxon；
    10 个结构为一族做 Holm 校正；效应量为匹配对 rank-biserial r。
"""
import csv
import math
import os
import random
import statistics as st

import numpy as np
from scipy import stats as sps

BASE = os.path.join("configs", "workdir")
EXP = os.path.join("configs", "workdir_mednet")
ROIS = ["PTV", "CTV", "Bladder", "Rectum", "Bag_Bowel", "Spinal Cord",
        "Bone_Pelvic", "Femoral Head L", "Femoral Head R", "Body"]


def load_centroid(wd):
    out = {}
    p = os.path.join(wd, "centroid_results.csv")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    with open(p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                out[r["case_id"]] = dict(
                    d=float(r["d_pred_gt"]),
                    ex=float(r["err_x"]), ey=float(r["err_y"]), ez=float(r["err_z"]),
                    pred_vox=float(r["pred_voxels"]), gt_vox=float(r["gt_ptv_voxels"]),
                )
            except (ValueError, KeyError):
                continue
    return out


def load_roi(wd):
    out = {}
    p = os.path.join(wd, "test_metrics_per_case.csv")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    with open(p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                dice = float(r["dice"])
            except (ValueError, KeyError):
                continue

            def _f(key):
                try:
                    v = (r.get(key) or "").strip()
                    return float(v) if v else float("nan")
                except ValueError:
                    return float("nan")

            out[(r["case_id"], r["roi"])] = (_f("hd95_mm"), _f("asd_mm"), dice)
    return out


def describe(v):
    v = sorted(v)
    n = len(v)
    q1, q3 = np.percentile(v, [25, 75])
    return dict(
        n=n, median=float(np.median(v)), q1=float(q1), q3=float(q3),
        mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if n > 1 else 0.0,
        p90=float(v[max(0, math.ceil(0.9 * n) - 1)]),
        le3=100.0 * sum(1 for x in v if x <= 3) / n,
        le5=100.0 * sum(1 for x in v if x <= 5) / n,
        le10=100.0 * sum(1 for x in v if x <= 10) / n,
    )


def paired(a, b, n_boot=10000, seed=0):
    """a=实验组, b=基线; diff = a - b（负值表示实验组更小更好）"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    n = len(d)
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    tcrit = float(sps.t.ppf(0.975, n - 1))
    t_stat, p_t = sps.ttest_rel(a, b)
    try:
        p_w = float(sps.wilcoxon(a, b, zero_method="wilcox").pvalue)
    except ValueError:
        p_w = 1.0

    rng = random.Random(seed)
    meds = sorted(st.median([d[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))

    # rank-biserial r（匹配对）
    ranks = sps.rankdata(np.abs(d))
    pos = ranks[d > 0].sum()
    neg = ranks[d < 0].sum()
    r_rb = float((pos - neg) / ranks.sum()) if ranks.sum() else 0.0

    return dict(
        diff_mean=m, ci_lo=m - tcrit * se, ci_hi=m + tcrit * se, sd_diff=sd,
        diff_median=float(np.median(d)),
        med_ci_lo=float(meds[int(0.025 * n_boot)]),
        med_ci_hi=float(meds[int(0.975 * n_boot) - 1]),
        p_t=float(p_t), p_w=p_w, r_rb=r_rb,
        n_better=int((d < 0).sum()), n_worse=int((d > 0).sum()), n=n,
    )


def holm(pvals):
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    out = [1.0] * m
    running = 0.0
    for rank, i in enumerate(idx):
        adj = min(1.0, (m - rank) * pvals[i])
        running = max(running, adj)
        out[i] = running
    return out


def main():
    cb, ce = load_centroid(BASE), load_centroid(EXP)
    rb, re_ = load_roi(BASE), load_roi(EXP)
    ks = sorted(set(cb) & set(ce))
    print("共同病例数: %d（基线 %d, 实验 %d）" % (len(ks), len(cb), len(ce)))

    # ---------- 质心 ----------
    print("\n=== PTV 质心误差 d_pred_gt (mm) ===")
    print("%-12s %-22s %-20s %6s %6s %6s" % ("模型", "中位(IQR)", "均值±SD", "P90", "≤5mm", "≤10mm"))
    cent = {}
    for name, c in (("基线 MONAI UNet", cb), ("MedicalNet R18", ce)):
        v = [c[k]["d"] for k in ks]
        s = describe(v)
        cent[name] = s
        print("%-12s %6.2f (%.2f–%.2f)   %6.2f ± %5.2f      %6.2f %6.1f %6.1f"
              % (name, s["median"], s["q1"], s["q3"], s["mean"], s["sd"],
                 s["p90"], s["le5"], s["le10"]))

    pc = paired([ce[k]["d"] for k in ks], [cb[k]["d"] for k in ks])
    print("\n配对差 (MedicalNet − 基线): %+.2f mm [95%%CI %+.2f, %+.2f]  "
          "中位差 %+.2f [bootstrap %.2f, %.2f]"
          % (pc["diff_mean"], pc["ci_lo"], pc["ci_hi"],
             pc["diff_median"], pc["med_ci_lo"], pc["med_ci_hi"]))
    print("  p(t)=%.4g  p(Wilcoxon)=%.4g  r=%.3f  更好 %d / 更差 %d (n=%d)"
          % (pc["p_t"], pc["p_w"], pc["r_rb"], pc["n_better"], pc["n_worse"], pc["n"]))

    print("\n误差方向（均值）")
    for name, c in (("基线", cb), ("MedicalNet", ce)):
        print("  %-11s err_x=%+.2f  err_y=%+.2f  err_z=%+.2f  |err_z|=%.2f  体积比=%.3f"
              % (name,
                 st.mean([c[k]["ex"] for k in ks]), st.mean([c[k]["ey"] for k in ks]),
                 st.mean([c[k]["ez"] for k in ks]), st.mean([abs(c[k]["ez"]) for k in ks]),
                 st.mean([c[k]["pred_vox"] / max(1.0, c[k]["gt_vox"]) for k in ks])))

    # ---------- 逐结构 Dice ----------
    print("\n=== 逐结构 Dice ===")
    rows = []
    pvals = []
    for roi in ROIS:
        use = [k for k in ks if (k, roi) in rb and (k, roi) in re_]
        if len(use) < 5:
            continue
        a = [re_[(k, roi)][2] for k in use]
        b = [rb[(k, roi)][2] for k in use]
        s = paired(a, b)
        pvals.append(s["p_t"])
        rows.append(dict(roi=roi, n=len(use),
                         dice_base=float(np.mean(b)), dice_exp=float(np.mean(a)),
                         **{k: v for k, v in s.items() if k != "n"}))

    ph = holm(pvals)
    for r, p in zip(rows, ph):
        r["p_holm"] = p

    print("%-15s %4s %8s %8s %9s %-20s %9s %9s"
          % ("结构", "n", "基线", "本实验", "Δ", "95%CI", "p(t)", "p(Holm)"))
    for r in rows:
        flag = " *" if r["p_holm"] < 0.05 else ""
        print("%-15s %4d %8.4f %8.4f %+9.4f [%+.4f, %+.4f] %9.2g %9.2g%s"
              % (r["roi"], r["n"], r["dice_base"], r["dice_exp"], r["diff_mean"],
                 r["ci_lo"], r["ci_hi"], r["p_t"], r["p_holm"], flag))

    mean_b = float(np.mean([r["dice_base"] for r in rows]))
    mean_e = float(np.mean([r["dice_exp"] for r in rows]))
    print("\n10 结构平均 Dice: 基线 %.4f → 本实验 %.4f (%+.4f)"
          % (mean_b, mean_e, mean_e - mean_b))

    # ---------- 写文件 ----------
    out_csv = "compare_mednet.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["roi", "n", "dice_base", "dice_exp", "diff_mean", "ci_lo", "ci_hi",
                    "diff_median", "med_ci_lo", "med_ci_hi", "p_t", "p_w", "p_holm",
                    "r_rb", "exp_better", "exp_worse"])
        for r in rows:
            w.writerow([r["roi"], r["n"], "%.4f" % r["dice_base"], "%.4f" % r["dice_exp"],
                        "%.4f" % r["diff_mean"], "%+.4f" % r["ci_lo"], "%+.4f" % r["ci_hi"],
                        "%+.4f" % r["diff_median"], "%+.4f" % r["med_ci_lo"],
                        "%+.4f" % r["med_ci_hi"], "%.4g" % r["p_t"], "%.4g" % r["p_w"],
                        "%.4g" % r["p_holm"], "%+.3f" % r["r_rb"],
                        r["n_better"], r["n_worse"]])
    print("\n已写出: %s" % out_csv)

    md = ["# MedicalNet R18-UNet vs 基线", "",
          "## PTV 质心误差（n=%d）" % len(ks), "",
          "| 模型 | 中位 (IQR) mm | 均值±SD | P90 | ≤5 mm | 10 mm |".replace("10 mm", "≤10 mm"),
          "|---|---|---|---|---|---|"]
    for name, s in cent.items():
        md.append("| %s | %.2f (%.2f–%.2f) | %.2f±%.2f | %.2f | %.1f%% | %.1f%% |"
                  % (name, s["median"], s["q1"], s["q3"], s["mean"], s["sd"],
                     s["p90"], s["le5"], s["le10"]))
    md += ["", "配对差 %+.2f mm [95%%CI %+.2f, %+.2f]，p(t)=%.3g，p(W)=%.3g，r=%.3f"
           % (pc["diff_mean"], pc["ci_lo"], pc["ci_hi"], pc["p_t"], pc["p_w"], pc["r_rb"]),
           "", "## 逐结构 Dice", "",
           "| 结构 | n | 基线 | 本实验 | Δ | 95% CI | p(Holm) |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| %s | %d | %.4f | %.4f | %+.4f | [%+.4f, %+.4f] | %.3g |"
                  % (r["roi"], r["n"], r["dice_base"], r["dice_exp"], r["diff_mean"],
                     r["ci_lo"], r["ci_hi"], r["p_holm"]))
    md.append("| **平均** | | %.4f | %.4f | %+.4f | | |" % (mean_b, mean_e, mean_e - mean_b))
    with open("compare_mednet.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("已写出: compare_mednet.md")


if __name__ == "__main__":
    main()
