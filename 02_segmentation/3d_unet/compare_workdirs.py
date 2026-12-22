# -*- coding: utf-8 -*-
"""
任意两个 workdir 的逐病例配对统计（通用版）。

用途：把预训练效应与容量效应拆开
    baseline(MONAI UNet, 1.0M)  vs  mednet(R18 预训练, 42M)   -> 容量 + 预训练
    baseline                    vs  randinit(R18 随机初始化)  -> 纯容量
    mednet                      vs  randinit                   -> 纯预训练（迁移）

输入：--base / --exp 两个 workdir，各需
    centroid_results.csv     (case_id, d_pred_gt, err_x/y/z, pred_voxels, gt_ptv_voxels)
    test_metrics_per_case.csv(case_id, roi, dice, hd95_mm, asd_mm)
输出：compare_<tag>.csv / compare_<tag>.md

口径与 _compare_3models/compute_stats.py 一致：
    逐例配对；diff = exp - base（质心误差负值=更好，Dice 正值=更好）；
    Δ 的 95%CI 用配对 t；p 同时给配对 t 与 Wilcoxon；
    10 个结构为一族做 Holm 校正；效应量为匹配对 rank-biserial r。

示例：
    python compare_workdirs.py --base configs/workdir --exp configs/workdir_mednet \
        --base-name "基线 MONAI UNet" --exp-name "MedicalNet R18" --tag mednet
"""
import argparse
import csv
import math
import os
import random
import statistics as st

import numpy as np
from scipy import stats as sps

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
    """a=实验组, b=基线; diff = a - b（质心误差负值表示实验组更小更好）"""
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
        t_stat=float(t_stat),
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
    ap = argparse.ArgumentParser(description="两个 workdir 的逐病例配对统计")
    ap.add_argument("--base", default=os.path.join("configs", "workdir"))
    ap.add_argument("--exp", default=os.path.join("configs", "workdir_mednet"))
    ap.add_argument("--base-name", default="基线 MONAI UNet")
    ap.add_argument("--exp-name", default="MedicalNet R18")
    ap.add_argument("--tag", default="mednet", help="输出文件名后缀 compare_<tag>.csv/.md")
    ap.add_argument("--outdir", default=".", help="输出目录")
    args = ap.parse_args()

    BASE, EXP = args.base, args.exp
    nb, ne = args.base_name, args.exp_name

    cb, ce = load_centroid(BASE), load_centroid(EXP)
    rb, re_ = load_roi(BASE), load_roi(EXP)
    ks = sorted(set(cb) & set(ce))
    print("对比: %s (base, n=%d)  vs  %s (exp, n=%d)" % (nb, len(cb), ne, len(ce)))
    print("共同病例数: %d" % len(ks))
    if len(ks) < 5:
        raise SystemExit("共同病例过少，无法配对")

    # ---------- 质心 ----------
    print("\n=== PTV 质心误差 d_pred_gt (mm) ===")
    print("%-22s %-24s %-16s %6s %6s %6s"
          % ("模型", "中位(IQR)", "均值±SD", "P90", "<=5mm", "<=10mm"))
    cent = {}
    for name, c in ((nb, cb), (ne, ce)):
        v = [c[k]["d"] for k in ks]
        s = describe(v)
        cent[name] = s
        print("%-22s %6.2f (%.2f-%.2f)   %6.2f ± %5.2f   %6.2f %6.1f %6.1f"
              % (name, s["median"], s["q1"], s["q3"], s["mean"], s["sd"],
                 s["p90"], s["le5"], s["le10"]))

    pc = paired([ce[k]["d"] for k in ks], [cb[k]["d"] for k in ks])
    print("\n配对差 (%s - %s): %+.2f mm [95%%CI %+.2f, %+.2f]  中位差 %+.2f [bootstrap %.2f, %.2f]"
          % (ne, nb, pc["diff_mean"], pc["ci_lo"], pc["ci_hi"],
             pc["diff_median"], pc["med_ci_lo"], pc["med_ci_hi"]))
    print("  p(t)=%.4g  p(Wilcoxon)=%.4g  r=%.3f  更好 %d / 更差 %d (n=%d)"
          % (pc["p_t"], pc["p_w"], pc["r_rb"], pc["n_better"], pc["n_worse"], pc["n"]))

    print("\n误差方向（均值）")
    for name, c in ((nb, cb), (ne, ce)):
        print("  %-22s err_x=%+.2f  err_y=%+.2f  err_z=%+.2f  |err_z|=%.2f  体积比=%.3f"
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
          % ("结构", "n", "base", "exp", "Δ", "95%CI", "p(t)", "p(Holm)"))
    for r in rows:
        flag = " *" if r["p_holm"] < 0.05 else ""
        print("%-15s %4d %8.4f %8.4f %+9.4f [%+.4f, %+.4f] %9.2g %9.2g%s"
              % (r["roi"], r["n"], r["dice_base"], r["dice_exp"], r["diff_mean"],
                 r["ci_lo"], r["ci_hi"], r["p_t"], r["p_holm"], flag))

    mean_b = float(np.mean([r["dice_base"] for r in rows]))
    mean_e = float(np.mean([r["dice_exp"] for r in rows]))
    print("\n10 结构平均 Dice: base %.4f -> exp %.4f (%+.4f)"
          % (mean_b, mean_e, mean_e - mean_b))

    # ---------- 写文件 ----------
    os.makedirs(args.outdir, exist_ok=True)
    out_csv = os.path.join(args.outdir, "compare_%s.csv" % args.tag)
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

    md = ["# %s vs %s" % (ne, nb), "",
          "## PTV 质心误差（n=%d）" % len(ks), "",
          "| 模型 | 中位 (IQR) mm | 均值±SD | P90 | ≤5 mm | ≤10 mm |",
          "|---|---|---|---|---|---|"]
    for name, s in cent.items():
        md.append("| %s | %.2f (%.2f–%.2f) | %.2f±%.2f | %.2f | %.1f%% | %.1f%% |"
                  % (name, s["median"], s["q1"], s["q3"], s["mean"], s["sd"],
                     s["p90"], s["le5"], s["le10"]))
    md += ["", "配对差 %+.2f mm [95%%CI %+.2f, %+.2f]，中位差 %+.2f [bootstrap %+.2f, %+.2f]，"
           "p(t)=%.3g，p(W)=%.3g，r=%.3f，更好 %d / 更差 %d"
           % (pc["diff_mean"], pc["ci_lo"], pc["ci_hi"], pc["diff_median"],
              pc["med_ci_lo"], pc["med_ci_hi"], pc["p_t"], pc["p_w"], pc["r_rb"],
              pc["n_better"], pc["n_worse"]),
           "", "## 逐结构 Dice", "",
           "| 结构 | n | base | exp | Δ | 95% CI | p(t) | p(Holm) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| %s | %d | %.4f | %.4f | %+.4f | [%+.4f, %+.4f] | %.3g | %.3g |"
                  % (r["roi"], r["n"], r["dice_base"], r["dice_exp"], r["diff_mean"],
                     r["ci_lo"], r["ci_hi"], r["p_t"], r["p_holm"]))
    md.append("| **平均** | | %.4f | %.4f | %+.4f | | | |" % (mean_b, mean_e, mean_e - mean_b))

    # 质心误差方向也补一张小表，便于查系统性偏移
    md += ["", "## 误差方向（均值 mm）", "",
           "| 模型 | err_x | err_y | err_z | abs(err_z) | 预测/真值体积比 |",
           "|---|---|---|---|---|---|"]
    for name, c in ((nb, cb), (ne, ce)):
        md.append("| %s | %+.2f | %+.2f | %+.2f | %.2f | %.3f |"
                  % (name,
                     st.mean([c[k]["ex"] for k in ks]), st.mean([c[k]["ey"] for k in ks]),
                     st.mean([c[k]["ez"] for k in ks]), st.mean([abs(c[k]["ez"]) for k in ks]),
                     st.mean([c[k]["pred_vox"] / max(1.0, c[k]["gt_vox"]) for k in ks])))

    out_md = os.path.join(args.outdir, "compare_%s.md" % args.tag)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("已写出: %s" % out_md)


if __name__ == "__main__":
    main()
