# -*- coding: utf-8 -*-
"""官方 nnU-Net（Dataset102, 3d_fullres fold0）与三套自研模型的配对比较。

读入
    eval_official.csv                                官方，85 例 C2
    3D_unet / Swin_UNETR / nnunetv2 的 centroid_results.csv   自研三套

输出
    official_vs_baselines.csv    逐项：中位数、均值、Δ、95%CI、p(t)、p(W)、更优例数
    official_vs_baselines.json   同上，便于后续直接读取

注意官方与自研的训练集不完全相同
    自研  : C1 划 115 train / 20 val，C2 全部 85 例做 test
    官方  : C1 的 135 例做 fold0 -> 108 train / 27 val，C2 同样 85 例做 test
两者测试集完全一致，训练集官方少 7 例。做结论时应在论文中注明这一差异。
"""
import csv
import json
import math
import os
import statistics as st

from scipy import stats

ROOT = "D:/LYC/Prediction_iso"
OUT_DIR = os.path.join(ROOT, "_official_nnunet")

BASELINES = {
    "3D U-Net": os.path.join(ROOT, "3D_unet/configs/workdir/centroid_results.csv"),
    "Swin UNETR": os.path.join(ROOT, "Swin_UNETR/configs/workdir/centroid_results.csv"),
    "nnUNet(自研)": os.path.join(
        ROOT, "nnunetv2/nnUNet_results/Dataset101_CervixPTV/"
             "nnUNetTrainer_PTV__nnUNetPlans__3d_fullres/fold_0/centroid_results.csv"),
}
OFFICIAL = os.path.join(OUT_DIR, "eval_official.csv")


def load_centroid(path, key="d_pred_gt"):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                out[r["case_id"]] = float(r[key])
            except (TypeError, ValueError, KeyError):
                pass
    return out


def wilcoxon(a, b):
    d = [x - y for x, y in zip(a, b)]
    d = [v for v in d if abs(v) > 1e-12]
    if len(d) < 6:
        return float("nan")
    try:
        return float(stats.wilcoxon(d).pvalue)
    except ValueError:
        return float("nan")


def desc(v):
    sv = sorted(v)
    n = len(sv)
    q1, _, q3 = st.quantiles(sv, n=4)
    return dict(n=n, median=st.median(sv), q1=q1, q3=q3, mean=st.mean(sv),
                sd=st.stdev(sv) if n > 1 else float("nan"),
                p90=sv[int(math.ceil(0.9 * n)) - 1],
                le3=sum(1 for x in sv if x <= 3) / n * 100,
                le5=sum(1 for x in sv if x <= 5) / n * 100,
                le10=sum(1 for x in sv if x <= 10) / n * 100)


def paired(a, b):
    """a - b 的配对统计。a 是官方，b 是基线。"""
    diff = [x - y for x, y in zip(a, b)]
    n = len(diff)
    m, s = st.mean(diff), st.stdev(diff)
    se = s / math.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    t_stat, p_t = stats.ttest_rel(a, b)
    p_w = wilcoxon(a, b)
    return dict(n=n, mean_diff=m, sd_diff=s,
                ci_lo=m - tcrit * se, ci_hi=m + tcrit * se,
                median_diff=st.median(diff),
                t=float(t_stat), p_t=float(p_t), p_w=p_w,
                # 官方误差更小的例数（差为负 = 官方更接近 GT）
                official_better=sum(1 for d in diff if d < 0),
                baseline_better=sum(1 for d in diff if d > 0),
                tie=sum(1 for d in diff if abs(d) <= 1e-12))


def holm(pvals):
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    out = [1.0] * m
    run = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, (m - rank) * pvals[i])
        run = max(run, val)
        out[i] = run
    return out


def main():
    off = load_centroid(OFFICIAL)
    if not off:
        raise SystemExit(
            f"找不到 {OFFICIAL}\n先跑完训练，再执行 run_predict_eval.bat")

    models = {"官方 nnU-Net": off}
    for name, p in BASELINES.items():
        d = load_centroid(p)
        if d:
            models[name] = d

    ks = sorted(set.intersection(*[set(d) for d in models.values()]))
    print(f"共同病例 {len(ks)} 例；参与比较的模型：{list(models)}\n")

    rows = []
    # 1) 各模型的分布描述
    print("=== 质心误差 d_pred_gt (mm) ===")
    print(f"{'模型':<14} {'n':>4} {'中位':>7} {'IQR':>15} {'均值±SD':>14} "
          f"{'P90':>7} {'≤5mm%':>7}")
    for name, d in models.items():
        v = [d[k] for k in ks]
        s = desc(v)
        print(f"{name:<14} {s['n']:>4} {s['median']:>7.2f} "
              f"[{s['q1']:.2f},{s['q3']:.2f}]".ljust(0)
              + f" {s['mean']:>7.2f}±{s['sd']:.2f} {s['p90']:>7.2f} {s['le5']:>6.1f}")
        rows.append(dict(kind="desc", model=name, **s))

    # 2) 官方 vs 各基线
    print("\n=== 配对比较（官方 − 基线，负值=官方更准）===")
    print(f"{'基线':<14} {'Δ均值[95%CI]':>26} {'p(t)':>9} {'p(W)':>9} {'更优例数':>10}")
    comps = []
    names = [n for n in models if n != "官方 nnU-Net"]
    for name in names:
        a = [off[k] for k in ks]
        b = [models[name][k] for k in ks]
        c = paired(a, b)
        comps.append((name, c))
        print(f"{name:<14} {c['mean_diff']:>+7.2f} "
              f"[{c['ci_lo']:+.2f},{c['ci_hi']:+.2f}]".ljust(0)
              + f" {c['p_t']:>9.4f} {c['p_w']:>9.4f} "
                f"{c['official_better']:>4}/{c['n']}")
        rows.append(dict(kind="paired", baseline=name, **c))

    ph = holm([c["p_t"] for _, c in comps])
    for (name, c), p in zip(comps, ph):
        c["p_holm"] = p
        print(f"  Holm 校正后 {name:<14} p = {p:.4f}"
              f"{'  *' if p < 0.05 else ''}")

    # 3) 误差方向（z 向系统性偏移是否也存在）
    print("\n=== err_z 均值（正=预测偏头侧，负=偏足侧）===")
    for name, d in models.items():
        ez = load_centroid(
            OFFICIAL if name == "官方 nnU-Net" else BASELINES[name], key="err_z")
        v = [ez[k] for k in ks if k in ez]
        if v:
            print(f"{name:<14} {st.mean(v):+.2f} mm  (|err_z| 均值 "
                  f"{st.mean([abs(x) for x in v]):.2f})")

    out_csv = os.path.join(OUT_DIR, "official_vs_baselines.csv")
    keys = sorted({k for r in rows for k in r})
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.splitext(out_csv)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n已写出 {out_csv}")


if __name__ == "__main__":
    main()
