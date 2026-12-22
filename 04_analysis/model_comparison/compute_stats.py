"""三模型（3D U-Net / Swin UNETR / nnUNet）配对统计，输出论文用数据。

统计方法
  * 均值差 + t 分布 95% 置信区间（配对 t 检验）
  * Wilcoxon 符号秩检验（双侧）作为非参数稳健性检验
  * 中位数差 + bootstrap 95%CI（质心指标右偏，中位数更稳）
  * 多重比较：同一比较族内 Holm-Bonferroni 校正
输出：stats_centroid.csv / stats_per_roi.csv / stats_summary.json
"""
import csv, json, math, os, random, statistics as st
from scipy import stats as sps

ROOT = r"D:\LYC\Prediction_iso"
OUT = os.path.join(ROOT, "_compare_3models")
os.makedirs(OUT, exist_ok=True)

RR = r"nnunetv2\nnUNet_results\Dataset101_CervixPTV\nnUNetTrainer_PTV__nnUNetPlans__3d_fullres\fold_0"
PATHS = {
    "3D U-Net": os.path.join(ROOT, r"3D_unet\configs\workdir\centroid_results.csv"),
    "Swin UNETR": os.path.join(ROOT, r"Swin_UNETR\configs\workdir\centroid_results.csv"),
    "nnUNet": os.path.join(ROOT, RR, "centroid_results.csv"),
}
CASE_PATHS = {
    "3D U-Net": os.path.join(ROOT, r"3D_unet\configs\workdir\test_metrics_per_case.csv"),
    "Swin UNETR": os.path.join(ROOT, r"Swin_UNETR\configs\workdir\test_metrics_per_case.csv"),
    "nnUNet": os.path.join(ROOT, RR, "test_metrics_per_case.csv"),
}
ROIS = ["PTV", "CTV", "Bladder", "Rectum", "Bag_Bowel", "Spinal Cord",
        "Bone_Pelvic", "Femoral Head L", "Femoral Head R", "Body"]
PAIRS = [("Swin UNETR", "3D U-Net"), ("nnUNet", "3D U-Net"), ("Swin UNETR", "nnUNet")]


def pctl(v, q):
    pos = (len(v) - 1) * q
    lo = int(math.floor(pos)); hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def paired(a, b):
    """均值差、t 95%CI、配对 t 检验 p、Wilcoxon p、rank-biserial r。"""
    n = len(a)
    diff = [x - y for x, y in zip(a, b)]
    m, sd = st.mean(diff), st.stdev(diff)
    se = sd / math.sqrt(n)
    tcrit = sps.t.ppf(0.975, n - 1)
    p_t = float(sps.ttest_rel(a, b).pvalue)
    try:
        p_w = float(sps.wilcoxon(a, b, zero_method="wilcox").pvalue)
    except ValueError:
        p_w = float("nan")
    nz = [d for d in diff if abs(d) > 1e-12]
    rmb = 0.0
    if nz:
        ranks = sps.rankdata([abs(d) for d in nz])
        wp = sum(r for r, d in zip(ranks, nz) if d > 0)
        wm = sum(r for r, d in zip(ranks, nz) if d < 0)
        rmb = (wp - wm) / (wp + wm) if (wp + wm) else 0.0
    return dict(n=n, mean_diff=m, ci_lo=m - tcrit * se, ci_hi=m + tcrit * se,
                sd_diff=sd, p_t=p_t, p_w=p_w, r=rmb,
                n_up=sum(1 for d in diff if d > 0), n_down=sum(1 for d in diff if d < 0),
                tie=sum(1 for d in diff if abs(d) <= 1e-12))


def boot_median_ci(diff, n_boot=10000, seed=0):
    rng = random.Random(seed); n = len(diff)
    meds = sorted(st.median([diff[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    return meds[int(0.025 * n_boot)], meds[int(0.975 * n_boot)]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: (ps[i] if ps[i] == ps[i] else 2))
    m, adj, prev = len(ps), [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        prev = max(prev, min(1.0, (m - k) * ps[i]))
        adj[i] = prev
    return adj


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def load_centroid(p):
    out = {}
    with open(p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                out[r["case_id"]] = dict(d=float(r["d_pred_gt"]), ex=float(r["err_x"]),
                                         ey=float(r["err_y"]), ez=float(r["err_z"]),
                                         conf=_f(r.get("tta_confidence")))
            except (TypeError, ValueError):
                pass
    return out


def load_cases(p):
    out = {}
    with open(p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("case_id") and r.get("roi"):
                out[(r["case_id"], r["roi"])] = (_f(r.get("dice")), _f(r.get("hd95_mm")),
                                                 _f(r.get("asd_mm")))
    return out


C = {k: load_centroid(v) for k, v in PATHS.items()}
CASES = {k: load_cases(v) for k, v in CASE_PATHS.items()}
ks = sorted(set(C["3D U-Net"]) & set(C["Swin UNETR"]) & set(C["nnUNet"]))
print("共同病例 n =", len(ks))

# ---------------- 质心 ----------------
cen = []
for name in C:
    v = [C[name][k]["d"] for k in ks]; sv = sorted(v)
    cen.append(dict(model=name, n=len(v), median=st.median(v), q1=pctl(sv, .25), q3=pctl(sv, .75),
                    mean=st.mean(v), sd=st.stdev(v), p90=pctl(sv, .90),
                    le3=sum(x <= 3 for x in v) / len(v) * 100,
                    le5=sum(x <= 5 for x in v) / len(v) * 100,
                    le10=sum(x <= 10 for x in v) / len(v) * 100,
                    errx=st.mean([C[name][k]["ex"] for k in ks]),
                    erry=st.mean([C[name][k]["ey"] for k in ks]),
                    errz=st.mean([C[name][k]["ez"] for k in ks]),
                    absz=st.mean([abs(C[name][k]["ez"]) for k in ks]),
                    conf=(st.mean([C[name][k]["conf"] for k in ks
                                   if C[name][k]["conf"] == C[name][k]["conf"]])
                          if name != "nnUNet" else None)))

cen_pairs = []
for a, b in PAIRS:
    da = [C[a][k]["d"] for k in ks]; db = [C[b][k]["d"] for k in ks]
    r = paired(da, db)
    diff = [x - y for x, y in zip(da, db)]
    r["med_diff"] = st.median(diff)
    r["med_ci"] = boot_median_ci(diff)
    r["a"], r["b"] = a, b
    cen_pairs.append(r)
for r, ph in zip(cen_pairs, holm([x["p_t"] for x in cen_pairs])):
    r["p_holm"] = ph

# ---------------- 逐 ROI ----------------
roi_rows = []
for roi in ROIS:
    use = [k for k in ks if all((k, roi) in CASES[m] for m in CASES)]
    rec = dict(roi=roi, n=len(use))
    vals = {}
    for name in CASES:
        vals[name] = [CASES[name][(k, roi)] for k in use]
        d = [v[0] for v in vals[name]]
        hd = [v[1] for v in vals[name] if v[1] == v[1]]
        asd = [v[2] for v in vals[name] if v[2] == v[2]]
        rec[name] = dict(dice=st.mean(d), sd=st.stdev(d),
                         hd95=st.mean(hd) if hd else float("nan"),
                         asd=st.mean(asd) if asd else float("nan"))
    for a, b in PAIRS[:2]:
        rec[f"{a}|{b}"] = paired([v[0] for v in vals[a]], [v[0] for v in vals[b]])
    roi_rows.append(rec)
for key in [f"{a}|{b}" for a, b in PAIRS[:2]]:
    for r, ph in zip(roi_rows, holm([x[key]["p_t"] for x in roi_rows])):
        r[key]["p_holm"] = ph

# ---------------- 落盘 ----------------
json.dump(dict(n_cases=len(ks), centroid=cen, centroid_pairs=cen_pairs, per_roi=roi_rows),
          open(os.path.join(OUT, "stats_summary.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2, default=float)

with open(os.path.join(OUT, "stats_per_roi.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["ROI", "n", "Dice_3D", "SD_3D", "Dice_Swin", "SD_Swin", "Dice_nnUNet", "SD_nnUNet",
                "HD95_3D", "HD95_Swin", "HD95_nnUNet", "ASD_3D", "ASD_Swin", "ASD_nnUNet",
                "d_Swin-3D", "CI_lo", "CI_hi", "p_t", "p_Wilcoxon", "p_Holm", "r_rb", "Swin_better",
                "d_nn-3D", "CI_lo_nn", "CI_hi_nn", "p_t_nn", "p_Wilcoxon_nn", "p_Holm_nn",
                "r_rb_nn", "nn_better"])
    for r in roi_rows:
        s, n = r["Swin UNETR|3D U-Net"], r["nnUNet|3D U-Net"]
        w.writerow([r["roi"], r["n"],
                    f"{r['3D U-Net']['dice']:.4f}", f"{r['3D U-Net']['sd']:.4f}",
                    f"{r['Swin UNETR']['dice']:.4f}", f"{r['Swin UNETR']['sd']:.4f}",
                    f"{r['nnUNet']['dice']:.4f}", f"{r['nnUNet']['sd']:.4f}",
                    f"{r['3D U-Net']['hd95']:.2f}", f"{r['Swin UNETR']['hd95']:.2f}",
                    f"{r['nnUNet']['hd95']:.2f}",
                    f"{r['3D U-Net']['asd']:.2f}", f"{r['Swin UNETR']['asd']:.2f}",
                    f"{r['nnUNet']['asd']:.2f}",
                    f"{s['mean_diff']:+.4f}", f"{s['ci_lo']:+.4f}", f"{s['ci_hi']:+.4f}",
                    f"{s['p_t']:.3g}", f"{s['p_w']:.3g}", f"{s['p_holm']:.3g}",
                    f"{s['r']:+.3f}", s["n_up"],
                    f"{n['mean_diff']:+.4f}", f"{n['ci_lo']:+.4f}", f"{n['ci_hi']:+.4f}",
                    f"{n['p_t']:.3g}", f"{n['p_w']:.3g}", f"{n['p_holm']:.3g}",
                    f"{n['r']:+.3f}", n["n_up"]])

with open(os.path.join(OUT, "stats_centroid.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["model", "n", "median", "IQR_lo", "IQR_hi", "mean", "sd", "P90",
                "le3_pct", "le5_pct", "le10_pct", "err_x", "err_y", "err_z", "abs_err_z",
                "tta_conf"])
    for r in cen:
        w.writerow([r["model"], r["n"], f"{r['median']:.2f}", f"{r['q1']:.2f}", f"{r['q3']:.2f}",
                    f"{r['mean']:.2f}", f"{r['sd']:.2f}", f"{r['p90']:.2f}", f"{r['le3']:.1f}",
                    f"{r['le5']:.1f}", f"{r['le10']:.1f}", f"{r['errx']:+.2f}",
                    f"{r['erry']:+.2f}", f"{r['errz']:+.2f}", f"{r['absz']:.2f}",
                    "" if r["conf"] is None else f"{r['conf']:.4f}"])
    w.writerow([])
    w.writerow(["pair", "mean_diff", "CI_lo", "CI_hi", "median_diff", "med_CI_lo", "med_CI_hi",
                "sd_diff", "p_t", "p_Wilcoxon", "p_Holm", "r_rb", "a_better/n"])
    for r in cen_pairs:
        w.writerow([f"{r['a']} - {r['b']}", f"{r['mean_diff']:+.2f}", f"{r['ci_lo']:+.2f}",
                    f"{r['ci_hi']:+.2f}", f"{r['med_diff']:+.2f}", f"{r['med_ci'][0]:+.2f}",
                    f"{r['med_ci'][1]:+.2f}", f"{r['sd_diff']:.2f}", f"{r['p_t']:.3g}",
                    f"{r['p_w']:.3g}", f"{r['p_holm']:.3g}", f"{r['r']:+.3f}",
                    f"{r['n_down']}/{r['n']}"])

print("\n--- 质心 d_pred_gt ---")
for r in cen:
    print(f"{r['model']:12s} median={r['median']:.2f} IQR=[{r['q1']:.2f},{r['q3']:.2f}] "
          f"mean={r['mean']:.2f}±{r['sd']:.2f} P90={r['p90']:.2f} le5={r['le5']:.1f}% "
          f"errz={r['errz']:+.2f}")
for r in cen_pairs:
    print(f"{r['a']:12s}-{r['b']:9s} dmean={r['mean_diff']:+.2f} "
          f"[{r['ci_lo']:+.2f},{r['ci_hi']:+.2f}] p_t={r['p_t']:.4f} p_W={r['p_w']:.4f} "
          f"Holm={r['p_holm']:.4f} r={r['r']:+.3f}")

print("\n--- 逐 ROI Dice ---")
for r in roi_rows:
    s, n = r["Swin UNETR|3D U-Net"], r["nnUNet|3D U-Net"]
    print(f"{r['roi']:14s} {r['3D U-Net']['dice']:.4f} {r['Swin UNETR']['dice']:.4f} "
          f"{r['nnUNet']['dice']:.4f} | Swin {s['mean_diff']:+.4f} p_t={s['p_t']:.4f} "
          f"p_W={s['p_w']:.4f} | nn {n['mean_diff']:+.4f} p_t={n['p_t']:.4f} p_W={n['p_w']:.4f}")
print("\n写出:", OUT)
