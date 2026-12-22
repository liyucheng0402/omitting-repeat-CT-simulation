# -*- coding: utf-8 -*-
"""03 回收后分析：观察者间 PTV 质心变异。

目录约定：
    returns/OBS-01/A.dcm   returns/OBS-01/B.dcm   ...   （观察者文件名即观察者代号）
    returns/OBS-02/A.dcm   ...

用法：
    python 03_analyze_observers.py                     # 全量分析
    python 03_analyze_observers.py --min-obs 2         # 只要求至少 2 位观察者

产出：
    observer_pairwise.csv   每例每对观察者的 Δx/Δy/Δz/3D 距离
    per_case_summary.csv    逐例共识质心、最大两两距离
    summary.md              可直接进论文的结果段（数字 + 表）
    fig_observer_dist.png   两两距离分布与 P95
    fig_axis_compare.png    三轴 |Δ| 与模型误差对照
"""
import os
import sys
import csv
import json
import glob
import argparse
import itertools
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ROOT, load_case_table, read_roi_centroid, pairwise_distances,
                    icc_2_1, bland_altman, describe, set_cjk_font, boot_ci_cluster)

RET = os.path.join(ROOT, "returns")
MODEL_CSV = os.path.join(os.path.dirname(ROOT), "3D_unet", "analysis_thickness_generalization.csv")

# 真实 TPS / 勾画软件导出 RTSTRUCT 时 Manufacturer 会落在这些名字上
REAL_TPS = ("VARIAN", "ECLIPSE", "ELEKTA", "MONACO", "PHILIPS", "PINNACLE",
            "RAYSEARCH", "RAYSTATION", "SIEMENS", "ACCURAY", "BRAINLAB", "MIM",
            "CMS", "THERAPLAN", "UNITED IMAGING", "UIH")
# 本中心自研勾画系统的导出标识（非商业 TPS，但为真实医师勾画）
SELF_DEV = ("ISO_SYSTEM",)


def _ratio(a, b):
    """a/b；分母为 0 时返回 nan（自测里人为构造的零变异会触发）。"""
    return float(a) / float(b) if abs(float(b)) > 1e-12 else float("nan")


def check_provenance(ret):
    """核查回收结构集的导出环境，返回需要写进 Methods 的说明。

    两种情形：
    - 商业 TPS（Varian/Elekta/Philips/RaySearch…）：正常；
    - 本中心自研系统（ISO_SYSTEM）：属真实医师勾画，但 Manufacturer 非商业 TPS，
      且通常不带 InstanceCreationDate/Time，投稿时须在 Methods 注明勾画平台与导出方式，
      否则审稿人无法判断勾画环境；
    - 其它完全陌生的标识：提示复核，避免混入非临床数据。
    """
    import pydicom
    mfrs, no_time, n = {}, 0, 0
    for fp in sorted(glob.glob(os.path.join(ret, "*", "*.dcm"))):
        try:
            ds = pydicom.dcmread(fp, stop_before_pixels=True, force=True)
        except Exception:
            continue
        n += 1
        m = str(ds.get("Manufacturer", "")).strip()
        mfrs[m] = mfrs.get(m, 0) + 1
        if not str(ds.get("InstanceCreationDate", "")).strip():
            no_time += 1
    if n == 0:
        return []
    out = []
    selfdev = {(m, c) for m, c in mfrs.items() if any(k in m.upper() for k in SELF_DEV)}
    other = {(m, c) for m, c in mfrs.items()
             if not any(k in m.upper() for k in REAL_TPS + SELF_DEV)}
    if selfdev:
        out.append("导出环境为自研勾画系统（Manufacturer = %s，%d/%d 个文件），无 InstanceCreationDate/Time。"
                   % ("、".join(m for m, _ in selfdev), sum(c for _, c in selfdev), n))
        out.append("**投稿前须在 Methods 注明勾画平台为该自研系统、观察者在其上独立勾画并导出 RTSTRUCT**，"
                   "否则审稿人无法判断勾画环境。")
    if other:
        out.append("以下 Manufacturer 不在已知 TPS 或自研系统名单内，请复核是否混入非临床数据：%s"
                   % "、".join("%s×%d" % (m or "空", c) for m, c in sorted(other)))
    return out



def load_observers(sample, min_obs, ret=RET):
    """返回 ({observer: {blind_id: centroid}}, 全部盲法编号)。

    支持两种回收结构（可混用）：
      returns/<代号>/OBS-07.dcm   推荐：代号只体现在文件夹名，文件名保持病例号不变
      returns/OBS-07/<代号>.dcm   兼容旧格式：目录是病例号，文件名是观察者代号

    为什么推荐前者：医师侧不需要"改文件名"，只需把结构集存进自己的文件夹，
    文件名沿用病例号（TPS 导出时最不容易写错）；研究者收齐后改名即可。
    """
    obs = {}

    def put(observer, bid, fp):
        try:
            cen, nsl, vol = read_roi_centroid(fp, "PTV")
        except Exception as e:
            print("  !! %s 读取失败：%s" % (fp, e))
            return
        if cen is None:
            print("  !! %s 中未找到可算轮廓（ROI 名称须为 PTV）" % fp)
            return
        if bid in obs.get(observer, {}):
            print("  !! %s 的 %s 出现重复文件，已保留先读到的：%s" % (observer, bid, fp))
            return
        obs.setdefault(observer, {})[bid] = cen

    for d in sorted(glob.glob(os.path.join(ret, "*"))):
        if not os.path.isdir(d):
            continue
        base = os.path.basename(d)
        for fp in sorted(glob.glob(os.path.join(d, "*.dcm"))):
            stem = os.path.splitext(os.path.basename(fp))[0]
            if base.upper().startswith("OBS-"):
                put(stem, base, fp)      # 旧格式：目录=病例，文件=观察者
            else:
                put(base, stem, fp)      # 新格式：目录=观察者，文件=病例

    ids = [r["blind_id"] for r in sample]
    keep = [k for k, v in obs.items() if len(v) >= min_obs]
    print("观察者：", {k: len(v) for k, v in obs.items()})
    for k in obs:
        miss = [i for i in ids if i not in obs[k]]
        if miss:
            print("  %s 缺 %d 例：%s" % (k, len(miss), miss))
    return {k: obs[k] for k in keep}, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-obs", type=int, default=2)
    ap.add_argument("--sample", default=os.path.join(ROOT, "observer_sample.csv"))
    ap.add_argument("--returns", default=RET, help="回收目录（默认 returns/）")
    ap.add_argument("--outdir", default=ROOT, help="输出目录（默认脚本目录）")
    args = ap.parse_args()

    with open(args.sample, encoding="utf-8-sig") as f:
        sample = list(csv.DictReader(f))
    meta = {r["blind_id"]: r for r in sample}
    tab = load_case_table()

    obs, ids = load_observers(sample, args.min_obs, args.returns)
    names = sorted(obs)
    if len(names) < 2:
        print("\n可用观察者不足 2 位，无法计算观察者间变异。把回收的结构集放进 returns/OBS-xx/ 再运行。")
        return

    # 只保留所有观察者都完成的病例（配对完整，避免缺失偏倚）
    complete = [i for i in ids if all(i in obs[k] for k in names)]
    dropped = [i for i in ids if i not in complete]
    print("\n可用病例 %d / %d；因缺失剔除：%s" % (len(complete), len(ids), dropped or "无"))
    if len(complete) < 3:
        print("完整病例过少，无法分析。")
        return

    C = np.array([[obs[k][i] for i in complete] for k in names])   # (n_obs, n_case, 3)
    d3, comp = pairwise_distances(C)

    # ---------------- 逐对明细 ----------------
    rows = []
    for ci, case in enumerate(complete):
        for a, b in itertools.combinations(range(len(names)), 2):
            v = C[a, ci] - C[b, ci]
            rows.append(dict(case=case, center=meta[case]["center"], vol_cc=float(meta[case]["vol_cc"]),
                             obs_i=names[a], obs_j=names[b],
                             dx=round(float(v[0]), 3), dy=round(float(v[1]), 3),
                             dz=round(float(v[2]), 3), d3=round(float(np.linalg.norm(v)), 3)))
    with open(os.path.join(args.outdir, "observer_pairwise.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # ---------------- 逐例汇总 ----------------
    cons = C.mean(axis=0)
    pcs = []
    for ci, case in enumerate(complete):
        sub = [r["d3"] for r in rows if r["case"] == case]
        pcs.append(dict(case=case, center=meta[case]["center"], vol_cc=float(meta[case]["vol_cc"]),
                        n_obs=len(names), consensus_x=round(float(cons[ci, 0]), 2),
                        consensus_y=round(float(cons[ci, 1]), 2), consensus_z=round(float(cons[ci, 2]), 2),
                        mean_pairwise=round(float(np.mean(sub)), 2),
                        max_pairwise=round(float(np.max(sub)), 2)))
    with open(os.path.join(args.outdir, "per_case_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(pcs[0].keys()))
        w.writeheader(); w.writerows(pcs)

    # ---------------- 统计 ----------------
    S = describe(d3)
    # 同一病例贡献多个配对数，不独立 -> 按病例整群 bootstrap 才不低估 CI
    S["p95_ci_cluster"] = boot_ci_cluster(d3, np.array([r["case"] for r in rows]),
                                          lambda v: float(np.percentile(v, 95)),
                                          n_boot=2000, seed=1)
    by_center = {}
    for c in ["center1", "center2"]:
        m = np.array([r["d3"] for r in rows if r["center"] == c])
        if len(m):
            by_center[c] = describe(m)
    axis_stats = {}
    for ax, nm in enumerate("xyz"):
        aa = np.abs(comp[:, ax])
        axis_stats[nm] = dict(abs_median=float(np.median(aa)), abs_p95=float(np.percentile(aa, 95)),
                              ba=bland_altman(comp[:, ax]))
    icc = {nm: icc_2_1(C[:, :, ax].T) for ax, nm in enumerate("xyz")}
    d_cons = np.linalg.norm(C - cons[None, :, :], axis=2)          # (n_obs, n_case)

    # ---------------- 分层：PTV 体积三分位 ----------------
    vols = np.array([float(meta[c]["vol_cc"]) for c in complete])
    vq1, vq2 = np.percentile(vols, [33.333, 66.667]) if len(vols) >= 9 else (np.median(vols),) * 2
    by_vol = {}
    for lab, sel in [("T1 小", vols <= vq1), ("T2 中", (vols > vq1) & (vols <= vq2)),
                     ("T3 大", vols > vq2)]:
        cset = {complete[i] for i in np.where(sel)[0]}
        m = np.array([r["d3"] for r in rows if r["case"] in cset])
        if len(m) >= 3:
            by_vol[lab] = describe(m)
            by_vol[lab]["n_case"] = len(cset)

    # ---------------- 每位观察者相对共识的有符号偏移 ----------------
    # 用于抓"某人整体偏上/偏下"：这是系统偏移，不是随机变异，必须在 Results 里交代
    ob_bias = {}
    for k, nm in enumerate(names):
        v = C[k] - cons                                             # (n_case, 3)
        ob_bias[nm] = dict(dx=float(v[:, 0].mean()), dy=float(v[:, 1].mean()),
                           dz=float(v[:, 2].mean()),
                           d3_median=float(np.median(np.linalg.norm(v, axis=1))))

    # ---------------- 阈值判定（对应 protocol 第六节先写死的三种情形） ----------------
    frac_le5 = float(np.mean(d3 <= 5.0))
    case_all_ok = [r["case"] for r in pcs if r["max_pairwise"] <= 5.0]
    scenario = ("A 有利（P95 ≥ 5 mm）" if S["p95"] >= 5
                else "B 边界（3–5 mm）" if S["p95"] >= 3 else "C 不利（< 3 mm）")

    # ---------------- 模型误差（论文主结果口径） ----------------
    # 不要用 centroids_normalized.csv 的 PTV_dist3d_mm：那一列是另一条处理链的
    # 中间量（中位 ~45 mm），与论文报告的 4.79 mm 不是一个口径，直接引用会得出
    # "模型误差 54 mm" 这种离谱结论。主结果口径在 analysis_thickness_generalization.csv。
    MS = MG = MC = None
    if os.path.exists(MODEL_CSV):
        mrows = list(csv.DictReader(open(MODEL_CSV, encoding="utf-8-sig")))
        cmap = {"center1": "C1_5mm", "center2": "C2_3mm"}
        per = {(r["center"], r["case"]): r for r in mrows}
        # (a) 外部测试集整体（与论文 Results 同口径，仅作量级基准）
        ext = [r for r in mrows if r["center"] == "C2_3mm"]
        if len(ext) > 2:
            MS = describe([float(r["d3"]) for r in ext])
            MS["axis_abs_median"] = {ax: float(np.median([abs(float(r[ax])) for r in ext]))
                                     for ax in ("err_x", "err_y", "err_z")}
        # (b) 与观察者研究同一批病例（能匹配上的子集），报告样本数
        mm, ma = [], {"err_x": [], "err_y": [], "err_z": []}
        for c in complete:
            k = (cmap.get(meta[c]["center"], ""), meta[c]["case"])
            if k in per:
                mm.append(float(per[k]["d3"]))
                for ax in ma:
                    ma[ax].append(abs(float(per[k][ax])))
        if len(mm) >= 8:
            MC = describe(mm)
            MC["axis_abs_median"] = {ax: float(np.median(v)) for ax, v in ma.items()}
            MC["paired_ids"] = [c for c in complete
                                if (cmap.get(meta[c]["center"], ""), meta[c]["case"]) in per]

    # ---------------- 图 ----------------
    import matplotlib.pyplot as plt
    set_cjk_font()

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=200)
    ax[0].hist(d3, bins=24, color="#4C72B0", edgecolor="white")
    for val, c, lab in [(S["median"], "#2C3E50", "中位 %.1f" % S["median"]),
                        (S["p95"], "#C44E52", "P95 %.1f" % S["p95"])]:
        ax[0].axvline(val, color=c, lw=1.4, ls="--")
        ax[0].text(val, ax[0].get_ylim()[1] * 0.92, " " + lab, color=c, fontsize=8, ha="left")
    ax[0].axvline(5, color="#999999", lw=1, ls=":")
    ax[0].text(5, ax[0].get_ylim()[1] * 0.78, " 5 mm 阈值", color="#777777", fontsize=8)
    ax[0].set_xlabel("观察者间 PTV 质心距离 (mm)")
    ax[0].set_ylabel("配对数")
    ax[0].set_title("(a) 观察者间质心距离分布", fontsize=10, loc="left")

    data = [np.abs(comp[:, 0]), np.abs(comp[:, 1]), np.abs(comp[:, 2])]
    bp = ax[1].boxplot(data, labels=["左右 x", "前后 y", "头脚 z"], patch_artist=True,
                       widths=0.55, showfliers=False)
    for p, c in zip(bp["boxes"], ["#8FA8C8", "#8FA8C8", "#C44E52"]):
        p.set_facecolor(c); p.set_edgecolor("#2C3E50")
    for med in bp["medians"]:
        med.set_color("#2C3E50")
    ax[1].set_ylabel("|Δ| (mm)")
    ax[1].set_title("(b) 三轴分量的绝对差", fontsize=10, loc="left")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "fig_observer_dist.png"))
    plt.close(fig)

    # ---------------- 报告 ----------------
    lines = []
    A = lines.append
    prov = check_provenance(args.returns)
    if prov:
        A("> **数据来源说明（投稿前须处理）**")
        for m in prov:
            A("> - %s" % m)
        A("")
    A("# 观察者间 PTV 质心变异 —— 结果\n")
    A("观察者 %d 位（%s），完整病例 %d 例，配对 %d 对。\n"
      % (len(names), "、".join(names), len(complete), len(d3)))
    A("## 一、观察者间质心距离（3D）\n")
    A("| 指标 | 值 (mm) |\n|---|---|")
    A("| 中位 (95%% CI) | %.2f (%.2f–%.2f) |" % (S["median"], *S["median_ci"]))
    A("| 均值 ± SD | %.2f ± %.2f |" % (S["mean"], S["sd"]))
    A("| IQR | %.2f – %.2f |" % (S["p25"], S["p75"]))
    A("| **P95（整群 bootstrap 95%% CI）** | **%.2f (%.2f–%.2f)** |" % (S["p95"], *S["p95_ci_cluster"]))
    A("| 最大 | %.2f |" % S["max"])
    for c, v in by_center.items():
        A("| %s 中位 / P95 | %.2f / %.2f |" % (c, v["median"], v["p95"]))
    A("")
    A("## 二、分轴分解（Bland–Altman，两两差值）\n")
    A("| 轴 | 绝对差中位 | 绝对差 P95 | bias | LoA 下限 | LoA 上限 |\n|---|---|---|---|---|---|")
    for nm, st in axis_stats.items():
        A("| %s | %.2f | %.2f | %+.2f | %+.2f | %+.2f |"
          % (nm, st["abs_median"], st["abs_p95"], st["ba"]["bias"], st["ba"]["loa_low"], st["ba"]["loa_high"]))
    A("")
    A("## 三、一致性（ICC(2,1)，绝对一致、单评分者）\n")
    A("| 轴 | ICC(2,1) |\n|---|---|")
    for nm, v in icc.items():
        A("| %s | %.3f |" % (nm, v))
    A("")
    A("## 四、与模型误差对照\n")
    A("- 观察者相对共识的偏差：中位 %.2f mm，P95 %.2f mm"
      % (float(np.median(d_cons)), float(np.percentile(d_cons, 95))))
    if MS:
        A("- 模型 PTV 质心 3D 误差（外部测试集 n=%d，论文 Results 口径）：中位 %.2f mm，P95 %.2f mm"
          % (MS["n"], MS["median"], MS["p95"]))
        A("- **两者不是同一批病例，只作量级参照**：模型误差是「模型 vs 参考勾画」，含系统偏差；"
          "观察者间距离是「人 vs 人」，是随机变异。二者的 P95 不可直接相除。")
    if MC:
        if MC["n"] >= 15:
            A("- 同一批可匹配病例（n=%d）：模型 3D 误差中位 %.2f mm，P95 %.2f mm"
              % (MC["n"], MC["median"], MC["p95"]))
        else:
            A("- 同一批可匹配病例仅 n=%d，尾部不可靠，只报中位：模型 3D 误差中位 %.2f mm"
              % (MC["n"], MC["median"]))
    if MS:
        A("")
        A("| 轴 | 观察者间 \\|Δ\\| 中位 | 模型 \\|误差\\| 中位 | 模型/人间 |\n|---|---|---|---|")
        for ax, nm in [("err_x", "x"), ("err_y", "y"), ("err_z", "z")]:
            mo = MS["axis_abs_median"][ax]
            hu = axis_stats[nm]["abs_median"]
            A("| %s | %.2f | %.2f | %.2f× |" % (nm, hu, mo, mo / hu if hu else float("nan")))
        A("")
        A("**怎么读这两组数：**")
        A("1. 观察者间 P95 = %.2f mm，是「同一例换个人勾，质心会偏多少」的临床上限；"
          "模型的 P95 = %.2f mm 含少数灾难病例，不宜直接比。"
          % (S["p95"], MS["p95"]))
        A("2. 更稳的比法是中位：模型总误差 %.2f mm vs 人间距离中位 %.2f mm，"
          "即模型误差约为「两个人之间的典型分歧」的 %.1f 倍。"
          % (MS["median"], S["median"], _ratio(MS["median"], S["median"])))
        A("3. 分轴看，z 方向模型/人间 = %.2f×，x/y 为 %.2f×/%.2f×——"
          "若 z 的倍数明显更高，说明头脚方向仍有算法可改进空间，不能全推给层厚。"
          % (_ratio(MS["axis_abs_median"]["err_z"], axis_stats["z"]["abs_median"]),
             _ratio(MS["axis_abs_median"]["err_x"], axis_stats["x"]["abs_median"]),
             _ratio(MS["axis_abs_median"]["err_y"], axis_stats["y"]["abs_median"])))
        A("4. 若观察者间 P95 ≥ 5 mm，则「≤5 mm 省略复位」这一要求本身就比医师之间更严格，"
          "换言之该阈值不是宽松而是偏紧——这是本研究给 5 mm 找的出处。")
    A("")
    A("## 五、分层分析\n")
    if by_vol:
        A("### 5.1 按 PTV 体积三分位（切点 %.0f / %.0f cc）\n" % (vq1, vq2))
        A("| 层 | 例数 | 配对 | 中位 | P95 |\n|---|---|---|---|---|")
        for lab, st in by_vol.items():
            A("| %s | %d | %d | %.2f | %.2f |" % (lab, st["n_case"], st["n"], st["median"], st["p95"]))
        A("")
    A("### 5.2 按中心（层厚）\n")
    A("| 中心 | 层厚 | 例数 | 配对 | 中位 | P95 |\n|---|---|---|---|---|---|")
    for c in ["center1", "center2"]:
        st = by_center.get(c)
        if not st:
            continue
        ncase = sum(1 for r in complete if meta[r]["center"] == c)
        A("| %s | %s | %d | %d | %.2f | %.2f |"
          % (c, "5 mm" if c == "center1" else "3 mm", ncase, st["n"], st["median"], st["p95"]))
    A("")
    A("### 5.3 每位观察者相对四人共识的平均偏移（有符号，mm）\n")
    A("| 观察者 | Δx | Δy | Δz | 3D 偏差中位 |\n|---|---|---|---|---|")
    for nm, v in ob_bias.items():
        A("| %s | %+.2f | %+.2f | %+.2f | %.2f |"
          % (nm, v["dx"], v["dy"], v["dz"], v["d3_median"]))
    A("")
    A("任一位在某一轴出现 1.5 mm 以上的同向偏移，即为系统偏移而非随机分歧；"
      "此时应在 Results 中说明，并考虑按观察者分层报告。")
    A("")
    A("## 六、阈值判定与情形归属\n")
    A("- 两两距离 ≤ 5 mm 的比例：**%.1f%%**（%d/%d 对）" % (frac_le5 * 100, int(round(frac_le5 * len(d3))), len(d3)))
    A("- 四人全部落在 5 mm 内的病例：**%d / %d**（%.0f%%）"
      % (len(case_all_ok), len(complete), 100.0 * len(case_all_ok) / len(complete)))
    A("- 主终点 P95 = **%.2f mm**（95%% CI %.2f–%.2f）→ 归入 **%s**"
      % (S["p95"], *S["p95_ci_cluster"], scenario))
    A("")
    if scenario.startswith("A"):
        A("按 protocol 第六节预设：5 mm 阈值获得临床出处，模型误差可表述为"
          "「与医师间变异同量级或更小」，无需改动主线。")
    elif scenario.startswith("B"):
        A("按 protocol 第六节预设：阈值应改为「与人间变异同量级」，结论从"
          "「满足 5 mm 阈值」改为「处于临床可接受区间」，不改主线。")
    else:
        A("按 protocol 第六节预设：如实报告，把「层厚是瓶颈」降级为「部分解释」，"
          "并增加「算法仍有优化空间」一段。")
    A("")

    A("## 七、最难的 5 例（两两距离最大）\n")
    A("| 病例 | 中心 | 体积 cc | 两两均值 | 两两最大 |\n|---|---|---|---|---|")
    for r in sorted(pcs, key=lambda t: -t["max_pairwise"])[:5]:
        A("| %s | %s | %.0f | %.2f | %.2f |" % (r["case"], r["center"], r["vol_cc"],
                                                r["mean_pairwise"], r["max_pairwise"]))
    A("")

    with open(os.path.join(args.outdir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(n_obs=len(names), observers=names, n_case=len(complete),
                       pairwise=S, by_center=by_center, axis=axis_stats, icc=icc,
                       model=None if not MS else MS,
                       model_same_cases=None if not MC else MC,
                       dev_to_consensus=describe(d_cons)), f, ensure_ascii=False, indent=1)

    print("\n" + "\n".join(lines))
    print("\n输出：observer_pairwise.csv / per_case_summary.csv / summary.md / summary.json / fig_observer_dist.png")


if __name__ == "__main__":
    main()
