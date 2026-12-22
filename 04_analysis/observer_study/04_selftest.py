# -*- coding: utf-8 -*-
"""04 自测：在医师动笔之前，先证明分析管线是对的。

做三件事：
  A. ICC(2,1) 的统计性质检验（已知结构的数据，结论可预判）
  B. 轮廓面积加权质心的平移不变性（整体 +5 mm，重算必须正好 +5 mm）
  C. 端到端：用真实 RTSTRUCT 伪造 3 位观察者（z 向人为偏移 0 / 3 / 6 mm），
     跑完整 03 流程，检查两两距离是否正好为 3 / 3 / 6 mm

任何一项不过，说明脚本有问题，此时不要让医师开始勾画。
"""
import os
import sys
import csv
import json
import shutil
import tempfile

import numpy as np
import pydicom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ROOT, load_case_table, case_dir, contour_centroid, icc_2_1,
                    read_roi_centroid)

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  [PASS] " if cond else "  [FAIL] ") + name + ("  " + detail if detail else ""))


# ------------------------------------------------------------------ A. ICC
def test_icc():
    print("\n[A] ICC(2,1) 统计性质")
    rng = np.random.default_rng(7)

    X = np.tile(rng.normal(0, 10, (20, 1)), (1, 4))
    check("四位观察者完全一致 -> ICC = 1.0", abs(icc_2_1(X) - 1.0) < 1e-9,
          "ICC=%.4f" % icc_2_1(X))

    # 真值方差 tau^2，独立噪声 sigma^2 -> ICC 理论值 tau^2/(tau^2+sigma^2)
    n, k, tau, sig = 4000, 4, 4.0, 2.0
    subj = rng.normal(0, tau, (n, 1))
    X = subj + rng.normal(0, sig, (n, k))
    theo = tau ** 2 / (tau ** 2 + sig ** 2)
    got = icc_2_1(X)
    check("仿真方差结构下 ICC 收敛到理论值", abs(got - theo) < 0.02,
          "实测 %.3f / 理论 %.3f" % (got, theo))

    # 绝对一致性应惩罚评分者系统偏移：加入大偏移后 ICC(2,1) 必须明显下降
    X = subj + rng.normal(0, 0.5, (n, k))
    base = icc_2_1(X)
    X2 = X + np.array([0, 8, -8, 16])[None, :]
    with_off = icc_2_1(X2)
    check("评分者系统偏移使 ICC(2,1) 下降", with_off < base - 0.1,
          "%.3f -> %.3f" % (base, with_off))


# ------------------------------------------------- B. 质心平移不变性
def test_centroid_shift():
    print("\n[B] 轮廓面积加权质心的平移不变性")
    tab = load_case_table()
    center, case = next(iter(sorted(tab)))
    cd = case_dir(center, case)
    rs_path = next(os.path.join(cd, f) for f in os.listdir(cd)
                   if str(pydicom.dcmread(os.path.join(cd, f), stop_before_pixels=True,
                                          force=True).get("Modality", "")) == "RTSTRUCT")
    ds = pydicom.dcmread(rs_path, force=True)
    from dicom_io import _roi_number, _roi_contours
    num = _roi_number(ds, "PTV")
    cs = _roi_contours(ds, num)
    c0, n0, v0 = contour_centroid(cs)
    check("能读出质心与层数", c0 is not None and n0 > 10,
          "nSlice=%d  vol=%.0f cc" % (n0, v0 / 1000))

    for shift in (5.0, -7.5):
        for c in cs:
            p = np.array(c.ContourData, dtype=float).reshape(-1, 3)
            p[:, 2] += shift
            c.ContourData = [float(v) for v in p.ravel()]
        c1, _, _ = contour_centroid(cs)
        err = abs((c1[2] - c0[2]) - shift)
        check("z 整体平移 %+.1f mm 后可精确复现" % shift, err < 1e-6, "残差 %.2e mm" % err)
        for c in cs:                              # 复位
            p = np.array(c.ContourData, dtype=float).reshape(-1, 3)
            p[:, 2] -= shift
            c.ContourData = [float(v) for v in p.ravel()]


# ------------------------------------------------- C. 端到端
def test_end_to_end(tmp):
    print("\n[C] 端到端：伪造 3 位观察者跑完整分析")
    with open(os.path.join(ROOT, "observer_sample.csv"), encoding="utf-8-sig") as f:
        sample = list(csv.DictReader(f))[:3]

    ret = os.path.join(tmp, "returns")
    shifts = {"A": 0.0, "B": 3.0, "C": 6.0}
    for r in sample:
        cd = case_dir(r["center"], r["case"])
        rs_path = next(os.path.join(cd, f) for f in os.listdir(cd)
                       if str(pydicom.dcmread(os.path.join(cd, f), stop_before_pixels=True,
                                              force=True).get("Modality", "")) == "RTSTRUCT")
        for obs, dz in shifts.items():
            ds = pydicom.dcmread(rs_path, force=True)
            from dicom_io import _roi_number, _roi_contours
            num = _roi_number(ds, "PTV")
            for c in _roi_contours(ds, num):
                p = np.array(c.ContourData, dtype=float).reshape(-1, 3)
                p[:, 2] += dz
                c.ContourData = [float(v) for v in p.ravel()]
            if obs == "C":                       # 故意留一位用旧格式，覆盖兼容分支
                d = os.path.join(ret, r["blind_id"])
                fn = obs + ".dcm"
            else:                                # 新格式：目录=观察者，文件=病例号
                d = os.path.join(ret, obs)
                fn = r["blind_id"] + ".dcm"
            os.makedirs(d, exist_ok=True)
            ds.save_as(os.path.join(d, fn), write_like_original=False)

    sub = os.path.join(tmp, "sample3.csv")
    with open(sub, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(sample[0].keys()))
        w.writeheader()
        w.writerows(sample)

    import subprocess
    exe = sys.executable
    script = os.path.join(ROOT, "03_analyze_observers.py")
    r = subprocess.run([exe, script, "--sample", sub, "--returns", ret, "--outdir", tmp],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        check("03 脚本运行成功", False, (r.stderr or "")[-400:])
        return
    check("03 脚本运行成功", True)

    pw = os.path.join(tmp, "observer_pairwise.csv")
    if not os.path.exists(pw):
        check("生成 observer_pairwise.csv", False)
        return
    with open(pw, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    d3 = np.array([float(x["d3"]) for x in rows])
    dzc = np.array([float(x["dz"]) for x in rows])
    check("配对数量 = 3 例 x C(3,2) = 9", len(rows) == 9, "实际 %d" % len(rows))
    check("3D 距离集合应为 {3,3,6}", set(np.round(d3, 2)) == {3.0, 6.0},
          "实测 " + str(sorted(set(np.round(d3, 2)))))
    check("Δz 集合应为 {±3, ±6}", set(np.round(np.abs(dzc), 2)) == {3.0, 6.0},
          "实测 " + str(sorted(set(np.round(np.abs(dzc), 2)))))

    sj = os.path.join(tmp, "summary.json")
    if os.path.exists(sj):
        with open(sj, encoding="utf-8") as f:
            S = json.load(f)
        check("P95 = 6.00 mm", abs(S["pairwise"]["p95"] - 6.0) < 1e-6,
              "实测 %.3f" % S["pairwise"]["p95"])
        check("ICC(z) 接近 1（仅平移，排序不变）", S["icc"]["z"] > 0.99,
              "ICC(z)=%.4f" % S["icc"]["z"])
        check("三亚轴中位绝对差 ≈ 0", max(S["axis"][a]["abs_median"] for a in "xy") < 0.5,
              "x %.3f / y %.3f" % (S["axis"]["x"]["abs_median"], S["axis"]["y"]["abs_median"]))


def main():
    print("=" * 70)
    print("观察者研究分析管线自测")
    print("=" * 70)
    test_icc()
    test_centroid_shift()
    tmp = tempfile.mkdtemp(prefix="obs_selftest_")
    try:
        test_end_to_end(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + "=" * 70)
    print("通过 %d 项，失败 %d 项" % (len(OK), len(FAIL)))
    if FAIL:
        print("失败项：" + "；".join(FAIL))
        print("**不要在此状态启动医师勾画**——先修脚本。")
        sys.exit(1)
    print("管线可用。可以生成数据包并交给医师。")


if __name__ == "__main__":
    main()
