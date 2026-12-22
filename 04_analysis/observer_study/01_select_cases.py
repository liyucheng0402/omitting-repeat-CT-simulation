# -*- coding: utf-8 -*-
"""01 分层抽样：按「中心 × PTV 体积三分位」抽 25 例，生成盲法编号。

为什么这样分层：
- 中心：C1 5 mm 层厚 / C2 3 mm 层厚，勾画变异随层厚变化，两中心必须都有代表；
- PTV 体积：勾画变异最大的驱动因素是靶区大小与邻近器官对比度，按体积三分位分层
  可避免抽到一堆"大而好画"的病例，把观察者间变异系统性低估。

输出：
- observer_sample.csv   给分析用的清单（含盲法编号，不含真实病例名）
- key_map.csv           盲法编号 ↔ 真实病例（**单独保存，医师不可见**）
"""
import os
import csv
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_case_table, ROOT

N_TOTAL = 25
SEED = 20261212
RATIO = {"center1": 0.614, "center2": 0.386}   # 135 : 85


def largest_remainder(total, weights):
    raw = {k: total * w for k, w in weights.items()}
    base = {k: int(np.floor(v)) for k, v in raw.items()}
    left = total - sum(base.values())
    order = sorted(raw, key=lambda k: raw[k] - base[k], reverse=True)
    for k in order[:left]:
        base[k] += 1
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_TOTAL)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    tab = load_case_table()
    by_center = {}
    for (center, case), v in tab.items():
        c = "center1" if center.lower().startswith("center1") else "center2"
        by_center.setdefault(c, []).append((case, v))

    rng = np.random.default_rng(args.seed)

    # 1) 中心间分配
    n_center = largest_remainder(args.n, RATIO)

    picked = []
    print("=" * 78)
    print("分层抽样：%d 例，seed=%d" % (args.n, args.seed))
    print("=" * 78)
    for c in ["center1", "center2"]:
        items = sorted(by_center[c], key=lambda t: t[1]["vol_cc"])
        vols = np.array([v["vol_cc"] for _, v in items])
        q1, q2 = np.percentile(vols, [33.333, 66.667])
        strata = {"T1(小)": [], "T2(中)": [], "T3(大)": []}
        for case, v in items:
            k = "T1(小)" if v["vol_cc"] <= q1 else ("T2(中)" if v["vol_cc"] <= q2 else "T3(大)")
            strata[k].append((case, v))

        # 2) 层内按比例分配
        tot = sum(len(s) for s in strata.values())
        n_str = largest_remainder(n_center[c], {k: len(s) / tot for k, s in strata.items()})

        print("\n[%s] 总体 n=%d，PTV 体积三分位切点 %.1f / %.1f cc，抽 %d 例"
              % (c, len(items), q1, q2, n_center[c]))
        for k in ["T1(小)", "T2(中)", "T3(大)"]:
            pool = strata[k]
            take = min(n_str[k], len(pool))
            idx = rng.choice(len(pool), size=take, replace=False)
            sel = [pool[i] for i in idx]
            picked.extend([(c, case, v, k) for case, v in sel])
            vr = [v["vol_cc"] for _, v in sel]
            print("   %-6s 池 %2d 例  抽 %d 例  体积 %.0f–%.0f cc（中位 %.0f）"
                  % (k, len(pool), take, min(vr), max(vr), float(np.median(vr))))

    # 3) 生成盲法编号：**随机置换**
    #    若按体积排序编号，编号本身就泄露了靶区大小（医师按序勾画会形成预期），
    #    故打乱后再编号；编号与中心、体积均无对应关系。
    order = rng.permutation(len(picked))
    blink = []
    for pos, i in enumerate(order):
        c, case, v, k = picked[i]
        blink.append((pos + 1, c, case, v, k))

    rows = []
    for n, (bid, c, case, v, k) in enumerate(blink, start=1):
        rows.append(dict(blind_id="OBS-%02d" % bid, center=c, case=case,
                         vol_cc=round(v["vol_cc"], 1), stratum=k,
                         x_mm=round(v["x"], 2), y_mm=round(v["y"], 2), z_mm=round(v["z"], 2)))

    with open(os.path.join(ROOT, "observer_sample.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["blind_id", "center", "case", "vol_cc", "stratum",
                                          "x_mm", "y_mm", "z_mm"])
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(ROOT, "key_map.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["blind_id", "center", "case"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in ["blind_id", "center", "case"]})

    vol = np.array([r["vol_cc"] for r in rows])
    print("\n" + "=" * 78)
    print("已抽 %d 例  体积 %.0f–%.0f cc（中位 %.0f，IQR %.0f–%.0f）"
          % (len(rows), vol.min(), vol.max(), np.median(vol),
             np.percentile(vol, 25), np.percentile(vol, 75)))
    print("中心构成：C1 %d 例 / C2 %d 例"
          % (sum(r["center"] == "center1" for r in rows),
             sum(r["center"] == "center2" for r in rows)))
    print("输出：observer_sample.csv（给分析）、key_map.csv（盲底，勿给医师）")


if __name__ == "__main__":
    main()
