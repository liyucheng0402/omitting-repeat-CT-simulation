# -*- coding: utf-8 -*-
"""三模型 PTV 概率融合 / 后处理探针：能不能同时把 Dice 和质心都改善？

为什么先做这一步
----------------
"再训一个模型" 是最贵的选项。在动手之前必须先回答两个便宜问题：
  1. 三个已训好的模型误差是否**去相关**？去相关 -> 融合有收益。
  2. 质心误差是被**远处假阳性小岛**拉偏的吗？是 -> 连通域清理就能同时救两个指标
     （因为删掉 GT 外的远处体素，Dice 分子不变、分母不变，反而可能因去噪上升）。

口径
----
* PTV 概率 = 各模型 npz 里的 ``prob[1]``（已含 4 路镜像 TTA，``prob_tta_mean`` 与之逐字节相同）。
* 二值化 = ``prob > 0.5``（与三套代码统一后的 ``ptv_from="prob"`` 一致）。
* Dice / 质心全部在**原始网格**上算，还原链复用 ``evaluation.centroid.restore_to_original_grid``
  （unpad -> zoom order=0），与论文数字同口径。

输出
----
``--out`` 目录下：``ensemble_probe_per_case.csv`` / ``ensemble_probe.md``

用法（nnunetv2 目录下）::

    python tools\\ensemble_probe.py
    python tools\\ensemble_probe.py --limit 10        # 冒烟
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

NNUNET_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if NNUNET_ROOT not in sys.path:
    sys.path.insert(0, NNUNET_ROOT)

from nnunetv2_ptv.evaluation.centroid import restore_to_original_grid  # noqa: E402
from nnunetv2_ptv.utilities.geometry import centroid_from_mask, unpad_to  # noqa: E402

DATASET = "Dataset101_CervixPTV"
PREP = os.path.join(NNUNET_ROOT, "nnUNet_preprocessed", DATASET, "nnUNetPlans_3d_fullres")
PRED_DIRS = {
    "unet": r"E:\workbuddy\prediction_iso\3D_unet\configs\workdir\predictions",
    "swin": r"E:\workbuddy\prediction_iso\Swin_UNETR\configs\workdir\predictions",
    "nnunet": os.path.join(NNUNET_ROOT, "nnUNet_results", DATASET,
                           "nnUNetTrainer_PTV__nnUNetPlans__3d_fullres", "fold_0", "predictions"),
}
REF_CSV = r"E:\workbuddy\output\prediction_iso_cross_model\seg_metrics\per_case_seg_merged.csv"
DEFAULT_OUT = r"E:\workbuddy\output\prediction_iso_cross_model\ensemble_probe"
MODEL_LABEL = {"unet": "3D UNet", "swin": "Swin UNETR", "nnunet": "nnUNet v2"}


# --------------------------------------------------------------------------- 后处理
def largest_cc(mask: np.ndarray) -> np.ndarray:
    """只留体积最大的连通域（6 邻域）。"""
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, lab, index=range(1, n + 1))
    keep = int(np.argmax(sizes)) + 1
    return lab == keep


def keep_cc_frac(mask: np.ndarray, frac: float) -> np.ndarray:
    """保留体积 >= 最大连通域 ``frac`` 倍的所有连通域（容忍 PTV 天然分成两三块）。"""
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = np.asarray(ndimage.sum(mask, lab, index=range(1, n + 1)), dtype=float)
    thr = sizes.max() * frac
    keep = np.where(sizes >= thr)[0] + 1
    return np.isin(lab, keep)


# --------------------------------------------------------------------------- 指标
def dice(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = int(a.sum()), int(b.sum())
    if na + nb == 0:
        return 1.0
    inter = int(np.logical_and(a, b).sum())
    return 2.0 * inter / (na + nb)


def eval_mask(mask_orig: np.ndarray, gt_orig: np.ndarray, c_gt, spacing, origin):
    n = int(mask_orig.sum())
    out = {"voxels": n, "dice": dice(mask_orig, gt_orig), "cen": float("nan")}
    if n > 0:
        c = centroid_from_mask(mask_orig, spacing, origin)
        if c is not None:
            out["cen"] = float(np.linalg.norm(c - c_gt))
    return out


def soft_centroid(prob: np.ndarray, target_shape, infer_spacing, orig_spacing,
                  spacing, origin) -> Optional[np.ndarray]:
    """概率加权质心（不阈值化）：w=p 的一阶矩。

    用于回答"质心误差是不是纯粹由阈值/二值化造成"——如果软质心明显更准，
    说明信息还在概率图里，只是二值化把它丢了。
    概率是连续量，还原用线性插值（order=1），不能用 mask 那套 order=0。
    """
    from scipy.ndimage import zoom

    from nnunetv2_ptv.utilities.geometry import array_zoom_factor, unpad_to

    pp = unpad_to(prob, target_shape).astype(np.float32)
    if not np.allclose(np.asarray(infer_spacing, float), np.asarray(orig_spacing, float)):
        pp = zoom(pp, array_zoom_factor(infer_spacing, orig_spacing), order=1)
    w = np.clip(pp, 0.0, None)
    s = float(w.sum())
    if s <= 1e-6:
        return None
    d = float((w.sum(axis=(1, 2)) * np.arange(w.shape[0])).sum() / s)
    r = float((w.sum(axis=(0, 2)) * np.arange(w.shape[1])).sum() / s)
    c = float((w.sum(axis=(0, 1)) * np.arange(w.shape[2])).sum() / s)
    sx, sy, sz = (float(v) for v in spacing)
    x0, y0, z0 = (float(v) for v in origin)
    return np.array([x0 + (c + 0.5) * sx, y0 + (r + 0.5) * sy, z0 + (d + 0.5) * sz])


# --------------------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ids = sorted(f[:-4] for f in os.listdir(PRED_DIRS["nnunet"]) if f.endswith(".npz"))
    for m in ("unet", "swin"):
        have = {f[:-4] for f in os.listdir(PRED_DIRS[m]) if f.endswith(".npz")}
        ids = [i for i in ids if i in have]
    if args.limit:
        ids = ids[:args.limit]
    print("cases:", len(ids))

    ref = {}
    if os.path.isfile(REF_CSV):
        with open(REF_CSV, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["roi"] == "PTV":
                    ref[(r["case_id"], r["model"])] = float(r["dice"])

    rows: List[dict] = []
    t0 = time.time()
    for k, cid in enumerate(ids, 1):
        with np.load(os.path.join(PREP, cid + ".npz")) as zs:
            gt_inf = np.asarray(zs["seg"][1]) > 0
            spacing = np.asarray(zs["original_spacing"], float)
            origin = np.asarray(zs["origin"], float)
            target_shape = tuple(int(x) for x in np.asarray(zs["source_shape"]))
            infer_spacing = np.asarray(zs["spacing"], float)
        gt_inf = unpad_to(gt_inf, target_shape)

        probs: Dict[str, np.ndarray] = {}
        for m, d in PRED_DIRS.items():
            with np.load(os.path.join(d, cid + ".npz")) as zp:
                p = np.asarray(zp["prob"][1], dtype=np.float32)
            # 三套代码的 z 向 padding 不同（UNet 补到 128，Swin/nnUNet 补到 124/125…），
            # 必须先按居中补齐规则裁回 source_shape，否则 18 例无法逐体素融合。
            probs[m] = unpad_to(p, target_shape)
        shapes = {p.shape for p in probs.values()}
        if len(shapes) != 1 or gt_inf.shape != target_shape:
            rows.append({"case_id": cid, "error": "shape mismatch %s vs %s"
                         % (sorted(shapes), target_shape)})
            print("  skip", cid, sorted(shapes), target_shape)
            continue

        gt_orig = restore_to_original_grid(gt_inf, target_shape, infer_spacing, spacing)
        c_gt = centroid_from_mask(gt_orig, spacing, origin)
        gt_n = int(gt_orig.sum())

        masks: Dict[str, np.ndarray] = {}
        for m in probs:
            masks[m] = probs[m] > 0.5
        pmean = (probs["unet"] + probs["swin"] + probs["nnunet"]) / 3.0
        masks["ens"] = pmean > 0.5
        masks["ens_lcc"] = largest_cc(masks["ens"])
        masks["ens_t45"] = pmean > 0.45
        masks["ens_t55"] = pmean > 0.55
        masks["ens_t60"] = pmean > 0.60

        # 软质心（概率加权一阶矩）：检验"误差是二值化/阈值造成的，还是概率图本身偏"
        c = soft_centroid(pmean, target_shape, infer_spacing, spacing, spacing, origin)
        soft = {"ens": float("nan") if c is None else float(np.linalg.norm(c - c_gt))}
        del probs, pmean

        rec = {"case_id": cid, "gt_voxels": gt_n}
        for name, mk in masks.items():
            mo = restore_to_original_grid(mk, target_shape, infer_spacing, spacing)
            r = eval_mask(mo, gt_orig, c_gt, spacing, origin)
            rec[name + "_dice"] = round(r["dice"], 6)
            rec[name + "_cen"] = None if np.isnan(r["cen"]) else round(r["cen"], 4)
            rec[name + "_vox"] = r["voxels"]
        for name, v in soft.items():
            rec[name + "_soft_dice"] = rec[name + "_dice"]
            rec[name + "_soft_vox"] = rec[name + "_vox"]
            rec[name + "_soft_cen"] = None if np.isnan(v) else round(v, 4)
        rows.append(rec)
        if k % 10 == 0 or k == len(ids):
            print("  %d/%d  %.1fs" % (k, len(ids), time.time() - t0))

    # ---------------- 汇总 ----------------
    ok = [r for r in rows if "error" not in r]
    variants = ["unet", "swin", "nnunet", "ens", "ens_soft", "ens_t45",
                "ens_t55", "ens_t60", "ens_lcc"]
    gt_arr = np.array([r["gt_voxels"] for r in ok], float)

    def arr(v, key):
        return np.array([r[v + "_" + key] if r.get(v + "_" + key) is not None else np.nan
                         for r in ok], float)

    summary = {}
    for v in variants:
        d, c, n = arr(v, "dice"), arr(v, "cen"), arr(v, "vox")
        summary[v] = {
            "dice_mean": float(np.nanmean(d)), "dice_median": float(np.nanmedian(d)),
            "cen_mean": float(np.nanmean(c)), "cen_median": float(np.nanmedian(c)),
            "cen_le5_pct": float(np.nanmean(c <= 5) * 100),
            "cen_le3_pct": float(np.nanmean(c <= 3) * 100),
            "vol_ratio": float(np.nansum(n) / gt_arr.sum()),
            "n_empty": int(np.sum(n == 0)),
        }

    def paired(a_key, b_key, higher_better, label):
        from scipy.stats import wilcoxon
        a, b = arr(a_key[0], a_key[1]), arr(b_key[0], b_key[1])
        m = np.isfinite(a) & np.isfinite(b)
        diff = (a[m] - b[m]) * (1 if higher_better else -1)
        try:
            p = float(wilcoxon(a[m], b[m]).pvalue)
        except Exception:
            p = float("nan")
        return {"pair": label, "mean_diff": float(diff.mean()), "median_diff": float(np.median(diff)),
                "win": int((diff > 0).sum()), "lose": int((diff < 0).sum()), "p": p}

    # 只保留有意义的对比：软质心/阈值/LCC 各自跟它的二值基线比；融合系列跟两个单模型比
    compare = [("ens", "nnunet"), ("ens", "unet"), ("ens", "swin"),
               ("ens_soft", "ens"), ("ens_t45", "ens"), ("ens_t55", "ens"),
               ("ens_t60", "ens"), ("ens_lcc", "ens"), ("ens_t60", "swin")]
    pairs = []
    for v, base in compare:
        pairs.append(paired((v, "dice"), (base, "dice"), True, "%s - %s [Dice]" % (v, base)))
        pairs.append(paired((v, "cen"), (base, "cen"), False, "%s - %s [质心]" % (v, base)))

    # 机制：逐例"体积比"与"质心误差"的相关性（如果质心误差主要来自体积偏差，两者应强相关）
    from scipy.stats import spearmanr
    mech = []
    for v in ("nnunet", "unet", "swin", "ens"):
        vr = arr(v, "vox") / gt_arr
        ce = arr(v, "cen")
        m = np.isfinite(vr) & np.isfinite(ce)
        rho, p = spearmanr(np.abs(vr[m] - 1.0), ce[m])
        rho2, p2 = spearmanr(vr[m], ce[m])
        mech.append({"model": v, "spearman_absvolbias_cen": float(rho), "p": float(p),
                     "spearman_volratio_cen": float(rho2), "p2": float(p2)})

    # 失例分析：基线 nnunet 最差 8 例
    idx = np.argsort(-arr("nnunet", "cen"))
    hard = []
    for i in idx[:8]:
        r = ok[i]
        hard.append({k: r.get(k) for k in ("case_id", "nnunet_cen", "ens_cen", "ens_lcc_cen",
                                           "nnunet_dice", "ens_dice", "ens_lcc_dice")})

    # ---------------- 落盘 ----------------
    os.makedirs(args.out, exist_ok=True)
    pc = os.path.join(args.out, "ensemble_probe_per_case.csv")
    cols = ["case_id", "gt_voxels"]
    for v in variants:
        cols += [v + "_dice", v + "_cen", v + "_vox"]
    with open(pc, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "ensemble_probe.json"), "w", encoding="utf-8") as f:
        json.dump({"n": len(ok), "summary": summary, "paired": pairs, "mech": mech,
                   "hard": hard}, f, ensure_ascii=False, indent=2)

    # 与论文表格对齐校验
    chk = []
    for m, lab in (("unet", "3D UNet (ep950)"), ("swin", "SwinUNETR (ep860)"),
                   ("nnunet", "nnUNet v2 (ep320)")):
        vals = [ref.get((r["case_id"], lab)) for r in ok]
        if all(v is not None for v in vals):
            mine = arr(m, "dice")
            chk.append("%s: max|%.0e|" % (m, 0) if False else
                       "%s max|Δdice|=%.4f" % (m, float(np.max(np.abs(mine - np.array(vals))))))

    L = []
    L.append("# 三模型 PTV 概率融合 / 后处理探针\n")
    L.append("病例数 n=%d（三模型预测齐全）。口径：`prob[1]>0.5`，原始网格算 Dice/质心。\n" % len(ok))
    L.append("## 1. 汇总\n")
    L.append("| 方案 | PTV Dice 均值 | Dice 中位 | 质心均值 mm | 质心中位 mm | ≤5mm | ≤3mm | Pred/GT 体积 | 空预测 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for v in variants:
        s = summary[v]
        L.append("| %s | %.4f | %.4f | %.2f | %.2f | %.1f%% | %.1f%% | %.3f | %d |"
                 % (v, s["dice_mean"], s["dice_median"], s["cen_mean"], s["cen_median"],
                    s["cen_le5_pct"], s["cen_le3_pct"], s["vol_ratio"], s["n_empty"]))
    L.append("\n## 2. 配对检验（Wilcoxon，逐例）\n")
    L.append("| 对比 | 平均改善 | 中位改善 | 变好 | 变差 | p |")
    L.append("|---|---|---|---|---|---|")
    for p in pairs:
        L.append("| %s | %+.4f | %+.4f | %d | %d | %.3g |"
                 % (p["pair"], p["mean_diff"], p["median_diff"], p["win"], p["lose"], p["p"]))
    L.append("\n## 2.5 机制：体积偏差 vs 质心误差（逐例 Spearman）\n")
    L.append("| 模型 | ρ(\\|体积比−1\\|, 质心误差) | p | ρ(体积比, 质心误差) | p |")
    L.append("|---|---|---|---|---|")
    for m in mech:
        L.append("| %s | %.3f | %.3g | %.3f | %.3g |"
                 % (m["model"], m["spearman_absvolbias_cen"], m["p"],
                    m["spearman_volratio_cen"], m["p2"]))
    L.append("\n## 3. 基线最差 8 例（按 nnUNet 质心误差）\n")
    L.append("| 病例 | nnUNet 质心 | 融合 质心 | 融合+LCC 质心 | nnUNet Dice | 融合 Dice | 融合+LCC Dice |")
    L.append("|---|---|---|---|---|---|---|")
    for h in hard:
        L.append("| %s | %.2f | %.2f | %.2f | %.4f | %.4f | %.4f |"
                 % (h["case_id"], h["nnunet_cen"], h["ens_cen"], h["ens_lcc_cen"],
                    h["nnunet_dice"], h["ens_dice"], h["ens_lcc_dice"]))
    if chk:
        L.append("\n## 4. 与论文表格一致性校验\n")
        L.append("逐个病例对比 `per_case_seg_merged.csv` 的 PTV Dice：" + "；".join(chk) + "\n")
    md = os.path.join(args.out, "ensemble_probe.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    print("\n".join(L))
    print("\n-> %s\n-> %s" % (md, pc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
