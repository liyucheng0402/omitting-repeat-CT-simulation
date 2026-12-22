"""重训结束后的收尾流程：预测(TTA 4) -> 质心 -> 指标 -> 与基线备份对比。

用法（在 nnunetv2 目录下）::

    python tools\\after_retrain.py                      # 默认跟 ep260 那轮比
    python tools\\after_retrain.py --baseline fold_0_ep320   # 跟上一轮比
    python tools\\after_retrain.py --skip-predict        # 只重生成对比表

默认做四件事：
    1. nnunetv2_predict --tta      （恒等+D+H+D&H 四路，与另两套同口径）
    2. nnunetv2_centroid           （主指标 d_pred_gt）
    3. nnunetv2_evaluate           （Dice / HD95 / ASD，含 npz 反读的 tta_flips）
    4. 读新旧 summary + 训练曲线，生成 retrain_compare.md / .csv

``--baseline`` 可指定任意归档目录：既支持 ``<dir>/test_metrics_summary.json``，
也支持 ``<dir>/superseded_*/test_metrics_summary.json``（ep260 的归档布局）。
基线只读，脚本不会写它。
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

NNUNET_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = "Dataset101_CervixPTV"
TRAINER_DIR = os.path.join(NNUNET_ROOT, "nnUNet_results", DATASET,
                           "nnUNetTrainer_PTV__nnUNetPlans__3d_fullres")
FOLD = os.path.join(TRAINER_DIR, "fold_0")
# 基线：默认 ep260 那轮（旧 bug 版）；--baseline 可换成 fold_0_ep320 等
BASELINE_LABEL = "ep260"
BASELINE_SUMMARY = os.path.join(TRAINER_DIR, "fold_0_ep260", "superseded_ep260",
                                "test_metrics_summary.json")
BASELINE_METRICS = os.path.join(FOLD, "metrics_ep260.csv")
NEW_SUMMARY = os.path.join(FOLD, "test_metrics_summary.json")
OUT_DIR = r"E:\workbuddy\output\prediction_iso_cross_model\tta_experiment"

ROI_ORDER = ["PTV", "CTV", "Bladder", "Rectum", "Bag_Bowel", "Spinal Cord",
             "Bone_Pelvic", "Femoral Head L", "Femoral Head R", "Body"]
KEY_ROIS = ["PTV", "CTV"]


def resolve_baseline(spec: str) -> Tuple[str, str, str]:
    """把一个归档目录/名字解析成 (label, summary_path, metrics_path)。

    支持三种布局：
      * ``<dir>/test_metrics_summary.json``（fold_0 直接归档）
      * ``<dir>/superseded_*/test_metrics_summary.json``（ep260 的嵌套归档）
      * 直接给 summary 文件路径
    曲线文件按 ``metrics.csv`` / ``metrics_ep*.csv`` 依次找，找不到就空着。
    """
    path = spec if os.path.isabs(spec) else os.path.join(TRAINER_DIR, spec)
    if os.path.isfile(path):
        summary = path
        base_dir = os.path.dirname(path)
    elif os.path.isdir(path):
        base_dir = path
        summary = os.path.join(path, "test_metrics_summary.json")
        if not os.path.isfile(summary):
            # 嵌套归档（ep260 的布局）：只认正名，避开 _noTTA / _tta8 这类变体
            nested = sorted(glob.glob(os.path.join(path, "superseded_*",
                                                   "test_metrics_summary.json")))
            if nested:
                summary = nested[0]
            else:
                raise SystemExit("在 %s 下找不到 test_metrics_summary.json" % path)
    else:
        raise SystemExit("基线路径不存在：%s" % path)

    metrics = ""
    for pat in ("metrics.csv", "metrics_ep*.csv"):
        cand = sorted(glob.glob(os.path.join(base_dir, pat)))
        if cand:
            metrics = max(cand, key=os.path.getmtime)
            break
    if not metrics:
        # ep260 的曲线在 fold_0/metrics_ep260.csv 里，退一步按名字找
        cand = sorted(glob.glob(os.path.join(FOLD, "metrics_ep*.csv")))
        named = [c for c in cand if os.path.basename(base_dir).replace("fold_0_", "") in c]
        metrics = (named or cand or [""])[0]

    label = os.path.basename(base_dir).replace("fold_0_", "") or "baseline"
    if label.startswith("fold_0"):
        label = "ep_unknown"
    return label, summary, metrics


# --------------------------------------------------------------------------- 子进程
def run(cmd: List[str]) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = NNUNET_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    print("\n$ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=NNUNET_ROOT, env=env)


def pipeline() -> None:
    py = sys.executable
    steps = [
        [py, "-m", "nnunetv2_ptv.run.nnunetv2_predict",
         "-d", "101", "-i", r"nnUNet_raw\Dataset101_CervixPTV\imagesTs",
         "-tr", "nnUNetTrainer_PTV", "--tta"],
        [py, "-m", "nnunetv2_ptv.run.nnunetv2_centroid",
         "-d", "101", "-tr", "nnUNetTrainer_PTV"],
        [py, "-m", "nnunetv2_ptv.run.nnunetv2_evaluate",
         "-d", "101", "-tr", "nnUNetTrainer_PTV"],
    ]
    for cmd in steps:
        rc = run(cmd)
        if rc != 0:
            raise SystemExit("步骤失败（exit %d）：%s" % (rc, " ".join(cmd)))


# --------------------------------------------------------------------------- 读文件
def load_json(path: str) -> Optional[dict]:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fold_of(summary_path: str) -> Optional[str]:
    """从 summary 路径找它所属的 fold 目录（兼容 superseded_* 这层嵌套）。"""
    if not summary_path:
        return None
    d = os.path.dirname(os.path.abspath(summary_path))
    for _ in range(3):
        if os.path.isfile(os.path.join(d, "centroid_results.csv")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None


def _read_csv(path: str) -> List[dict]:
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _centroid_map(fold_dir: str) -> Dict[str, float]:
    """case_id -> d_pred_gt（mm）。"""
    out: Dict[str, float] = {}
    for r in _read_csv(os.path.join(fold_dir, "centroid_results.csv")):
        try:
            out[r["case_id"]] = float(r["d_pred_gt"])
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _vol_ratio(fold_dir: str) -> Dict[str, float]:
    """ROI -> median(pred_voxels / gt_voxels)，用于发现体积膨胀。"""
    bucket: Dict[str, List[float]] = {}
    for r in _read_csv(os.path.join(fold_dir, "test_metrics_per_case.csv")):
        try:
            p, g = float(r["pred_voxels"]), float(r["gt_voxels"])
        except (KeyError, TypeError, ValueError):
            continue
        if g > 0:
            bucket.setdefault(r["roi"], []).append(p / g)
    return {k: float(np.median(v)) for k, v in bucket.items() if v}


def roi_table(summary: Optional[dict]) -> Dict[str, dict]:
    if not summary:
        return {}
    return summary.get("per_roi") or {}


def pick(table: dict, name: str) -> Optional[dict]:
    """ROI 名在 summary 里带下划线（Bone_Pelvic），允许宽松匹配。"""
    if name in table:
        return table[name]
    norm = name.replace(" ", "_").lower()
    for k, v in table.items():
        if k.replace(" ", "_").lower() == norm:
            return v
    return None


def load_curve(path: str) -> Dict[int, dict]:
    """metrics.csv -> {epoch: row}"""
    if not os.path.isfile(path):
        return {}
    out: Dict[int, dict] = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            try:
                ep = int(float(row["epoch"]))
            except (KeyError, ValueError):
                continue
            out[ep] = row
    return out


def best_epoch(curve: Dict[int, dict]) -> Tuple[Optional[int], Optional[float]]:
    best_ep, best = None, None
    for ep, row in curve.items():
        try:
            d = float(row.get("val_mean_dice", "nan"))
        except ValueError:
            continue
        if best is None or d > best:
            best_ep, best = ep, d
    return best_ep, best


def check_finished(curve: Dict[int, dict]) -> Tuple[bool, Optional[int]]:
    """判断最后一次训练是否已收尾。

    run.log 是**追加**写的（续训会接在同一文件后），所以不能只看"有没有出现过
    训练结束"。这里按顺序扫：遇到 epoch 行就置 False，遇到结束行就置 True，
    最终值反映"最后一个 epoch 之后有没有收尾"。
    """
    tail_ep = max(curve) if curve else None
    log_path = os.path.join(FOLD, "run.log")
    if not os.path.isfile(log_path):
        return False, tail_ep
    finished = False
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if "epoch " in line and "/1000" in line:
                    finished = False
                elif "训练结束" in line or "早停" in line:
                    finished = True
    except OSError:
        return False, tail_ep
    return finished, tail_ep


# --------------------------------------------------------------------------- 对比
def build_report(baseline_label: str = BASELINE_LABEL,
                 baseline_summary: str = BASELINE_SUMMARY,
                 baseline_metrics: str = BASELINE_METRICS) -> str:
    new_s = load_json(NEW_SUMMARY)
    old_s = load_json(baseline_summary)
    if new_s is None:
        raise SystemExit("找不到新 summary：%s（先跑完 predict+evaluate）" % NEW_SUMMARY)
    if old_s is None:
        raise SystemExit("找不到基线 summary：%s（用 --baseline 指定）" % baseline_summary)

    new_t, old_t = roi_table(new_s), roi_table(old_s)
    new_c = load_curve(os.path.join(FOLD, "metrics.csv"))
    old_c = load_curve(baseline_metrics)
    new_be, new_bd = best_epoch(new_c)
    old_be, old_bd = best_epoch(old_c)

    finished, tail_ep = check_finished(new_c)
    L: List[str] = []
    L.append("# nnUNet 重训结果 vs 基线（%s）\n" % baseline_label)
    if not finished:
        L.append("> ⚠️ 训练看起来**还没结束**（metrics.csv 最后一个验证点 ep%s，run.log 里最后一个"
                 "epoch 之后没有「训练结束 / 早停」）。下面的新数字是**中途快照**，仅供看趋势，别当结论。\n"
                 % tail_ep)
    L.append("## 1. 训练侧\n")
    L.append("| | 基线（%s） | 本次 |" % baseline_label)
    L.append("|---|---|---|")
    L.append("| 最优 epoch | %s | %s |" % (old_be, new_be))
    L.append("| 最优 val_mean_dice | %s | %s |" % (
        "%.4f" % old_bd if old_bd else "-", "%.4f" % new_bd if new_bd else "-"))
    L.append("| 记录的验证点数 | %d | %d |" % (len(old_c), len(new_c)))
    L.append("| tta_flips（外测） | %s | %s |" % (old_s.get("tta_flips"), new_s.get("tta_flips")))
    L.append("| best 权重 epoch | %s | %s |" % (old_s.get("ckpt_epoch"), new_s.get("ckpt_epoch")))
    L.append("| 纳入病例 | %s | %s |" % (old_s.get("n_cases"), new_s.get("n_cases")))
    L.append("")

    L.append("## 2. 外测 C2 分割指标（同一批病例、同一 TTA 口径）\n")
    L.append("| ROI | Dice 旧 | Dice 新 | Δ | HD95 旧 | HD95 新 | Δ |")
    L.append("|---|---|---|---|---|---|---|")
    diffs: List[Tuple[str, float]] = []
    for roi in ROI_ORDER:
        a, b = pick(old_t, roi), pick(new_t, roi)
        if not a or not b:
            continue
        da, db = a.get("dice_mean"), b.get("dice_mean")
        ha, hb = a.get("hd95_mean_mm"), b.get("hd95_mean_mm")
        cell = "| %s | %s | %s | %s | %s | %s | %s |" % (
            roi,
            "%.4f" % da if da is not None else "-",
            "%.4f" % db if db is not None else "-",
            "%+.4f" % (db - da) if None not in (da, db) else "-",
            "%.2f" % ha if ha is not None else "-",
            "%.2f" % hb if hb is not None else "-",
            "%+.2f" % (hb - ha) if None not in (ha, hb) else "-",
        )
        L.append(cell)
        if None not in (da, db):
            diffs.append((roi, db - da))

    for key, label in (("overall_dice_mean", "10-ROI 均值"),):
        a, b = old_s.get(key), new_s.get(key)
        if None not in (a, b):
            L.append("| **%s** | **%.4f** | **%.4f** | **%+.4f** |  |  |  |"
                     % (label, a, b, b - a))
    L.append("")

    if diffs:
        better = sum(1 for _, d in diffs if d > 1e-9)
        worse = sum(1 for _, d in diffs if d < -1e-9)
        key_d = {r: d for r, d in diffs if r in KEY_ROIS}
        L.append("ROI 层面：**%d 项变好 / %d 项变差**（共 %d 项有值）。" % (better, worse, len(diffs)))
        for r, d in key_d.items():
            L.append("- %s Dice %+.4f" % (r, d))
        L.append("")

    # ---- 2.5 质心与体积：Dice 与几何定位可以背离，必须单独看 ----
    base_dir = _fold_of(baseline_summary)
    if base_dir:
        cent_new, cent_old = _centroid_map(FOLD), _centroid_map(base_dir)
        vol_new, vol_old = _vol_ratio(FOLD), _vol_ratio(base_dir)
        if cent_new and cent_old:
            pairs = [(cent_old[k], cent_new[k]) for k in cent_new if k in cent_old]
            if pairs:
                a = np.array([p[0] for p in pairs], dtype=float)
                b = np.array([p[1] for p in pairs], dtype=float)
                d = b - a
                L.append("## 2.5 质心与预测体积\n")
                L.append("Dice 只看重叠、质心看位置，两者会背离——**在本来预测偏大的模型上继续训练，"
                         "Dice 趋平而质心持续变差**。这一节专门盯这件事。\n")
                L.append("| | 基线（%s） | 本次 | Δ |" % baseline_label)
                L.append("|---|---|---|---|")
                L.append("| PTV 质心中位 (mm) | %.2f | %.2f | %+.2f |" % (
                    np.median(a), np.median(b), np.median(b) - np.median(a)))
                L.append("| PTV 质心均值 (mm) | %.2f | %.2f | %+.2f |" % (a.mean(), b.mean(), d.mean()))
                try:
                    from scipy.stats import wilcoxon
                    _, p = wilcoxon(b, a)
                    L.append("| Wilcoxon p | | | %s |" % ("%.4g" % p))
                except Exception:
                    p = float("nan")
                L.append("| 逐例变好 / 变差 | | | %d / %d |" % ((d < -0.01).sum(), (d > 0.01).sum()))
                for roi in KEY_ROIS:
                    if roi in vol_old and roi in vol_new:
                        L.append("| %s 预测体积/GT | %.4f | %.4f | %+.1f%% |" % (
                            roi, vol_old[roi], vol_new[roi],
                            (vol_new[roi] / vol_old[roi] - 1) * 100))
                L.append("")
                bad_centroid = np.isfinite(p) and p < 0.05 and d.mean() > 0
                if bad_centroid:
                    L.append("> ⚠️ **质心显著变差（p<0.05 且均值上升）**：即使 Dice 微涨，也不建议采用本次权重。"
                             "先看上面体积比是否同步膨胀——膨胀 >2%% 基本可确认是「用体积换 Dice」。\n")

    L.append("## 3. 判读要点\n")
    L.append("- 变量只有训练长度 / 学习率调度（若基线是上一轮），或「每个 epoch 是否换新 patch」（若基线是 ep260）。")
    L.append("- HD95 若基本不动、Dice 提升，说明改善主要来自体素重叠，边界距离对 TTA/训练扰动不敏感。")
    L.append("- 结论以 `n_cases` 一致为前提；若新 summary 少了病例，先看 `excluded_cases`。")
    return "\n".join(L) + "\n"


def write_outputs(report: str, baseline_summary: str = BASELINE_SUMMARY,
                  suffix: str = "") -> str:
    """suffix 非空时输出 retrain_compare<suffix>.md/.csv，避免覆盖上一组结论。"""
    os.makedirs(OUT_DIR, exist_ok=True)
    md = os.path.join(OUT_DIR, "retrain_compare%s.md" % suffix)
    with open(md, "w", encoding="utf-8") as f:
        f.write(report)

    # 同步一份扁平 CSV，便于直接贴进论文附表
    new_s, old_s = load_json(NEW_SUMMARY), load_json(baseline_summary)
    new_t, old_t = roi_table(new_s), roi_table(old_s)
    csv_path = os.path.join(OUT_DIR, "retrain_compare%s.csv" % suffix)
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["roi", "dice_old", "dice_new", "dice_delta",
                    "hd95_old", "hd95_new", "hd95_delta",
                    "asd_old", "asd_new", "asd_delta"])
        for roi in ROI_ORDER:
            a, b = pick(old_t, roi) or {}, pick(new_t, roi) or {}
            def g(d, k):
                v = d.get(k)
                return "%.6g" % v if isinstance(v, (int, float)) else ""
            w.writerow([
                roi, g(a, "dice_mean"), g(b, "dice_mean"),
                ("%.6g" % (b["dice_mean"] - a["dice_mean"])
                 if None not in (a.get("dice_mean"), b.get("dice_mean")) else ""),
                g(a, "hd95_mean_mm"), g(b, "hd95_mean_mm"),
                ("%.6g" % (b["hd95_mean_mm"] - a["hd95_mean_mm"])
                 if None not in (a.get("hd95_mean_mm"), b.get("hd95_mean_mm")) else ""),
                g(a, "asd_mean_mm"), g(b, "asd_mean_mm"),
                ("%.6g" % (b["asd_mean_mm"] - a["asd_mean_mm"])
                 if None not in (a.get("asd_mean_mm"), b.get("asd_mean_mm")) else ""),
            ])
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description="重训后收尾：预测/质心/指标 + 与基线对比")
    ap.add_argument("--skip-predict", action="store_true",
                    help="跳过 predict/centroid/evaluate，只重生成对比表")
    ap.add_argument("--baseline", default="fold_0_ep260",
                    help="基线归档目录或 summary 路径（默认 fold_0_ep260）")
    ap.add_argument("--suffix", default="",
                    help="输出文件名后缀，如 _vs_ep320 -> retrain_compare_vs_ep320.md")
    args = ap.parse_args()

    label, summ, metrics = resolve_baseline(args.baseline)
    print("基线：%s（%s）\n曲线：%s" % (label, summ, metrics or "未找到"))

    if not args.skip_predict:
        pipeline()
    report = build_report(label, summ, metrics)
    md = write_outputs(report, summ, args.suffix)
    print("\n" + "=" * 70)
    print(report)
    print("=" * 70)
    print("已写入：\n  %s\n  %s" % (md, md.replace(".md", ".csv")))


if __name__ == "__main__":
    main()
