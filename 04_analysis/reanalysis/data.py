# -*- coding: utf-8 -*-
"""统一数据加载层 | 宫颈癌等中心前置设定研究，全部结果数据的唯一入口。

设计原则
--------
1. 每个数据源只在这里解析一次，下游脚本不直接读原始文件——避免同一指标出现两个口径。
2. 加载即校验：行数、重复、缺失、case_id 交集，一律打印出来，不做静默清洗。
3. 不做任何"看起来更合理"的改写。数据有问题就报出来，让人决定。

口径备忘（重要，别混）
----------------------
* 主队列 = C2 外部测试 85 例（GYN_*），三模型与官方 nnU-Net 同批，可配对。
* 层厚泛化表里 C2_3mm 是这 85 例，C1_5mm 是内部集 20 例子集，两者是**独立样本**
  且来自不同中心，任何 C1 vs C2 的比较都是混杂的，只能标 exploratory。
* 观察者研究 25 例（C1 15 / C2 10），4 人 × 25 例 = 150 对，完全交叉设计。
* 剂量平移用官方 nnU-Net 预测，85 例。
* d_pred_plan / plan_iso 一类字段**不可用**：RTPLAN 等中心在导出时被匿名化改写
  （C2 84/85 例未替换），与几何质心不是同一量。只用 d_pred_gt。
"""
import os
import numpy as np
import pandas as pd

ROOT = r"D:\LYC\Prediction_iso"
R1A = r"D:\work\output\rpt_paper_材料与方法结果\stage3\r1a"

MODEL_FILES = {
    "3D U-Net": os.path.join(ROOT, r"3D_unet\configs\workdir\centroid_results.csv"),
    "Swin UNETR": os.path.join(ROOT, r"Swin_UNETR\configs\workdir\centroid_results.csv"),
    "nnUNet(自研)": os.path.join(
        ROOT, r"nnunetv2\nnUNet_results\Dataset101_CervixPTV"
              r"\nnUNetTrainer_PTV__nnUNetPlans__3d_fullres\fold_0\centroid_results.csv"),
}
MODEL_DICE_FILES = {
    "3D U-Net": os.path.join(ROOT, r"3D_unet\configs\workdir\test_metrics_per_case.csv"),
    "Swin UNETR": os.path.join(ROOT, r"Swin_UNETR\configs\workdir\test_metrics_per_case.csv"),
    "nnUNet(自研)": os.path.join(
        ROOT, r"nnunetv2\nnUNet_results\Dataset101_CervixPTV"
              r"\nnUNetTrainer_PTV__nnUNetPlans__3d_fullres\fold_0\test_metrics_per_case.csv"),
}
OFFICIAL = os.path.join(ROOT, r"_official_nnunet\eval_official.csv")
OFFICIAL_HD95 = os.path.join(ROOT, r"_official_nnunet\eval_official_hd95.csv")
THICK = os.path.join(ROOT, r"3D_unet\analysis_thickness_generalization.csv")
OBS_PAIR = os.path.join(ROOT, r"observer_study\observer_pairwise.csv")
OBS_CASE = os.path.join(ROOT, r"observer_study\per_case_summary.csv")
OBS_SAMPLE = os.path.join(ROOT, r"observer_study\observer_sample.csv")
DOSE = os.path.join(R1A, "r1a_nnUNetofficial.csv")
ISO = os.path.join(ROOT, "iso_vs_centroid.csv")

ROIS = ["PTV", "CTV", "Bladder", "Rectum", "Bag_Bowel",
        "Spinal Cord", "Bone_Pelvic", "Femoral Head L", "Femoral Head R", "Body"]


def _rd(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df


# ---------------------------------------------------------------- 质心误差
def load_centroids(verbose=True):
    """返回 dict[model] -> DataFrame[case_id, d3, err_x, err_y, err_z, tta_conf]。"""
    out = {}
    for m, p in MODEL_FILES.items():
        df = _rd(p)
        for c in ("d_pred_gt", "err_x", "err_y", "err_z"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        n0 = len(df)
        bad = df["d_pred_gt"].isna() | (df["d_pred_gt"] <= 0)
        df = df.loc[~bad, ["case_id", "d_pred_gt", "err_x", "err_y", "err_z"]].copy()
        df["tta_conf"] = pd.to_numeric(_rd(p).get("tta_confidence"), errors="coerce") \
            if "tta_confidence" in _rd(p).columns else np.nan
        df = df.rename(columns={"d_pred_gt": "d3"})
        dup = df["case_id"].duplicated().sum()
        out[m] = df.reset_index(drop=True)
        if verbose:
            print("[质心] %-12s 原始 %d 行 -> 有效 %d（剔除 %d）重复 %d"
                  % (m, n0, len(df), n0 - len(df), dup))

    off = _rd(OFFICIAL)
    for c in ("d_pred_gt", "err_x", "err_y", "err_z"):
        off[c] = pd.to_numeric(off[c], errors="coerce")
    off = off.loc[off["d_pred_gt"].notna(), ["case_id", "d_pred_gt", "err_x", "err_y", "err_z"]]
    off = off.rename(columns={"d_pred_gt": "d3", "case_id": "case_id"})
    off["case_id"] = off["case_id"].astype(str).str.strip()
    off["tta_conf"] = np.nan
    out["官方 nnU-Net"] = off.reset_index(drop=True)
    if verbose:
        print("[质心] %-12s 有效 %d" % ("官方 nnU-Net", len(off)))
    return out


def check_pairing(cent):
    """确认四模型是否严格同一批病例、同一顺序。返回公共 case_id 列表。"""
    keys = {m: set(d["case_id"].astype(str).str.strip()) for m, d in cent.items()}
    base = keys["3D U-Net"]
    print("\n[配对校验] 各模型病例数:", {m: len(v) for m, v in keys.items()})
    for m, v in keys.items():
        if v != base:
            print("   !! %s 与 3D U-Net 病例集不同：多 %d 缺 %d"
                  % (m, len(v - base), len(base - v)))
    common = sorted(set.intersection(*keys.values()))
    print("   四模型公共病例 n = %d" % len(common))
    return common


def centroid_matrix(cent, common, col="d3"):
    """宽表：index=case_id, columns=model，按 common 对齐（保证配对）。"""
    frames = []
    for m in ["3D U-Net", "Swin UNETR", "nnUNet(自研)", "官方 nnU-Net"]:
        s = cent[m].set_index(cent[m]["case_id"].astype(str).str.strip())[col]
        s = s.reindex(common)
        s.name = m
        frames.append(s)
    return pd.concat(frames, axis=1)


# ---------------------------------------------------------------- 分割质量
def load_dice(verbose=True):
    """长表 [model, case_id, roi, dice, hd95, asd]。官方来自 eval_official_hd95.csv。"""
    parts = []
    for m, p in MODEL_DICE_FILES.items():
        df = _rd(p)
        for c in ("dice", "hd95_mm", "asd_mm"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["model"] = m
        parts.append(df[["model", "case_id", "roi", "dice", "hd95_mm", "asd_mm"]])
    off = _rd(OFFICIAL_HD95)
    for c in ("dice", "hd95_mm", "asd_mm"):
        off[c] = pd.to_numeric(off[c], errors="coerce")
    off["model"] = "官方 nnU-Net"
    parts.append(off[["model", "case_id", "roi", "dice", "hd95_mm", "asd_mm"]])
    long = pd.concat(parts, ignore_index=True)
    long["case_id"] = long["case_id"].astype(str).str.strip()
    if verbose:
        print("\n[分割] 长表 %d 行 | 每模型 ROI 行数：" % len(long))
        print(long.groupby("model").agg(n=("dice", "size"),
                                        cases=("case_id", "nunique"),
                                        rois=("roi", "nunique")).to_string())
    return long


# ---------------------------------------------------------------- 观察者
def load_observer(verbose=True):
    pw = _rd(OBS_PAIR)
    for c in ("vol_cc", "dx", "dy", "dz", "d3"):
        pw[c] = pd.to_numeric(pw[c], errors="coerce")
    pc = _rd(OBS_CASE)
    for c in ("vol_cc", "mean_pairwise", "max_pairwise"):
        pc[c] = pd.to_numeric(pc[c], errors="coerce")
    if verbose:
        print("\n[观察者] 配对 %d 行 | 病例 %d | 每例对数 %s"
              % (len(pw), pc["case"].nunique(), pw.groupby("case").size().unique()))
        print("         中心分布:", pc["center"].value_counts().to_dict())
        print("         体积范围 %.0f–%.0f cc" % (pc["vol_cc"].min(), pc["vol_cc"].max()))
    return pw, pc


def observer_centroids():
    """从 per_case_summary 无法拿到每人坐标，需返回宽表时必须用原脚本产物。
    这里仅返回 consensus 供对照；四人坐标请用 03_analyze_observers.py 的缓存。"""
    return _rd(OBS_CASE)


# ---------------------------------------------------------------- 剂量
def load_dose(verbose=True):
    df = _rd(DOSE)
    num = [c for c in df.columns if c not in ("case_id",)]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if verbose:
        print("\n[剂量] %d 例 | 处方 %.0f Gy | mag 中位 %.2f P95 %.2f max %.2f"
              % (len(df), df["rx_dose"].iloc[0], df["mag"].median(),
                 df["mag"].quantile(0.95), df["mag"].max()))
        print("       ΔD95 中位 %.2f P5 %.2f min %.2f"
              % (df["d_D95"].median(), df["d_D95"].quantile(0.05), df["d_D95"].min()))
    return df


# ---------------------------------------------------------------- 层厚
def load_thickness(verbose=True):
    df = _rd(THICK)
    for c in ("d3", "err_x", "err_y", "err_z", "dice"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if verbose:
        print("\n[层厚] %s" % df.groupby("center").size().to_dict())
    return df


# ---------------------------------------------------------------- 等中心
def load_iso(verbose=True):
    df = _rd(ISO)
    for c in ("iso_x", "iso_y", "iso_z", "cen_x", "cen_y", "cen_z", "dx", "dy", "dz", "dist"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if verbose:
        print("\n[等中心] n=%d | 3D 距离中位 %.2f max %.2f"
              % (len(df), df["dist"].median(), df["dist"].max()))
    return df


if __name__ == "__main__":
    print("=" * 74)
    print("数据加载与校验")
    print("=" * 74)
    cent = load_centroids()
    common = check_pairing(cent)
    M = centroid_matrix(cent, common)
    print("\n质心矩阵 %d × %d，缺失值 %d" % (M.shape[0], M.shape[1], int(M.isna().sum().sum())))
    print(M.describe().round(2).to_string())
    load_dice()
    load_observer()
    load_dose()
    load_thickness()
    load_iso()
    print("\n完成。")
