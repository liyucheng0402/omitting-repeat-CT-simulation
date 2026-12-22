# -*- coding: utf-8 -*-
"""
analyze_thickness_generalization.py
================================================================================
层厚影响 + 跨中心泛化 的量化分析（论文一的方法学贡献核心）

回答两个问题：
1. 跨中心泛化 gap：同一个模型在「内部（C1 val，5mm 层厚）」与
   「跨中心（C2 test，3mm 层厚）」上的质心/Dice 差异有多大？
2. 层厚限制：z 轴（头脚，层厚方向）的质心误差是否系统性大于 x/y 轴（面内）？
   层厚差异（5mm vs 3mm）是否解释了 z 轴误差的差异？

数据来源：
- C1 val（20 例，5mm）：自研 3D_unet 基线模型，训练时未见（干净内部泛化）
- C2 test（85 例，3mm）：同一模型，跨中心外部
- 层厚信息来自原始 DICOM（C1=5mm GE，C2=3mm Philips）

输出：
- 内部 vs 跨中心的质心/Dice 对比表
- 分轴误差（z vs x/y）的对比与统计检验
- 层厚限制的量化证据
"""

import os
import numpy as np
import pandas as pd
import torch
from scipy import stats

from config import load_config, resolve_device
import dataset_index
from data_transforms import build_eval_transforms
from monai.data import Dataset
from iso_tta import predict_volume


def eval_centroid_on_ids(cfg, model, device, ids, spacing):
    """对给定病例列表做预测，返回逐例质心误差（分轴）与 Dice。"""
    ds_dir = cfg.dataset_dir
    files = [{"image": os.path.join(ds_dir, i + "_img.npy"),
              "label": os.path.join(ds_dir, i + "_lbl.npy")} for i in ids]
    ds = Dataset(data=files, transform=build_eval_transforms(cfg))

    rows = []
    for i, batch in enumerate(ds):
        cid = ids[i]
        lbl = batch["label"]
        gt = (lbl[1] > 0.5).numpy()

        out = predict_volume(model, batch["image"].unsqueeze(0),
                             patch_size=cfg.patch_size, sw_batch=cfg.val_sw_batch,
                             multi_label=True, tta_flips=cfg.get("tta_flips", 0),
                             tta_axes=tuple(cfg.get("tta_axes", (0, 1, 2))),
                             tta_mode=cfg.get("tta_mode", "legacy"), device=device)
        pred = out["ptv"]
        if pred.shape != gt.shape:
            pred = pred[tuple(slice(0, s) for s in gt.shape)]

        def centroid(m):
            nz = np.nonzero(m)
            if len(nz[0]) == 0:
                return None
            c = np.array([nz[0].mean(), nz[1].mean(), nz[2].mean()])
            return c * np.array(spacing, dtype=float)

        cp, cg = centroid(pred), centroid(gt)
        if cp is None or cg is None:
            continue
        err = cp - cg  # (z, y, x) 带符号
        d3 = np.linalg.norm(err)
        # Dice
        inter = np.logical_and(pred, gt).sum()
        dice = 2 * inter / (pred.sum() + gt.sum() + 1e-6)
        rows.append({"case": cid, "d3": d3, "err_z": err[0],
                     "err_y": err[1], "err_x": err[2], "dice": dice})
    return pd.DataFrame(rows)


def summarize(df, name):
    print(f"\n{'='*60}\n{name} (n={len(df)})")
    print(f"  质心 3D 误差: 中位={df['d3'].median():.2f}mm, 均值={df['d3'].mean():.2f}±{df['d3'].std():.2f}")
    print(f"    ≤3mm {100*(df['d3']<=3).mean():.0f}%  ≤5mm {100*(df['d3']<=5).mean():.0f}%  ≤10mm {100*(df['d3']<=10).mean():.0f}%")
    print(f"  PTV Dice: {df['dice'].mean():.3f}±{df['dice'].std():.3f}")
    for ax in ['err_z', 'err_y', 'err_x']:
        print(f"    {ax}: |误差|中位={df[ax].abs().median():.2f}mm, std={df[ax].std():.2f}mm")
    return df


def main():
    cfg = load_config("configs/run.yaml")  # 基线自研模型
    device = resolve_device(cfg)
    index = dataset_index.build_index(cfg)
    splits = dataset_index.make_splits(cfg, index)

    from predict import load_model
    model, oc, rn, path, ck = load_model(cfg, device)
    spacing = list(cfg.target_spacing)

    # 1) C1 val（内部，5mm 层厚）
    val_ids = splits["val"]
    df_val = eval_centroid_on_ids(cfg, model, device, val_ids, spacing)
    summarize(df_val, "C1 内部验证集（5mm 层厚，GE）")

    # 2) C2 test（跨中心，3mm 层厚）
    test_ids = splits["test"]
    df_test = eval_centroid_on_ids(cfg, model, device, test_ids, spacing)
    summarize(df_test, "C2 跨中心测试集（3mm 层厚，Philips）")

    # 3) 跨中心 gap
    print(f"\n{'='*60}\n跨中心泛化 gap（内部 vs 外部）")
    for metric in ['d3', 'err_z', 'err_y', 'err_x', 'dice']:
        v, t = df_val[metric], df_test[metric]
        u, p = stats.mannwhitneyu(t, v, alternative='two-sided')
        print(f"  {metric}: 内部 {v.median():.2f} vs 外部 {t.median():.2f} "
              f"(Δ={t.median()-v.median():+.2f}, Mann-Whitney p={p:.3f})")

    # 4) 层厚限制：z 轴 vs 面内（x/y）
    print(f"\n{'='*60}\n层厚方向 vs 面内方向（合并 C1+C2）")
    all_df = pd.concat([df_val.assign(center='C1_5mm'), df_test.assign(center='C2_3mm')])
    z_abs = all_df['err_z'].abs()
    inplane = all_df[['err_x', 'err_y']].abs().mean(axis=1)
    print(f"  z轴(层厚方向) |误差| 中位 = {z_abs.median():.2f}mm")
    print(f"  面内(x/y) |误差| 中位 = {inplane.median():.2f}mm")
    print(f"  比值 z/面内 = {z_abs.median()/inplane.median():.2f}x")
    w, p = stats.wilcoxon(z_abs, inplane)
    print(f"  Wilcoxon 检验（z vs 面内）: p={p:.4f}")

    # 5) 层厚差异：C1(5mm) z误差 vs C2(3mm) z误差
    print(f"\n{'='*60}\n层厚差异对 z 轴误差的影响")
    z_c1 = df_val['err_z'].abs()
    z_c2 = df_test['err_z'].abs()
    print(f"  C1(5mm) z轴|误差|中位 = {z_c1.median():.2f}mm (n={len(z_c1)})")
    print(f"  C2(3mm) z轴|误差|中位 = {z_c2.median():.2f}mm (n={len(z_c2)})")
    u, p = stats.mannwhitneyu(z_c2, z_c1, alternative='two-sided')
    print(f"  Mann-Whitney: p={p:.3f}")

    # 保存
    all_df.to_csv("analysis_thickness_generalization.csv", index=False, encoding="utf-8-sig")
    print(f"\n逐例结果已保存: analysis_thickness_generalization.csv")


if __name__ == "__main__":
    main()
