# -*- coding: utf-8 -*-
"""
eval_val_centroid.py
================================================================================
在验证集（val，C1 内部划分）上评估 PTV 质心误差，用于超参搜索的选择标准。

背景：centroid.py / evaluate.py 只作用于 test 集（C2 外部），而超参搜索必须在
验证集上选，避免用 test 集调参导致过拟合。

本脚本复用与 predict.py 完全相同的推理入口（iso_tta.predict_volume），保证
预测口径与正式评估一致；然后对 val 集算 d_pred_gt（预测质心 vs GT 质心，mm）。

用法：
    python eval_val_centroid.py --config configs/run_centroid.yaml
"""
import os
import argparse

import numpy as np
import torch
from monai.data import Dataset

import dataset_index
from common import log
from config import load_config, resolve_device
from data_transforms import build_eval_transforms
from iso_tta import predict_volume


def centroid_physical(mask, spacing):
    """mask: (D,H,W) bool，返回物理质心(mm)，轴序 (D,H,W)。"""
    nz = np.nonzero(mask)
    if len(nz[0]) == 0:
        return None
    c = np.array([nz[0].mean(), nz[1].mean(), nz[2].mean()])
    return c * np.array(spacing, dtype=float)


def run(cfg_path):
    cfg = load_config(cfg_path)
    device = resolve_device(cfg)
    index = dataset_index.build_index(cfg)
    splits = dataset_index.make_splits(cfg, index)
    val_ids = splits["val"]
    if not val_ids:
        log.error("验证集为空")
        return

    from predict import load_model
    model, out_channels, roi_names, path, ck = load_model(cfg, device)
    spacing = list(cfg.target_spacing)

    ds_dir = cfg.dataset_dir
    val_files = [{"image": os.path.join(ds_dir, i + "_img.npy"),
                  "label": os.path.join(ds_dir, i + "_lbl.npy")} for i in val_ids]
    val_ds = Dataset(data=val_files, transform=build_eval_transforms(cfg))

    tta_flips = int(cfg.get("tta_flips", 0))
    tta_axes = tuple(int(a) for a in (cfg.get("tta_axes") or (0, 1, 2)))
    tta_mode = str(cfg.get("tta_mode", "legacy") or "legacy")

    dists = []
    for i, batch in enumerate(val_ds):
        cid = val_ids[i]
        lbl = batch["label"]  # (C,D,H,W)
        # PTV 是通道 1（0=背景）
        gt_ptv = (lbl[1] > 0.5).numpy()

        out = predict_volume(model, batch["image"].unsqueeze(0), patch_size=cfg.patch_size,
                             sw_batch=int(cfg.val_sw_batch), multi_label=True,
                             tta_flips=tta_flips, tta_axes=tta_axes, tta_mode=tta_mode,
                             device=device)
        pred_ptv = out["ptv"]  # 二值 PTV mask，与 image 同空间

        # 裁掉 SpatialPadd 的补零，缩回原网格（与 centroid.py 相同处理）
        # predict_volume 返回的 mask 与 batch["image"] 同形状（已 pad），
        # 而 gt_ptv 来自 label（未 pad？）——需确认形状一致性
        if pred_ptv.shape != gt_ptv.shape:
            # 裁掉 pred 的尾部补零，对齐 gt
            slices = tuple(slice(0, s) for s in gt_ptv.shape)
            pred_ptv = pred_ptv[slices]

        c_pred = centroid_physical(pred_ptv, spacing)
        c_gt = centroid_physical(gt_ptv, spacing)
        if c_pred is None or c_gt is None:
            log.warning("%s: 空 mask，跳过", cid)
            continue
        d = float(np.linalg.norm(c_pred - c_gt))
        dists.append(d)
        log.info("  %s: d_pred_gt=%.2f mm", cid, d)

    if not dists:
        log.error("无有效质心误差")
        return
    d = np.array(dists)
    log.info("=" * 50)
    log.info("验证集 PTV 质心误差（n=%d）", len(d))
    log.info("  中位数 = %.2f mm", np.median(d))
    log.info("  均值±sd = %.2f ± %.2f mm", d.mean(), d.std())
    log.info("  ≤3mm: %.1f%%  ≤5mm: %.1f%%  ≤10mm: %.1f%%",
             100 * (d <= 3).mean(), 100 * (d <= 5).mean(), 100 * (d <= 10).mean())
    log.info("  max = %.2f mm", d.max())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/run_centroid.yaml")
    args = ap.parse_args()
    run(args.config)
