# -*- coding: utf-8 -*-
"""推理结果导出（对应 ``nnunetv2.inference.export_prediction``）。

两种产物：

    {case}.npz   本研究下游（centroid / evaluate）读的格式，
                 键与旧 ``predict.py`` 完全一致，见下
    {case}.nii.gz nnUNet 风格的整幅分割（argmax 标签图，供浏览/导入 TPS 核对）

npz 键（逐字对齐旧版本，别随意改名）：
    prob              (C,D,H,W) float32   各结构概率（逐通道 sigmoid）
    pred              (D,H,W)   uint8     argmax 类别图（仅可视化对照）
    ptv               (D,H,W)   uint8     PTV 二值 mask（centroid 优先用它）
    roi_names         (C-1,)    str       结构名
    spacing           (3,)      float64   推理网格间距
    ckpt_epoch / ckpt_val_dice / ckpt_best_dice / preprocess_version
    tta_flips         int                 本次用了几种翻转（0=关）
    prob_tta_mean     (C,D,H,W) float32   仅 TTA 时写（= prob）
    ptv_vote_fraction (D,H,W)   float32   仅 TTA 时写（每体素判为 PTV 的比例）
"""
import os
from typing import Optional, Sequence

import numpy as np


def build_prediction_payload(prob: np.ndarray, vote: Optional[np.ndarray],
                            source_shape: Sequence[int], spacing: Sequence[float],
                            roi_names: Sequence[str], checkpoint_meta: dict,
                            tta_flips: int = 0, ptv_index: int = 1,
                            preprocess_version: int = 2) -> dict:
    prob = np.asarray(prob, dtype=np.float32)
    # PTV 与其余 ROI 同一条规则：TTA 概率平均后取阈值（nnUNet 官方 / MONAI 惯例）。
    # 旧版在 TTA 时用 ``vote > 0.5``（多数投票），会让「centroid 算质心的 mask」与
    # 「evaluate 算 Dice 的 mask（prob>0.5）」不是同一个，指标对不上账。
    # vote 只作 ptv_vote_fraction 置信度保留，不参与二值化。
    ptv = (prob[ptv_index] > 0.5).astype(np.uint8)
    pred = np.argmax(prob, axis=0).astype(np.uint8)

    payload = {
        "prob": prob,
        "pred": pred,
        "ptv": ptv,
        "roi_names": np.asarray(list(roi_names)),
        "spacing": np.asarray(spacing, dtype=np.float64),
        "ckpt_epoch": np.int64(checkpoint_meta.get("epoch", -1)),
        "ckpt_val_dice": np.float64(checkpoint_meta.get("val_dice", float("nan"))),
        "ckpt_best_dice": np.float64(checkpoint_meta.get("best_dice", float("nan"))),
        "preprocess_version": np.int64(preprocess_version),
        "tta_flips": np.int64(int(tta_flips)),
    }
    if tta_flips and tta_flips > 1:
        payload["prob_tta_mean"] = prob.astype(np.float32)
    if vote is not None:
        payload["ptv_vote_fraction"] = np.asarray(vote, dtype=np.float32)
    return payload


def save_prediction_npz(payload: dict, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


def export_segmentation_nifti(label_map_dhw: np.ndarray, spacing: Sequence[float],
                              origin: Sequence[float], path: str,
                              dtype=np.uint8) -> str:
    """把 (D,H,W) 标签图写成 NIfTI（仿射与 dataset_conversion 保持一致）。"""
    from ..preprocessing.dataset_conversion import build_affine, save_nifti
    affine = build_affine(spacing, origin)
    arr_xyz = np.transpose(np.asarray(label_map_dhw), (2, 1, 0))
    return save_nifti(arr_xyz, affine, path, dtype=dtype)


def export_probabilities_nifti(prob: np.ndarray, spacing, origin, path: str,
                               ptv_index: int = 1) -> str:
    """把 PTV 概率体单独存成 float32 NIfTI（可选，方便在其它软件里看）。"""
    from ..preprocessing.dataset_conversion import build_affine, save_nifti
    affine = build_affine(spacing, origin)
    arr_xyz = np.transpose(np.asarray(prob[ptv_index], dtype=np.float32), (2, 1, 0))
    return save_nifti(arr_xyz, affine, path, dtype=np.float32)
