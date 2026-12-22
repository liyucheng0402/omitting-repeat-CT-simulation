# -*- coding: utf-8 -*-
"""实验规划：生成 ``nnUNetPlans.json``（对应 ``nnunetv2.experiment_planning.experiment_planner``）。

与官方 nnUNetv2 的差别
----------------------
官方会按 GPU 显存自动搜索 patch/batch，并允许各向异性配置。本项目**已经有一份训练好的
权重**，几何设置（128³ / 4 / 3 mm）是既有实验结果的一部分，因此默认**沿用既有设置**，
自动规划只在显式传 ``--auto`` 时启用。这样「换框架」不会把实验结果换掉。
"""
import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..configuration import (DEFAULT_BATCH_SIZE, DEFAULT_PATCH_SIZE, DEFAULT_PLANS_IDENTIFIER,
                             DEFAULT_SPACING, DEFAULT_CONFIGURATION)
from ..utilities.logging_utils import log

# 4×128³ ≈ 8.4M 体素，是既有配置实测能在 12 GB 卡上跑满的量级；
# --auto 时用它当"每步体素预算"。
DEFAULT_VOXEL_BUDGET = 8_388_608


def _read_header(path: str):
    import nibabel as nib
    img = nib.load(path)
    return tuple(int(x) for x in img.shape), tuple(float(z) for z in img.header.get_zooms()[:3])


def compute_dataset_fingerprint(raw_dir: str, dataset_json: dict, num_cases: Optional[int] = None):
    """扫描 imagesTr，统计中位 spacing / 中位 shape（只看文件头，不读像素）。"""
    fe = dataset_json.get("file_ending", ".nii.gz")
    img_dir = os.path.join(raw_dir, "imagesTr")
    if not os.path.isdir(img_dir):
        raise FileNotFoundError("找不到 %s" % img_dir)
    files = sorted(f for f in os.listdir(img_dir) if f.endswith(fe))
    if not files:
        raise FileNotFoundError("%s 下没有 %s 文件" % (img_dir, fe))
    if num_cases:
        files = files[: int(num_cases)]

    spacings, shapes = [], []
    for f in files:
        shape_xyz, zoom_xyz = _read_header(os.path.join(img_dir, f))
        # nibabel 数组是 (X,Y,Z)；网络吃的是 (D,H,W)=(Z,Y,X)
        shapes.append(tuple(reversed(shape_xyz)))
        spacings.append((zoom_xyz[1], zoom_xyz[0], zoom_xyz[2]))   # -> [sy, sx, sz]

    arr_sp = np.asarray(spacings, dtype=float)
    arr_sh = np.asarray(shapes, dtype=float)
    fp = {
        "n_cases": len(files),
        "spacings": [[round(float(v), 4) for v in s] for s in spacings],
        "shapes_after_transpose": [[int(v) for v in s] for s in shapes],
        "median_spacing": [round(float(v), 4) for v in np.median(arr_sp, axis=0)],
        "median_shape": [int(v) for v in np.median(arr_sh, axis=0)],
        "min_shape": [int(v) for v in arr_sh.min(axis=0)],
        "max_shape": [int(v) for v in arr_sh.max(axis=0)],
    }
    log.info("fingerprint：%d 例，中位 spacing=%s，中位 shape=%s",
             fp["n_cases"], fp["median_spacing"], fp["median_shape"])
    return fp


def compute_intensity_properties(raw_dir: str, dataset_json: dict, max_cases: int = 8,
                                 hu_foreground_threshold: float = -500.0) -> dict:
    """粗估各通道前景强度分位数（对应 nnUNetv2 的 foreground_intensity_properties）。

    说明：本项目的归一化是固定 HU 窗，**不依赖**这些统计量；写进 plans 只为可追溯
    与日后切到 ZScore 时可直接复用。前景定义为 HU > ``hu_foreground_threshold``
    （即体轮廓内的组织），每 4 层取 1 层以控时间。
    """
    import nibabel as nib
    fe = dataset_json.get("file_ending", ".nii.gz")
    img_dir = os.path.join(raw_dir, "imagesTr")
    files = sorted(f for f in os.listdir(img_dir) if f.endswith(fe))[:max_cases]
    vals = []
    for f in files:
        arr = np.asanyarray(nib.load(os.path.join(img_dir, f)).dataobj).astype(np.float32)
        arr = arr[..., ::4].ravel()
        fg = arr[arr > hu_foreground_threshold]
        if fg.size:
            vals.append(fg)
    if not vals:
        return {"0": {"mean": 0.0, "median": 0.0, "std": 0.0, "percentile_99_5": 0.0,
                      "percentile_00_5": 0.0}}
    v = np.concatenate(vals)
    props = {
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "std": float(np.std(v)),
        "percentile_99_5": float(np.percentile(v, 99.5)),
        "percentile_00_5": float(np.percentile(v, 0.5)),
        # 扩展：记录本项目实际使用的窗宽窗位，便于核对
        "hu_window": [-1000.0, 1000.0],
    }
    log.info("前景强度（HU，n=%d 体素）：中位 %.1f，P0.5 %.1f，P99.5 %.1f",
             v.size, props["median"], props["percentile_00_5"], props["percentile_99_5"])
    return {"0": props}


def _auto_patch_batch(median_shape: Sequence[int], voxel_budget: int = DEFAULT_VOXEL_BUDGET):
    """按"每步体素预算"推 patch/batch：patch 取 32 的整数倍、不超过中位形状与 160。"""
    patch = []
    for dim in median_shape:
        p = min(160, int(dim) // 32 * 32)
        patch.append(max(64, p))
    while np.prod(patch) > voxel_budget and min(patch) > 64:
        i = int(np.argmax(patch))
        patch[i] -= 32
    batch = max(1, int(voxel_budget // int(np.prod(patch))))
    return [int(p) for p in patch], batch


def build_plans(dataset_name: str,
                dataset_json: dict,
                fingerprint: Optional[dict] = None,
                intensity_properties: Optional[dict] = None,
                patch_size: Optional[Sequence[int]] = None,
                batch_size: Optional[int] = None,
                spacing: Optional[Sequence[float]] = None,
                plans_name: str = DEFAULT_PLANS_IDENTIFIER,
                auto: bool = False,
                voxel_budget: int = DEFAULT_VOXEL_BUDGET,
                deep_supervision: bool = False) -> dict:
    """生成一份 nnUNetv2 形态的 plans（只含 3d_fullres）。"""
    if auto and fingerprint is not None:
        patch_size, batch_size = _auto_patch_batch(fingerprint["median_shape"], voxel_budget)
        log.info("--auto 规划：patch=%s batch=%d（体素预算 %d）", patch_size, batch_size, voxel_budget)

    patch_size = list(int(x) for x in (patch_size or DEFAULT_PATCH_SIZE))
    batch_size = int(batch_size or DEFAULT_BATCH_SIZE)
    spacing = [float(x) for x in (spacing or DEFAULT_SPACING)]

    for p in patch_size:
        if p % 32:
            raise ValueError("patch_size 每维必须是 32 的倍数（下采样 3 次），当前 %s" % patch_size)
    if fingerprint and not auto:
        med = fingerprint["median_shape"]
        for i, (p, m) in enumerate(zip(patch_size, med)):
            if p > m:
                log.warning("patch 第 %d 维 %d 大于中位形状 %d：该维会整段 padding，"
                            "等价于把整段放进网络（不影响正确性，只影响显存）", i, p, m)

    data_identifier = "%s_%s" % (plans_name, DEFAULT_CONFIGURATION)
    plans = {
        "dataset_name": dataset_name,
        "plans_name": plans_name,
        "output_file": plans_name + ".json",
        "original_median_spacing_after_transp": (fingerprint or {}).get("median_spacing"),
        "original_median_shape_after_transp": (fingerprint or {}).get("median_shape"),
        "image_reader_writer": "NibabelIO",
        "transpose_forward": None,
        "transpose_backward": None,
        "configurations": {
            DEFAULT_CONFIGURATION: {
                "data_identifier": data_identifier,
                "preprocessor_name": "PTVDefaultPreprocessor",
                "batch_size": batch_size,
                "patch_size": patch_size,
                "spacing": spacing,
                "normalization_schemes": ["HUWindowNormalization"],
                "use_mask_for_norm": [False],
                "resampling_fn_data": "resample_data_or_seg_to_shape",
                "resampling_fn_seg": "resample_data_or_seg_to_shape",
                "resampling_fn_data_kwargs": {"order": 1, "order_z": 0, "extrapolate": False},
                "resampling_fn_seg_kwargs": {"order": 0, "order_z": 0, "extrapolate": False},
                "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
                "resampling_fn_probabilities_kwargs": {"order": 1, "order_z": 0,
                                                       "extrapolate": False},
                "batch_dice": True,
                "deep_supervision": bool(deep_supervision),
                "pool_op_kernel_sizes": [[1, 1, 1]] + [[2, 2, 2]] * 3,
                "conv_kernel_sizes": [[3, 3, 3]] * 4,
                "num_pool_per_axis": [3, 3, 3],
                "architecture": {
                    "network_class_name":
                        "nnunetv2_ptv.network_architecture.monai_unet.MONAIUNet",
                    "arch_kwargs": {
                        "channels": [32, 64, 128, 256],
                        "strides": [2, 2, 2],
                        "num_res_units": 2,
                        "norm": "INSTANCE",
                    },
                    "_kw_requires_import": ["channels", "strides"],
                },
                # ---- 本项目扩展：推理时的补齐/聚合口径 ----
                # overlap=0.25、constant 加权 —— 与旧 predict.py 调用的
                # MONAI sliding_window_inference 默认值完全一致（其默认 overlap=0.25、
                # mode="constant"）。对应 nnUNetv2 的写法是 tile_step_size=0.75、
                # use_gaussian=False。
                "inference": {
                    "pad_mode": "center_to_patch",
                    "overlap": 0.25,
                    "mode": "constant",
                    "tile_step_size": 0.75,
                    "use_gaussian": False,
                    "mirroring_axes": [0, 1],
                },
                "label_encoding": dataset_json.get("label_encoding", "multi_hot"),
            }
        },
        "foreground_intensity_properties_per_channel":
            intensity_properties or {"0": {"mean": 0.0, "median": 0.0, "std": 0.0,
                                           "percentile_99_5": 0.0, "percentile_00_5": 0.0}},
    }
    return plans


def save_plans(plans: dict, preprocessed_dir: str, plans_name: str = DEFAULT_PLANS_IDENTIFIER):
    os.makedirs(preprocessed_dir, exist_ok=True)
    path = os.path.join(preprocessed_dir, plans_name + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(plans, f, indent=4, ensure_ascii=False)
        f.write("\n")
    log.info("plans 已写出：%s", path)
    return path
