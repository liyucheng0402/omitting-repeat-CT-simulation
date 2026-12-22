# -*- coding: utf-8 -*-
"""重采样函数（对应 ``nnunetv2.preprocessing.resampling.default_resampling``）。

plans 里用字符串 ``resampling_fn_data`` / ``resampling_fn_seg`` 指定函数名，
预处理器按名字取用，因此这里必须保持**签名稳定**：

    resample_data_or_seg_to_shape(data, new_shape, current_spacing, new_spacing,
                                  is_seg=False, order=1, order_z=0, extrapolate=False)

数值口径
--------
官方 nnUNetv2 用 ``skimage.transform.resize``（数据 order=3 样条、标签 order=0）；
本项目沿用 **scipy.ndimage.zoom**（数据 order=1、标签 order=0），因为既有权重
是在这个口径下训练出来的，换成 order=3 样条会改变输入分布。
函数名与参数名保持 nnUNetv2 一致，日后要切换只需在 plans 里换实现。
"""
import numpy as np
from scipy.ndimage import zoom

from ..utilities.geometry import array_zoom_factor


def _resample_one(arr, factor, order):
    if all(abs(f - 1.0) < 1e-8 for f in factor):
        return arr
    return zoom(arr, factor, order=order)


def _fit_shape(arr, target_shape):
    """把 arr 末尾三维居中裁剪/补齐到 target_shape（只在对不齐时触发）。"""
    target_shape = tuple(int(x) for x in target_shape)
    n = len(target_shape)
    cur = tuple(arr.shape[-n:])
    if cur == target_shape:
        return arr
    slices = []
    pads = []
    for c, t in zip(cur, target_shape):
        if c >= t:
            s = (c - t) // 2
            slices.append(slice(s, s + t))
            pads.append((0, 0))
        else:
            d = t - c
            slices.append(slice(0, c))
            pads.append((d // 2, d - d // 2))
    lead = tuple(slice(0, int(s)) for s in arr.shape[: arr.ndim - n])
    arr = arr[lead + tuple(slices)]
    if any(p != (0, 0) for p in pads):
        arr = np.pad(arr, [(0, 0)] * (arr.ndim - n) + pads, mode="constant", constant_values=0)
    return arr


def resample_data_or_seg_to_shape(data, new_shape, current_spacing, new_spacing,
                                  is_seg: bool = False, order: int = 1,
                                  order_z: int = 0, extrapolate: bool = False):
    """按 spacing 重采样；``data`` 可为 (D,H,W) 或 (C,D,H,W)。

    ``current_spacing`` / ``new_spacing`` 的轴序是数组轴序 ``(z, y, x)``
    （nnUNetv2 内部就是这样传的；不要传 DICOM 的 ``[sy,sx,sz]``）。
    """
    current = np.asarray(current_spacing, dtype=np.float64)
    new = np.asarray(new_spacing, dtype=np.float64)
    factor = current / new                       # 数组轴序，逐轴
    use_order = 0 if is_seg else int(order)

    if data.ndim == 4:
        out = np.stack([_resample_one(data[c], factor, use_order) for c in range(data.shape[0])],
                       axis=0)
    else:
        out = _resample_one(data, factor, use_order)

    if new_shape is not None:
        out = _fit_shape(out, new_shape)
    if is_seg:
        out = (out > 0.5).astype(np.uint8) if out.dtype != np.uint8 else out
    return out


def compute_new_shape(old_shape, old_spacing, new_spacing):
    """spacing 变化后的数组形状（与 scipy.zoom 的取整方式一致，避免差 1 个体素）。"""
    old_spacing = np.asarray(old_spacing, float)
    new_spacing = np.asarray(new_spacing, float)
    old_shape = np.asarray(old_shape, float)
    factor = old_spacing / new_spacing
    return tuple(int(x) for x in np.round(old_shape * factor).astype(int))


def resample_to_spacing(data, current_spacing_dhw, new_spacing_dhw, is_seg=False, order=1):
    """便捷封装：轴序 (z,y,x) 的 spacing，自动推算 new_shape。"""
    new_shape = compute_new_shape(data.shape[-3:], current_spacing_dhw, new_spacing_dhw)
    return resample_data_or_seg_to_shape(data, new_shape, current_spacing_dhw,
                                         new_spacing_dhw, is_seg=is_seg, order=order), new_shape
