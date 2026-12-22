# -*- coding: utf-8 -*-
"""几何工具：spacing/原点换算、重采样、patch 补齐/裁剪、体素质心。

**这里的每个函数都必须与 ``prediction_iso/code`` 里的同名逻辑逐值一致**，
否则重采样或 padding 偏移会直接把 mm 级的质心误差做偏。
"""
import numpy as np
from scipy.ndimage import zoom

# spacing 的约定沿用 DICOM：``[sy, sx, sz]``
#   PixelSpacing[0] = 行方向(y)，PixelSpacing[1] = 列方向(x)，层距 = z
# 而数组轴序是 (D, H, W) = (z, y, x)。


def array_zoom_factor(old_spacing, new_spacing):
    """spacing -> 数组各轴缩放因子。

    spacing 是 [sy, sx, sz]，数组轴是 (z, y, x)，必须换序成 [sz, sy, sx] 再逐轴相除。
    历史上这里搞错过：拿 y 的比例去缩 z、x 完全不重采样（164×512×512@[0.834,0.834,3.0]
    被压成 46×142×512），所以 ``PREPROCESS_VERSION`` 有 v1/v2 之分。
    """
    old = np.asarray(old_spacing, dtype=np.float64)[[2, 0, 1]]
    new = np.asarray(new_spacing, dtype=np.float64)[[2, 0, 1]]
    return old / new


def resample_array(arr, old_spacing, new_spacing, order):
    """按体素间距重采样（物理尺寸不变）。``arr`` 可为 (D,H,W) 或 (C,D,H,W)。"""
    if np.allclose(np.asarray(old_spacing, float), np.asarray(new_spacing, float)):
        return arr
    zf = array_zoom_factor(old_spacing, new_spacing)
    if arr.ndim == 4:
        return np.stack([zoom(arr[c], zf, order=order) for c in range(arr.shape[0])], axis=0)
    return zoom(arr, zf, order=order)


def normalize_ct(image, win_min, win_max):
    """HU 裁剪到 [win_min, win_max] 后线性归一到 [0,1]（float32）。"""
    img = np.clip(image, win_min, win_max)
    img = (img - win_min) / max(1e-6, (win_max - win_min))
    return img.astype(np.float32)


def pad_offsets(padded_shape, target_shape):
    """MONAI ``SpatialPadd`` 是**居中补齐**：每维前置 = (diff // 2)。

    实测 monai 1.6.1：5→8 before=1/after=2；5→7 before=1/after=1；5→11 before=3/after=6。
    还原时**不能从下标 0 开始裁**，否则整体偏移 ``(diff//2)*spacing`` 毫米。
    """
    return [max(0, int(a) - int(b)) // 2 for a, b in zip(padded_shape, target_shape)]


def unpad_to(mask, target_shape):
    """把（可能居中补齐过的）mask 裁回 ``target_shape``，返回视图。

    兼容 3D (D,H,W) 与 4D (C,D,H,W)：只有末尾 ``len(target_shape)`` 维参与对齐。
    """
    target_shape = tuple(int(x) for x in target_shape)
    n = len(target_shape)
    spatial = tuple(mask.shape[-n:])
    if spatial == target_shape:
        return mask
    lead = tuple(slice(0, int(s)) for s in mask.shape[: mask.ndim - n])
    starts = pad_offsets(spatial, target_shape)
    crop = tuple(slice(s, s + t) for s, t in zip(starts, target_shape))
    return mask[lead + crop]


def pad_to_min_shape(arr, min_shape):
    """居中补齐到每维 >= ``min_shape``（与 MONAI ``SpatialPadd`` 完全同语义）。"""
    min_shape = tuple(int(x) for x in min_shape)
    n = len(min_shape)
    spatial = tuple(arr.shape[-n:])
    if all(a >= b for a, b in zip(spatial, min_shape)):
        return arr
    pads = []
    for cur, want in zip(arr.shape[: arr.ndim - n], [0] * (arr.ndim - n)):
        pads.append((0, 0))
    for cur, want in zip(spatial, min_shape):
        diff = max(0, want - cur)
        pads.append((diff // 2, diff - diff // 2))
    return np.pad(arr, pads, mode="constant", constant_values=0)


def centroid_from_mask(mask, spacing, origin):
    """体素质心（患者物理坐标 mm）。``mask``: (D,H,W) bool。

    物理坐标：x = x0 + (c+0.5)*sx ; y = y0 + (r+0.5)*sy ; z = z0 + (d+0.5)*sz
    """
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return None
    sy, sx, sz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    x0, y0, z0 = float(origin[0]), float(origin[1]), float(origin[2])
    d, r, c = (idx[:, k].astype(np.float64) for k in range(3))
    X = x0 + (c + 0.5) * sx
    Y = y0 + (r + 0.5) * sy
    Z = z0 + (d + 0.5) * sz
    return np.array([X.mean(), Y.mean(), Z.mean()], dtype=np.float64)


def mask_volume_ml(mask, spacing):
    """mask 体积（mL）。1 mL = 1000 mm³。"""
    vox = float(np.asarray(spacing, dtype=float).prod())
    return float(np.asarray(mask).sum()) * vox / 1000.0
