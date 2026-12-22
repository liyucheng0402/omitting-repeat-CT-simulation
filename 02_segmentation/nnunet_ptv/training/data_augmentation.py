# -*- coding: utf-8 -*-
"""训练期数据增强（对应 ``nnunetv2.training.data_augmentation``）。

**刻意沿用旧实现的增强集合**，而不是 nnUNetv2 的默认流水线：

    水平翻转 H（概率 0.5）→ 水平翻转 W（0.5）→ 90° 旋转（0.5, max_k=3）
    → 强度缩放 (1±0.1, 0.3) → 强度平移 (±0.1, 0.3)

原因：``best_model.pt`` 就是在这套增强下训出来的。换增强 = 换分布 = 指标不可比。
需要 nnUNetv2 默认增强（旋转/弹性/噪声/模糊/亮度）时，另起一个 trainer 变体即可，
不必改这里的基类。

注意翻转轴：数组轴序是 (D,H,W)，所以"翻 H"= axis 1、"翻 W"= axis 2，与旧代码
``RandFlipd(spatial_axis=[1])`` / ``[2]`` 一致；**D 方向从不翻转**，这也是
推理期 ``mirroring_axes`` 只允许 [0,1] 的原因（W 没训过，加进去属分布外）。
"""
import numpy as np


def rand_flip(data: np.ndarray, target: np.ndarray, axis: int, p: float, rng) -> None:
    if rng.random() < p:
        data[...] = np.flip(data, axis=axis)
        target[...] = np.flip(target, axis=axis)


def rand_rotate90(data: np.ndarray, target: np.ndarray, p: float, max_k: int, rng,
                  axes=(1, 2)) -> None:
    """在 (axes[0], axes[1]) 平面上随机旋转 k×90°（k∈[0,max_k]）。

    轴序 (C,D,H,W)：``axes`` 必须落在**空间维**上。旧代码用的
    ``RandRotate90d`` 默认 ``spatial_axes=(0, 1)``，其 0/1 指"去掉通道维之后的第 0/1 个
    空间维"，即数组轴 1（D）、2（H）——所以在 (D,H) 平面上旋转。
    一度写成 ``axes=(0, 1)`` 会把通道轴与 D 轴对调，形状直接错位。
    """
    if rng.random() >= p:
        return
    k = int(rng.integers(1, max_k + 1))
    d = np.rot90(data, k, axes=axes)
    t = np.rot90(target, k, axes=axes)
    data[...] = d
    target[...] = t


def rand_scale_intensity(data: np.ndarray, factors: float, p: float, rng) -> None:
    if rng.random() < p:
        f = 1.0 + float(rng.uniform(-factors, factors))
        data *= f


def rand_shift_intensity(data: np.ndarray, offsets: float, p: float, rng) -> None:
    if rng.random() < p:
        data += float(rng.uniform(-offsets, offsets))


def apply_train_augmentations(data, target, rng=None) -> None:
    """原地增强。``data`` (1,D,H,W)、``target`` (K,D,H,W)，float32。"""
    rng = rng or np.random.default_rng()
    rand_flip(data, target, axis=1, p=0.5, rng=rng)      # H
    rand_flip(data, target, axis=2, p=0.5, rng=rng)      # W
    rand_rotate90(data, target, p=0.5, max_k=3, rng=rng, axes=(1, 2))
    rand_scale_intensity(data, factors=0.1, p=0.3, rng=rng)
    rand_shift_intensity(data, offsets=0.1, p=0.3, rng=rng)
