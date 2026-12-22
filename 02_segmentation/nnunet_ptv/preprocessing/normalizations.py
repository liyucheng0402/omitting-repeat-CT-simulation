# -*- coding: utf-8 -*-
"""归一化方案（对应 ``nnunetv2.preprocessing.normalization``）。

nnUNetv2 自带 ``ZScoreNormalization`` / ``CTNormalization`` / ``RescaleTo01Normalization``。
本数据集用**固定 HU 窗**：裁剪到 [-1000, 1000] 再线性映射到 [0, 1]。

为什么不用 ZScore：既有权重（``best_model.pt``，epoch 950 / Dice 0.8657）就是按 HU 窗
训练出来的。换归一化 = 换输入分布 = 旧权重不可用、指标不可比。要改用 ZScore 属于
**另一组实验**，需要重训。
"""
import numpy as np


class NormalizationScheme:
    """归一化基类。``run`` 必须返回与原图同 shape 的 float32。"""

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self):
        return self.__class__.__name__


class HUWindowNormalization(NormalizationScheme):
    def __init__(self, window_min: float = -1000.0, window_max: float = 1000.0):
        self.window_min = float(window_min)
        self.window_max = float(window_max)
        if self.window_max <= self.window_min:
            raise ValueError("window_max 必须大于 window_min")

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        img = np.clip(np.asarray(image, dtype=np.float32), self.window_min, self.window_max)
        img = (img - self.window_min) / max(1e-6, (self.window_max - self.window_min))
        return img.astype(np.float32)

    def __repr__(self):
        return "HUWindowNormalization(%.0f, %.0f)" % (self.window_min, self.window_max)


class ZScoreNormalization(NormalizationScheme):
    """备用：全局 Z-Score（若日后改口径，只需在 plans 里换名字）。"""

    def __init__(self, use_mask_for_norm: bool = False, intensityproperties: dict = None):
        self.use_mask_for_norm = use_mask_for_norm
        self.intensityproperties = intensityproperties or {}

    def run(self, image, seg=None):
        image = np.asarray(image, dtype=np.float32)
        if self.use_mask_for_norm and seg is not None:
            vals = image[np.asarray(seg) > 0]
        else:
            vals = image.reshape(-1)
        mean = self.intensityproperties.get("mean", float(vals.mean()))
        std = self.intensityproperties.get("std", float(vals.std()))
        return ((image - mean) / max(std, 1e-8)).astype(np.float32)


REGISTRY = {
    "HUWindowNormalization": HUWindowNormalization,
    "ZScoreNormalization": ZScoreNormalization,
}


def get_normalization_scheme(name: str, **kwargs) -> NormalizationScheme:
    if name not in REGISTRY:
        raise KeyError("未知归一化方案 %r（可选：%s）" % (name, sorted(REGISTRY)))
    return REGISTRY[name](**kwargs)
