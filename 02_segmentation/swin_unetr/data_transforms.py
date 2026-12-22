# -*- coding: utf-8 -*-
"""
数据读取与增强变换。

为什么单独成文件：Windows 下 DataLoader(num_workers>0) 使用 spawn 启动子进程，
**定义在函数内部的类/闭包无法被 pickle**，会直接导致 worker 崩溃。因此这里把
变换类放在模块顶层。

标签约定（与 preprocess.py 输出一致）：
    *_img.npy : (D,H,W)  float32，HU 裁剪并归一到 [0,1]
    *_lbl.npy : (C,D,H,W) uint8，one-hot（通道 0=背景，1..C-1=roi_names 顺序）

注意：真实数据中结构是**重叠**的（Body 覆盖全身、CTV 几乎完全位于 PTV 内），
因此训练采用 **multi-label**（逐结构独立 sigmoid），而不是 softmax+argmax。
argmax 会把 CTV 的体素全部判给 PTV（220/224 例 CTV 100% 含于 PTV），使 CTV 永远
学不出来、Dice 恒为 0。multi_label=False 时退回旧的 argmax 单标签口径，仅供对照。
"""
import numpy as np
import torch
from monai.transforms import (
    Compose,
    MapTransform,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    RandScaleIntensityd,
    RandShiftIntensityd,
    SpatialPadd,
)


def pad_offsets(padded_shape, target_shape):
    """MONAI ``SpatialPadd`` 是**居中补齐**：每维前置 = (diff // 2)，后置 = diff - 前置。

    实测（monai 1.6.1）：5 -> 8 时 before=1/after=2；5 -> 7 时 before=1/after=1；
    5 -> 11 时 before=3/after=6。因此把 padding 后的 mask 还原回原网格时，
    **不能从下标 0 开始裁**，否则整体偏移 ``(diff//2)*spacing`` 毫米，
    质心与 mm 距离会带系统性误差。本函数返回每维的前置补零宽度。
    """
    return [max(0, int(a) - int(b)) // 2 for a, b in zip(padded_shape, target_shape)]


def unpad_to(mask, target_shape):
    """把（可能被 SpatialPadd 居中补齐的）mask 裁回 target_shape，返回新数组。

    兼容 3D (D,H,W) 与 4D (C,D,H,W)：只有末尾 len(target_shape) 维参与对齐。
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


class LoadCaseD(MapTransform):
    """读取 image / label，并按需生成前景指示图 fg（用于正负样本裁剪采样）。"""

    def __init__(self, keys, multi_label=True, with_label=True):
        super().__init__(keys, allow_missing_keys=True)
        self.multi_label = multi_label
        self.with_label = with_label

    def __call__(self, data):
        d = dict(data)
        img = np.load(d["image"])                       # (D,H,W)
        d["image"] = torch.from_numpy(np.ascontiguousarray(img[None]).astype(np.float32))

        if self.with_label and "label" in d and d["label"] is not None:
            lbl = np.load(d["label"])                   # (C,D,H,W) one-hot uint8
            lbl = torch.from_numpy(np.ascontiguousarray(lbl))
            if self.multi_label:
                d["label"] = lbl.float()                # (C,D,H,W) multi-hot
                # 前景 = 任一结构为 1；作为 crop 的采样依据
                d["fg"] = (lbl[1:].sum(dim=0, keepdim=True) > 0).to(torch.uint8)
            else:
                # 旧口径：argmax 单标签（会吞掉被包含的结构，仅作对照）
                d["label"] = lbl.argmax(dim=0, keepdim=True).to(torch.long)
                d["fg"] = (d["label"] > 0).to(torch.uint8)
        return d


def build_train_transforms(cfg):
    multi = bool(cfg.get("multi_label", True))
    keys = ["image", "label", "fg"]
    return Compose([
        LoadCaseD(keys=["image", "label"], multi_label=multi),
        SpatialPadd(keys=keys, spatial_size=cfg.patch_size),
        RandCropByPosNegLabeld(
            keys=keys, label_key="fg", spatial_size=cfg.patch_size,
            pos=cfg.pos_ratio, neg=cfg.neg_ratio, num_samples=cfg.get("num_samples", 4)),
        RandFlipd(keys=keys, spatial_axis=[1], prob=0.5),
        RandFlipd(keys=keys, spatial_axis=[2], prob=0.5),
        RandRotate90d(keys=keys, prob=0.5, max_k=3),
        RandScaleIntensityd(keys="image", factors=0.1, prob=0.3),
        RandShiftIntensityd(keys="image", offsets=0.1, prob=0.3),
    ])


def build_eval_transforms(cfg):
    """验证/推理：只补齐到 patch 尺寸，不做随机增强。"""
    multi = bool(cfg.get("multi_label", True))
    return Compose([
        LoadCaseD(keys=["image", "label"], multi_label=multi),
        SpatialPadd(keys=["image", "label", "fg"], spatial_size=cfg.patch_size),
    ])


def build_infer_transforms(cfg):
    """纯推理：没有 label。"""
    return Compose([
        LoadCaseD(keys=["image"], multi_label=True, with_label=False),
        SpatialPadd(keys=["image"], spatial_size=cfg.patch_size),
    ])
