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


class RandCropCenteredOnPtvd(MapTransform):
    """以 PTV 质心为中心的大 patch 裁剪（供决策感知/质心损失训练使用）。

    目的：保证 PTV 完整落在 patch 内（不贴边），使质心损失能在完整 PTV 上计算，
    避免随机裁剪截断 PTV 导致的"有偏质心目标"问题。

    实现：取 label 的 PTV 通道（通道 1）算体素质心，以质心为中心裁出 patch_size，
    中心点加随机抖动（增强多样性，但抖动幅度受限于 PTV 必须仍完整落在 patch 内，
    默认 max_jitter = (patch_size - pvt_extent)/2 的保守值，由运行时估算）。
    """

    def __init__(self, keys, label_key="label", spatial_size=None, ptv_channel=1,
                 max_jitter=8, num_samples=1, allow_missing_keys=False):
        super().__init__(keys, allow_missing_keys=allow_missing_keys)
        self.label_key = label_key
        self.spatial_size = tuple(spatial_size)
        self.ptv_channel = ptv_channel
        self.max_jitter = max_jitter
        self.num_samples = num_samples

    def __call__(self, data):
        d = dict(data)
        lbl = d[self.label_key]          # (C,D,H,W)
        ptv = lbl[self.ptv_channel]      # (D,H,W)

        # PTV 质心（体素坐标）
        nz = torch.nonzero(ptv > 0.5)
        if len(nz) == 0:
            # 无 PTV（理论上不应发生，require_ptv 已过滤），退回中心裁剪
            center = torch.tensor([s // 2 for s in ptv.shape], dtype=torch.long)
        else:
            center = nz.float().mean(dim=0).long()

        # 对每个 key 做以 center 为中心、带抖动的裁剪
        results = {k: [] for k in self.keys}
        for _ in range(self.num_samples):
            jitter = torch.randint(-self.max_jitter, self.max_jitter + 1, (3,))
            c = center + jitter
            # 裁剪起点（clip 到有效范围）
            starts = []
            for i, (s, ps) in enumerate(zip(ptv.shape, self.spatial_size)):
                s0 = int(c[i].item()) - ps // 2
                s0 = max(0, min(s0, s - ps))
                starts.append(s0)

            # 先 pad 再裁（保证边界不越界）
            pad_needed = []
            for i, (s, ps, s0) in enumerate(zip(ptv.shape, self.spatial_size, starts)):
                lo = max(0, -s0)
                hi = max(0, s0 + ps - s)
                pad_needed.append((lo, hi))

            for k in self.keys:
                arr = d[k]
                # pad
                if any(lo > 0 or hi > 0 for lo, hi in pad_needed):
                    pad = [0, 0] * (arr.dim() - 3)  # 通道维不 pad
                    for lo, hi in pad_needed:
                        pad = pad + [lo, hi]
                    arr = torch.nn.functional.pad(arr, pad, mode="constant", value=0)
                # crop
                slices = tuple(slice(s0, s0 + ps) for s0, ps in zip(starts, self.spatial_size))
                # 保留通道维：对 (C,D,H,W) 用 [:, dz, dy, dx]，对 (D,H,W) 用 [dz,dy,dx]
                if arr.dim() == 4:
                    crop_slices = (slice(None),) + slices
                elif arr.dim() == 3:
                    crop_slices = slices
                else:
                    raise ValueError(f"不支持 {arr.dim()}D 张量")
                results[k].append(arr[crop_slices])

        for k in self.keys:
            d[k] = results[k][0] if self.num_samples == 1 else torch.stack(results[k], dim=0)
        return d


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


def _norm_steps(cfg, keys=("image",)):
    """归一化口径。

    默认 ``window``：保持历史行为（预处理阶段已 clip→[0,1]，加载后不再动）。
    ``ct``：加载后补一遍 nnU-Net 的 CTNormalization（clip 分位 → z-score → clip±9），
    用于「归一化口径」单变量对照。统计量由 ``norm_stats_path`` 指定。
    """
    scheme = str(cfg.get("norm_scheme", "window")).strip().lower()
    if scheme in ("ct", "ctnorm", "ct_normalization"):
        from ct_normalization import CTNormD, load_stats
        stats = cfg.get("norm_stats") or load_stats(cfg.norm_stats_path)
        return [CTNormD(keys=list(keys), stats=stats)]
    if scheme not in ("window", "", "none"):
        raise ValueError("未知 norm_scheme: %r（可选 window / ct）" % scheme)
    return []


def build_train_transforms(cfg):
    multi = bool(cfg.get("multi_label", True))
    keys = ["image", "label", "fg"]
    common = [
        LoadCaseD(keys=["image", "label"], multi_label=multi),
        *_norm_steps(cfg),
        RandRotate90d(keys=keys, prob=0.5, max_k=3, spatial_axes=(1, 2)),
        SpatialPadd(keys=keys, spatial_size=cfg.patch_size),
    ]
    tail = [
        RandFlipd(keys=keys, spatial_axis=[1], prob=0.5),
        RandFlipd(keys=keys, spatial_axis=[2], prob=0.5),
        RandScaleIntensityd(keys="image", factors=0.1, prob=0.3),
        RandShiftIntensityd(keys="image", offsets=0.1, prob=0.3),
    ]
    # 决策感知训练（质心损失启用）时，用「以 PTV 质心为中心」的大 patch 裁剪，
    # 保证 PTV 完整落在 patch 内，质心项才有正确的全局目标。
    use_centroid_crop = (float(cfg.get("centroid_lambda", 0.0)) > 0
                         or float(cfg.get("centroid_mu", 0.0)) > 0)
    if use_centroid_crop:
        crop = [RandCropCenteredOnPtvd(
            keys=keys, label_key="label", spatial_size=cfg.patch_size,
            ptv_channel=1, max_jitter=cfg.get("centroid_crop_jitter", 8),
            num_samples=cfg.get("num_samples", 1))]
    else:
        crop = [RandCropByPosNegLabeld(
            keys=keys, label_key="fg", spatial_size=cfg.patch_size,
            pos=cfg.pos_ratio, neg=cfg.neg_ratio, num_samples=cfg.get("num_samples", 4))]
    return Compose(common + crop + tail)


def build_eval_transforms(cfg):
    """验证/推理：只补齐到 patch 尺寸，不做随机增强。"""
    multi = bool(cfg.get("multi_label", True))
    return Compose([
        LoadCaseD(keys=["image", "label"], multi_label=multi),
        *_norm_steps(cfg),
        SpatialPadd(keys=["image", "label", "fg"], spatial_size=cfg.patch_size),
    ])


def build_infer_transforms(cfg):
    """纯推理：没有 label。"""
    return Compose([
        LoadCaseD(keys=["image"], multi_label=True, with_label=False),
        *_norm_steps(cfg),
        SpatialPadd(keys=["image"], spatial_size=cfg.patch_size),
    ])
