# -*- coding: utf-8 -*-
"""训练/验证数据加载（对应 ``nnunetv2.training.dataloading``）。

两种样本来源：

    训练  每个病例切 ``num_samples_per_case`` 个 patch（默认 2），
          以 0.5 概率取"以随机前景体素为中心"的正样本（对应旧实现的 pos=1/neg=1）
    验证  整卷（居中补齐到 >= patch 后交给滑窗推理，与旧实现一致）

为什么不用 nnUNetv2 的 ``nnUNetDataLoader``：它是 IterableDataset + 逐 batch 组织，
且裁剪时不先补边（越界处 pad）。本项目验证/推理依赖"先居中补齐再滑窗"这一确定性行为
（否则边界的预测会变，质心也会动）。因此这里用 map-style Dataset：
``__len__ = 病例数 × 每例样本数``，行为可复现、Windows 下多进程也安全。
"""
import math

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..dataset.nnunet_dataset import NNUNetDataset
from ..utilities.geometry import pad_to_min_shape
from .data_augmentation import apply_train_augmentations


def _pad_to_min(arr, min_shape):
    """居中补齐到每维 >= min_shape（等同 MONAI SpatialPadd 语义）。"""
    return pad_to_min_shape(arr, min_shape)


def _crop_patch(volume, label, patch_size, center=None, rng=None):
    """从 volume/label 里裁 patch；center 为空则随机。越界自动夹到边界内。"""
    rng = rng or np.random.default_rng()
    starts = []
    for dim, ps in zip(volume.shape[1:], patch_size):
        if center is None:
            s = int(rng.integers(0, max(1, dim - ps + 1)))
        else:
            s = 0
        starts.append(s)
    if center is not None:
        starts = [int(min(max(0, c - ps // 2), max(0, dim - ps)))
                  for c, ps, dim in zip(center, patch_size, volume.shape[1:])]
    sl = tuple(slice(s, s + ps) for s, ps in zip(starts, patch_size))
    return volume[(slice(None),) + sl], label[(slice(None),) + sl]


class PTVTrainDataset(Dataset):
    """一个样本 = 一个 patch。``index // num_samples`` 决定用哪个病例。"""

    def __init__(self, dataset: NNUNetDataset, case_ids, patch_size,
                 num_samples_per_case: int = 2, pos_ratio: float = 1.0,
                 neg_ratio: float = 1.0, oversample_foreground_percent: float = 0.5,
                 augment: bool = True, seed: int = 0):
        self.dataset = dataset
        self.case_ids = list(case_ids)
        self.patch_size = tuple(int(x) for x in patch_size)
        self.num_samples_per_case = max(1, int(num_samples_per_case))
        self.oversample_foreground_percent = float(oversample_foreground_percent)
        self.augment = augment
        self.seed = int(seed)
        self.epoch = 0
        self._cache = {}

    def set_epoch(self, epoch: int) -> None:
        """由 trainer 在每个 epoch 开始时调用（等价于 ``DistributedSampler.set_epoch``）。

        为什么必须有：``__getitem__`` 的随机源是 ``(seed, epoch, idx)`` 的确定性哈希。
        2026-11-13 之前的版本只用了 ``(seed, idx)``，而 ``num_workers>0`` 且
        ``persistent_workers=True`` 时 dataset 对象在 worker 里**从头到尾只有一份**，
        于是每个 epoch 返回的 patch 与增强**逐字节相同** —— 1000 个 epoch 实际只见过
        ``115×2=230`` 个固定 patch，模型在 ep200 左右背下来，之后验证指标一路下滑
        （详见 docs/TRAINING_PLATEAU.md）。加上 epoch 后每轮都是新 crop + 新增强。
        """
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.case_ids) * self.num_samples_per_case

    def _case(self, cid):
        if cid not in self._cache:
            d = self.dataset[cid]
            data = np.asarray(d["data"], dtype=np.float32)          # (1,D,H,W)
            seg = np.asarray(d["seg"])
            if seg.ndim == 3:                                        # argmax 口径 -> one-hot
                k = int(seg.max()) + 1
                hot = np.zeros((k,) + seg.shape, dtype=np.uint8)
                for c in range(k):
                    hot[c] = (seg == c)
                seg = hot
            data = _pad_to_min(data, self.patch_size)
            seg = _pad_to_min(seg, self.patch_size)
            self._cache[cid] = (data, seg.astype(np.float32))
            if len(self._cache) > 8:                                 # 控制内存
                self._cache.pop(next(iter(self._cache)))
        return self._cache[cid]

    def __getitem__(self, idx):
        cid = self.case_ids[idx // self.num_samples_per_case]
        data, seg = self._case(cid)
        # 随机源 = (seed, epoch, idx)。epoch 由 set_epoch() 每轮更新，
        # 保证同一 idx 在不同 epoch 拿到不同 crop 与不同增强（见 set_epoch 的说明）。
        rng = np.random.default_rng(
            (self.seed * 1_000_003 + self.epoch * 7_919 + idx) % (2 ** 32))

        fg = seg[1:].sum(axis=0) > 0
        use_pos = False
        if fg.any():
            use_pos = rng.random() < self.oversample_foreground_percent
        center = None
        if use_pos:
            idxs = np.argwhere(fg)
            center = idxs[int(rng.integers(0, idxs.shape[0]))]
        d, s = _crop_patch(data, seg, self.patch_size, center=center, rng=rng)
        d = np.array(d, dtype=np.float32, copy=True)
        s = np.array(s, dtype=np.float32, copy=True)
        if self.augment:
            apply_train_augmentations(d, s, rng=rng)
        return {"data": torch.from_numpy(d), "target": torch.from_numpy(s)}


class PTVValDataset(Dataset):
    """一个样本 = 一整例（已居中补齐到 >= patch），供滑窗推理。"""

    def __init__(self, dataset: NNUNetDataset, case_ids, patch_size):
        self.dataset = dataset
        self.case_ids = list(case_ids)
        self.patch_size = tuple(int(x) for x in patch_size)

    def __len__(self):
        return len(self.case_ids)

    def __getitem__(self, i):
        cid = self.case_ids[i]
        d = self.dataset[cid]
        data = np.asarray(d["data"], dtype=np.float32)
        seg = np.asarray(d["seg"])
        if seg.ndim == 3:
            k = int(seg.max()) + 1
            hot = np.zeros((k,) + seg.shape, dtype=np.uint8)
            for c in range(k):
                hot[c] = (seg == c)
            seg = hot
        data = _pad_to_min(data, self.patch_size)
        seg = _pad_to_min(seg, self.patch_size)
        return {"data": torch.from_numpy(data),
                "target": torch.from_numpy(seg.astype(np.float32)),
                "case_id": cid,
                "source_shape": torch.from_numpy(np.asarray(d["source_shape"], dtype=np.int64))}


def get_train_dataloader(dataset, case_ids, patch_size, batch_size, num_samples_per_case=2,
                         num_workers=0, seed=0, augment=True) -> DataLoader:
    ds = PTVTrainDataset(dataset, case_ids, patch_size,
                         num_samples_per_case=num_samples_per_case,
                         augment=augment, seed=seed)
    # persistent_workers 必须为 False：worker 进程在 Windows 下是 spawn 出来的，
    # dataset 会被**序列化一份副本**。若持久化，副本里的 epoch 永远停在 0，
    # trainer 的 set_epoch() 改不到它，随机性又退化成"每轮同一批 patch"。
    # 关掉后每轮重新 spawn，改 epoch 才会生效；代价是本项目 IO 量级下可忽略。
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return DataLoader(ds, batch_size=int(batch_size), shuffle=True, generator=gen,
                      drop_last=len(ds) >= batch_size,
                      num_workers=int(num_workers), pin_memory=True,
                      persistent_workers=False)


def get_val_dataloader(dataset, case_ids, patch_size, num_workers=0) -> DataLoader:
    ds = PTVValDataset(dataset, case_ids, patch_size)
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=int(num_workers),
                      pin_memory=True)


def num_iterations_per_epoch(n_cases: int, num_samples_per_case: int, batch_size: int) -> int:
    return max(1, int(math.ceil(n_cases * num_samples_per_case / float(batch_size))))
