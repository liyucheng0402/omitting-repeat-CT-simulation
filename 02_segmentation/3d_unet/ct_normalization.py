# -*- coding: utf-8 -*-
"""
CTNormalization（nnU-Net 口径）—— 归一化单变量对照用。

为什么不需要重新预处理
----------------------
`*_img.npy` 里存的是 HU 经 clip[-1000,1000] 后线性映射到 [0,1] 的结果：
    v = (HU + 1000) / 2000
z-score 对仿射变换等变，所以「在 [0,1] 空间用映射后的统计量做 z-score」
与「在 HU 空间直接做 z-score」数学上完全等价：
    HU_thr = v_thr * 2000 - 1000
    mean_HU = mean_v * 2000 - 1000 ,  std_HU = std_v * 2000
因此只需在加载时把 [0,1] 体数据按 (p0.5, p99.5) 裁剪再 z-score，即可复现
CTNormalization，**不必重跑 220 例预处理**。

与官方的差异（写报告要交代）
    - 官方统计量是全局的（135 例、0.977 网格，见 dataset_fingerprint.json：
      mean −7.221 / std 184.10 / p0.5 −818 / p99.5 872）。本文件默认在**本项目 3mm
      网格、C1 训练集**上重算，避免把 0.977 的重采样平滑差异带进来。
    - 官方先 crop_to_nonzero 再统计；这里用「Body 通道 ∪ 任一结构」作为统计掩膜，
      等效于只统计患者体内部，不做几何裁剪（裁剪不影响 z-score 的均值/方差）。
    - 官方 CTNormalization 末尾再 clip 到 [-9, 9]（防止极端值）。本文件同样处理。
"""
import json
import os

import numpy as np
import torch
from monai.transforms import MapTransform


def compute_stats(split_csv, dataset_dir, out_json, train_only=True, verbose=True):
    """在训练集上统计前景强度属性，写成 nnU-Net fingerprint 同构的 json。

    返回 dict: {mean, std, percentile_00_5, percentile_99_5, n_cases, n_voxels}
    单位：归一化后的 [0,1] 空间。
    """
    import csv as _csv

    cases = []
    with open(split_csv, "r", encoding="utf-8-sig") as f:
        for r in _csv.DictReader(f):
            if train_only and r["split"] != "train":
                continue
            cases.append(r["case_id"])

    # 单遍累积（体素量大，避免把所有体素堆进内存）
    n = 0
    s1 = 0.0
    s2 = 0.0
    hist_bins = 20000          # [0,1] 上 5e-5 一格，精度足够
    hist = np.zeros(hist_bins, dtype=np.int64)

    for i, cid in enumerate(cases):
        ip = os.path.join(dataset_dir, "%s_img.npy" % cid)
        lp = os.path.join(dataset_dir, "%s_lbl.npy" % cid)
        img = np.load(ip, mmap_mode="r")
        lbl = np.load(lp, mmap_mode="r")
        mask = np.asarray(lbl[1:]).any(axis=0)
        v = np.asarray(img)[mask].astype(np.float64)
        if v.size == 0:
            continue
        n += v.size
        s1 += v.sum()
        s2 += (v * v).sum()
        h, _ = np.histogram(v, bins=hist_bins, range=(0.0, 1.0))
        hist += h
        if verbose and (i + 1) % 30 == 0:
            print("  [stats] %d/%d" % (i + 1, len(cases)), flush=True)

    mean = s1 / n
    std = float(np.sqrt(max(s2 / n - mean * mean, 1e-12)))

    # 分位数用累积直方图近似（体素太多，精排会吃光内存）
    cum = np.cumsum(hist)
    total = cum[-1]

    def pct(q):
        idx = int(np.searchsorted(cum, q * total))
        return min(idx / hist_bins, 1.0)

    info = dict(
        mean=float(mean), std=float(std),
        percentile_00_5=float(pct(0.005)), percentile_99_5=float(pct(0.995)),
        n_cases=len(cases), n_voxels=int(n),
        space="normalized_0_1", source=os.path.basename(split_csv),
        note="v = (HU + 1000) / 2000; HU = v*2000 - 1000",
    )
    info["hu_equivalent"] = dict(
        mean=info["mean"] * 2000 - 1000,
        std=info["std"] * 2000,
        percentile_00_5=info["percentile_00_5"] * 2000 - 1000,
        percentile_99_5=info["percentile_99_5"] * 2000 - 1000,
    )
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
    if verbose:
        print("[stats] n=%d voxels, mean=%.5f std=%.5f p0.5=%.5f p99.5=%.5f"
              % (n, info["mean"], info["std"],
                 info["percentile_00_5"], info["percentile_99_5"]))
        print("[stats] 折算回 HU: mean=%.1f std=%.1f p0.5=%.1f p99.5=%.1f"
              % (info["hu_equivalent"]["mean"], info["hu_equivalent"]["std"],
                 info["hu_equivalent"]["percentile_00_5"],
                 info["hu_equivalent"]["percentile_99_5"]))
    return info


class CTNormD(MapTransform):
    """nnU-Net CTNormalization：clip(p0.5, p99.5) -> (x-mean)/std -> clip(-9,9)。

    输入 image 已是 (1,D,H,W) float32 的 [0,1] 数据，原地返回同形状张量。
    放在 LoadCaseD 之后、SpatialPadd/裁剪之前（与 nnU-Net 对整卷归一化一致）。
    """

    def __init__(self, keys, stats, clip_to=9.0, tag=""):
        super().__init__(keys, allow_missing_keys=True)
        self.lo = float(stats["percentile_00_5"])
        self.hi = float(stats["percentile_99_5"])
        self.mean = float(stats["mean"])
        self.std = max(float(stats["std"]), 1e-8)
        self.clip_to = float(clip_to)
        self.tag = tag

    def __call__(self, data):
        d = dict(data)
        for k in self.key_iterator(d):
            x = d[k]
            if not torch.is_tensor(x):
                x = torch.as_tensor(x)
            x = x.float()
            x = torch.clamp(x, self.lo, self.hi)
            x = (x - self.mean) / self.std
            d[k] = torch.clamp(x, -self.clip_to, self.clip_to)
        return d


def load_stats(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
