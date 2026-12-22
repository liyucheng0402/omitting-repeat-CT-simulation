# -*- coding: utf-8 -*-
"""滑窗推理（对应 ``nnunetv2.inference.sliding_window_prediction``）。

聚合口径固定为 **overlap=0.25 + constant 加权**，也就是 MONAI
``sliding_window_inference`` 的默认参数 —— 旧 ``predict.py`` 正是这样调的
（它没有显式传 overlap / mode）。这一点很关键：换聚合方式会改变窗口边界处的
概率，进而改变 PTV 的体素质心，而质心正是本研究的主指标。

**本文件只负责"滑窗"这一件事。** 翻转枚举、逆翻转、TTA 概率平均统一走仓库根
``iso_tta.py``（与 ``3D_unet`` / ``Swin_UNETR`` 共用同一份实现）——此前这里是
第三份独立实现，且默认只翻 D/H 四路，与另两套的 8 路对不上，三模型并列比较时
口径会悄悄分叉。
"""
import os
import sys
from typing import List, Sequence, Tuple

import torch
from monai.inferers import sliding_window_inference

# ---- 共用 TTA 实现：prediction_iso/iso_tta.py ---------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))                    # nnunetv2_ptv/inference
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))      # prediction_iso
if os.path.isfile(os.path.join(_REPO, "iso_tta.py")) and _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from iso_tta import (MODE_LEGACY, MODE_MIRROR, describe, flip_spatial,  # noqa: E402,F401
                     legacy_flip_sets, mirror_flip_sets, predict_volume, resolve_flip_sets)


def mirror_axes_combinations(axes: Sequence[int]) -> List[Tuple[int, ...]]:
    """兼容别名：轴的**全部组合**（只返回轴，不带名字）。

    这是 nnUNetv2 ``inference_allowed_mirroring_axes`` 的语义：2^n 个，第一个是恒等。
    本项目训练增强只翻过 D/H，所以默认 ``axes=(0, 1)`` → 4 种。
    """
    return [combo for _name, combo in mirror_flip_sets(axes)]


def legacy_tta_augmentations(max_flips: int = 8) -> List[Tuple[str, Tuple[int, ...]]]:
    """兼容别名：旧 ``predict.py`` 的翻转顺序（恒等 → 单轴 → 双轴 → 三轴，含 W 轴）。

    注意 N=4 拿到的是「恒等 + 三个单轴（含 W）」；「D/H 的全部组合」是
    ``mirror_axes_combinations((0, 1))``，两者**不是同一组**，别混用。
    """
    return legacy_flip_sets(max_flips)


def predict_sliding_window_return_logits(network, data: torch.Tensor,
                                         patch_size: Sequence[int],
                                         sw_batch_size: int = 2,
                                         overlap: float = 0.25,
                                         mode: str = "constant",
                                         sigma_scale: float = 0.125,
                                         device=None) -> torch.Tensor:
    """对一个已补齐的 (1,1,D,H,W) 张量做滑窗，返回 (1,K,D,H,W) 的聚合 logits。"""
    dev = device or next(network.parameters()).device
    network.eval()
    with torch.no_grad():
        out = sliding_window_inference(
            data.to(dev), tuple(int(x) for x in patch_size), int(sw_batch_size), network,
            overlap=float(overlap), mode=mode, sigma_scale=float(sigma_scale),
            padding_mode="constant", cval=0.0)
    return out


def predict_with_mirroring(network, data: torch.Tensor, patch_size: Sequence[int],
                           sw_batch_size: int, overlap: float, mode: str,
                           augmentation_axes: Sequence[Tuple[int, ...]], device=None):
    """镜像 TTA：逐种翻转推理 -> 概率平均。返回 ``(mean_prob (1,K,D,H,W), n_flips)``。

    实现委托给 ``iso_tta.predict_volume``（这里只把「轴组合列表」翻译成翻转集）。
    返回的是**概率**（逐通道 sigmoid 后），与旧 predict.py 的 TTA 口径一致：
    先 sigmoid 再平均，而不是平均 logits。
    """
    combos = [tuple(int(a) for a in ax) for ax in (list(augmentation_axes) or [()])]
    sets = [("identity" if not ax else "flip" + "_".join(str(a) for a in ax), ax) for ax in combos]
    out = predict_volume(
        network, data, patch_size=patch_size, sw_batch=sw_batch_size,
        multi_label=True, flip_sets=sets, overlap=overlap, blend_mode=mode, device=device)
    return torch.from_numpy(out["prob"][None]), len(sets)
