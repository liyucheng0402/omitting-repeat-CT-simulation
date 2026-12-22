# -*- coding: utf-8 -*-
"""
TTA（测试时增强）推理的**唯一实现**，供三套代码共用：

    prediction_iso/3D_unet        MONAI 3D UNet   patch 128³  (multi-label sigmoid)
    prediction_iso/Swin_UNETR     MONAI SwinUNETR patch 96³   (multi-label sigmoid)
    prediction_iso/nnunetv2       nnUNetv2 风格    patch 128³  (sigmoid 逐通道)

为什么抽成一份
--------------
原先这三套各写一份：``3D_unet/predict.py`` 与 ``Swin_UNETR/predict.py`` 是近乎
逐字复制的两份，``nnunetv2_ptv/inference/sliding_window.py`` 是第三份，且口径已经
漂移过——前两者默认 8 路（含 W 轴），后者默认只翻 D/H 共 4 路。论文里三个模型并列
比较时，"TTA 开没开、开了几条路"必须是同一件事，否则表里的差值说不清是模型差异
还是增强差异。所以这里做成单一源，三边都 import 它。

设计约束（改动前请先读完）
--------------------------
1. **只用翻转，不用旋转/缩放。** 翻转是自逆的（再翻一次精确还原），不引入任何
   重采样误差；PTV 质心是本研究的主指标，插值误差会直接算进 d_pred_gt。
2. **概率域平均，不平均 logits。** 与旧 ``predict.py`` 的产物逐值可比（旧实现是
   ``sigmoid(logits)`` 之后 ``stack.mean(0)``）。改成 logits 平均会让历史结果对不上。
3. **pad / unpad 由调用方负责。** 本模块的输入输出**形状一致**，不猜任何几何约定
   （SpatialPadd 是居中补齐、nnUNet 是 pad_to_min_shape，两者规则不同，混在一起必错）。
4. **滑窗聚合方式由调用方注入**（``infer_fn``）。MONAI 直调 ``sliding_window_inference``
   与 nnUNet 的 overlap/mode 都会改变窗口边界概率、进而改变质心，不能在公共层
   "顺手统一"。

用法
----
    from iso_tta import predict_volume

    out = predict_volume(
        model, image, patch_size=cfg.patch_size, sw_batch=int(cfg.val_sw_batch),
        multi_label=True, tta_flips=int(cfg.get("tta_flips", 0)), device=device)
    out["prob"]        # (C,D,H,W) float32  各结构概率（TTA 已平均）
    out["ptv"]         # (D,H,W) uint8      PTV 二值 mask（TTA 为多数投票）
    out["ptv_vote"]    # (D,H,W) float32    每个体素被判为 PTV 的比例（质心置信度）
    out["tta_flips"]   # int                实际用的翻转次数；0 = 未开 TTA
    out["flip_names"]  # List[str]          便于日志/复现

自测：
    python iso_tta.py --selftest
"""
import argparse
import itertools
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# TTA 口径
MODE_LEGACY = "legacy"   # 旧 predict.py 的顺序：恒等 → 单轴 → 双轴 → 三轴（含 W），最多 8
MODE_MIRROR = "mirror"   # nnUNet 语义：给定轴的**全部组合**，2^n 个

# PTV 二值化口径：
#   prob = 概率平均后取阈值（默认，nnUNet 官方 / MONAI 的 TTA 惯例，各 ROI 同一规则）
#   vote = 各次翻转二值 mask 的多数投票（旧 predict.py 的自创口径，仅作复现/对照）
PTV_FROM_PROB = "prob"
PTV_FROM_VOTE = "vote"

FlipSet = Tuple[str, Tuple[int, ...]]


# ---------------------------------------------------------------- 翻转集合
def legacy_flip_sets(max_flips: int = 8) -> List[FlipSet]:
    """旧 ``predict.py:_tta_augmentations()[:N]`` 的原样复刻。

    顺序：identity → flip0 / flip1 / flip2（单轴）→ flip0_1 / flip0_2 / flip1_2
    → flip0_1_2，共 8 种。``max_flips`` 截断时**取前 N 个**，所以 N=4 拿到的是
    「恒等 + 三个单轴翻转」，其中 flip2 是 W 轴——与「D/H 的全部组合」不是同一组。

    注意：``mirror_flip_sets((0,1,2))`` 生成的顺序与本函数 8 路**逐项相同**
    （都是 itertools.combinations 按长度递增枚举），因此「legacy 8 路」与
    「mirror 三轴」在数值上等价，可以放心混用。
    """
    augs: List[FlipSet] = [("identity", ())]
    axes = [0, 1, 2]
    for a in axes:
        augs.append(("flip%d" % a, (a,)))
    for i in range(len(axes)):
        for j in range(i + 1, len(axes)):
            augs.append(("flip%d_%d" % (axes[i], axes[j]), (axes[i], axes[j])))
    augs.append(("flip0_1_2", (0, 1, 2)))
    n = max(1, int(min(int(max_flips), len(augs))))
    return augs[:n]


def mirror_flip_sets(axes: Sequence[int] = (0, 1)) -> List[FlipSet]:
    """nnUNet ``inference_allowed_mirroring_axes`` 语义：轴的**全部组合**。

    ``axes=(0,1)`` → 4 种；``axes=(0,1,2)`` → 8 种（顺序与 ``legacy_flip_sets(8)``
    完全一致）。空 axes → 只有恒等。
    """
    axes = [int(a) for a in axes]
    out: List[FlipSet] = [("identity", ())]
    for k in range(1, len(axes) + 1):
        for combo in itertools.combinations(axes, k):
            out.append(("flip" + "_".join(str(x) for x in combo), combo))
    return out


def resolve_flip_sets(tta_flips: int = 0, tta_axes: Sequence[int] = (0, 1, 2),
                      mode: str = MODE_LEGACY) -> List[FlipSet]:
    """把配置项翻译成具体的翻转列表。``tta_flips <= 0`` 恒返回 ``[identity]``。"""
    tta_flips = int(tta_flips or 0)
    if tta_flips <= 0:
        return [("identity", ())]
    if mode == MODE_MIRROR:
        sets = mirror_flip_sets(tta_axes)
    elif mode == MODE_LEGACY:
        sets = legacy_flip_sets(tta_flips)
    else:
        raise ValueError("未知 tta_mode=%r（可选 %r / %r）" % (mode, MODE_LEGACY, MODE_MIRROR))
    # 至少要包含恒等，否则 TTA 与单次推理没有可比性
    return sets if len(sets) > 1 else [("identity", ())]


# ---------------------------------------------------------------- 翻转算子
def flip_spatial(x, spatial_axes: Sequence[int]):
    """对张量/数组**末尾三维**（D,H,W）做翻转。

    ``spatial_axes`` 用 0/1/2 表示 D/H/W，不关心前面有没有 batch/channel 维
    （偏移量自动取 ``ndim - 3``）。翻转自逆，所以还原就是「再调一次同样的轴」。
    """
    if not spatial_axes:
        return x
    offset = x.ndim - 3
    dims = tuple(offset + int(a) for a in spatial_axes)
    if isinstance(x, np.ndarray):
        return np.flip(x, axis=dims)
    return torch.flip(x, dims=dims)


def _to_5d(image, device) -> torch.Tensor:
    """把 (D,H,W) / (C,D,H,W) / (1,C,D,H,W) 统一成 (1,C,D,H,W) 的 torch 张量。"""
    if isinstance(image, np.ndarray):
        t = torch.from_numpy(np.ascontiguousarray(image))
    else:
        t = image
    if not torch.is_tensor(t):
        raise TypeError("image 必须是 torch.Tensor 或 np.ndarray，收到 %r" % type(image))
    if t.ndim == 3:
        t = t[None, None]
    elif t.ndim == 4:
        t = t[None]
    elif t.ndim != 5:
        raise ValueError("image 维度应为 3/4/5，收到 %d 维" % t.ndim)
    if not torch.is_floating_point(t):
        t = t.float()
    return t if device is None else t.to(device)


def _unbatch(logits) -> torch.Tensor:
    """infer_fn 返回 (1,K,D,H,W) 或 (K,D,H,W)，统一取成 (K,D,H,W)。"""
    if not torch.is_tensor(logits):
        logits = torch.as_tensor(logits)
    return logits[0] if logits.ndim == 5 else logits


# ---------------------------------------------------------------- 主入口
def predict_volume(model=None, image=None, patch_size: Optional[Sequence[int]] = None,
                   sw_batch: int = 1, *,
                   multi_label: bool = True,
                   tta_flips: int = 0,
                   tta_axes: Sequence[int] = (0, 1, 2),
                   tta_mode: str = MODE_LEGACY,
                   ptv_channel: int = 1,
                   ptv_from: str = PTV_FROM_PROB,
                   overlap: float = 0.25,
                   blend_mode: str = "constant",
                   sigma_scale: float = 0.125,
                   device=None,
                   infer_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                   flip_sets: Optional[Sequence[FlipSet]] = None,
                   ) -> Dict[str, object]:
    """对一个**已补齐到 patch 尺寸**的体数据做（可带 TTA 的）滑窗推理。

    Parameters
    ----------
    model
        ``torch.nn.Module``。给了 ``infer_fn`` 时可省略（nnUNet 侧自带滑窗函数）。
    image
        (D,H,W) / (C,D,H,W) / (1,C,D,H,W)，torch 或 numpy。**必须是已 pad 的形状**，
        本函数不做任何补齐/裁剪，输出与输入同形状。
    patch_size, sw_batch, overlap, blend_mode, sigma_scale
        仅在 ``infer_fn is None`` 时用于调用 MONAI ``sliding_window_inference``。
    multi_label
        True：逐通道 sigmoid（本研究口径）。False：softmax + argmax（旧单标签口径）。
    tta_flips
        0 = 不开；>0 = 开启。legacy 模式下表示「取前 N 种翻转」，上限 8。
    tta_axes, tta_mode
        ``MODE_MIRROR`` 时用 ``tta_axes`` 枚举全部组合；``MODE_LEGACY`` 忽略 tta_axes。
    ptv_channel
        PTV 在输出通道里的下标（本项目固定 1）。
    ptv_from
        PTV 二值化口径。``"prob"``（默认）概率平均后取阈值，与其余 ROI 同规则；
        ``"vote"`` 各次二值 mask 多数投票（旧 predict.py 口径，仅复现/对照用）。
    infer_fn
        ``f(x_5d) -> logits``。用于注入调用方自己的滑窗实现（nnUNet 的 overlap/mode
        是写死在它自己那边的，不能在这里重新发明）。
    flip_sets
        直接把「要跑哪几种翻转」摆出来，优先于 ``tta_flips`` / ``tta_axes`` / ``tta_mode``。
        给那些已经把翻转列表算好的旧接口（如 ``predict_with_mirroring``）留的兼容口。

    Returns
    -------
    dict
        ``prob``       (C,D,H,W) float32  概率（TTA 各次平均）
        ``ptv``        (D,H,W) uint8      PTV 二值 mask（默认 = prob 阈值，见 ptv_from）
        ``ptv_vote``   (D,H,W) float32    每体素被判为 PTV 的比例 ∈ [0,1]（置信度）
        ``pred``       (D,H,W) uint8      argmax 类别图（仅可视化）
        ``tta_flips``  int                实际翻转次数；0 = 未开
        ``flip_names`` list[str]          本次用到的翻转名
    """
    if image is None:
        raise ValueError("必须提供 image")
    if device is None:
        device = next(model.parameters()).device if model is not None else torch.device("cpu")

    x0 = _to_5d(image, device)
    if infer_fn is None:
        if model is None or patch_size is None:
            raise ValueError("未提供 infer_fn 时必须同时给 model 和 patch_size")
        from monai.inferers import sliding_window_inference

        def infer_fn(x):                       # noqa: F811  局部闭包，覆盖入参
            return sliding_window_inference(
                x, tuple(int(v) for v in patch_size), int(sw_batch), model,
                overlap=float(overlap), mode=blend_mode,
                sigma_scale=float(sigma_scale), padding_mode="constant", cval=0.0)

    sets = _resolve(sets_arg=flip_sets, tta_flips=tta_flips, tta_axes=tta_axes, mode=tta_mode)
    use_tta = len(sets) > 1

    probs: List[np.ndarray] = []
    bins: List[np.ndarray] = []
    model_was_training = None
    if model is not None and hasattr(model, "training"):
        model_was_training = model.training
        model.eval()

    try:
        with torch.no_grad():
            for name, axes in sets:
                x = flip_spatial(x0, axes)
                logits = _unbatch(infer_fn(x))
                p = torch.sigmoid(logits) if multi_label else torch.softmax(logits, dim=0)
                # 逆翻转回原坐标系（翻转自逆，再翻同样的轴即可）
                p_np = flip_spatial(p.detach().cpu(), axes).numpy().astype(np.float32)
                probs.append(p_np)
                if multi_label and p_np.shape[0] > ptv_channel:
                    bins.append(p_np[ptv_channel] > 0.5)
    finally:
        if model_was_training is not None:
            model.train(model_was_training)

    if len(probs) == 1:
        prob = probs[0]
    else:
        prob = np.stack(probs, axis=0).mean(axis=0, dtype=np.float32)

    # PTV 二值化。默认走「概率平均后取阈值」，与其余 ROI 完全同一条规则，也与
    # nnUNet 官方 / MONAI 的 TTA 惯例一致（先平均概率，再决策）。
    # 旧 predict.py 用的是「各次二值 mask 多数投票」，两者在边界体素上不同：
    # 若 evaluate 用投票、centroid 用概率阈值，同一例就会有两个 PTV mask，
    # Dice 与质心对不上账 —— 所以默认统一成 prob。
    if multi_label:
        if bins:      # 只有收集到各次二值结果才谈得上投票比例
            vote = np.stack(bins, axis=0).mean(axis=0, dtype=np.float32)
        else:
            vote = (prob[ptv_channel] > 0.5).astype(np.float32)
        if ptv_from == PTV_FROM_VOTE:
            ptv = vote > 0.5
        elif ptv_from == PTV_FROM_PROB:
            ptv = prob[ptv_channel] > 0.5
        else:
            raise ValueError("ptv_from 只接受 %r / %r，收到 %r"
                             % (PTV_FROM_PROB, PTV_FROM_VOTE, ptv_from))
    else:
        am = np.argmax(prob, axis=0)
        ptv = am == ptv_channel
        vote = ptv.astype(np.float32)

    return {
        "prob": prob.astype(np.float32),
        "ptv": ptv.astype(np.uint8),
        "ptv_vote": vote.astype(np.float32),
        "pred": np.argmax(prob, axis=0).astype(np.uint8),
        "tta_flips": len(sets) if use_tta else 0,
        "flip_names": [n for n, _ in sets] if use_tta else [],
    }


def _resolve(sets_arg=None, tta_flips: int = 0, tta_axes: Sequence[int] = (0, 1, 2),
             mode: str = MODE_LEGACY) -> List[FlipSet]:
    """``flip_sets`` 优先；否则按 mode 翻译 ``tta_flips``。"""
    if sets_arg is not None:
        out: List[FlipSet] = []
        for name, ax in sets_arg:
            ax = tuple(int(a) for a in ax)
            out.append((str(name) if name else
                        ("identity" if not ax else "flip" + "_".join(str(a) for a in ax)), ax))
        return out or [("identity", ())]
    return resolve_flip_sets(tta_flips, tta_axes, mode)


def describe(sets: Sequence[FlipSet]) -> str:
    """日志用的简短描述，例如 ``8 flips [identity,flip0,...]``。"""
    return "%d flips [%s]" % (len(sets), ",".join(n for n, _ in sets))


# ---------------------------------------------------------------- 自测
class _IdentityNet(torch.nn.Module):
    """把单通道输入复制到 K 个输出通道的恒等网络，用于验证 TTA 不改变结果。"""

    def __init__(self, out_channels=3):
        super().__init__()
        self.out_channels = out_channels
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x.expand(-1, self.out_channels, -1, -1, -1) + self.dummy


def _selftest():
    torch.manual_seed(0)
    net = _IdentityNet(3).eval()
    img = torch.rand(1, 1, 12, 14, 10)
    patch = (12, 14, 10)                      # = 全图，滑窗只切一块，快

    ok = True

    # 1) 翻转自逆
    for axes in [(), (0,), (2,), (0, 1), (0, 1, 2)]:
        a = flip_spatial(img, axes)
        b = flip_spatial(a, axes)
        same = torch.equal(b, img)
        ok &= same
        print("  [%s] 翻转自逆 axes=%s : %s" % ("OK" if same else "FAIL", axes, same))

    # 2) 翻转列表口径
    legacy8 = legacy_flip_sets(8)
    mirror3 = mirror_flip_sets((0, 1, 2))
    same = [n for n, _ in legacy8] == [n for n, _ in mirror3]
    ok &= same
    print("  [%s] legacy 8 路 == mirror(0,1,2) 顺序 : %s"
          % ("OK" if same else "FAIL", [n for n, _ in legacy8]))
    print("       legacy(4) = %s（含 W 轴，与 D/H 全组合不同）"
          % [n for n, _ in legacy_flip_sets(4)])
    print("       mirror(0,1) = %s" % [n for n, _ in mirror_flip_sets((0, 1))])

    # 3) 恒等网络下：开 TTA 与不开 TTA 的概率必须一致（翻转不改变"概率=输入"的映射）
    base = predict_volume(net, img, patch, 1, multi_label=True, tta_flips=0)
    for flips in (4, 8):
        tta = predict_volume(net, img, patch, 1, multi_label=True, tta_flips=flips)
        diff = float(np.abs(tta["prob"] - base["prob"]).max())
        same = diff < 1e-6
        ok &= same
        print("  [%s] 恒等网络 flips=%d 与单次一致 max|Δ|=%.2e（tta_flips=%d, names=%d）"
              % ("OK" if same else "FAIL", flips, diff, tta["tta_flips"],
                 len(tta["flip_names"])))

    # 4) 输出契约
    need = {"prob", "ptv", "ptv_vote", "pred", "tta_flips", "flip_names"}
    same = need <= set(base) and base["prob"].shape == (3, 12, 14, 10)
    ok &= same
    print("  [%s] 输出键/形状 : prob=%s ptv=%s"
          % ("OK" if same else "FAIL", base["prob"].shape, base["ptv"].shape))

    # 5) PTV 与各 ROI 同规则（prob 阈值），且 vote 是「比例」而非二值
    tta8 = predict_volume(net, img, patch, 1, multi_label=True, tta_flips=8)
    same = np.array_equal(tta8["ptv"].astype(bool), tta8["prob"][1] > 0.5)
    ok &= same
    print("  [%s] ptv == prob[1]>0.5（与其余 ROI 同规则）: %s"
          % ("OK" if same else "FAIL", same))
    v = tta8["ptv_vote"]
    same = bool(v.min() >= 0.0 and v.max() <= 1.0)
    ok &= same
    print("  [%s] ptv_vote ∈ [0,1]（比例，非二值）: [%.2f, %.2f]"
          % ("OK" if same else "FAIL", v.min(), v.max()))

    # 6) ptv_from="vote" 仍可复现旧口径
    tv = predict_volume(net, img, patch, 1, multi_label=True, tta_flips=8,
                        ptv_from=PTV_FROM_VOTE)
    print("  [OK] ptv_from='vote' 可用（多数投票），与 prob 口径差异体素=%d"
          % int((tv["ptv"] != tta8["ptv"]).sum()))

    print("\n自测%s" % ("通过" if ok else "**失败**"))
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="iso_tta 自测")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(_selftest())
    ap.print_help()
