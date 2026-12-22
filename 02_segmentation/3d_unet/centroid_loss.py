# -*- coding: utf-8 -*-
"""
centroid_loss.py
================================================================================
可微质心损失（几何决策感知分割的核心组件）
================================================================================

对应路线图 3.2 节的方法学创新：把可微质心写进损失函数，让网络在优化 Dice/CE
的同时，直接最小化"预测 PTV 质心"与"金标准 PTV 质心"的距离。

数学（见文档 3.2.1）：
    设体素 i 属于 PTV 的预测概率为 p_i，体素物理坐标为 x_i，则
        Ĉ_pred = Σ_i p_i · x_i  /  Σ_i p_i          （预测质心）
        C_gt   = Σ_i y_i · x_i  /  Σ_i y_i          （金标准质心，y_i∈{0,1}）
        L_cent = ‖Ĉ_pred − C_gt‖²                    （质心距离平方，处处可微）
        L_vol  = |V̂ − V|                              （体积正则，抑制塌缩退化解）
        L_total = L_dice_ce + λ · L_cent + μ · L_vol

坐标系简化（关键）：
    训练时 patch 为 128^3 各向同性（target_spacing=[3,3,3]），数据增强仅含
    90° 整数倍旋转与坐标轴翻转（等距变换，不改变欧氏距离与质心相对偏移）。
    因此"patch 体素网格上的质心误差"与"物理坐标质心误差"只差一个常数因子
    spacing=3mm，等价。这里直接用体素坐标计算，物理 mm 偏差 = 体素偏差 × 3。

用法：
    from centroid_loss import CentroidLoss
    loss_cent = CentroidLoss(spacing=3.0)   # spacing 仅用于把误差换算成 mm（可选）
    L = loss_cent(ptv_prob, ptv_gt)          # 返回 (质心误差 mm, 体积误差 cc)
"""

import torch
import torch.nn as nn


class CentroidLoss(nn.Module):
    """
    可微质心损失。

    参数
    ----
    spacing : float 或 [dz,dy,dx]
        体素物理尺寸（mm），用于把质心误差从"体素单位"换算成"毫米"。
        target_spacing=[3,3,3] 时传 3.0 即可。
    eps : float
        数值稳定项（避免除零）。
    """

    def __init__(self, spacing=3.0, eps=1e-6):
        super().__init__()
        if isinstance(spacing, (int, float)):
            self.spacing = float(spacing)
        else:
            self.spacing = spacing  # list/tuple，后续按轴乘
        self.eps = eps

    def _weighted_centroid(self, prob, gt=None):
        """
        计算（加权）质心（体素坐标，单位 = 体素）。

        prob : (B, 1, D, H, W) 或 (B, D, H, W)，预测概率
        gt   : 若给，则用 gt 的 mask 作为权重算"金标准质心"；否则用 prob 算"预测质心"
        返回 : (B, 3) 质心坐标 [z, y, x]，以及归一化系数（总质量）
        """
        if prob.dim() == 5:
            prob = prob[:, 0]  # (B, D, H, W)
        B, D, H, W = prob.shape
        device = prob.device

        # 权重：预测质心用 prob，金标准质心用二值 mask
        w = prob if gt is None else (gt > 0.5).float()

        total = w.sum(dim=(1, 2, 3)) + self.eps          # (B,)
        # 坐标网格（与输入同设备）
        zz = torch.arange(D, device=device, dtype=prob.dtype).view(1, D, 1, 1)
        yy = torch.arange(H, device=device, dtype=prob.dtype).view(1, 1, H, 1)
        xx = torch.arange(W, device=device, dtype=prob.dtype).view(1, 1, 1, W)

        cz = (w * zz).sum(dim=(1, 2, 3)) / total
        cy = (w * yy).sum(dim=(1, 2, 3)) / total
        cx = (w * xx).sum(dim=(1, 2, 3)) / total
        return torch.stack([cz, cy, cx], dim=1), total    # (B,3), (B,)

    def forward(self, ptv_prob, ptv_gt, return_components=False):
        """
        ptv_prob : (B, 1, D, H, W) 或 (B, D, H, W)，PTV 通道的预测概率（已 sigmoid）
        ptv_gt   : (B, D, H, W)，PTV 二值金标准
        返回     : (cent_dist, vol_err) 其中 cent_dist 单位 mm，vol_err 单位体素数
        """
        c_pred, _ = self._weighted_centroid(ptv_prob, gt=None)
        c_gt, v_gt = self._weighted_centroid(ptv_prob, gt=ptv_gt)

        # 质心距离（体素单位 -> mm）
        diff = (c_pred - c_gt) * self._spacing_vec(ptv_prob.device, ptv_prob.dim())
        cent_dist = torch.norm(diff, dim=1)                # (B,) 单位 mm

        # 体积（体素数）
        p = ptv_prob if ptv_prob.dim() == 4 else ptv_prob[:, 0]
        v_pred = p.sum(dim=(1, 2, 3))
        v_gt_vol = v_gt  # 金标准体素数（_weighted_centroid 返回的 total 已含 eps）

        vol_err = (v_pred - v_gt_vol).abs()                # (B,)

        if return_components:
            return cent_dist, vol_err, c_pred, c_gt
        return cent_dist, vol_err

    def _spacing_vec(self, device, dim):
        """返回 (3,) 的 spacing 向量（体素单位），dim 指示是否含通道维。"""
        if isinstance(self.spacing, float):
            s = torch.tensor([self.spacing, self.spacing, self.spacing],
                             device=device)
        else:
            s = torch.tensor(self.spacing, device=device)
        return s


def centroid_total_loss(logits, y, loss_fn, cfg, centroid_loss):
    """
    在 deep_sup_loss 基础上追加质心损失项（备用接口，train.py 用 total_loss）。
    """
    base = loss_fn(logits, y) if not isinstance(logits, (list, tuple)) else \
        _deep_sup_base(logits, y, loss_fn, cfg)

    main = logits[0] if isinstance(logits, (list, tuple)) else logits
    ptv_prob = torch.sigmoid(main[:, 1:2])
    ptv_gt = y[:, 1]

    lam = float(cfg.get("centroid_lambda", 0.0))
    mu = float(cfg.get("centroid_mu", 0.0))
    if lam <= 0 and mu <= 0:
        return base

    cent_dist, vol_err = centroid_loss(ptv_prob, ptv_gt)
    rel_vol = vol_err / (ptv_gt.sum(dim=(1, 2, 3)) + 1e-6)
    total = base
    if lam > 0:
        total = total + lam * cent_dist.mean()
    if mu > 0:
        total = total + mu * rel_vol.mean()
    return total


def _deep_sup_base(logits, y, loss_fn, cfg):
    weights = cfg.get("ds_weights")
    if not weights or len(weights) != len(logits):
        weights = [1.0 / (2 ** i) for i in range(len(logits))]
    wsum = float(sum(weights))
    total = 0.0
    for w, o in zip(weights, logits):
        yy = y if tuple(o.shape[2:]) == tuple(y.shape[2:]) else \
            torch.nn.functional.interpolate(y, size=o.shape[2:], mode="nearest")
        total = total + float(w) * loss_fn(o, yy)
    return total / wsum
