# -*- coding: utf-8 -*-
"""
nnU-Net 风格 PlainConvUNet（6 层）—— 用于「网络深度」单变量验证。

背景
----
官方 nnU-Net 的 3d_fullres 是 6 个 stage（5 次下采样）：
    features_per_stage = [32, 64, 128, 256, 320, 320]
    n_conv_per_stage   = [2, 2, 2, 2, 2, 2]
    kernels            = [[1,3,3], [3,3,3] x5]      # stage0 只做面内卷积
    InstanceNorm3d(affine=True, eps=1e-5) + LeakyReLU(inplace=True)
本项目基线是 MONAI UNet：channels [32,64,128,256]、strides [2,2,2]，即 4 个 stage /
3 次下采样，bottleneck 停在 1/8 分辨率。

本文件只把「深度」这一项对齐官方，其余（损失、增强、优化器、无 deep supervision、
单输出头）与基线逐项保持一致，保证是单变量对照。

与官方仍有的差异（故意保留，写报告时需交代）
    - 无 deep supervision（官方 6 个输出头，权重 1/2^i）。基线也没有，保留才可比。
    - 无各向异性 kernel 的「只面内卷积」特化：本文件支持 kernels 参数，默认给出
      官方那一组 [[1,3,3],[3,3,3]...]，但 3mm 各向同性数据下建议全用 3x3x3。
    - 无 conv_bias（官方 True，本项目全部 conv bias=False + norm）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PlainConvBlock(nn.Module):
    """n_conv 个 (Conv3d -> InstanceNorm3d -> LeakyReLU)，与 nnU-Net 的 ConvDropoutNormReLU 同构。

    order = conv -> norm -> nonlin，bias=False（norm 自带仿射）。
    """

    def __init__(self, in_ch, out_ch, kernel_size=(3, 3, 3), n_conv=2, eps=1e-5,
                 stride=(1, 1, 1)):
        super().__init__()
        layers = []
        c_in = in_ch
        for i in range(n_conv):
            # 只有第一层带下采样步长——与 nnU-Net 一致：stage 的首个 strided conv
            # 同时完成「降分辨率 + 升通道」，不是独立的 downsample 模块。
            layers += [
                nn.Conv3d(c_in, out_ch, kernel_size=kernel_size,
                          stride=tuple(stride) if i == 0 else (1, 1, 1),
                          padding=tuple(k // 2 for k in kernel_size), bias=False),
                nn.InstanceNorm3d(out_ch, affine=True, eps=eps),
                nn.LeakyReLU(inplace=True),
            ]
            c_in = out_ch
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class PlainConvUNet(nn.Module):
    """nnU-Net PlainConvUNet 的等价实现（编码器 + 逐级转置卷积解码器）。

    Args:
        out_channels: 输出通道数（本项目 = 背景 + 10 个 ROI = 11）
        features: 每个 stage 的通道数，长度 = stage 数
        strides: 每个 stage 的下采样步长，长度 = stage 数；第一个必须是 (1,1,1)
                 （nnU-Net 约定：stage0 不下采样，只提特征）
        kernels: 每个 stage 的卷积核，长度 = stage 数
        n_conv_per_stage: 每个 stage 的卷积层数，长度 = stage 数
    """

    def __init__(self, out_channels, in_channels=1,
                 features=(32, 64, 128, 256, 320, 320),
                 strides=None,
                 kernels=None,
                 n_conv_per_stage=(2, 2, 2, 2, 2, 2),
                 eps=1e-5, deep_supervision=False):
        super().__init__()
        features = list(features)
        n = len(features)
        if strides is None:
            # 第一个 stage 不下采样，其余全部 2x 下采样（各向同性数据的 nnU-Net 默认）
            strides = [(1, 1, 1)] + [(2, 2, 2)] * (n - 1)
        strides = [tuple(s) for s in strides]
        if kernels is None:
            kernels = [(3, 3, 3)] * n
        kernels = [tuple(k) for k in kernels]
        for name, seq in (("strides", strides), ("kernels", kernels),
                          ("n_conv_per_stage", n_conv_per_stage)):
            if len(seq) != n:
                raise ValueError("%s 长度 %d != stage 数 %d" % (name, len(seq), n))
        if strides[0] != (1, 1, 1):
            raise ValueError("第一个 stage 的 stride 必须是 (1,1,1)，当前 %r" % (strides[0],))

        # ---- 编码器 ----
        # 每个 stage 的首个 conv 自带 stride，同时完成下采样与升通道（nnU-Net 口径）
        self.stages = nn.ModuleList()
        c_in = in_channels
        for i in range(n):
            self.stages.append(
                PlainConvBlock(c_in, features[i], kernels[i],
                               int(n_conv_per_stage[i]), eps, stride=strides[i]))
            c_in = features[i]

        # ---- 解码器 ----
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i in range(n - 1, 0, -1):
            self.upconvs.append(
                nn.ConvTranspose3d(features[i], features[i - 1],
                                   kernel_size=strides[i], stride=strides[i], bias=False))
            self.decoders.append(
                PlainConvBlock(features[i - 1] * 2, features[i - 1],
                               kernel_size=(3, 3, 3), n_conv=int(n_conv_per_stage[i - 1]),
                               eps=eps))

        self.seg_head = nn.Conv3d(features[0], out_channels, kernel_size=1, bias=True)

        # ---- 深监督（nnU-Net 口径）----
        # 解码器共 n-1 个输出：features[0]（全分辨率）… features[n-2]（最粗）。
        # 每一级挂一个 1x1 seg 头，loss 按 1/2^i 加权（全分辨率权重 1）。
        self.deep_supervision = bool(deep_supervision)
        if self.deep_supervision:
            self.ds_heads = nn.ModuleList([
                nn.Conv3d(features[i], out_channels, kernel_size=1, bias=True)
                for i in range(n - 1)
            ])

    def forward(self, x):
        skips = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)

        outs = []
        for j, (up, dec) in enumerate(zip(self.upconvs, self.decoders)):
            skip = skips[-2 - j]
            x = up(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = dec(torch.cat([x, skip], dim=1))
            outs.append(x)          # 由粗到细：features[n-2] … features[0]

        # 反转成「由细到粗」，与 ds_heads(按 features[0..n-2]) 对齐
        outs = outs[::-1]
        if self.deep_supervision:
            if self.training:
                return [head(o) for head, o in zip(self.ds_heads, outs)]
            # 推理/验证必须走 ds_heads[0]：深监督训练时 seg_head 不参与前向，
            # 从未收到梯度（随机初始化）。与 nnU-Net 一致——多分辨率输出头里
            # 全分辨率那一个（权重 1）就是推理时用的头。
            return self.ds_heads[0](outs[0])
        return self.seg_head(outs[0])


def build_plainconv_unet(out_channels, cfg):
    """从 cfg（含 channels / arch_strides / arch_kernels）构建。"""
    n = len(list(cfg.channels))
    strides = cfg.get("arch_strides") or None
    kernels = cfg.get("arch_kernels") or None
    if strides is not None:
        strides = [tuple(int(v) for v in s) for s in strides]
    if kernels is not None:
        kernels = [tuple(int(v) for v in s) for s in kernels]
    n_conv = cfg.get("arch_n_conv_per_stage") or [2] * n
    return PlainConvUNet(
        out_channels=out_channels,
        in_channels=1,
        features=list(cfg.channels),
        strides=strides,
        kernels=kernels,
        n_conv_per_stage=tuple(int(v) for v in n_conv),
        deep_supervision=bool(cfg.get("deep_supervision", False)),
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="128,128,128")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--cuda", action="store_true")
    a = ap.parse_args()
    size = tuple(int(v) for v in a.size.split(","))

    m = PlainConvUNet(out_channels=11)
    n_par = sum(p.numel() for p in m.parameters())
    print("[自检] 参数量 %.2fM" % (n_par / 1e6))
    dev = "cuda" if (a.cuda and torch.cuda.is_available()) else "cpu"
    m = m.to(dev)
    x = torch.randn(a.batch, 1, *size, device=dev)
    y = m(x)
    print("[自检] 输入 %s → 输出 %s on %s" % (tuple(x.shape), tuple(y.shape), dev))
    y.mean().backward()
    if dev == "cuda":
        print("[自检] 显存峰值 %.0f MB" % (torch.cuda.max_memory_allocated() / 1e6))
