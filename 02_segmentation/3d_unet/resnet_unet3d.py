# -*- coding: utf-8 -*-
"""
MedicalNet ResNet-18 主干 + U-Net 解码器（3D）。

为什么要新建这个文件
--------------------
MedicalNet 的 `resnet_18_23dataset.pth` 是标准 3D-ResNet-18（conv1 + layer1..4），
而本项目原来的模型是 MONAI `UNet`（`model.*` 命名、ResBlock 结构）。
两者的 state_dict 键名**没有一个重合**（见 pretrained_weights/reports/
compat_medicalnet__project_unet3d.json：0/49 命中），所以"直接 load 进 UNet"
在技术上不可行，只能把 R18 当编码器、自己搭一个解码器。

因此本文件实现：
    MedicalNetResNet18   与官方 resnet.py 逐层同构（BasicBlock、shortcut B、kernel 7/3）
    MedicalNetUNet       上述编码器 + 逐级上采样解码器 + 1x1x1 输出头
    load_medicalnet()    剥掉 'module.' 前缀，只加载编码器，返回命中统计

与基线的差异（写论文时要交代）
    - 编码器来自 MedicalNet 23 数据集预训练（腹部 CT 为主，含 8 类分割任务）
    - 参数量 ~14M vs 基线 ~1M
    - 解码器为普通上采样+双卷积，无 deep supervision（与基线保持一致）
    - 归一化：编码器保留预训练的 BatchNorm（含 running stats），解码器用 InstanceNorm，
      与项目 `norm: INSTANCE` 口径一致
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 编码器：与 MedicalNet 官方 resnet.py 逐层对齐
# --------------------------------------------------------------------------- #
def _downsample_basic_block(x, planes, stride):
    """MedicalNet `shortcut_type='A'`：无参数恒等映射 + 零填充扩通道。

    官方实现即 avg_pool(stride) 后右侧补零通道。这里转成逐元素幂等的写法，
    保证与官方权重语义一致（该 shortcut 本身没有可学习参数）。
    """
    out = F.avg_pool3d(x, kernel_size=1, stride=stride)
    extra = planes - out.size(1)
    if extra > 0:
        zero = torch.zeros(out.size(0), extra, out.size(2), out.size(3), out.size(4),
                           dtype=out.dtype, device=out.device)
        out = torch.cat([out, zero], dim=1)
    return out


class BasicBlock(nn.Module):
    """MedicalNet 的 BasicBlock：两层 3x3x3 conv（无 dilation、bias=False）。"""

    expansion = 1

    def __init__(self, inplanes, planes, stride=1, shortcut_a=False):
        super().__init__()
        self.conv1 = nn.Conv3d(inplanes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(planes, planes, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(planes)
        self.stride = stride
        # 需要改维度时走零填充（A），或 1x1x1 conv（B）
        self.use_shortcut_a = shortcut_a and (stride != 1 or inplanes != planes)
        self.downsample = None
        if not self.use_shortcut_a and (stride != 1 or inplanes != planes):
            self.downsample = nn.Sequential(
                nn.Conv3d(inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(planes),
            )
        self.planes = planes

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.use_shortcut_a:
            residual = _downsample_basic_block(x, self.planes, self.stride)
        elif self.downsample is not None:
            residual = self.downsample(x)
        out = self.relu(out + residual)
        return out


class MedicalNetResNet18(nn.Module):
    """3D ResNet-18，参数布局与 MedicalNet 官方实现完全一致。"""

    def __init__(self, in_channels=1, layers=(2, 2, 2, 2)):
        super().__init__()
        self.inplanes = 64
        # 官方：kernel 7, stride 2, padding 3
        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        # 官方：maxpool kernel 3, stride 2, padding 1
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, layers[0], stride=1)
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)

    def _make_layer(self, planes, blocks, stride=1):
        layers = [BasicBlock(self.inplanes, planes, stride, shortcut_a=True)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.inplanes, planes, shortcut_a=True))
        return nn.Sequential(*layers)

    def forward_features(self, x):
        """返回 5 个层级的特征，供解码器做 skip connection。

        s0: conv1 后（stride 2，64ch）
        s1: layer1 后（stride 4，64ch）
        s2: layer2 后（stride 8，128ch）
        s3: layer3 后（stride 16，256ch）
        s4: layer4 后（stride 32，512ch）
        """
        s0 = self.relu(self.bn1(self.conv1(x)))     # /2
        s1 = self.layer1(self.maxpool(s0))          # /4
        s2 = self.layer2(s1)                        # /8
        s3 = self.layer3(s2)                        # /16
        s4 = self.layer4(s3)                        # /32
        return [s0, s1, s2, s3, s4]


# --------------------------------------------------------------------------- #
# 解码器
# --------------------------------------------------------------------------- #
class DecoderBlock(nn.Module):
    """上采样 → 与 skip 拼接 → 双 3x3x3 conv。"""

    def __init__(self, in_ch, skip_ch, out_ch, norm="INSTANCE"):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv1 = nn.Conv3d(out_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = self._norm(out_ch, norm)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = self._norm(out_ch, norm)
        self.relu = nn.ReLU(inplace=True)

    @staticmethod
    def _norm(ch, norm):
        n = str(norm).upper()
        if n == "INSTANCE":
            return nn.InstanceNorm3d(ch, affine=True)
        if n == "BATCH":
            return nn.BatchNorm3d(ch)
        return nn.Identity()

    def forward(self, x, skip):
        x = self.up(x)
        # 尺寸对齐（奇数尺寸时 ConvTranspose 可能差 1）
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.relu(self.norm1(self.conv1(x)))
        x = self.relu(self.norm2(self.conv2(x)))
        return x


class MedicalNetUNet(nn.Module):
    """MedicalNet R18 编码器 + U-Net 解码器。

    输入 (B,1,D,H,W) → 输出 (B,out_channels,D,H,W)，无 deep supervision，
    与基线 3D_unet 的输出口径一致（逐通道 logits，配合 sigmoid + DiceCE）。
    """

    def __init__(self, out_channels=11, in_channels=1, decoder_channels=(256, 128, 64, 64, 32),
                 norm="INSTANCE"):
        super().__init__()
        self.encoder = MedicalNetResNet18(in_channels=in_channels)
        d = list(decoder_channels)
        # 4 次上采样 + 1 次回到原分辨率
        self.dec4 = DecoderBlock(512, 256, d[0], norm)    # /32 -> /16, skip s3(256)
        self.dec3 = DecoderBlock(d[0], 128, d[1], norm)   # /16 -> /8,  skip s2(128)
        self.dec2 = DecoderBlock(d[1], 64, d[2], norm)    # /8  -> /4,  skip s1(64)
        self.dec1 = DecoderBlock(d[2], 64, d[3], norm)    # /4  -> /2,  skip s0(64)
        self.up0 = nn.Sequential(
            nn.ConvTranspose3d(d[3], d[4], kernel_size=2, stride=2),
            nn.Conv3d(d[4], d[4], kernel_size=3, padding=1, bias=False),
            DecoderBlock._norm(d[4], norm),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv3d(d[4], out_channels, kernel_size=1)

    def forward(self, x):
        s0, s1, s2, s3, s4 = self.encoder.forward_features(x)
        x = self.dec4(s4, s3)
        x = self.dec3(x, s2)
        x = self.dec2(x, s1)
        x = self.dec1(x, s0)
        x = self.up0(x)
        return self.head(x)


# --------------------------------------------------------------------------- #
# 加载预训练权重
# --------------------------------------------------------------------------- #
def load_medicalnet(model, ckpt_path, verbose=True):
    """把 MedicalNet R18 权重加载进 model.encoder。

    返回 dict：matched / missing / unexpected / shape_mismatch 统计。
    只加载编码器；解码器随机初始化（预训练权重里没有解码器）。
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError("MedicalNet 权重不存在: %s" % ckpt_path)

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw

    # 剥掉 'module.' 前缀（官方权重是 DataParallel 存出来的）
    cleaned = {}
    for k, v in sd.items():
        cleaned[k[len("module."):] if k.startswith("module.") else k] = v

    enc = model.encoder
    enc_sd = enc.state_dict()

    matched, shape_mismatch, missing = [], [], []
    for k, v in enc_sd.items():
        if k in cleaned:
            if tuple(cleaned[k].shape) == tuple(v.shape):
                matched.append(k)
            else:
                shape_mismatch.append((k, tuple(cleaned[k].shape), tuple(v.shape)))
        else:
            missing.append(k)
    unexpected = [k for k in cleaned if k not in enc_sd]

    to_load = {k: cleaned[k] for k in matched}
    missing_keys, unexpected_keys = enc.load_state_dict(to_load, strict=False)
    real_missing = [k for k in missing_keys if k not in unexpected]

    n_par_ckpt = sum(v.numel() for v in cleaned.values())
    n_par_matched = sum(cleaned[k].numel() for k in matched)

    info = dict(
        n_ckpt_keys=len(cleaned), n_encoder_keys=len(enc_sd),
        n_matched=len(matched), n_missing=len(real_missing),
        n_unexpected=len(unexpected), n_shape_mismatch=len(shape_mismatch),
        param_match_rate=(n_par_matched / n_par_ckpt if n_par_ckpt else 0.0),
        matched_params=n_par_matched,
    )
    if verbose:
        print("[MedicalNet] 权重: %s" % ckpt_path)
        print("[MedicalNet] 编码器命中 %d/%d 键, 参数量命中 %.1f%% (%.2fM / %.2fM)"
              % (info["n_matched"], info["n_encoder_keys"],
                 info["param_match_rate"] * 100,
                 n_par_matched / 1e6, n_par_ckpt / 1e6))
        if real_missing:
            print("[MedicalNet] 未命中: %s" % real_missing[:6])
        if shape_mismatch:
            print("[MedicalNet] 形状不符: %s" % shape_mismatch[:4])
    return info


def build_medicalnet_unet(out_channels, pretrained_path="", norm="INSTANCE", verbose=True):
    """按项目 cfg 口径构建模型，可选加载预训练。"""
    model = MedicalNetUNet(out_channels=out_channels, norm=norm)
    info = None
    if pretrained_path:
        info = load_medicalnet(model, pretrained_path, verbose=verbose)
    return model, info


# --------------------------------------------------------------------------- #
# 自检
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=r"D:/LYC/Prediction_iso/pretrained_weights/medicalnet/resnet_18_23dataset.pth")
    ap.add_argument("--out-channels", type=int, default=11)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--backward", action="store_true")
    a = ap.parse_args()

    m, info = build_medicalnet_unet(a.out_channels, a.ckpt)
    n_par = sum(p.numel() for p in m.parameters())
    n_enc = sum(p.numel() for p in m.encoder.parameters())
    print("[自检] 总参数 %.2fM（编码器 %.2fM / 解码器 %.2fM）"
          % (n_par / 1e6, n_enc / 1e6, (n_par - n_enc) / 1e6))

    dev = "cuda" if (a.cuda and torch.cuda.is_available()) else "cpu"
    m = m.to(dev)
    x = torch.randn(1, 1, a.size, a.size, a.size, device=dev)
    y = m(x)
    print("[自检] 输入 %s → 输出 %s on %s" % (tuple(x.shape), tuple(y.shape), dev))
    if a.backward:
        y.mean().backward()
        print("[自检] 反向传播 OK")
        if dev == "cuda":
            print("[自检] 显存峰值 %.0f MB" % (torch.cuda.max_memory_allocated() / 1e6))
