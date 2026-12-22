# -*- coding: utf-8 -*-
"""网络结构：MONAI 3D UNet 的 nnUNetv2 适配外壳。

为什么要包一层：nnUNetv2 的 plans 里用
``architecture.network_class_name`` 指定类、``arch_kwargs`` 传参，
由 ``get_network_from_plans`` 动态实例化。这里让 MONAI UNet 满足这套接口
（``num_input_channels`` / ``num_output_channels``），同时**继承而不是组合**，
保证 ``state_dict`` 的键名与既有 ``best_model.pt`` 逐字一致（conv_0.weight …），
老权重可以 strict=True 直接加载。
"""
import torch.nn as nn
from monai.networks.nets import UNet


class MONAIUNet(UNet):
    """参数名对齐 nnUNetv2 的 MONAI UNet。

    额外参数 ``deep_supervision`` / ``num_regions`` 只为兼容 nnUNetv2 的
    构造约定而接受；本网络是单输出（multi-hot 逐通道 sigmoid），不支持深监督，
    传 True 会立即报错而不是静默忽略。
    """

    def __init__(self,
                 num_input_channels: int,
                 num_output_channels: int,
                 channels=(32, 64, 128, 256),
                 strides=(2, 2, 2),
                 num_res_units: int = 2,
                 norm: str = "INSTANCE",
                 deep_supervision: bool = False,
                 **_ignored):
        if deep_supervision:
            raise NotImplementedError(
                "MONAIUNet 为单输出网络，不支持 deep_supervision=True；"
                "plans 里请保持 deep_supervision=false。")
        super().__init__(
            spatial_dims=3,
            in_channels=int(num_input_channels),
            out_channels=int(num_output_channels),
            channels=tuple(int(c) for c in channels),
            strides=tuple(int(s) for s in strides),
            num_res_units=int(num_res_units),
            norm=norm,
        )


class MONAIUNetDS(MONAIUNet):
    """占位：保留类名，便于日后接入深监督时无缝替换。"""


def count_parameters(net: nn.Module) -> float:
    return sum(p.numel() for p in net.parameters()) / 1e6
