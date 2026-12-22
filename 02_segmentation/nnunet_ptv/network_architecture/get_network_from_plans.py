# -*- coding: utf-8 -*-
"""按 plans 动态构建网络（对应 ``nnunetv2.utilities.get_network_from_plans``）。

plans 里这样描述网络：

    "architecture": {
        "network_class_name": "nnunetv2_ptv.network_architecture.monai_unet.MONAIUNet",
        "arch_kwargs": {"channels": [32,64,128,256], "strides": [2,2,2],
                        "num_res_units": 2, "norm": "INSTANCE"},
        "_kw_requires_import": ["channels", "strides"]
    }

``_kw_requires_import`` 里的键在 JSON 里是 list，构建前转成 tuple
（nnUNetv2 的同名机制，用来区分"这个值是参数"还是"这个值要 import"）。
"""
import importlib
from typing import Iterable, Optional

import torch.nn as nn


def _import_class(path: str):
    if "." not in path:
        raise ValueError("network_class_name 必须是完整路径（module.ClassName），当前 %r" % path)
    module_name, cls_name = path.rsplit(".", 1)
    mod = importlib.import_module(module_name)
    if not hasattr(mod, cls_name):
        raise ImportError("模块 %s 里没有类 %s" % (module_name, cls_name))
    return getattr(mod, cls_name)


def get_network_from_plans(arch_class_name: str,
                           arch_kwargs: dict,
                           arch_kwargs_requires_import: Optional[Iterable[str]] = None,
                           num_input_channels: int = 1,
                           num_output_channels: int = 2,
                           allow_init: bool = True,
                           deep_supervision: bool = True) -> nn.Module:
    cls = _import_class(arch_class_name)
    kwargs = dict(arch_kwargs or {})
    for k in (arch_kwargs_requires_import or []):
        if k in kwargs and isinstance(kwargs[k], list):
            kwargs[k] = tuple(kwargs[k])
    # nnUNetv2 约定：通道数由 dataset.json 决定，不写死在 arch_kwargs 里
    kwargs["num_input_channels"] = int(num_input_channels)
    kwargs["num_output_channels"] = int(num_output_channels)
    kwargs["deep_supervision"] = bool(deep_supervision)
    try:
        return cls(**kwargs)
    except TypeError as e:
        raise TypeError("按 plans 构建网络失败（%s）：%s\narch_kwargs=%s"
                        % (arch_class_name, e, kwargs))


def build_network_from_configuration(configuration: dict, num_input_channels: int,
                                     num_output_channels: int,
                                     deep_supervision: bool = False) -> nn.Module:
    """从 ``plans["configurations"][cfg]`` 取架构并实例化。"""
    arch = configuration["architecture"]
    return get_network_from_plans(
        arch_class_name=arch["network_class_name"],
        arch_kwargs=arch["arch_kwargs"],
        arch_kwargs_requires_import=arch.get("_kw_requires_import"),
        num_input_channels=num_input_channels,
        num_output_channels=num_output_channels,
        deep_supervision=deep_supervision,
    )
