# -*- coding: utf-8 -*-
"""training 子包：训练器、数据加载、增强。"""
from .dataloader import (PTVTrainDataset, PTVValDataset, get_train_dataloader,  # noqa: F401
                         get_val_dataloader, num_iterations_per_epoch)
from .nnunet_trainer import nnUNetTrainer  # noqa: F401

# 注意：导入子包 ``training.nnUNetTrainer`` 时，Python 会把父包上的 ``nnUNetTrainer``
# 属性**覆盖成那个子模块**（不是类）。这里先留一份类引用，避免 get_trainer_class 被劫持。
_BASE_TRAINER_CLASS = nnUNetTrainer


def get_trainer_class(trainer_name: str):
    """按名字取训练器类（nnUNetv2 的 ``-tr`` 机制）。

    先在 ``training/nnUNetTrainer/`` 目录里按类名找，找不到再退回基类。
    """
    import importlib
    import os
    from ..utilities.json_utils import recursive_find_python_class

    if trainer_name in ("", None, "nnUNetTrainer"):
        return _BASE_TRAINER_CLASS
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nnUNetTrainer")
    cls = recursive_find_python_class(folder, trainer_name, "nnunetv2_ptv.training.nnUNetTrainer")
    if cls is not None:
        return cls
    # 也允许写 完整路径 module:Class
    if ":" in trainer_name:
        mod, name = trainer_name.split(":", 1)
        return getattr(importlib.import_module(mod), name)
    raise ImportError("找不到训练器 %r（在 %s 下按类名检索）" % (trainer_name, folder))
