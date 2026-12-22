# -*- coding: utf-8 -*-
"""训练器变体目录。

nnUNetv2 的约定：``-tr nnUNetTrainer_XXX`` 会在 ``training/nnUNetTrainer/`` 下按类名查找。
现有变体：

    nnUNetTrainer_PTV        本项目默认（对齐旧 train.py 超参）
    nnUNetTrainer_PTV_Smoke  2 epoch 冒烟测试
"""
from .nnUNetTrainer_PTV import nnUNetTrainer_PTV, nnUNetTrainer_PTV_Smoke  # noqa: F401
