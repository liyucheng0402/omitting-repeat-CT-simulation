# -*- coding: utf-8 -*-
"""本项目的默认训练器变体：``nnUNetTrainer_PTV``。

nnUNetv2 里"换一组超参"的惯例就是继承 ``nnUNetTrainer`` 写一个同名子类，
放在 ``training/nnUNetTrainer/`` 下，命令行用 ``-tr nnUNetTrainer_PTV`` 指定。
这里的取值全部对齐旧 ``train.py`` + ``configs/run.yaml``：

    max_epochs            1000
    num_samples / case    2        （= 旧 num_samples，每例裁 2 个 patch）
    batch_size            4        （写在 plans 里）
    val_every             10
    val_sw_batch          2
    lr / weight_decay     1e-4 / 1e-5（AdamW，恒定）
    前景采样比例          0.5      （= 旧 pos_ratio=1 / neg_ratio=1）
"""
from ..nnunet_trainer import nnUNetTrainer


class nnUNetTrainer_PTV(nnUNetTrainer):
    num_epochs = 1000
    num_samples_per_case = 2
    val_every = 10
    val_sw_batch_size = 2
    initial_lr = 1e-4
    weight_decay = 1e-5
    num_workers = 2
    oversample_foreground_percent = 0.5

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


class nnUNetTrainer_PTV_Smoke(nnUNetTrainer_PTV):
    """冒烟测试用：2 个 epoch、每例 1 个 patch，验证管线能跑通。"""

    num_epochs = 2
    num_samples_per_case = 1
    val_every = 1
