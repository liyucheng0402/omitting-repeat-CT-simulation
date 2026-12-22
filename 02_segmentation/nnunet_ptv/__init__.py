# -*- coding: utf-8 -*-
"""nnunetv2_ptv —— 宫颈癌放疗靶区/OAR 分割 + PTV 质心预测，nnUNetv2 风格实现。

设计目标
--------
1. **项目结构/命名/接口与 nnUNetv2 对齐**：``nnUNet_raw`` / ``nnUNet_preprocessed`` /
   ``nnUNet_results`` 三目录约定、``DatasetXXX_Name`` 命名、``dataset.json`` /
   ``nnUNetPlans.json`` / ``splits_final.json``、``nnUNetTrainer_<Variant>`` 训练器、
   ``nnUNetPredictor`` 推理器、``fold_X/checkpoint_best.pth`` 权重、``imagesTr/imagesTs`` 划分。
2. **数值行为与原有实现（``prediction_iso/code``）保持一致**：预处理的重采样/归一化、
   滑窗聚合方式、TTA 方式、loss/指标、npz 输出键、质心评估口径全部沿用，
   已用 GYN_0001 做过逐体素比对（见 ``tests/test_pipeline_equivalence.py``）。

与官方 nnUNetv2 的差异（均为有意为之，见 ``docs/MIGRATION.md``）
    * 标签采用 **4D multi-hot**（结构可重叠：CTV⊂PTV、Body 覆盖全身），
      nnUNetv2 默认的互斥 label map 无法表达；
    * 归一化采用 **HU 窗 [-1000,1000] → [0,1]**（而非 ZScore），因为既有权重是按此口径训练的；
    * 重采样采用 **scipy.ndimage.zoom 线性/最近邻**（而非 skimage order-3），同上；
    * 网络用 **MONAI UNet**（而非 ``PlainConvUNet``），仍通过 plans 的
      ``architecture.network_class_name`` 动态构建，保持 nnUNetv2 的"形状由 plans 驱动"约定。
"""
__version__ = "1.0.0"
__author__ = "prediction_iso"

from . import configuration  # noqa: F401  （导入即校验环境变量/目录）
