# -*- coding: utf-8 -*-
"""命令行入口（对应 nnUNetv2 安装后提供的那组 console scripts）。

    python -m nnunetv2_ptv.run.nnunetv2_convert_raw           DICOM -> nnUNet_raw
    python -m nnunetv2_ptv.run.nnunetv2_plan_and_preprocess   fingerprint + plans + 预处理
    python -m nnunetv2_ptv.run.nnunetv2_train -d 101 -c 3d_fullres -f 0
    python -m nnunetv2_ptv.run.nnunetv2_predict              滑窗推理（含 TTA）
    python -m nnunetv2_ptv.run.nnunetv2_evaluate             外部测试集 Dice/HD95/ASD
    python -m nnunetv2_ptv.run.nnunetv2_centroid             PTV 质心误差 d_pred_gt
"""
