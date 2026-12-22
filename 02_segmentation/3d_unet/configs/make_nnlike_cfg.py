# -*- coding: utf-8 -*-
"""从 run_depth6.yaml 派生出「整包对齐官方」的配置。"""
import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
s = io.open(os.path.join(HERE, "run_depth6.yaml"), encoding="utf-8").read()

reps = [
    ('workdir: "./workdir_depth6"', 'workdir: "./workdir_nnlike"'),
    ('dataset_dir: "D:/LYC/Prediction_iso/3D_unet/configs/workdir/dataset"',
     'dataset_dir: "D:/LYC/Prediction_iso/_exp_977/dataset"'),
    ('target_spacing: [3, 3, 3]',
     'target_spacing: [0.976562, 0.976562, 3.0]'),
    ('patch_size: [128, 128, 128]', 'patch_size: [64, 192, 160]'),
    ('max_epochs: 200', 'max_epochs: 1000'),
    ('val_every: 10', 'val_every: 20'),
    ('learning_rate: 0.0001',
     'learning_rate: 0.0001\nlr_schedule: "poly"'),
    ('norm_stats_path: "D:/LYC/Prediction_iso/3D_unet/configs/norm_stats_ct.json"',
     'norm_stats_path: "D:/LYC/Prediction_iso/3D_unet/configs/norm_stats_ct_977.json"'),
    ('arch_strides: [[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]]',
     'arch_strides: [[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]]\n'
     'deep_supervision: true'),
]
for a, b in reps:
    if a not in s and a.split(":")[0] not in ("max_epochs", "val_every"):
        print("[warn] 未命中:", a[:60])
    s = s.replace(a, b)

out = os.path.join(HERE, "run_nnlike.yaml")
io.open(out, "w", encoding="utf-8").write(s)
print("wrote", out)
for line in s.splitlines():
    k = line.split(":")[0].strip()
    if k in ("workdir", "dataset_dir", "target_spacing", "patch_size", "batch_size",
             "amp", "arch", "channels", "deep_supervision", "norm_scheme",
             "max_epochs", "val_every", "lr_schedule", "num_workers"):
        print("  " + line)
