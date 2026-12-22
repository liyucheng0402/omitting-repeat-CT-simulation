# -*- coding: utf-8 -*-
"""把自研 nnunetv2_ptv 的 4D multi-hot 标签转成官方 nnU-Net 可用的 3D 互斥整数标签。

官方框架的硬约束：label 必须是三维整数图，一个体素只属于一个类（softmax）。
原始数据是 4D multi-hot（每通道一个二值 mask），且结构之间存在真实嵌套：
    CTV ⊂ PTV          （实测 121881/121881 全在 PTV 内）
    PTV 与各 OAR 部分重叠
    所有结构 ⊂ Body
因此必须按优先级压平。本脚本的优先级顺序（高→低）保证两件事：
    1. PTV 100% 不被吞 —— 它是论文主指标（质心误差）的载体
    2. 小器官优先于包住它们的容器（股骨头先于骨盆骨，所有器官先于 Body）

用法：
    python build_dataset102.py --check          # 只统计损失，不写文件
    python build_dataset102.py                  # 全量转换
"""
import argparse
import json
import os
import shutil

import numpy as np
import nibabel as nib

SRC_RAW = "D:/LYC/Prediction_iso/nnunetv2/nnUNet_raw/Dataset101_CervixPTV"
DST_ROOT = "D:/LYC/Prediction_iso/nnUNet_official/nnUNet_raw"
DST_NAME = "Dataset102_CervixPTV9"

# 原始 4D 标签的通道索引（来自 dataset.json labels 0..10）
SRC_CH = {
    "PTV": 1, "CTV": 2, "Bladder": 3, "Rectum": 4, "Bag_Bowel": 5,
    "Spinal Cord": 6, "Bone_Pelvic": 7, "Femoral Head L": 8,
    "Femoral Head R": 9, "Body": 10,
}
SRC_BG_CH = 0  # background 通道 = Body 之外

# 压平优先级：越靠前优先级越高，先占位
# CTV 被排除（它 100% 嵌套在 PTV 内，压平后不留任何体素）
PRIORITY = [
    "PTV",            # 1  靶区，必须最高
    "Spinal Cord",    # 2  细长，最容易被吞
    "Rectum",         # 3
    "Femoral Head L", # 4  髋臼内，先于 Bone_Pelvic
    "Femoral Head R", # 5
    "Bladder",        # 6
    "Bag_Bowel",      # 7
    "Bone_Pelvic",    # 8  包住股骨头，故在其后
    "Body",           # 9  兜底容器，最后
]
LABEL_ID = {n: i + 1 for i, n in enumerate(PRIORITY)}


def flatten(multi):
    """multi: (x, y, z, C) 0/1 → (x, y, z) uint8 互斥标签"""
    out = np.zeros(multi.shape[:3], dtype=np.uint8)
    taken = np.zeros(multi.shape[:3], dtype=bool)
    gain = {}
    for name in PRIORITY:
        m = multi[..., SRC_CH[name]] > 0
        free = m & ~taken
        out[free] = LABEL_ID[name]
        taken |= m
        gain[name] = int(free.sum())
    return out, gain


def audit(cases, label_dir):
    print(f"{'structure':16s} {'原始体素':>11} {'压平后':>11} {'保留率':>8}")
    agg = {n: [0, 0] for n in PRIORITY}
    ctv_total = 0
    for c in cases:
        p = os.path.join(label_dir, c + ".nii.gz")
        multi = np.asanyarray(nib.load(p).dataobj)
        _, gain = flatten(multi)
        for n in PRIORITY:
            agg[n][0] += int(multi[..., SRC_CH[n]].sum())
            agg[n][1] += gain[n]
        ctv_total += int(multi[..., SRC_CH["CTV"]].sum())
    for n in PRIORITY:
        raw, kept = agg[n]
        pct = kept / raw * 100 if raw else 0.0
        flag = "  <-- 损失较大" if pct < 90 else ""
        print(f"{n:16s} {raw:>11,} {kept:>11,} {pct:>7.1f}%{flag}")
    print(f"\nCTV 原始体素 {ctv_total:,}，压平后 0（100% 嵌套于 PTV，无法保留）")


def link_images(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    n_link = n_copy = 0
    for f in os.listdir(src_dir):
        s, d = os.path.join(src_dir, f), os.path.join(dst_dir, f)
        if os.path.exists(d):
            continue
        try:
            os.link(s, d)
            n_link += 1
        except OSError:
            shutil.copy2(s, d)
            n_copy += 1
    print(f"  硬链接 {n_link} 个，复制 {n_copy} 个")


def convert_labels(cases, src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for i, c in enumerate(cases, 1):
        img = nib.load(os.path.join(src_dir, c + ".nii.gz"))
        multi = np.asanyarray(img.dataobj)
        lab3d, _ = flatten(multi)
        out = nib.Nifti1Image(lab3d, img.affine)
        out.header.set_data_dtype(np.uint8)
        out.set_qform(img.get_qform(), int(img.header["qform_code"]))
        out.set_sform(img.get_sform(), int(img.header["sform_code"]))
        nib.save(out, os.path.join(dst_dir, c + ".nii.gz"))
        if i % 20 == 0 or i == len(cases):
            print(f"  {i}/{len(cases)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只审计，不写文件")
    args = ap.parse_args()

    tr_cases = sorted(f[:-7] for f in os.listdir(os.path.join(SRC_RAW, "labelsTr"))
                      if f.endswith(".nii.gz"))
    ts_cases = sorted(f[:-7] for f in os.listdir(os.path.join(SRC_RAW, "labelsTs"))
                      if f.endswith(".nii.gz"))
    print(f"训练 {len(tr_cases)} 例，测试 {len(ts_cases)} 例\n")

    print("=== 压平损失审计（训练集）===")
    audit(tr_cases, os.path.join(SRC_RAW, "labelsTr"))

    if args.check:
        print("\n[check 模式] 未写入任何文件")
        return

    dst = os.path.join(DST_ROOT, DST_NAME)
    print(f"\n=== 写入 {dst} ===")
    print("图像 imagesTr:")
    link_images(os.path.join(SRC_RAW, "imagesTr"), os.path.join(dst, "imagesTr"))
    print("图像 imagesTs:")
    link_images(os.path.join(SRC_RAW, "imagesTs"), os.path.join(dst, "imagesTs"))
    print("标签 labelsTr:")
    convert_labels(tr_cases, os.path.join(SRC_RAW, "labelsTr"), os.path.join(dst, "labelsTr"))
    print("标签 labelsTs:")
    convert_labels(ts_cases, os.path.join(SRC_RAW, "labelsTs"), os.path.join(dst, "labelsTs"))

    labels = {"background": 0}
    labels.update(LABEL_ID)
    meta = {
        "channel_names": {"0": "CT"},
        "labels": labels,
        "numTraining": len(tr_cases),
        "file_ending": ".nii.gz",
        "name": DST_NAME,
        "description": "宫颈癌 PTV+8OAR，由 Dataset101 的 4D multi-hot 压平为 3D 互斥；CTV 因完全嵌套于 PTV 而排除",
        "reference": "prediction_iso",
        "licence": "",
        "converted_by": "build_dataset102.py",
    }
    with open(os.path.join(dst, "dataset.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4, ensure_ascii=False)
    print("\ndataset.json:")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print("\n完成")


if __name__ == "__main__":
    main()
