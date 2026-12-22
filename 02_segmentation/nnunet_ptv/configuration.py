# -*- coding: utf-8 -*-
"""全局配置与环境变量（对应 ``nnunetv2.configuration``）。

nnUNetv2 的约定：三个目录由**环境变量**指定，而不是写在配置文件里。

    nnUNet_raw            原始数据集（imagesTr / labelsTr / imagesTs + dataset.json）
    nnUNet_preprocessed   预处理结果 + nnUNetPlans.json + splits_final.json
    nnUNet_results        训练输出与推理结果（fold_X/checkpoint_best.pth）

未设置时回退到本包上一级的 ``nnUNet_raw`` 等目录（便携、免装即用）；
设置方式见项目根目录 ``env.bat``。
"""
import os
from typing import Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- 目录约定
def _env_dir(name: str) -> str:
    v = os.environ.get(name)
    if v:
        return os.path.abspath(v)
    return os.path.join(PROJECT_ROOT, name)


nnUNet_raw = _env_dir("nnUNet_raw")
nnUNet_preprocessed = _env_dir("nnUNet_preprocessed")
nnUNet_results = _env_dir("nnUNet_results")

# ---------------------------------------------------------------- 计划默认值
# 与既有训练口径完全一致（改这些值会让此前的权重失效）
DEFAULT_CONFIGURATION = "3d_fullres"
DEFAULT_PLANS_IDENTIFIER = "nnUNetPlans"
DEFAULT_TRAINER = "nnUNetTrainer_PTV"
DEFAULT_DATASET_ID = 101
DEFAULT_DATASET_NAME = "CervixPTV"

DEFAULT_PATCH_SIZE = (128, 128, 128)
DEFAULT_BATCH_SIZE = 4
DEFAULT_SPACING = (3.0, 3.0, 3.0)

# 预处理几何版本。v2 修正了 v1 的轴序 bug（z 按 y 比例缩放、x 未重采样），
# 与 ``prediction_iso/3D_unet/preprocess.py:PREPROCESS_VERSION`` 同义。
PREPROCESS_VERSION = 2

# 推理默认超参。
# overlap=0.25 / mode="constant" 是 MONAI sliding_window_inference 的默认值，
# 也是旧 predict.py 实际使用的口径（它没显式传参）。换成 nnUNet 常用的
# tile_step_size=0.5 + gaussian 会改变边界像素，进而动到质心，故不做"顺手优化"。
DEFAULT_OVERLAP = 0.25
DEFAULT_BLEND_MODE = "constant"
DEFAULT_TILE_STEP_SIZE = 0.75         # = 1 - overlap，等价写法
DEFAULT_NUM_PROCESSES = 8
ANISO_THRESHOLD = 3.0

# 训练期镜像 TTA 允许轴。训练增强只翻 D/H（spatial_axis=[1],[2] → 数组轴 0/1），
# W 从未翻过，开三轴属分布外，会让 PTV 质心沿 x 系统性偏移，故默认只允许 [0,1]。
DEFAULT_MIRRORING_AXES = (0, 1)

# 推理期 TTA 默认翻转轴。**与训练期的 mirroring_axes 是两件事**，但取值相同：
# 训练增强只翻过 D/H，W 轴属分布外，而且 W 镜像 = 左右互换，会把股骨头这类
# 偏侧结构毁掉。实测（2026-11-13，C2 89 例）：
#     D/H 4 路 -> PTV Dice 0.7799，Femoral Head L/R 0.644/0.637（正常）
#     D/H/W 8 路 -> PTV Dice 0.7819（仅 +0.002），但股骨头崩到 0.059/0.064，
#                   10-ROI 平均 Dice 从 0.710 掉到 0.595
# 故默认 (0, 1)。要复现 8 路结果用 --mirroring-axes 0 1 2（仅作敏感性分析）。
DEFAULT_TTA_AXES = (0, 1)


def check_and_update_config(verbose: bool = True) -> dict:
    """确保三个目录存在（不存在就建）；返回其绝对路径。"""
    out = {}
    for name in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        d = globals()[name]
        try:
            os.makedirs(d, exist_ok=True)
        except OSError as e:
            raise RuntimeError(
                "目录不可写：%s = %s (%s)\n"
                "请设置环境变量 nnUNet_raw / nnUNet_preprocessed / nnUNet_results "
                "指向可写目录（可用 env.bat）。" % (name, d, e))
        out[name] = d
    if verbose:
        for k, v in out.items():
            print("%-22s %s" % (k, v))
    return out


def determine_num_input_channels(dataset_json: dict) -> int:
    """输入通道数：nnUNetv2 用 ``channel_names`` 的条数，缺省时退回 ``modality``。"""
    if "channel_names" in dataset_json:
        return len(dataset_json["channel_names"])
    if "modality" in dataset_json:
        return len(dataset_json["modality"])
    return 1


def determine_num_segmentation_heads(dataset_json: dict) -> int:
    """输出头数量。

    多标签（multi-hot）口径：每个 label（含 background）各占一个通道，
    因此 = ``len(labels)``；与既有实现的 ``len(roi_names) + 1`` 完全等价。
    """
    labels = dataset_json["labels"]
    if isinstance(labels, dict):
        return len(labels)
    return len(labels) + 1


def dataset_folder_name(dataset_id: int, dataset_name: str) -> str:
    return "Dataset%03d_%s" % (int(dataset_id), dataset_name)


def resolve_dataset_id(dataset_id) -> str:
    """接受 ``101`` / ``"101"`` / ``"Dataset101_CervixPTV"``，统一返回文件夹名。"""
    if isinstance(dataset_id, str) and dataset_id.startswith("Dataset"):
        return dataset_id
    if isinstance(dataset_id, str) and "_" in dataset_id:
        return "Dataset%03d_%s" % (int(dataset_id.split("_")[0]), "_".join(dataset_id.split("_")[1:]))
    return "Dataset%03d_%s" % (int(dataset_id), DEFAULT_DATASET_NAME)


def get_default_paths() -> Tuple[str, str, str]:
    return nnUNet_raw, nnUNet_preprocessed, nnUNet_results
