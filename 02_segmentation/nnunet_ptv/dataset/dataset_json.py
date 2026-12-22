# -*- coding: utf-8 -*-
"""``dataset.json`` 的读写与校验（对应 ``nnunetv2.dataset.dataset_json``）。

本项目在标准字段之外多了三个**扩展字段**（官方 nnUNetv2 会忽略未知键）：

    ``multi_label``      true = 结构可重叠，标签按 4D multi-hot 存（默认）
    ``label_encoding``   "multi_hot" | "argmax"
    ``external_test``    {"center": "C2", "cases": [...]}，仅记录，供评估阶段使用
"""
import json
import os
from typing import Dict, List, Optional


def build_dataset_json(*,
                       channel_names: Dict[str, str],
                       labels: Dict[str, int],
                       num_training: int,
                       file_ending: str = ".nii.gz",
                       description: str = "",
                       reference: str = "",
                       licence: str = "",
                       multi_label: bool = True,
                       label_encoding: str = "multi_hot",
                       external_test: Optional[dict] = None,
                       images: Optional[List[dict]] = None) -> dict:
    """按 nnUNetv2 的字段名组装 dataset.json。"""
    return {
        "channel_names": channel_names,
        "labels": labels,
        "numTraining": int(num_training),
        "file_ending": file_ending,
        "name": "nnunetv2_ptv",
        "description": description,
        "reference": reference,
        "licence": licence,
        "converted_by": "nnunetv2_ptv.dataset_conversion",
        # ---- 本项目扩展 ----
        "multi_label": bool(multi_label),
        "label_encoding": label_encoding,
        "external_test": external_test or {},
        **({"images": images} if images else {}),
    }


def save_dataset_json(dataset: dict, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=4, ensure_ascii=False)
        f.write("\n")
    return path


def load_dataset_json(path: str) -> dict:
    if not os.path.isfile(path):
        raise FileNotFoundError("dataset.json 不存在：%s" % path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _label_items(dataset: dict):
    labels = dataset["labels"]
    if isinstance(labels, dict):
        return labels.items()
    return {str(i): n for i, n in enumerate(["background"] + list(labels))}.items()


def get_label_names(dataset: dict) -> List[str]:
    """按 label 值升序的类别名列表（下标 = label 值）。"""
    items = [(int(v), k) for k, v in _label_items(dataset)]
    items.sort()
    return [k for _, k in items]


def check_dataset_json_valid(dataset: dict, num_input_channels: Optional[int] = None) -> bool:
    problems = []
    for k in ("channel_names", "labels", "numTraining", "file_ending"):
        if k not in dataset:
            problems.append("缺少必需字段 %r" % k)
    if not problems:
        if num_input_channels is not None and len(dataset["channel_names"]) != num_input_channels:
            problems.append("channel_names 有 %d 个，期望 %d"
                            % (len(dataset["channel_names"]), num_input_channels))
        names = get_label_names(dataset)
        if names and names[0] != "background":
            problems.append("labels 必须包含 background=0（当前首项 %r）" % names[0])
        if dataset["int32"] if "int32" in dataset else False:
            problems.append("int32=true 不受支持")
    if problems:
        raise RuntimeError("dataset.json 校验未通过：\n  - " + "\n  - ".join(problems))
    return True
