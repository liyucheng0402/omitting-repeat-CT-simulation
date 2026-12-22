# -*- coding: utf-8 -*-
"""路径解析（对应 ``nnunetv2.paths``）。

只做"数据集名 → 目录"的翻译，不碰数据本身。
"""
import json
import os
from typing import Dict, List, Optional, Tuple

from . import configuration


def get_dataset_name_from_id(dataset_id) -> str:
    return configuration.resolve_dataset_id(dataset_id)


def join_raw(dataset_name: str) -> str:
    return os.path.join(configuration.nnUNet_raw, dataset_name)


def join_preprocessed(dataset_name: str) -> str:
    return os.path.join(configuration.nnUNet_preprocessed, dataset_name)


def join_results(dataset_name: str) -> str:
    return os.path.join(configuration.nnUNet_results, dataset_name)


def get_dataset_json_path(dataset_name: str, which: str = "raw") -> str:
    base = {"raw": join_raw, "preprocessed": join_preprocessed,
            "results": join_results}[which](dataset_name)
    return os.path.join(base, "dataset.json")


def read_dataset_json(dataset_name: str, which: str = "raw") -> dict:
    p = get_dataset_json_path(dataset_name, which)
    if not os.path.isfile(p):
        raise FileNotFoundError(
            "找不到 dataset.json：%s\n"
            "先运行 nnUNetv2_convert_raw（把 DICOM 转成 nnUNet_raw 结构）。" % p)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def get_case_identifiers(folder: str, file_ending: str = ".nii.gz") -> List[str]:
    """目录下的病例 ID（去掉 ``_0000`` 通道后缀与扩展名），升序。"""
    if not os.path.isdir(folder):
        return []
    ids = set()
    for f in os.listdir(folder):
        if not f.endswith(file_ending):
            continue
        stem = f[: -len(file_ending)]
        if stem.endswith("_0000"):
            stem = stem[:-5]
        ids.add(stem)
    return sorted(ids)


def get_filenames_of_train_images_and_targets(dataset_json: dict, dataset_name: str) -> Dict[str, dict]:
    """返回 ``{case_id: {"image": [...], "label": "..."}}``（nnUNetv2 同名函数语义）。"""
    fe = dataset_json.get("file_ending", ".nii.gz")
    raw = join_raw(dataset_name)
    n_ch = configuration.determine_num_input_channels(dataset_json)
    out = {}
    for c in dataset_json.get("images", []):
        img = c["image"] if isinstance(c["image"], (list, tuple)) else [c["image"]]
        cid = os.path.basename(img[0])[: -len(fe)]
        if cid.endswith("_0000"):
            cid = cid[:-5]
        out[cid] = {
            "image": [os.path.join(raw, p) for p in img],
            "label": os.path.join(raw, c["label"]) if c.get("label") else None,
            "n_channels": n_ch,
        }
    return out


def get_output_folder(dataset_name: str, trainer_name: str, plans_identifier: str,
                      configuration_name: str, fold: int) -> str:
    """``nnUNet_results/<dataset>/<trainer>__<plans>__<config>/fold_<n>``"""
    run_dir = "%s__%s__%s" % (trainer_name, plans_identifier, configuration_name)
    return os.path.join(join_results(dataset_name), run_dir, "fold_%s" % fold)


def get_trainer_run_dir(dataset_name: str, trainer_name: str, plans_identifier: str,
                        configuration_name: str) -> str:
    run_dir = "%s__%s__%s" % (trainer_name, plans_identifier, configuration_name)
    return os.path.join(join_results(dataset_name), run_dir)


def get_plans_path(dataset_name: str, plans_identifier: str = configuration.DEFAULT_PLANS_IDENTIFIER,
                   which: str = "preprocessed") -> str:
    base = join_preprocessed(dataset_name) if which == "preprocessed" else join_results(dataset_name)
    return os.path.join(base, plans_identifier + ".json")


def get_splits_path(dataset_name: str) -> str:
    return os.path.join(join_preprocessed(dataset_name), "splits_final.json")


def load_splits(dataset_name: str) -> List[dict]:
    p = get_splits_path(dataset_name)
    if not os.path.isfile(p):
        raise FileNotFoundError(
            "找不到 splits_final.json：%s\n"
            "先运行 nnUNetv2_plan_and_preprocess（会自动按 plan 生成划分）。" % p)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def find_dataset_folder(dataset_id) -> Optional[str]:
    """按 ID 在 ``nnUNet_raw`` 下找 DatasetXXX_* 目录。"""
    name = configuration.resolve_dataset_id(dataset_id)
    if os.path.isdir(join_raw(name)):
        return name
    prefix = "Dataset%03d_" % int(str(dataset_id).split("_")[0]) if not str(dataset_id).startswith("Dataset") \
        else "Dataset" + str(dataset_id)[7:10] + "_"
    hits = [d for d in os.listdir(configuration.nnUNet_raw)
            if d.startswith(prefix) and os.path.isdir(os.path.join(configuration.nnUNet_raw, d))]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        raise RuntimeError("ID %s 匹配到多个数据集目录：%s" % (dataset_id, hits))
    raise FileNotFoundError(
        "nnUNet_raw 下找不到 %s。现有：%s" % (
            prefix, os.listdir(configuration.nnUNet_raw) if os.path.isdir(configuration.nnUNet_raw) else []))


def list_datasets() -> List[Tuple[str, str]]:
    """返回 ``[(dataset_folder_name, path)]``。"""
    root = configuration.nnUNet_raw
    if not os.path.isdir(root):
        return []
    return sorted((d, os.path.join(root, d)) for d in os.listdir(root)
                  if d.startswith("Dataset") and os.path.isdir(os.path.join(root, d)))
