# -*- coding: utf-8 -*-
"""命交叉验证划分（对应 nnUNetv2 的 ``splits_final.json``）。

nnUNetv2 的划分文件是一个 **list**，每项 ``{"train": [...], "val": [...]}`` 代表一个 fold。
本项目只有 1 个 fold（fold_0），因为外部中心 C2 已充当独立测试集，不做内部交叉验证；
训练中心 C1 内部再按 ``val_ratio`` 划一小组验证集，用于挑 best checkpoint。

与旧实现的一致性：旧代码是

    pool = sorted(C1 有效病例); random.Random(seed).shuffle(pool)
    n_val = round(len(pool) * val_ratio); val = sorted(pool[:n_val]); train = sorted(pool[n_val:])

这里逐步照搬，因此只要病例集合相同，划分结果逐字相同。
"""
import json
import os
import random
from typing import Dict, List, Optional, Sequence


def train_case_ids(dataset_json: dict, file_ending: Optional[str] = None) -> List[str]:
    """从 ``dataset.json`` 取**训练**病例 id，排除 ``imagesTs``。

    ``dataset.json`` 的 ``images`` 字段同时收录 ``imagesTr``（训练中心 C1）与
    ``imagesTs``（外部测试中心 C2），而测试病例在本研究里也带 ``labelsTs`` 标注
    （要算外部测试指标），因此**不能用"有没有 label"判断训练集**，只能按路径前缀。
    漏掉这个过滤会把测试病例划进 train/val，导致训练时报"没有预处理文件"
    （预处理阶段只处理 imagesTr）。
    """
    fe = file_ending or dataset_json.get("file_ending", ".nii.gz")
    out: List[str] = []
    for e in dataset_json.get("images", []) or []:
        img = e.get("image")
        if isinstance(img, (list, tuple)):
            img = img[0] if img else None
        if not img:
            continue
        rel = str(img).replace("\\", "/")
        if rel.startswith("imagesTs/") or "/imagesTs/" in "/" + rel:
            continue
        cid = os.path.basename(rel)
        if cid.endswith(fe):
            cid = cid[: -len(fe)]
        if cid.endswith("_0000"):
            cid = cid[:-5]
        out.append(cid)
    return sorted(out)


def make_splits(case_ids: Sequence[str], val_ratio: float = 0.15, seed: int = 42) -> List[dict]:
    pool = sorted(case_ids)
    if len(pool) < 2:
        return [{"train": pool, "val": []}]
    rng = random.Random(int(seed))
    shuffled = list(pool)
    rng.shuffle(shuffled)
    n_val = int(round(len(shuffled) * float(val_ratio)))
    n_val = max(1, min(n_val, len(shuffled) - 1))
    return [{"train": sorted(shuffled[n_val:]), "val": sorted(shuffled[:n_val])}]


def make_kfold_splits(case_ids: Sequence[str], k: int = 5, seed: int = 42) -> List[dict]:
    """需要真交叉验证时用（nnUNetv2 默认 5 折）。"""
    pool = sorted(case_ids)
    rng = random.Random(int(seed))
    shuffled = list(pool)
    rng.shuffle(shuffled)
    folds = []
    for i in range(int(k)):
        val = sorted(shuffled[i::int(k)])
        train = sorted(set(shuffled) - set(val))
        folds.append({"train": train, "val": val})
    return folds


def load_splits_from_legacy(path: str, case_ids: Optional[Sequence[str]] = None) -> List[dict]:
    """从旧实现导出的 ``workdir/split.json`` 取回 train/val，保证实验可复现。

    旧文件形如 ``{"train_ids": [...], "val_ids": [...], "test_ids": [...]}``。
    """
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    train = list(d.get("train_ids") or d.get("train") or [])
    val = list(d.get("val_ids") or d.get("val") or [])
    if not train and not val:
        raise ValueError("%s 里没有 train_ids / val_ids" % path)
    if case_ids is not None:
        keep = set(case_ids)
        dropped = [c for c in train + val if c not in keep]
        if dropped:
            raise ValueError("旧划分里有 %d 例不在当前数据集：%s"
                             % (len(dropped), dropped[:8]))
    return [{"train": train, "val": val}]


def save_splits(splits: List[dict], path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=4, ensure_ascii=False)
        f.write("\n")
    return path


def load_splits(path: str) -> List[Dict]:
    if not os.path.isfile(path):
        raise FileNotFoundError("找不到 splits_final.json：%s" % path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
