# -*- coding: utf-8 -*-
"""
病例索引构建 + 数据质量校验 + 训练/验证/测试划分。

设计原则（与方案 v2.0 一致）：
  * 中心归属由**显式前缀映射**（config.center_prefix）决定，不靠猜。
  * C1 只用于 train/val；C2 只用于外部测试，绝不参与训练、验证与模型选择。
  * 划分按**病例级**固定随机种子，结果落盘（split.csv / split.json）以便复现。
  * 任何无法读通、标签全空、缺 PTV 的病例一律剔除并记录原因，不静默跳过。
"""
import csv
import json
import os
import random
import re

import numpy as np

from common import log

IMG_SUFFIX = "_img.npy"
LBL_SUFFIX = "_lbl.npy"


def _case_id_of(fname):
    return fname[: -len(IMG_SUFFIX)]


def _center_of(case_id, prefix_map):
    """按配置的前缀映射判定中心；多个前缀命中时取最长匹配。未命中返回 None。"""
    hits = [p for p in prefix_map if case_id.startswith(p)]
    if not hits:
        return None
    return prefix_map[max(hits, key=len)]


def _probe(case_id, ds_dir, n_channels, require_ptv):
    """
    轻量校验单个病例（只用 mmap 读必要通道，避免把 6MB×11 全载入内存）。
    返回 (ok: bool, info: dict, reason: str|None)
    """
    img_path = os.path.join(ds_dir, case_id + IMG_SUFFIX)
    lbl_path = os.path.join(ds_dir, case_id + LBL_SUFFIX)
    npz_path = os.path.join(ds_dir, case_id + ".npz")

    info = {"case_id": case_id, "image": img_path, "label": lbl_path, "npz": npz_path}

    for p, what in ((img_path, "image"), (lbl_path, "label")):
        if not os.path.exists(p):
            return False, info, "%s file missing: %s" % (what, p)

    try:
        img = np.load(img_path, mmap_mode="r")
    except Exception as e:
        return False, info, "image unreadable (%s: %s)" % (type(e).__name__, e)
    try:
        lbl = np.load(lbl_path, mmap_mode="r")
    except Exception as e:
        return False, info, "label unreadable (%s: %s)" % (type(e).__name__, e)

    info["img_shape"] = list(img.shape)
    info["lbl_shape"] = list(lbl.shape)

    if img.ndim != 3:
        return False, info, "image expected 3D (D,H,W), got ndim=%d" % img.ndim
    if lbl.ndim != 4:
        return False, info, "label expected 4D (C,D,H,W), got ndim=%d" % lbl.ndim
    if tuple(lbl.shape[1:]) != tuple(img.shape):
        return False, info, "spatial mismatch image%s vs label%s" % (img.shape, lbl.shape[1:])
    if lbl.shape[0] != n_channels:
        return False, info, "label channels %d != expected %d (1 background + %d ROI)" % (
            lbl.shape[0], n_channels, n_channels - 1)

    # 只用通道 1（PTV）与整体前景做判断，成本可控
    ptv = np.asarray(lbl[1])
    n_ptv = int(ptv.sum())
    info["ptv_voxels"] = n_ptv
    # 标签值合法性（PTV 通道 + 背景通道抽查）
    for c in (0, 1):
        u = np.unique(np.asarray(lbl[c]))
        if not set(u.tolist()).issubset({0, 1}):
            return False, info, "label channel %d has non-binary values %s" % (c, u.tolist()[:5])

    n_fg = int(sum(int(np.asarray(lbl[c]).sum()) for c in range(1, n_channels)))
    info["fg_voxels"] = n_fg

    if n_fg == 0:
        return False, info, "label is all-background (no structure rasterised)"
    if require_ptv and n_ptv == 0:
        return False, info, "PTV channel is empty"

    # 图像数值健全性（抽样，避免整卷载入）
    try:
        sub = np.asarray(img[:: max(1, img.shape[0] // 4)])
        if not np.isfinite(sub).all():
            return False, info, "image contains NaN/Inf"
        info["img_min"] = float(sub.min())
        info["img_max"] = float(sub.max())
        if info["img_max"] <= info["img_min"]:
            return False, info, "image is constant"
    except Exception as e:
        return False, info, "image content check failed (%s)" % e

    if not os.path.exists(npz_path):
        return False, info, "aux .npz missing (needed by centroid stage): %s" % npz_path

    return True, info, None


def build_index(cfg, verbose=True):
    """
    扫描 dataset_dir，构造有效病例索引。
    返回 dict: {"valid": [...], "invalid": [...], "counts": {...}}
    """
    ds_dir = cfg.dataset_dir
    if not os.path.isdir(ds_dir):
        raise FileNotFoundError(
            "dataset_dir 不存在: %s\n请先运行 `python main.py --config <cfg> --stage preprocess`，"
            "或检查 config 里的 workdir 设置。" % ds_dir)

    files = [f for f in os.listdir(ds_dir) if f.endswith(IMG_SUFFIX)]
    if not files:
        raise FileNotFoundError(
            "dataset_dir 中没有任何 *%s 文件: %s\n"
            "该目录可能指错了（例如指向了上一级 workdir）。" % (IMG_SUFFIX, ds_dir))

    n_channels = len(cfg.roi_names) + 1
    prefix_map = dict(cfg.center_prefix)
    exclude = set(cfg.get("exclude_ids") or [])

    valid, invalid = [], []
    for fname in sorted(files):
        cid = _case_id_of(fname)
        if cid in exclude:
            invalid.append({"case_id": cid, "reason": "excluded by config.exclude_ids"})
            continue
        center = _center_of(cid, prefix_map)
        if center is None:
            invalid.append({"case_id": cid,
                            "reason": "center unmapped: case_id 不匹配 center_prefix 中任何前缀 %s"
                                      % list(prefix_map)})
            continue
        ok, info, reason = _probe(cid, ds_dir, n_channels, cfg.require_ptv)
        info["center"] = center
        if ok:
            valid.append(info)
        else:
            invalid.append({"case_id": cid, "center": center, "reason": reason})

    counts = {}
    for c in valid:
        counts[c["center"]] = counts.get(c["center"], 0) + 1

    idx = {"valid": valid, "invalid": invalid, "counts": counts,
           "dataset_dir": ds_dir, "n_channels": n_channels}

    # 落盘索引明细，便于排查“为什么某例被剔除”
    try:
        os.makedirs(cfg.workdir, exist_ok=True)
        with open(os.path.join(cfg.workdir, "data_index.json"), "w", encoding="utf-8") as f:
            json.dump({"dataset_dir": ds_dir, "n_channels": n_channels,
                       "counts": counts,
                       "valid": [{"case_id": c["case_id"], "center": c["center"],
                                  "img_shape": c["img_shape"], "lbl_shape": c["lbl_shape"],
                                  "ptv_voxels": c["ptv_voxels"], "fg_voxels": c["fg_voxels"]}
                                 for c in valid],
                       "invalid": invalid}, f, ensure_ascii=False, indent=2)
    except Exception as e:      # 写盘失败不应阻断训练
        log.warning("写入 data_index.json 失败: %s", e)

    if verbose:
        log.info("数据集扫描: %s", ds_dir)
        log.info("  找到 *_img.npy: %d 个", len(files))
        log.info("  有效病例: %d  无效/剔除: %d", len(valid), len(invalid))
        for k, v in sorted(counts.items()):
            log.info("  中心 %s: %d 例", k, v)
        if invalid:
            for r in invalid[:20]:
                log.warning("  剔除 %s  [%s]  %s", r["case_id"], r.get("center", "?"), r["reason"])
            if len(invalid) > 20:
                log.warning("  ... 另有 %d 例被剔除，详见 workdir/data_index.json", len(invalid) - 20)
        if valid:
            ex = valid[0]
            log.info("  示例: %s (center=%s, img=%s, lbl=%s, PTV=%.0f vox)",
                     ex["case_id"], ex["center"], ex["img_shape"], ex["lbl_shape"], ex["ptv_voxels"])

    return idx


def make_splits(cfg, index):
    """
    生成 train/val/test 三份病例 ID 列表。
      * 若 config.train_ids / val_ids / test_ids 均已给出，则校验后直接采用（显式模式）。
      * 否则自动划分：C1 -> train/val（按 val_ratio，固定种子）；C2 -> test。
    强制约束：
      * train/val 只能来自训练中心（cfg.train_center，默认 C1）
      * test 只能来自外部测试中心（cfg.test_center，默认 C2）
      * 三者两两不相交
    """
    train_center = cfg.train_center
    test_center = cfg.test_center
    valid = index["valid"]
    by_center = {}
    for c in valid:
        by_center.setdefault(c["center"], []).append(c["case_id"])

    explicit = bool(cfg.train_ids) or bool(cfg.val_ids) or bool(cfg.test_ids)
    if explicit:
        train_ids = list(cfg.train_ids or [])
        val_ids = list(cfg.val_ids or [])
        test_ids = list(cfg.test_ids or [])
        known = {c["case_id"]: c["center"] for c in valid}
        missing = [i for i in (train_ids + val_ids + test_ids) if i not in known]
        if missing:
            raise ValueError(
                "config 里列出的病例不在有效病例集中（共 %d 个）: %s\n"
                "可能原因：文件名前缀不符、该例被数据校验剔除、或 config 与 dataset 不配套。"
                % (len(missing), missing[:10]))
        bad = [i for i in train_ids + val_ids if known[i] != train_center]
        if bad:
            raise ValueError("train/val 中出现非 %s 中心病例: %s" % (train_center, bad[:10]))
        bad = [i for i in test_ids if known[i] != test_center]
        if bad:
            raise ValueError("test 中出现非 %s 中心病例: %s" % (test_center, bad[:10]))
        mode = "explicit(config)"
    else:
        c_train_pool = sorted(by_center.get(train_center, []))
        if not c_train_pool:
            raise ValueError(
                "训练中心 %s 没有任何有效病例（center_prefix=%s）。请检查数据与 center_prefix 配置。"
                % (train_center, dict(cfg.center_prefix)))
        rng = random.Random(cfg.split_seed)
        pool = list(c_train_pool)
        rng.shuffle(pool)
        n_val = int(round(len(pool) * cfg.val_ratio))
        n_val = max(1, min(n_val, len(pool) - 1)) if len(pool) > 1 else 0
        val_ids = sorted(pool[:n_val])
        train_ids = sorted(pool[n_val:])
        test_ids = sorted(by_center.get(test_center, []))
        mode = "auto(seed=%d, val_ratio=%.2f)" % (cfg.split_seed, cfg.val_ratio)

    # 交叉检查
    s_tr, s_va, s_te = set(train_ids), set(val_ids), set(test_ids)
    if s_tr & s_va:
        raise ValueError("train 与 val 存在重叠病例: %s" % sorted(s_tr & s_va)[:10])
    if s_tr & s_te:
        raise ValueError("train 与 test 存在重叠病例（严禁外部测试集参与训练）: %s" % sorted(s_tr & s_te)[:10])
    if s_va & s_te:
        raise ValueError("val 与 test 存在重叠病例: %s" % sorted(s_va & s_te)[:10])
    if not train_ids:
        raise ValueError("训练集为空。请检查数据与 center_prefix / train_center 配置。")

    splits = {"train": train_ids, "val": val_ids, "test": test_ids, "mode": mode,
              "train_center": train_center, "test_center": test_center}
    return splits


def assert_nonempty(splits, require_val=True):
    """在创建 DataLoader 之前调用，给出可读的中文错误而不是 num_samples=0。"""
    problems = []
    if len(splits["train"]) == 0:
        problems.append("训练集为空（train=0）")
    if require_val and len(splits["val"]) == 0:
        problems.append("验证集为空（val=0）：无法做模型选择，请增大 val_ratio 或调整 split")
    if len(splits["test"]) == 0:
        problems.append("外部测试集为空（test=0）：请确认 %s 中心数据是否存在" % splits["test_center"])
    if problems:
        raise RuntimeError(
            "数据划分检查未通过：\n  - " + "\n  - ".join(problems) +
            "\n（病例划分结果见 workdir/split.csv；若 config.train_ids 等显式给出，请检查是否写错。）")
    return True


def save_splits(cfg, index, splits):
    """把索引与划分落盘，便于复现与论文附录引用。"""
    wd = cfg.workdir
    os.makedirs(wd, exist_ok=True)
    info = {c["case_id"]: c for c in index["valid"]}

    split_of = {}
    for k in ("train", "val", "test"):
        for cid in splits[k]:
            split_of[cid] = k

    csv_path = os.path.join(wd, "split.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "center", "split", "img_shape", "lbl_shape",
                    "ptv_voxels", "fg_voxels", "image_path", "label_path"])
        for cid in sorted(split_of):
            c = info[cid]
            w.writerow([cid, c["center"], split_of[cid],
                        "x".join(map(str, c["img_shape"])),
                        "x".join(map(str, c["lbl_shape"])),
                        c["ptv_voxels"], c["fg_voxels"], c["image"], c["label"]])

    summary = {
        "mode": splits["mode"],
        "dataset_dir": index["dataset_dir"],
        "n_channels": index["n_channels"],
        "roi_names": list(cfg.roi_names),
        "train_center": splits["train_center"],
        "test_center": splits["test_center"],
        "counts": {k: len(splits[k]) for k in ("train", "val", "test")},
        "center_counts_valid": index["counts"],
        "n_invalid": len(index["invalid"]),
        "invalid": index["invalid"],
        "train_ids": splits["train"],
        "val_ids": splits["val"],
        "test_ids": splits["test"],
        "split_seed": cfg.split_seed,
        "val_ratio": cfg.val_ratio,
    }
    json_path = os.path.join(wd, "split.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log.info("划分已保存: %s ; %s", csv_path, json_path)
    return csv_path, json_path
