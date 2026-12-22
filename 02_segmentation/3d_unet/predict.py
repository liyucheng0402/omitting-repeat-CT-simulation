# -*- coding: utf-8 -*-
"""
推理（在外部测试中心 C2 上跑分割）。

TTA（翻转 + 概率平均 + PTV 多数投票）的实现在仓库根 ``iso_tta.py``，
与 ``Swin_UNETR`` / ``nnunetv2`` 共用同一份，改一处三边同时生效。

输出 workdir/predictions/{case_id}.npz：
    prob      : (C,D,H,W) float32  各结构概率（multi_label: sigmoid；否则 softmax）
    pred      : (D,H,W) uint8      argmax 类别图（仅供可视化对照）
    ptv       : (D,H,W) uint8      PTV 二值 mask（centroid 阶段优先用它，避免 argmax 吞并）
    roi_names : (C,) 结构名
    spacing   : (3,) 推理网格体素间距（= cfg.target_spacing）
    tta_flips : 标量              0 = 未开 TTA；>0 = 实际用了几种翻转
    仅 TTA 时额外写：
    prob_tta_mean     : 与 prob 同值（保留旧键，历史脚本可直接对照）
    ptv_vote_fraction : (D,H,W) float32  每体素被判为 PTV 的比例（质心置信度代理）
"""
import os

import numpy as np
import torch
from monai.data import DataLoader, Dataset

import dataset_index
from common import log, set_log_dir
from config import resolve_device
from data_transforms import build_infer_transforms
from iso_tta import describe, predict_volume, resolve_flip_sets


def load_model(cfg, device):
    """加载权重；优先 cfg.ckpt_path（非空时），否则 workdir/checkpoints/best_model.pt。"""
    path = str(cfg.get("ckpt_path") or "").strip()
    if not path:
        path = os.path.join(cfg.workdir, "checkpoints", "best_model.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(
            "找不到模型权重: %s\n请先运行 --stage train，或在 config 里设置 ckpt_path。" % path)
    # weights_only=False：检查点自带 random/numpy 的 RNG 状态（断点续训用），
    # 属于本程序自己产出的文件，可安全反序列化
    ck = torch.load(path, map_location="cpu", weights_only=False)
    out_channels = int(ck.get("out_channels", len(cfg.roi_names) + 1))
    roi_names = list(ck.get("roi_names", cfg.roi_names))
    if not roi_names or roi_names[0] != "PTV":
        raise ValueError("权重内 roi_names 第 1 项不是 PTV（%r），与 centroid 约定不符" % (roi_names[:3],))

    from train import build_model
    from preprocess import dataset_geometry_version
    model = build_model(cfg, out_channels)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    cur_ver = int(dataset_geometry_version(cfg))
    ck_ver = int(ck.get("preprocess_version", 1))     # 缺字段 = v2 之前的老检查点
    if ck_ver != cur_ver:
        log.warning("权重的数据集几何版本 v%d 与当前数据 v%d 不一致：体素网格已变，"
                    "预测结果不可用。请用当前数据重新训练（或回退到配套的数据集）。", ck_ver, cur_ver)
    log.info("载入权重 %s (epoch=%s, val_dice=%s, multi_label=%s, 几何版本=v%s)",
             path, ck.get("epoch"), ck.get("dice"), ck.get("multi_label"), ck_ver)
    return model, out_channels, roi_names, path, ck


def test_cases(cfg):
    """外部测试集病例：经同一套数据校验后、属于 test_center、且未被 config 过滤。"""
    index = dataset_index.build_index(cfg, verbose=False)
    ids = [c["case_id"] for c in index["valid"] if c["center"] == cfg.test_center]
    if cfg.test_ids:
        want = set(cfg.test_ids)
        ids = [i for i in ids if i in want]
    invalid = [r for r in index["invalid"] if r.get("center") == cfg.test_center]
    if invalid:
        log.warning("外部测试中心有 %d 例未通过数据校验（无法评估，已跳过）：%s",
                    len(invalid), [(r["case_id"], r["reason"]) for r in invalid][:5])
    if not ids:
        raise RuntimeError(
            "外部测试集为空：center=%s 下没有可用病例。详见 workdir/data_index.json" % cfg.test_center)
    return ids


def run(cfg):
    set_log_dir(cfg.workdir)
    device = resolve_device(cfg)
    model, out_channels, roi_names, ckpt, ck = load_model(cfg, device)

    ids = test_cases(cfg)
    ds_dir = cfg.dataset_dir
    ds = Dataset(data=[{"image": os.path.join(ds_dir, c + "_img.npy")} for c in ids],
                 transform=build_infer_transforms(cfg))
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=int(cfg.num_workers))

    out_dir = os.path.join(cfg.workdir, "predictions")
    os.makedirs(out_dir, exist_ok=True)
    multi = bool(cfg.get("multi_label", True))
    spacing = np.asarray(cfg.target_spacing, dtype=np.float64)

    # TTA：0 = 关；>0 = 开。口径由 tta_mode / tta_axes 决定（见 iso_tta.py）：
    #   legacy  -> 旧顺序取前 N 种（含 W 轴）
    #   mirror  -> tta_axes 的全部组合（tta_axes=[0,1] 是 D/H 共 4 路，不含 W）
    tta_flips = int(cfg.get("tta_flips", 0))
    tta_mode = str(cfg.get("tta_mode", "legacy") or "legacy")
    tta_axes = tuple(int(a) for a in (cfg.get("tta_axes") or (0, 1, 2)))
    if tta_flips > 0:
        log.info("TTA 开启（%s）：%s", tta_mode, describe(resolve_flip_sets(tta_flips, tta_axes, tta_mode)))
    else:
        log.info("TTA 关闭：单次推理")

    # ckpt 元信息：随每例预测写盘，保证预测结果与权重可追溯
    ckpt_meta = {
        "ckpt_path": str(ckpt),
        "ckpt_epoch": int(ck.get("epoch", -1)) if isinstance(ck.get("epoch"), (int, float)) else -1,
        "ckpt_val_dice": float(ck.get("dice", float("nan"))) if ck.get("dice") is not None else float("nan"),
        "ckpt_best_dice": float(ck.get("best_dice", float("nan"))) if ck.get("best_dice") is not None else float("nan"),
        "preprocess_version": int(ck.get("preprocess_version", -1)) if ck.get("preprocess_version") is not None else -1,
    }

    for i, batch in enumerate(loader):
        cid = ids[i]
        # batch["image"] 是 (1,C,D,H,W)，已在 SpatialPadd 后；prob 与它同形状
        out = predict_volume(model, batch["image"], patch_size=cfg.patch_size,
                             sw_batch=int(cfg.val_sw_batch), multi_label=multi,
                             tta_flips=tta_flips, tta_axes=tta_axes, tta_mode=tta_mode,
                             device=device)
        prob, ptv, n_tta = out["prob"], out["ptv"], int(out["tta_flips"])

        save_kw = dict(prob=prob, pred=out["pred"], ptv=ptv,
                       roi_names=np.asarray(roi_names), spacing=spacing,
                       ckpt_epoch=np.int64(ckpt_meta["ckpt_epoch"]),
                       ckpt_val_dice=np.float64(ckpt_meta["ckpt_val_dice"]),
                       ckpt_best_dice=np.float64(ckpt_meta["ckpt_best_dice"]),
                       preprocess_version=np.int64(ckpt_meta["preprocess_version"]),
                       tta_flips=np.int64(n_tta))
        if n_tta:
            save_kw["prob_tta_mean"] = prob
            save_kw["ptv_vote_fraction"] = out["ptv_vote"]

        np.savez_compressed(os.path.join(out_dir, cid + ".npz"), **save_kw)
        log.info("预测完成 %s (%d/%d)  PTV 体素=%d  TTA=%s  ckpt_epoch=%s",
                 cid, i + 1, len(ids), int(ptv.sum()),
                 ("%d flip" % n_tta) if n_tta else "off", ckpt_meta["ckpt_epoch"])
    log.info("推理结束，共 %d 例 -> %s", len(ids), out_dir)
    return out_dir
