# -*- coding: utf-8 -*-
"""
训练入口。

流程：
    build_index -> make_splits -> assert_nonempty -> preflight(真实取一个 batch)
    -> DataLoader -> (可选)断点续训 -> 训练循环 -> 每 val_every 验证
    -> 保存 best/last（last 含完整训练状态）+ metrics.csv

标签口径（multi_label=True，默认）：
    每个结构独立二分类（sigmoid），标签 (C,D,H,W) multi-hot，loss/metric 均忽略背景通道。
    原因见 data_transforms.py 顶部说明：真实数据里 CTV 几乎完全包含于 PTV，
    softmax+argmax 会把 CTV 体素判给 PTV，导致 CTV 恒为 0。

断点续训（本文件 3 个函数 + run() 内两段）
    save_training_state()  原子写入 last_model.pt：模型/优化器/epoch/历史最优 best/
                           累计耗时/四个随机数状态/数据划分指纹/结构 meta
    load_training_state()  读回并做兼容性校验（通道数、ROI 顺序、patch、multi_label、
                           网络结构），不匹配时报可读错误而不是崩在 load_state_dict
    resolve_resume()       把 cfg.resume(bool|"auto") 与 cfg.resume_from 解析成具体路径
    resume=false          从头训练（若存在 last_model.pt 会提示如何续训）
    resume=true           必须存在 last_model.pt，否则报错
    resume=auto           存在就续训，不存在就从头
    命令行 --resume 等价于把 resume 强制设为 true。
"""
import csv
import hashlib
import json
import os
import random
import time

import numpy as np
import torch
from monai.data import DataLoader, Dataset
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.nets import UNet
from monai.utils import set_determinism

import dataset_index
from centroid_loss import CentroidLoss
from common import log, set_log_dir
from config import resolve_device
from data_transforms import build_eval_transforms, build_train_transforms
from preprocess import dataset_geometry_version


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
def build_model(cfg, out_channels):
    arch = str(cfg.get("arch", "monai_unet")).strip().lower()
    if arch in ("monai_unet", "unet", ""):
        return UNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=out_channels,
            channels=list(cfg.channels),
            strides=list(cfg.strides),
            num_res_units=int(cfg.num_res_units),
            norm=cfg.norm,
        )
    if arch in ("medicalnet_r18_unet", "mednet_r18_unet", "resnet18_unet"):
        from resnet_unet3d import build_medicalnet_unet
        model, info = build_medicalnet_unet(
            out_channels=out_channels,
            pretrained_path=str(cfg.get("pretrained_encoder") or ""),
            norm=str(cfg.get("norm", "INSTANCE")),
            verbose=True,
        )
        if info:
            log.info("MedicalNet 预训练加载: 编码器 %d/%d 键命中, 参数命中 %.1f%%",
                     info["n_matched"], info["n_encoder_keys"], info["param_match_rate"] * 100)
        else:
            log.info("MedicalNet R18 主干：随机初始化（未指定 pretrained_encoder）")
        return model
    if arch in ("plainconv6", "plainconv", "nnunet6", "nnunet_unet"):
        # nnU-Net 风格 6 层 PlainConvUNet（网络深度单变量对照）
        from plainconv_unet import build_plainconv_unet
        model = build_plainconv_unet(out_channels, cfg)
        log.info("PlainConvUNet: stages=%d features=%s strides=%s",
                 len(list(cfg.channels)), list(cfg.channels),
                 cfg.get("arch_strides") or "isotropic")
        return model
    raise ValueError("未知 arch: %r（可选 monai_unet / medicalnet_r18_unet / plainconv6）"
                     % arch)


def build_loss(cfg, out_channels):
    if cfg.get("multi_label", True):
        # 逐结构独立 sigmoid + BCE + soft Dice；背景通道不计入
        return DiceCELoss(sigmoid=True, softmax=False, to_onehot_y=False,
                          include_background=False, squared_pred=True, batch=True)
    # 旧口径（单标签 softmax），仅作对照
    return DiceCELoss(softmax=True, to_onehot_y=True,
                      include_background=True, squared_pred=True)


def _pred_for_loss(logits, cfg):
    return logits


def deep_sup_loss(logits, y, loss_fn, cfg):
    """深监督损失：多尺度输出按 1/2^i 加权平均（nnU-Net 口径）。

    模型在 train 模式下返回 [全分辨率, 1/2, 1/4, ...]；eval 模式只返回单张量，
    所以这里对 list/tuple 才做加权，其余直接走原损失，保证 predict/evaluate 不变。
    """
    if not isinstance(logits, (list, tuple)):
        return loss_fn(logits, y)
    weights = cfg.get("ds_weights")
    if not weights or len(weights) != len(logits):
        weights = [1.0 / (2 ** i) for i in range(len(logits))]
    wsum = float(sum(weights))
    total = 0.0
    for w, o in zip(weights, logits):
        yy = y if tuple(o.shape[2:]) == tuple(y.shape[2:]) else torch.nn.functional.interpolate(
            y, size=o.shape[2:], mode="nearest")
        total = total + float(w) * loss_fn(o, yy)
    return total / wsum


def total_loss(logits, y, loss_fn, cfg, centroid_loss=None):
    """总损失 = 深监督 DiceCE + λ·可微质心距离² + μ·体积正则。

    质心项只作用于 PTV 通道（通道 1，通道 0 为背景），概率取 sigmoid 后的主输出。
    λ/μ 由 cfg.centroid_lambda / cfg.centroid_mu 控制（默认 0 = 不启用）。
    """
    base = deep_sup_loss(logits, y, loss_fn, cfg)
    lam = float(cfg.get("centroid_lambda", 0.0))
    mu = float(cfg.get("centroid_mu", 0.0))
    if (lam <= 0 and mu <= 0) or centroid_loss is None:
        return base

    main = logits[0] if isinstance(logits, (list, tuple)) else logits
    # 通道约定：0=背景，1=PTV（roi_names[0]=PTV，加背景后 PTV 在通道 1）
    ptv_prob = torch.sigmoid(main[:, 1:2])          # (B,1,D,H,W) PTV 概率
    ptv_gt = y[:, 1]                                 # (B,D,H,W) PTV 金标准
    cent_dist, vol_err = centroid_loss(ptv_prob, ptv_gt)   # mm, 体素数

    # 关键 1：patch 可能被裁成纯背景（PTV 体素=0），质心/体积项无定义，
    # 用有效掩码置 0，避免 rel_vol 除零爆炸。
    gt_counts = ptv_gt.sum(dim=(1, 2, 3))            # (B,)
    valid = gt_counts > 0

    # 关键 2（核心修正）：PTV 若被 patch 边界截断（贴边），则 patch 内 PTV 质心
    # ≠ 完整 PTV 质心，质心项会优化一个错误的有偏目标，反而拖垮分割。
    # 对贴边的样本跳过质心损失（只用 DiceCE），保证质心项只在 PTV 完整可见时生效。
    def touches_edge(mask):
        # mask: (D,H,W) bool，检测非零体素是否触及 6 个边界中的任一
        nz = torch.nonzero(mask > 0.5)
        if len(nz) == 0:
            return True
        D, H, W = mask.shape
        return bool((nz[:, 0].min() == 0) or (nz[:, 0].max() == D - 1) or
                    (nz[:, 1].min() == 0) or (nz[:, 1].max() == H - 1) or
                    (nz[:, 2].min() == 0) or (nz[:, 2].max() == W - 1))

    edge_flags = torch.tensor([touches_edge(ptv_gt[b]) for b in range(ptv_gt.shape[0])],
                              device=ptv_gt.device, dtype=torch.bool)
    use_centroid = valid & (~edge_flags)             # 非空 且 不贴边

    if use_centroid.any():
        rel_vol_err = vol_err / (gt_counts + 1e-6)
        cent_term = cent_dist[use_centroid].mean()
        vol_term = rel_vol_err[use_centroid].mean()
    else:
        cent_term = vol_err.new_zeros(())
        vol_term = vol_err.new_zeros(())

    total = base
    if lam > 0:
        total = total + lam * cent_term                 # 质心距离 mm
    if mu > 0:
        total = total + mu * vol_term                   # 相对体积误差
    return total


def batch_target(batch, cfg):
    """返回与 logits 同形状、可直接喂 loss/metric 的目标张量。"""
    y = batch["label"]
    return y.float()


# --------------------------------------------------------------------------- #
# 断点续训：状态保存 / 读取 / 解析
# --------------------------------------------------------------------------- #
def _split_fingerprint(splits):
    """训练/验证名单的指纹。名单变了（例如重跑划分、增删病例）就不该续训。"""
    s = "|".join(splits["train"]) + "#" + "|".join(splits["val"])
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:12]


def _rng_state():
    st = {"python": random.getstate(), "numpy": np.random.get_state(),
          "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        try:
            st["cuda"] = torch.cuda.get_rng_state_all()
        except Exception:
            pass
    return st


def _restore_rng_state(st):
    """尽力恢复随机数状态；失败只警告（影响严格可复现，不影响训练正确性）。"""
    if not st:
        return False
    try:
        if "python" in st:
            random.setstate(st["python"])
        if "numpy" in st:
            np.random.set_state(st["numpy"])
        if "torch" in st:
            torch.set_rng_state(st["torch"])
        if "cuda" in st and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda"])
        return True
    except Exception as e:
        log.warning("随机数状态恢复失败（仅影响可复现性）: %s", e)
        return False


def save_training_state(path, *, model, optimizer, epoch, best_dice, mean_dice, train_loss,
                        val_loss, per_roi_dice, cfg, splits, out_channels, roi_names, elapsed):
    """把完整训练状态**原子**写入 path（先写 .tmp 再 os.replace，避免中断留半截文件）。"""
    payload = {
        "format": "iso-train-state/2",
        "epoch": int(epoch),
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "dice": float(mean_dice) if mean_dice is not None else float("nan"),
        # best_dice 是历史最优，独立于本轮 dice：续训后 best 不会被 last 的较差值覆盖
        "best_dice": float(best_dice),
        "train_loss": float(train_loss) if train_loss is not None else None,
        "val_loss": float(val_loss) if val_loss is not None else None,
        "per_roi_dice": per_roi_dice,
        "elapsed_seconds": float(elapsed),
        "rng": _rng_state(),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        # ---- 兼容性校验用 meta ----
        "out_channels": int(out_channels),
        "roi_names": list(roi_names),
        "multi_label": bool(cfg.get("multi_label", True)),
        "arch": str(cfg.get("arch", "monai_unet")),
        "patch_size": list(cfg.patch_size),
        "channels": list(cfg.channels),
        "strides": list(cfg.strides),
        "num_res_units": int(cfg.num_res_units),
        "norm": str(cfg.norm),
        "target_spacing": list(cfg.target_spacing),
        "preprocess_version": int(dataset_geometry_version(cfg)),
        "split_fingerprint": _split_fingerprint(splits),
        "n_train": len(splits["train"]),
        "n_val": len(splits["val"]),
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_training_state(path, cfg, out_channels, roi_names):
    """读回并校验；不匹配时报可读错误，而不是崩在 load_state_dict。"""
    if not os.path.exists(path):
        raise FileNotFoundError(
            "续训失败：找不到检查点 %s\n"
            "（resume=true 需要 workdir/checkpoints/last_model.pt 已存在）" % path)
    # weights_only=False：本文件由本程序产生，且含 random/numpy 的 RNG 状态
    st = torch.load(path, map_location="cpu", weights_only=False)

    problems = []
    if int(st.get("out_channels", -1)) != int(out_channels):
        problems.append("输出通道 %s != 当前 %d" % (st.get("out_channels"), out_channels))
    if list(st.get("roi_names") or []) != list(roi_names):
        problems.append("roi_names 不一致：%s vs %s" % (st.get("roi_names"), list(roi_names)))
    if bool(st.get("multi_label", True)) != bool(cfg.get("multi_label", True)):
        problems.append("multi_label 不一致：%s vs %s"
                        % (st.get("multi_label"), cfg.get("multi_label")))
    if list(st.get("patch_size") or []) != list(cfg.patch_size):
        problems.append("patch_size 不一致：%s vs %s" % (st.get("patch_size"), cfg.patch_size))
    # 老检查点没有 arch 字段，一律视为 monai_unet
    ck_arch = str(st.get("arch", "monai_unet"))
    cur_arch = str(cfg.get("arch", "monai_unet"))
    if ck_arch != cur_arch:
        problems.append("网络架构不一致：检查点 %s，当前 %s" % (ck_arch, cur_arch))
    if list(st.get("channels") or []) != list(cfg.channels):
        problems.append("channels 不一致：%s vs %s" % (st.get("channels"), cfg.channels))
    if list(st.get("strides") or []) != list(cfg.strides):
        problems.append("strides 不一致：%s vs %s" % (st.get("strides"), cfg.strides))
    if int(st.get("num_res_units", -1)) != int(cfg.num_res_units):
        problems.append("num_res_units 不一致：%s vs %s"
                        % (st.get("num_res_units"), cfg.num_res_units))
    if str(st.get("norm", "")).upper() != str(cfg.norm).upper():
        problems.append("norm 不一致：%s vs %s" % (st.get("norm"), cfg.norm))

    # 数据集几何版本：v1 轴序错误的数据集与 v2 的权重不可混用
    cur_ver = int(dataset_geometry_version(cfg))
    ck_ver = int(st.get("preprocess_version", 1))     # 缺字段 = v2 之前的老检查点
    if ck_ver != cur_ver:
        problems.append(
            "数据集几何版本不一致：检查点 v%d，当前数据 v%d。"
            "几何改动后体素网格已变，旧权重不能续训（请从头训练）。" % (ck_ver, cur_ver))

    if str(st.get("format", "")) != "iso-train-state/2":
        log.warning("检查点是旧格式（缺 %s 字段）：优化器/历史最优/随机数状态可能不完整",
                    "format=iso-train-state/2")

    if problems:
        raise RuntimeError(
            "续训失败：检查点 %s 与当前配置/数据不兼容：\n  - %s\n"
            "如确实要换配置重训，请把 checkpoints/last_model.pt 改名备份后从头训练。"
            % (path, "\n  - ".join(problems)))

    log.info("续训检查通过：%s（epoch=%s, best=%.4f, 已训练 %.1f min）",
             os.path.basename(path), st.get("epoch"), float(st.get("best_dice", -1)),
             float(st.get("elapsed_seconds", 0.0)) / 60)
    return st


def resolve_resume(cfg):
    """解析 cfg.resume / cfg.resume_from，返回要续训的检查点路径或 None。

    resume=false   从头训练（若存在 last_model.pt 会提示如何续训）
    resume=true    必须存在检查点，否则报错
    resume="auto"  存在就续训，不存在就从头
    resume_from    显式指定检查点路径（优先于 resume）
    """
    last_path = os.path.join(cfg.workdir, "checkpoints", "last_model.pt")

    explicit = str(cfg.get("resume_from") or "").strip()
    if explicit:
        p = explicit if os.path.isabs(explicit) else os.path.abspath(
            os.path.join(os.path.dirname(cfg["_config_path"]), explicit))
        if not os.path.exists(p):
            raise FileNotFoundError("resume_from 指定的检查点不存在: %s" % p)
        log.info("resume_from 指定检查点: %s", p)
        return p

    r = cfg.get("resume", False)
    mode = str(r).strip().lower() if isinstance(r, str) else ("true" if r else "false")

    if mode in ("auto",):
        return last_path if os.path.exists(last_path) else None
    if mode in ("true", "1", "yes", "on"):
        if not os.path.exists(last_path):
            raise FileNotFoundError(
                "resume=true 但找不到检查点: %s\n"
                "先跑一次 --stage train 产出 last_model.pt，或改用 resume=auto。" % last_path)
        return last_path
    if mode in ("false", "0", "no", "off", ""):
        if os.path.exists(last_path):
            log.info("检测到已有检查点 %s；如需续训请设 resume: true（或 --resume）", last_path)
        return None
    raise ValueError("resume 只能是 true/false/auto，当前 %r" % r)


# --------------------------------------------------------------------------- #
# 训练前检查
# --------------------------------------------------------------------------- #
def preflight(cfg, index, splits, out_channels):
    """在创建正式 DataLoader 之前把能查的都查一遍，失败即抛出可读错误。"""
    log.info("=== 训练前数据检查 ===")
    checks = []

    # 1) 目录
    if not os.path.isdir(cfg.dataset_dir):
        raise RuntimeError("[preflight] dataset_dir 不存在: %s" % cfg.dataset_dir)
    checks.append("dataset_dir 存在: %s" % cfg.dataset_dir)

    # 2) 有效病例
    if len(index["valid"]) == 0:
        raise RuntimeError("[preflight] 有效病例数为 0。无效明细见 workdir/data_index.json")
    checks.append("有效病例 %d 例（无效/剔除 %d 例）" % (len(index["valid"]), len(index["invalid"])))

    # 3) 划分非空
    dataset_index.assert_nonempty(splits, require_val=True)
    checks.append("train/val/test = %d/%d/%d" % (
        len(splits["train"]), len(splits["val"]), len(splits["test"])))

    # 4) 三集合互斥
    s_tr, s_va, s_te = set(splits["train"]), set(splits["val"]), set(splits["test"])
    if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te):
        raise RuntimeError("[preflight] 数据集之间存在交叉病例，已中止")
    checks.append("train/val/test 两两无交叉")

    # 5/6) 逐例文件、形状、通道（index 阶段已做，这里复核计数与通道）
    info = {c["case_id"]: c for c in index["valid"]}
    bad = []
    for cid in splits["train"] + splits["val"]:
        c = info[cid]
        for p in (c["image"], c["label"]):
            if not os.path.exists(p):
                bad.append((cid, p, "missing"))
        if c["lbl_shape"][0] != out_channels:
            bad.append((cid, c["label"], "channels %d != %d" % (c["lbl_shape"][0], out_channels)))
    if bad:
        for b in bad[:10]:
            log.error("  %s | %s | %s", *b)
        raise RuntimeError("[preflight] %d 个病例文件/通道不符合要求，已中止" % len(bad))
    checks.append("训练+验证集逐例文件存在、通道数 == %d（1 背景 + %d ROI）"
                  % (out_channels, out_channels - 1))

    # 7) 真实变换测试（抽 train 第 1 例）
    ds_dir = cfg.dataset_dir
    probe_cid = splits["train"][0]
    probe = {"image": os.path.join(ds_dir, probe_cid + "_img.npy"),
             "label": os.path.join(ds_dir, probe_cid + "_lbl.npy")}
    tr = build_train_transforms(cfg)
    try:
        out = tr(probe)
    except Exception as e:
        raise RuntimeError("[preflight] 变换执行失败（病例 %s）: %s: %s\n"
                           "  文件: %s / %s" % (probe_cid, type(e).__name__, e,
                                                probe["image"], probe["label"]))
    samples = out if isinstance(out, list) else [out]
    s = samples[0]
    img, lbl = s["image"], s["label"]
    checks.append("变换测试通过（%s）：image %s, label %s" %
                  (probe_cid, tuple(img.shape), tuple(lbl.shape)))
    if tuple(img.shape) != (1,) + tuple(cfg.patch_size):
        raise RuntimeError("[preflight] 裁剪后 image 形状 %s 与 patch_size %s 不符"
                           % (tuple(img.shape), cfg.patch_size))
    if cfg.get("multi_label", True):
        if tuple(lbl.shape) != (out_channels,) + tuple(cfg.patch_size):
            raise RuntimeError("[preflight] 裁剪后 label 形状 %s 与 (C=%d, patch=%s) 不符"
                               % (tuple(lbl.shape), out_channels, cfg.patch_size))
    else:
        if tuple(lbl.shape) != (1,) + tuple(cfg.patch_size):
            raise RuntimeError("[preflight] 单标签模式下 label 应为 (1,patch)，实际 %s" % (tuple(lbl.shape),))

    # 8) 真实 DataLoader 取一个 batch（num_workers=0，避免反复起进程）
    mini_files = [{"image": os.path.join(ds_dir, i + "_img.npy"),
                   "label": os.path.join(ds_dir, i + "_lbl.npy")}
                  for i in splits["train"][:min(2, len(splits["train"]))]]
    mini_ds = Dataset(data=mini_files, transform=tr)
    mini_loader = DataLoader(mini_ds, batch_size=1, shuffle=False, num_workers=0)
    try:
        batch = next(iter(mini_loader))
    except Exception as e:
        raise RuntimeError("[preflight] DataLoader 无法产生 batch: %s: %s" % (type(e).__name__, e))
    xb, yb = batch["image"], batch["label"]
    checks.append("DataLoader 取 batch 成功: image %s, label %s" % (tuple(xb.shape), tuple(yb.shape)))

    # 9) 前向 + loss 可算
    model = build_model(cfg, out_channels)
    dev = torch.device("cpu")
    model.to(dev)
    with torch.no_grad():
        logits = model(xb.to(dev))
    main_logits = logits[0] if isinstance(logits, (list, tuple)) else logits
    if main_logits.shape[1] != out_channels:
        raise RuntimeError("[preflight] 模型输出通道 %d != 期望 %d" % (main_logits.shape[1], out_channels))
    loss_fn = build_loss(cfg, out_channels)
    try:
        cl = CentroidLoss(spacing=float(cfg.get("target_spacing", [3, 3, 3])[0]))
        lv = total_loss(logits, yb.to(dev), loss_fn, cfg, cl)
    except Exception as e:
        raise RuntimeError("[preflight] loss 计算失败: %s: %s" % (type(e).__name__, e))
    if not torch.isfinite(lv):
        raise RuntimeError("[preflight] 首次 loss 非有限值: %s" % lv)
    checks.append("模型前向 + loss 正常: logits %s, loss=%.4f" % (tuple(main_logits.shape), float(lv)))

    for c in checks:
        log.info("  [OK] %s", c)
    log.info("=== 训练前检查全部通过 ===")
    return True


# --------------------------------------------------------------------------- #
# 验证
# --------------------------------------------------------------------------- #
def _binarize(logits, cfg):
    if cfg.get("multi_label", True):
        return (torch.sigmoid(logits) > 0.5).float()
    return torch.argmax(logits, dim=1, keepdim=True)


def evaluate(model, loader, cfg, device, out_channels, loss_fn=None):
    model.eval()
    dice = DiceMetric(include_background=False, reduction="mean_batch", get_not_nans=True)
    tot_loss, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device)
            y = batch["label"].to(device).float()
            logits = sliding_window_inference(x, cfg.patch_size, int(cfg.val_sw_batch), model)
            if loss_fn is not None:
                tot_loss += float(loss_fn(logits, y))
                n += 1
            pred = _binarize(logits, cfg)
            if not cfg.get("multi_label", True):
                # 单标签：把类别图转 one-hot 以对齐通道
                pred = torch.nn.functional.one_hot(
                    pred.squeeze(1).long(), num_classes=out_channels
                ).permute(0, 4, 1, 2, 3).float()
            dice(y_pred=pred, y=y)
    agg = dice.aggregate()            # get_not_nans=True -> (metric, not_nans)
    if isinstance(agg, (tuple, list)):
        per_class, _not_nans = agg
    else:
        per_class = agg
    per_class = np.asarray(torch.as_tensor(per_class).detach().cpu().numpy(),
                           dtype=float).flatten()
    mean_dice = float(np.nanmean(per_class)) if per_class.size else float("nan")
    return mean_dice, per_class, (tot_loss / max(1, n) if n else float("nan"))


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run(cfg):
    set_log_dir(cfg.workdir)
    os.makedirs(cfg.dataset_dir if os.path.isdir(cfg.dataset_dir) else cfg.workdir, exist_ok=True)
    set_determinism(seed=int(cfg.seed))
    log.info("配置文件: %s", cfg["_config_path"])
    log.info("workdir: %s", cfg.workdir)
    log.info("dataset_dir: %s", cfg.dataset_dir)

    device = resolve_device(cfg)

    # ---- 1. 索引与划分 ----
    index = dataset_index.build_index(cfg)
    splits = dataset_index.make_splits(cfg, index)
    dataset_index.assert_nonempty(splits, require_val=True)
    dataset_index.save_splits(cfg, index, splits)
    log.info("划分模式: %s", splits["mode"])
    log.info("train=%d (center %s)  val=%d  test=%d (center %s, 仅用于外部评估)",
             len(splits["train"]), splits["train_center"], len(splits["val"]),
             len(splits["test"]), splits["test_center"])

    out_channels = len(cfg.roi_names) + 1
    roi_names = list(cfg.roi_names)

    # ---- 2. 训练前检查（含真实 batch / 前向 / loss）----
    preflight(cfg, index, splits, out_channels)

    # ---- 3. Dataset / DataLoader ----
    ds_dir = cfg.dataset_dir
    train_files = [{"image": os.path.join(ds_dir, i + "_img.npy"),
                    "label": os.path.join(ds_dir, i + "_lbl.npy")} for i in splits["train"]]
    val_files = [{"image": os.path.join(ds_dir, i + "_img.npy"),
                  "label": os.path.join(ds_dir, i + "_lbl.npy")} for i in splits["val"]]

    train_ds = Dataset(data=train_files, transform=build_train_transforms(cfg))
    val_ds = Dataset(data=val_files, transform=build_eval_transforms(cfg))
    if len(train_ds) == 0 or len(val_ds) == 0:      # 双保险
        raise RuntimeError("Dataset 长度为 0（train=%d, val=%d）" % (len(train_ds), len(val_ds)))

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=int(cfg.batch_size), shuffle=True,
                              num_workers=int(cfg.num_workers), pin_memory=pin,
                              persistent_workers=int(cfg.num_workers) > 0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            num_workers=int(cfg.num_workers), pin_memory=pin)
    log.info("DataLoader: train %d 例 / val %d 例 (batch=%d, workers=%d)",
             len(train_ds), len(val_ds), int(cfg.batch_size), int(cfg.num_workers))

    # ---- 4. 模型 / 优化器 ----
    model = build_model(cfg, out_channels).to(device)
    log.info("模型参数量: %.2f M ; 输出通道: %d", sum(p.numel() for p in model.parameters()) / 1e6, out_channels)
    loss_fn = build_loss(cfg, out_channels)
    # 可微质心损失（几何决策感知）：λ/μ 从 cfg 读取，>0 时启用
    centroid_loss = CentroidLoss(spacing=float(cfg.get("target_spacing", [3, 3, 3])[0]))
    if float(cfg.get("centroid_lambda", 0.0)) > 0 or float(cfg.get("centroid_mu", 0.0)) > 0:
        log.info("启用可微质心损失: lambda=%.3f, mu=%.3f (spacing=%.1f mm)",
                 float(cfg.get("centroid_lambda", 0.0)),
                 float(cfg.get("centroid_mu", 0.0)),
                 float(cfg.get("target_spacing", [3, 3, 3])[0]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.learning_rate),
                                  weight_decay=float(cfg.weight_decay))

    # warm start：仅加载 init_from 的权重作初始化（不恢复 optimizer/epoch），
    # 供「基线收敛 → 质心项 fine-tune」的两阶段训练使用。
    init_from = str(cfg.get("init_from") or "").strip()
    if init_from:
        if not os.path.exists(init_from):
            raise FileNotFoundError("init_from 指定的权重不存在: %s" % init_from)
        ck = torch.load(init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        log.info("warm start: 已从 %s 加载权重初始化（epoch=%s, val_dice=%s），"
                 "重新从 epoch 1 训练", init_from, ck.get("epoch"), ck.get("dice"))

    # 混合精度：仅 CUDA 生效；BN/Dice 等敏感算子由 autocast 自动保持 fp32
    use_amp = bool(cfg.get("amp", False)) and device.type == "cuda"
    amp_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_clip = float(cfg.get("grad_clip", 0.0) or 0.0)
    if use_amp:
        log.info("混合精度(AMP)已启用；grad_clip=%s", grad_clip if grad_clip > 0 else "off")

    # 学习率调度：poly（nnU-Net 口径）lr = lr0 * (1 - epoch/max_epochs)^0.9
    lr_schedule = str(cfg.get("lr_schedule", "constant")).lower()
    lr0 = float(cfg.learning_rate)
    if lr_schedule == "poly":
        log.info("学习率调度: poly^0.9，lr0=%.4g", lr0)

    ckpt_dir = os.path.join(cfg.workdir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_path = os.path.join(ckpt_dir, "best_model.pt")
    last_path = os.path.join(ckpt_dir, "last_model.pt")

    # ---- 4.1 断点续训（resume / resume_from）----
    resume_path = resolve_resume(cfg)
    start_epoch, best, elapsed0 = 1, -1.0, 0.0
    if resume_path:
        st = load_training_state(resume_path, cfg, out_channels, roi_names)
        model.load_state_dict(st["state_dict"])
        if st.get("optimizer"):
            try:
                optimizer.load_state_dict(st["optimizer"])
            except Exception as e:
                log.warning("优化器状态无法恢复（将用初始 lr 继续）: %s", e)
        start_epoch = int(st.get("epoch", 0)) + 1
        best = float(st.get("best_dice", st.get("dice") or -1.0))
        elapsed0 = float(st.get("elapsed_seconds") or 0.0)
        ok = _restore_rng_state(st.get("rng"))
        log.info("断点续训: 从 epoch %d 继续（best dice=%.4f，已训练 %.1f min，随机数状态%s）",
                 start_epoch, best, elapsed0 / 60, "已恢复" if ok else "未恢复")
        if start_epoch > int(cfg.max_epochs):
            log.warning("检查点已完成 epoch %d，但 max_epochs=%d：本次不会继续训练。"
                        "如需多训几轮，请把 max_epochs 调大。", start_epoch - 1, int(cfg.max_epochs))

    # ---- 5. 训练循环 ----
    metrics_path = os.path.join(cfg.workdir, "metrics.csv")
    header = (["epoch", "train_loss", "val_loss", "val_mean_dice"]
              + ["dice_" + r.replace(" ", "_") for r in roi_names])
    if start_epoch > 1 and os.path.exists(metrics_path):
        # 续训：删掉 >= start_epoch 的旧行，避免重复/错序
        with open(metrics_path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        if rows:
            kept = [r for r in rows[1:] if r and int(float(r[0])) < start_epoch]
            with open(metrics_path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(kept)
    write_header = not os.path.exists(metrics_path) or start_epoch == 1
    mf = open(metrics_path, "w" if write_header else "a", newline="", encoding="utf-8-sig")
    mwriter = csv.writer(mf)
    if write_header:
        mwriter.writerow(header)

    last_val = {"mean": float("nan"), "per_roi": {}}
    t0 = time.time()
    for epoch in range(start_epoch, int(cfg.max_epochs) + 1):
        if lr_schedule == "poly":
            frac = max(0.0, 1.0 - float(epoch - 1) / float(cfg.max_epochs))
            cur_lr = lr0 * (frac ** 0.9)
            for g in optimizer.param_groups:
                g["lr"] = cur_lr
        model.train()
        ep_loss, nb = 0.0, 0
        for batch in train_loader:
            x = batch["image"].to(device)
            y = batch["label"].to(device).float()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = total_loss(logits, y, loss_fn, cfg, centroid_loss)
            amp_scaler.scale(loss).backward()
            if grad_clip > 0:
                amp_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            amp_scaler.step(optimizer)
            amp_scaler.update()
            ep_loss += float(loss)
            nb += 1
        train_loss = ep_loss / max(1, nb)
        elapsed = elapsed0 + (time.time() - t0)
        log.info("epoch %d/%d  train_loss=%.4f  (已训练 %.1f min)",
                 epoch, cfg.max_epochs, train_loss, elapsed / 60)

        val_due = (epoch % int(cfg.val_every) == 0) or (epoch == int(cfg.max_epochs))
        if val_due:
            mean_dice, per_class, val_loss = evaluate(model, val_loader, cfg, device, out_channels, loss_fn)
            log.info("  val_loss=%.4f  val_mean_dice=%.4f", val_loss, mean_dice)
            for i, r in enumerate(roi_names):
                if i < per_class.size:
                    log.info("    %-16s dice=%.4f", r, float(per_class[i]))

            pd = {r: (float(per_class[i]) if i < per_class.size else float("nan"))
                  for i, r in enumerate(roi_names)}
            last_val = {"mean": mean_dice, "per_roi": pd}
            mwriter.writerow([epoch, "%.6f" % train_loss, "%.6f" % val_loss, "%.6f" % mean_dice]
                             + ["%.6f" % pd[r] for r in roi_names])
            mf.flush()

            # 先判 best 再存盘：best_dice 单独存储，续训后不会被 last 的较差值覆盖
            improved = mean_dice > best
            if improved:
                best = mean_dice

        # 每个 epoch 都原子保存 last（中断最多损失 1 个 epoch，而不是 val_every 个）
        save_training_state(
            last_path, model=model, optimizer=optimizer, epoch=epoch, best_dice=best,
            mean_dice=last_val["mean"], train_loss=train_loss,
            val_loss=(val_loss if val_due else None), per_roi_dice=last_val["per_roi"],
            cfg=cfg, splits=splits, out_channels=out_channels, roi_names=roi_names,
            elapsed=elapsed)

        if val_due and improved:
            save_training_state(
                best_path, model=model, optimizer=optimizer, epoch=epoch, best_dice=best,
                mean_dice=mean_dice, train_loss=train_loss, val_loss=val_loss,
                per_roi_dice=pd, cfg=cfg, splits=splits, out_channels=out_channels,
                roi_names=roi_names, elapsed=elapsed)
            log.info("  -> 保存 best_model.pt (dice=%.4f)", best)

    mf.close()
    if not os.path.exists(last_path):
        save_training_state(
            last_path, model=model, optimizer=optimizer, epoch=int(cfg.max_epochs),
            best_dice=best, mean_dice=None, train_loss=None, val_loss=None,
            per_roi_dice={}, cfg=cfg, splits=splits, out_channels=out_channels,
            roi_names=roi_names, elapsed=elapsed0 + (time.time() - t0))
        log.warning("未触发验证，已保存 last_model.pt；建议把 val_every 设为 <= max_epochs")

    log.info("训练结束: best val mean dice = %.4f（累计 %.1f min）", best,
             (elapsed0 + (time.time() - t0)) / 60)
    log.info("权重: %s ; %s ; 指标: %s ; 划分: %s", best_path, last_path, metrics_path,
             os.path.join(cfg.workdir, "split.csv"))
    log.info("注意：外部测试集（center=%s, %d 例）未参与训练/验证/模型选择。",
             splits["test_center"], len(splits["test"]))
