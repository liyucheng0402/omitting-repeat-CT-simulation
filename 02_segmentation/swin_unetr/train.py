# -*- coding: utf-8 -*-
"""
训练入口（Swin UNETR 专用版）。

与原版 3D_unet/train.py 的唯一实质差异：build_model 使用 MONAI 的 SwinUNETR
（Transformer + U-Net 混合），并把断点续训的兼容性 meta 改为 swin 相关字段
（feature_size / depths / num_heads / window_size）。其余训练循环、验证、断点续训、
训练前检查逻辑完全复用原版思路。

标签口径（multi_label=True，默认）：
    每个结构独立二分类（sigmoid），标签 (C,D,H,W) multi-hot，loss/metric 均忽略背景通道。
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
from monai.networks.nets import SwinUNETR
from monai.utils import set_determinism

import dataset_index
from common import log, set_log_dir
from config import resolve_device
from data_transforms import build_eval_transforms, build_train_transforms
from preprocess import dataset_geometry_version


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
def build_model(cfg, out_channels):
    return SwinUNETR(
        in_channels=1,
        out_channels=out_channels,
        feature_size=int(cfg.feature_size),
        depths=tuple(int(x) for x in cfg.depths),
        num_heads=tuple(int(x) for x in cfg.num_heads),
        window_size=int(cfg.window_size),
        drop_rate=float(cfg.get("drop_rate", 0.0)),
        attn_drop_rate=float(cfg.get("attn_drop_rate", 0.0)),
        dropout_path_rate=float(cfg.get("dropout_path_rate", 0.0)),
        norm_name="instance",
        use_checkpoint=bool(cfg.get("use_checkpoint", False)),
        spatial_dims=3,
    )


def build_loss(cfg, out_channels):
    if cfg.get("multi_label", True):
        return DiceCELoss(sigmoid=True, softmax=False, to_onehot_y=False,
                          include_background=False, squared_pred=True, batch=True)
    return DiceCELoss(softmax=True, to_onehot_y=True,
                      include_background=True, squared_pred=True)


def _pred_for_loss(logits, cfg):
    return logits


def batch_target(batch, cfg):
    y = batch["label"]
    return y.float()


# --------------------------------------------------------------------------- #
# 断点续训：状态保存 / 读取 / 解析
# --------------------------------------------------------------------------- #
def _split_fingerprint(splits):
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
    payload = {
        "format": "iso-train-state-swin/1",
        "model": "SwinUNETR",
        "epoch": int(epoch),
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "dice": float(mean_dice) if mean_dice is not None else float("nan"),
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
        "patch_size": list(cfg.patch_size),
        "feature_size": int(cfg.feature_size),
        "depths": list(cfg.depths),
        "num_heads": list(cfg.num_heads),
        "window_size": int(cfg.window_size),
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
    if not os.path.exists(path):
        raise FileNotFoundError(
            "续训失败：找不到检查点 %s\n"
            "（resume=true 需要 workdir/checkpoints/last_model.pt 已存在）" % path)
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
    if int(st.get("feature_size", -1)) != int(cfg.feature_size):
        problems.append("feature_size 不一致：%s vs %s" % (st.get("feature_size"), cfg.feature_size))
    if list(st.get("depths") or []) != list(cfg.depths):
        problems.append("depths 不一致：%s vs %s" % (st.get("depths"), cfg.depths))
    if list(st.get("num_heads") or []) != list(cfg.num_heads):
        problems.append("num_heads 不一致：%s vs %s" % (st.get("num_heads"), cfg.num_heads))
    if int(st.get("window_size", -1)) != int(cfg.window_size):
        problems.append("window_size 不一致：%s vs %s" % (st.get("window_size"), cfg.window_size))

    cur_ver = int(dataset_geometry_version(cfg))
    ck_ver = int(st.get("preprocess_version", 1))
    if ck_ver != cur_ver:
        problems.append(
            "数据集几何版本不一致：检查点 v%d，当前数据 v%d。"
            "几何改动后体素网格已变，旧权重不能续训（请从头训练）。" % (ck_ver, cur_ver))

    if str(st.get("format", "")) != "iso-train-state-swin/1":
        log.warning("检查点是旧格式（缺 %s 字段）：优化器/历史最优/随机数状态可能不完整",
                    "format=iso-train-state-swin/1")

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
    log.info("=== 训练前数据检查 ===")
    checks = []

    if not os.path.isdir(cfg.dataset_dir):
        raise RuntimeError("[preflight] dataset_dir 不存在: %s" % cfg.dataset_dir)
    checks.append("dataset_dir 存在: %s" % cfg.dataset_dir)

    if len(index["valid"]) == 0:
        raise RuntimeError("[preflight] 有效病例数为 0。无效明细见 workdir/data_index.json")
    checks.append("有效病例 %d 例（无效/剔除 %d 例）" % (len(index["valid"]), len(index["invalid"])))

    dataset_index.assert_nonempty(splits, require_val=True)
    checks.append("train/val/test = %d/%d/%d" % (
        len(splits["train"]), len(splits["val"]), len(splits["test"])))

    s_tr, s_va, s_te = set(splits["train"]), set(splits["val"]), set(splits["test"])
    if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te):
        raise RuntimeError("[preflight] 数据集之间存在交叉病例，已中止")
    checks.append("train/val/test 两两无交叉")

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

    model = build_model(cfg, out_channels)
    dev = torch.device("cpu")
    model.to(dev)
    with torch.no_grad():
        logits = model(xb.to(dev))
    if logits.shape[1] != out_channels:
        raise RuntimeError("[preflight] 模型输出通道 %d != 期望 %d" % (logits.shape[1], out_channels))
    loss_fn = build_loss(cfg, out_channels)
    try:
        lv = loss_fn(logits, yb.to(dev))
    except Exception as e:
        raise RuntimeError("[preflight] loss 计算失败: %s: %s" % (type(e).__name__, e))
    if not torch.isfinite(lv):
        raise RuntimeError("[preflight] 首次 loss 非有限值: %s" % lv)
    checks.append("模型前向 + loss 正常: logits %s, loss=%.4f" % (tuple(logits.shape), float(lv)))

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
                pred = torch.nn.functional.one_hot(
                    pred.squeeze(1).long(), num_classes=out_channels
                ).permute(0, 4, 1, 2, 3).float()
            dice(y_pred=pred, y=y)
    agg = dice.aggregate()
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

    preflight(cfg, index, splits, out_channels)

    ds_dir = cfg.dataset_dir
    train_files = [{"image": os.path.join(ds_dir, i + "_img.npy"),
                    "label": os.path.join(ds_dir, i + "_lbl.npy")} for i in splits["train"]]
    val_files = [{"image": os.path.join(ds_dir, i + "_img.npy"),
                  "label": os.path.join(ds_dir, i + "_lbl.npy")} for i in splits["val"]]

    train_ds = Dataset(data=train_files, transform=build_train_transforms(cfg))
    val_ds = Dataset(data=val_files, transform=build_eval_transforms(cfg))
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError("Dataset 长度为 0（train=%d, val=%d）" % (len(train_ds), len(val_ds)))

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=int(cfg.batch_size), shuffle=True,
                              num_workers=int(cfg.num_workers), pin_memory=pin,
                              persistent_workers=int(cfg.num_workers) > 0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            num_workers=int(cfg.num_workers), pin_memory=pin)
    log.info("DataLoader: train %d 例 / val %d 例 (batch=%d, workers=%d)",
             len(train_ds), len(val_ds), int(cfg.batch_size), int(cfg.num_workers))

    model = build_model(cfg, out_channels).to(device)
    log.info("模型: SwinUNETR ; 参数量: %.2f M ; 输出通道: %d",
             sum(p.numel() for p in model.parameters()) / 1e6, out_channels)
    loss_fn = build_loss(cfg, out_channels)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.learning_rate),
                                  weight_decay=float(cfg.weight_decay))

    ckpt_dir = os.path.join(cfg.workdir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_path = os.path.join(ckpt_dir, "best_model.pt")
    last_path = os.path.join(ckpt_dir, "last_model.pt")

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

    metrics_path = os.path.join(cfg.workdir, "metrics.csv")
    header = (["epoch", "train_loss", "val_loss", "val_mean_dice"]
              + ["dice_" + r.replace(" ", "_") for r in roi_names])
    if start_epoch > 1 and os.path.exists(metrics_path):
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
        model.train()
        ep_loss, nb = 0.0, 0
        for batch in train_loader:
            x = batch["image"].to(device)
            y = batch["label"].to(device).float()
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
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

            improved = mean_dice > best
            if improved:
                best = mean_dice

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
