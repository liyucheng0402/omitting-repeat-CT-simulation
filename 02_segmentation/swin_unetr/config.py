# -*- coding: utf-8 -*-
"""
配置加载 + 默认值补齐 + 合法性校验（Swin UNETR 专用版）。

与 code/config.py 的区别：
  * patch_size 默认 [96,96,96]（Swin UNETR 需能被 32 整除，96 是 12GB 显存下的稳妥选择；
    128 虽 >96 但不可被 32 整除，会触发 SwinUNETR 的尺寸断言）
  * 新增 swin 专用默认值：feature_size / depths / num_heads / window_size
  * 其余字段与原版保持一致，复用同一套 dataset_index / preprocess / centroid / evaluate
"""
import os

import yaml

DEFAULTS = {
    # ---- 路径 ----
    "workdir": "./workdir",
    # ---- 数据与划分 ----
    "center_prefix": {"ZJGYN_": "C1", "GYN_": "C2"},
    "train_center": "C1",
    "test_center": "C2",
    "val_ratio": 0.15,
    "split_seed": 42,
    "require_ptv": True,
    "exclude_ids": [],
    "train_ids": [],
    "val_ids": [],
    "test_ids": [],
    # ---- 标签口径 ----
    "multi_label": True,
    # ---- 训练 ----
    "device": "cuda",
    "require_cuda": False,
    "seed": 42,
    "patch_size": [96, 96, 96],
    "batch_size": 2,
    "num_workers": 4,
    "num_samples": 4,
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "max_epochs": 300,
    "val_every": 10,
    "val_sw_batch": 2,
    "pos_ratio": 1.0,
    "neg_ratio": 1.0,
    "resume": False,
    "resume_from": "",
    # ---- 网络（Swin UNETR）----
    "feature_size": 24,
    "depths": [2, 2, 2, 2],
    "num_heads": [3, 6, 12, 24],
    "window_size": 7,
    "drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "dropout_path_rate": 0.0,
    "norm": "INSTANCE",
    "use_checkpoint": False,
    # ---- 预处理 ----
    "target_spacing": [3, 3, 3],
    "window_min": -1000,
    "window_max": 1000,
    "overwrite": False,
    # ---- 推理 ----
    "ckpt_path": "",
    "tta_flips": 0,
    # TTA 口径。legacy: 旧 predict.py 顺序（恒等→单轴→双轴→三轴，含 W），N 表示取前 N 种；
    # mirror: nnUNet 语义（tta_axes 的全部组合，2^n 种）。二者不可混为一谈：
    # tta_flips=4 在 legacy 下是「含 W 的三单轴」，在 mirror(axes=[0,1]) 下才是「D/H 全组合」。
    "tta_mode": "legacy",
    "tta_axes": [0, 1, 2],
}


class _NS(dict):
    """dot-access dict"""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, v):
        self[k] = v


def _wrap(o):
    if isinstance(o, dict):
        return _NS({k: _wrap(v) for k, v in o.items()})
    if isinstance(o, list):
        return [_wrap(x) for x in o]
    return o


def _deep_defaults(cfg, defaults):
    """只补缺失键，不覆盖用户显式写下的值（含空列表）。"""
    for k, v in defaults.items():
        if k not in cfg or cfg[k] is None:
            cfg[k] = _wrap(v) if isinstance(v, (dict, list)) else v
    return cfg


def load_config(path):
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError("配置文件不存在: %s" % path)
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    cfg = _wrap(raw)
    cfg = _deep_defaults(cfg, DEFAULTS)

    base = os.path.dirname(path)
    cfg["_config_path"] = path
    cfg["_base"] = base

    # 相对路径一律相对 config 文件所在目录解析（Windows 友好）
    for k in ("data_root", "workdir"):
        if cfg.get(k):
            v = str(cfg[k])
            if not os.path.isabs(v):
                v = os.path.join(base, v)
            cfg[k] = os.path.abspath(v)

    wd = cfg["workdir"]
    # dataset_dir 允许在 yaml 里显式覆盖（便于复用已产出的数据集、做 smoke 测试）
    user_ds = raw.get("dataset_dir")
    if user_ds:
        v = str(user_ds)
        cfg["dataset_dir"] = v if os.path.isabs(v) else os.path.abspath(os.path.join(base, v))
    else:
        cfg["dataset_dir"] = os.path.join(wd, "dataset")
    cfg["ckpt_dir"] = os.path.join(wd, "checkpoints")
    cfg["pred_dir"] = os.path.join(wd, "predictions")

    # centers 里若有相对路径也一并归一化
    for c in cfg.get("centers") or []:
        d = str(c.get("dir", ""))
        if d and not os.path.isabs(d):
            c["dir"] = os.path.abspath(os.path.join(base, d))

    if not cfg.get("roi_names"):
        cfg["roi_names"] = ["PTV", "CTV", "Bladder", "Rectum", "Bag_Bowel",
                            "Spinal Cord", "Bone_Pelvic", "Femoral Head L",
                            "Femoral Head R", "Body"]
    validate(cfg)
    return cfg


def validate(cfg):
    errs = []

    # 标签名
    roi = list(cfg["roi_names"])
    if not roi:
        errs.append("roi_names 为空")
    if roi and roi[0] != "PTV":
        errs.append("roi_names 的第 1 项必须是 PTV（centroid 阶段固定用通道 1），当前为 %r" % roi[0])
    if len(set(roi)) != len(roi):
        dup = [x for x in set(roi) if roi.count(x) > 1]
        errs.append("roi_names 有重复: %s" % dup)

    # 中心前缀
    cp = cfg.get("center_prefix") or {}
    if not isinstance(cp, dict) or not cp:
        errs.append("center_prefix 必须是非空映射，例如 {'ZJGYN_': 'C1', 'GYN_': 'C2'}")
    else:
        names = set(cp.values())
        if cfg["train_center"] not in names:
            errs.append("train_center=%r 不在 center_prefix 的取值 %s 中" % (cfg["train_center"], sorted(names)))
        if cfg["test_center"] not in names:
            errs.append("test_center=%r 不在 center_prefix 的取值 %s 中" % (cfg["test_center"], sorted(names)))
        if cfg["train_center"] == cfg["test_center"]:
            errs.append("train_center 与 test_center 相同，外部测试将失去意义")

    # 划分
    try:
        vr = float(cfg["val_ratio"])
    except Exception:
        vr = -1
    if not (0 <= vr < 1):
        errs.append("val_ratio 必须在 [0,1) 内，当前 %r" % cfg["val_ratio"])
    for k in ("train_ids", "val_ids", "test_ids", "exclude_ids"):
        if not isinstance(cfg[k], list):
            errs.append("%s 必须是列表，当前类型 %s" % (k, type(cfg[k]).__name__))

    # patch / batch
    ps = cfg["patch_size"]
    if not isinstance(ps, (list, tuple)) or len(ps) != 3:
        errs.append("patch_size 必须是 3 个整数（3D），当前 %r" % (ps,))
    else:
        for d in ps:
            if int(d) <= 0 or int(d) % 2:
                errs.append("patch_size 每维需为正偶数，当前 %r" % (ps,))
                break
        # Swin UNETR 需要每维能被 32 整除（patch_size=2 下采样 5 次，2^5=32）
        for d in ps:
            if int(d) % 32 != 0:
                errs.append("Swin UNETR 的 patch_size 每维需能被 32 整除，当前 %r（建议 [96,96,96]）" % (ps,))
                break
    if int(cfg["batch_size"]) < 1:
        errs.append("batch_size 必须 >= 1")
    if int(cfg["num_workers"]) < 0:
        errs.append("num_workers 必须 >= 0")
    if int(cfg["max_epochs"]) < 1:
        errs.append("max_epochs 必须 >= 1")
    if int(cfg["val_every"]) < 1:
        errs.append("val_every 必须 >= 1")

    # 网络（Swin UNETR）
    if len(cfg["depths"]) != 4:
        errs.append("Swin UNETR 的 depths 应为 4 个阶段，当前 %r" % (cfg["depths"],))
    if len(cfg["num_heads"]) != len(cfg["depths"]):
        errs.append("num_heads 长度应与 depths 一致，当前 %r vs %r" % (cfg["num_heads"], cfg["depths"]))
    if int(cfg["feature_size"]) <= 0:
        errs.append("feature_size 必须 > 0")
    if int(cfg["window_size"]) < 1:
        errs.append("window_size 必须 >= 1")

    # TTA 口径
    if str(cfg.get("tta_mode", "legacy")) not in ("legacy", "mirror"):
        errs.append("tta_mode 只能是 legacy 或 mirror，当前 %r" % (cfg.get("tta_mode"),))
    try:
        ax = [int(a) for a in (cfg.get("tta_axes") or [])]
        bad = [a for a in ax if a not in (0, 1, 2)]
        if bad:
            errs.append("tta_axes 只能取 0/1/2（D/H/W），越界: %s" % bad)
        if len(set(ax)) != len(ax):
            errs.append("tta_axes 有重复: %s" % ax)
    except (TypeError, ValueError):
        errs.append("tta_axes 必须是整数列表，当前 %r" % (cfg.get("tta_axes"),))
    try:
        if int(cfg.get("tta_flips", 0)) > 8:
            errs.append("tta_flips 上限为 8（legacy 一共只有 8 种组合），当前 %r"
                        % cfg.get("tta_flips"))
    except (TypeError, ValueError):
        errs.append("tta_flips 必须是整数，当前 %r" % (cfg.get("tta_flips"),))

    # 设备
    if str(cfg["device"]).startswith("cuda") and cfg["require_cuda"]:
        import torch
        if not torch.cuda.is_available():
            errs.append("require_cuda=true 但当前 PyTorch 不支持 CUDA（version=%s）。"
                        "请安装 CUDA 版 PyTorch，或把 require_cuda 改为 false 以允许 CPU 回退。"
                        % torch.__version__)

    if errs:
        raise ValueError("配置校验未通过（%s）：\n  - %s" % (cfg["_config_path"], "\n  - ".join(errs)))
    return True


def resolve_device(cfg):
    """返回实际使用的 torch.device，并明确打印，避免把 CPU 当 GPU 用。"""
    import torch
    from common import log

    want = str(cfg.get("device", "cpu"))
    if want.startswith("cuda"):
        if torch.cuda.is_available():
            dev = torch.device(want)
            log.info("设备: %s (%s, 可用卡数=%d)", dev, torch.cuda.get_device_name(0),
                     torch.cuda.device_count())
            return dev
        if cfg.get("require_cuda"):
            raise RuntimeError("配置要求 GPU（require_cuda=true），但 CUDA 不可用（torch=%s）" % torch.__version__)
        log.warning("配置要求 %s，但当前 PyTorch=%s 不支持 CUDA → 回退 CPU。"
                    "（CPU 训练 3D UNet 会非常慢，正式实验请务必使用 GPU）", want, torch.__version__)
        return torch.device("cpu")
    log.info("设备: %s（按配置显式指定）", want)
    return torch.device(want)
