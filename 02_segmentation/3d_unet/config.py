# -*- coding: utf-8 -*-
"""
配置加载 + 默认值补齐 + 合法性校验。

设计：yaml 只写“想改的”，其余字段由 DEFAULTS 补齐；载入后立即校验，
把配置错误在训练开始前就报出来（而不是等到 DataLoader 报 num_samples=0）。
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
    "patch_size": [128, 128, 128],
    "batch_size": 2,
    "num_workers": 4,
    "num_samples": 4,
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    # ---- 可微质心损失（几何决策感知分割）----
    "centroid_lambda": 0.0,   # 质心距离² 权重（mm² 均值），>0 启用
    "centroid_mu": 0.0,       # 体积误差权重（体素数），>0 启用（抑制塌缩）
    "max_epochs": 300,
    "val_every": 10,
    "val_sw_batch": 2,
    "pos_ratio": 1.0,
    "neg_ratio": 1.0,
    "resume": False,
    "resume_from": "",
    "init_from": "",          # warm start：仅加载权重初始化（不恢复 optimizer/epoch）
    # ---- 网络 ----
    # arch: monai_unet = 原基线（MONAI UNet，channels/strides 生效）
    #       medicalnet_r18_unet = MedicalNet 3D-ResNet18 主干 + U-Net 解码器
    #       （此时 channels/strides/num_res_units 不生效，仅用于记录）
    "arch": "monai_unet",
    "pretrained_encoder": "",     # MedicalNet 权重 .pth 路径；留空=随机初始化
    "amp": False,                 # 混合精度（仅 CUDA 生效）
    "grad_clip": 0.0,             # >0 时按该范数裁梯度
    "channels": [32, 64, 128, 256],
    "strides": [2, 2, 2],
    "num_res_units": 2,
    "norm": "INSTANCE",
    # ---- 归一化口径 ----
    # window: 历史行为（预处理已 clip→[0,1]，加载后不动）
    # ct    : 加载后补 nnU-Net CTNormalization（clip 分位 → z-score → clip±9）
    "norm_scheme": "window",
    "norm_stats_path": "configs/norm_stats_ct.json",
    "arch_strides": None,
    "arch_kernels": None,
    "arch_n_conv_per_stage": None,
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

    # 归一化统计量：相对路径按 config 文件目录解析
    if cfg.get("norm_stats_path"):
        v = str(cfg["norm_stats_path"])
        cfg["norm_stats_path"] = v if os.path.isabs(v) else os.path.abspath(os.path.join(base, v))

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
    if int(cfg["batch_size"]) < 1:
        errs.append("batch_size 必须 >= 1")
    if int(cfg["num_workers"]) < 0:
        errs.append("num_workers 必须 >= 0")
    if int(cfg["max_epochs"]) < 1:
        errs.append("max_epochs 必须 >= 1")
    if int(cfg["val_every"]) < 1:
        errs.append("val_every 必须 >= 1")

    # 网络
    ch, st = cfg["channels"], cfg["strides"]
    arch = str(cfg.get("arch", "monai_unet")).strip().lower()
    if arch not in ("monai_unet", "unet", "", "medicalnet_r18_unet", "mednet_r18_unet",
                    "resnet18_unet", "plainconv6", "plainconv", "nnunet6", "nnunet_unet"):
        errs.append("arch 只能是 monai_unet / medicalnet_r18_unet / plainconv6，当前 %r"
                    % (cfg.get("arch"),))
    if arch.startswith(("medicalnet", "mednet", "resnet18")):
        pe = str(cfg.get("pretrained_encoder") or "").strip()
        if pe and not os.path.exists(pe):
            errs.append("pretrained_encoder 指向的文件不存在: %s" % pe)
        # R18 主干要求每维能被 32 整除（5 次下采样）
        for d in (ps if isinstance(ps, (list, tuple)) else []):
            if int(d) % 32 != 0:
                errs.append("MedicalNet R18 主干要求 patch_size 每维能被 32 整除，当前 %r" % (ps,))
                break
    if len(ch) < 2:
        errs.append("channels 至少 2 层")
    if len(st) != len(ch) - 1:
        errs.append("strides 长度应为 len(channels)-1（%d），当前 %d" % (len(ch) - 1, len(st)))
    else:
        for d, p in zip(ps if isinstance(ps, (list, tuple)) else [1, 1, 1], st):
            if int(p) > 1 and int(d) % int(p) != 0:
                errs.append("patch_size 每维需能被 strides 整除（patch=%s, strides=%s）" % (ps, st))
                break

    # 各向异性 stride（仅 plainconv* 使用）：逐 stage 的三元组，长度须等于 stage 数
    ast = cfg.get("arch_strides")
    if ast:
        try:
            ast = [[int(v) for v in s] for s in ast]
        except (TypeError, ValueError):
            errs.append("arch_strides 必须是 [[d,h,w], ...] 形式，当前 %r"
                        % (cfg.get("arch_strides"),))
        else:
            if len(ast) != len(ch):
                errs.append("arch_strides 长度（%d）应等于 stage 数（%d）" % (len(ast), len(ch)))
            if ast and tuple(ast[0]) != (1, 1, 1):
                errs.append("arch_strides[0] 必须是 [1,1,1]（stage0 不下采样）")
            cum = [1, 1, 1]
            for s in ast:
                for i in range(3):
                    if s[i] > 1:
                        cum[i] *= s[i]
            for i, (c, d) in enumerate(zip(cum, ps if isinstance(ps, (list, tuple)) else [1, 1, 1])):
                if int(d) % c != 0 or int(d) // c < 1:
                    errs.append("patch_size 第 %d 维（%s）不能被累积 stride %d 整除"
                                % (i, d, c))
                    break

    # 归一化口径
    ns = str(cfg.get("norm_scheme", "window")).strip().lower()
    if ns not in ("window", "", "none", "ct", "ctnorm", "ct_normalization"):
        errs.append("norm_scheme 只能是 window 或 ct，当前 %r" % (cfg.get("norm_scheme"),))
    if ns in ("ct", "ctnorm", "ct_normalization"):
        p = str(cfg.get("norm_stats_path") or "")
        if not p or not os.path.exists(p):
            errs.append("norm_scheme=ct 需要有效的 norm_stats_path，当前 %r" % (p,))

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
