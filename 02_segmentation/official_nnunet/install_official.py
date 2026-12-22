# -*- coding: utf-8 -*-
"""安装官方 nnunetv2，且绝不触碰已有的 torch。

背景：nnunetv2 的 PyPI 元数据写着 torch!=2.9.*，直接 pip install 会把
torch 2.9.1+cu128 卸掉换成 CPU 版（已发生过一次）。所以这里全程 --no-deps，
只装 nnunetv2 本体和它缺的纯 Python 依赖，torch 保持不动。
"""
import importlib
import subprocess
import sys

PY = sys.executable
NNUNET_VERSION = "2.8.1"

# nnunetv2 的纯 python 依赖（torch 相关的一律不装）
PURE_DEPS = ["acvl-utils", "dynamic-network-architectures", "batchgenerators",
             "batchgeneratorsv2", "seaborn"]

# 运行时需要、但可能缺失的模块 → pip 包名
MODULE_TO_PKG = {
    "nnunetv2": None,
    "acvl_utils": "acvl-utils",
    "dynamic_network_architectures": "dynamic-network-architectures",
    "batchgenerators": "batchgenerators",
    "batchgeneratorsv2": "batchgeneratorsv2",
    "seaborn": "seaborn",
    "sklearn": "scikit-learn",
    "skimage": "scikit-image",
    "yaml": "pyyaml",
    "tifffile": "tifffile",
    "imagecodecs": "imagecodecs",
    "graphviz": "graphviz",
    "pandas": "pandas",
    "nibabel": "nibabel",
    "fuse": None,
}


def run(args):
    print(f"\n$ pip {' '.join(args)}")
    r = subprocess.run([PY, "-m", "pip", "install", *args],
                       capture_output=True, text=True)
    tail = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()][-4:]
    for l in tail:
        print("   ", l)
    return r.returncode == 0


def try_import(name):
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


def main():
    print("=" * 60)
    print("步骤 1：确认 torch 完好（不得改动）")
    print("=" * 60)
    import torch
    print(f"  torch {torch.__version__}  cuda={torch.version.cuda} "
          f"available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("  !! CUDA 不可用，先修 torch 再继续")
        return 1
    before = torch.__version__

    print("\n" + "=" * 60)
    print("步骤 2：--no-deps 安装 nnunetv2 本体")
    print("=" * 60)
    run([f"nnunetv2=={NNUNET_VERSION}", "--no-deps"])

    print("\n" + "=" * 60)
    print("步骤 3：--no-deps 补装纯 Python 依赖")
    print("=" * 60)
    run([*PURE_DEPS, "--no-deps"])

    print("\n" + "=" * 60)
    print("步骤 4：逐个探测缺失模块")
    print("=" * 60)
    missing = []
    for mod, pkg in MODULE_TO_PKG.items():
        ok = try_import(mod)
        print(f"  {'OK  ' if ok else 'MISS'} {mod}")
        if not ok and pkg:
            missing.append(pkg)
    if missing:
        print(f"\n  补装缺少的：{missing}")
        run([*missing, "--no-deps"])

    print("\n" + "=" * 60)
    print("步骤 5：最终验证 import 与 torch 是否被改动")
    print("=" * 60)
    try:
        import nnunetv2
        print(f"  nnunetv2 import OK  ({nnunetv2.__file__})")
    except Exception as e:
        print(f"  nnunetv2 import 失败：{type(e).__name__}: {e}")
        return 1
    for mod in ("acvl_utils", "dynamic_network_architectures", "batchgenerators"):
        print(f"  {mod}: {'OK' if try_import(mod) else 'MISS'}")

    import torch as t2
    print(f"\n  torch 安装前 {before} / 现在 {t2.__version__}"
          f"  cuda_available={t2.cuda.is_available()}")
    if t2.__version__ != before:
        print("  !! torch 版本被改动，需要回滚")
        return 1

    # 真正跑一次前向，确认 torch 与 nnunetv2 能共存
    print("\n  试跑 nnunetv2 的网络构建...")
    try:
        from dynamic_network_architectures.architectures.unet import PlainConvUNet
        import torch.nn as nn
        net = PlainConvUNet(input_channels=1, n_stages=5,
                            features_per_stage=(16, 32, 64, 128, 256),
                            conv_op=nn.Conv3d, kernel_sizes=3, strides=(1, 2, 2, 2, 2),
                            n_conv_per_stage=2, num_classes=10, n_conv_per_stage_decoder=2)
        x = t2.randn(1, 1, 32, 64, 64, device="cuda")
        with t2.no_grad():
            y = net(x)
        print(f"  前向 OK：输出 {tuple(y.shape)} on {x.device}")
    except Exception as e:
        print(f"  前向失败：{type(e).__name__}: {e}")
        return 1
    print("\n全部就绪")
    return 0


if __name__ == "__main__":
    sys.exit(main())
