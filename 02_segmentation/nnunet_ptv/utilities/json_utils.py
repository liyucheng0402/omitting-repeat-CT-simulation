# -*- coding: utf-8 -*-
"""JSON / YAML 读写的小工具（对应 ``nnunetv2.utilities.json_utils``）。"""
import json
import os
from typing import Any


def json_hook(obj):
    """让 numpy 标量/数组可被 json 序列化。"""
    import numpy as np
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError("Object of type %s is not JSON serializable" % type(obj).__name__)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: str, indent: int = 4) -> str:
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False, default=json_hook)
        f.write("\n")
    return path


def recursive_find_python_class(folder: str, class_name: str, current_module: str):
    """在 ``folder`` 目录里找名为 ``class_name`` 的类（nnUNetv2 同名函数的简化版）。

    用于按名字查训练器（``-tr nnUNetTrainer_PTV``）和预处理器。
    """
    import importlib
    if not os.path.isdir(folder):
        return None
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".py") or f.startswith("_"):
            continue
        modname = f[:-3]
        try:
            mod = importlib.import_module("%s.%s" % (current_module, modname))
        except Exception:
            continue
        if hasattr(mod, class_name):
            return getattr(mod, class_name)
    return None
