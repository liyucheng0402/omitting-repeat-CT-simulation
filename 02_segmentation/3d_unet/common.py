# -*- coding: utf-8 -*-
"""统一日志：带时间戳 + 级别，同时输出到 stdout 与 workdir/run.log。

另外负责一件事：把仓库根目录挂到 ``sys.path``，使 ``iso_tta.py``（TTA 推理的
唯一实现，三套代码共用）可以 ``import iso_tta``。放在这里是因为本模块被所有
其它模块 import，注入时机最早、且只需要一处。
"""
import logging
import os
import sys

_configured = False
_LOG_DIR = None


def _ensure_repo_root():
    """把 ``prediction_iso/`` 加进 sys.path（iso_tta.py 就在那里）。

    三套代码（3D_unet / Swin_UNETR / nnunetv2）共用同一份 TTA 实现：
    改一处，三边同时生效，不必再手工同步三份副本。
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if os.path.isfile(os.path.join(root, "iso_tta.py")) and root not in sys.path:
        sys.path.insert(0, root)
    return root


REPO_ROOT = _ensure_repo_root()


def _init():
    global _configured
    if _configured:
        return
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)
    _configured = True


def set_log_dir(d):
    global _LOG_DIR
    _init()
    if _LOG_DIR:
        return
    _LOG_DIR = d
    os.makedirs(d, exist_ok=True)
    fh = logging.FileHandler(os.path.join(d, "run.log"), encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(fh)


log = logging.getLogger("iso")
_init()
