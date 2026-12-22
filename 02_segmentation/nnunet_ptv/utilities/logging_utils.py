# -*- coding: utf-8 -*-
"""统一日志（原 ``common.py``）：带时间戳、同时输出到 stdout 与 run.log。"""
import logging
import os
import sys

_configured = False
_LOG_DIR = None


def _init():
    global _configured
    if _configured:
        return
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in root.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        root.addHandler(sh)
    _configured = True


def set_log_dir(d: str):
    """把后续日志同时写进 ``<d>/run.log``（只生效一次，避免重复 handler）。"""
    global _LOG_DIR
    _init()
    if _LOG_DIR:
        return
    _LOG_DIR = d
    os.makedirs(d, exist_ok=True)
    fh = logging.FileHandler(os.path.join(d, "run.log"), encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s",
                                      "%Y-%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(fh)


log = logging.getLogger("nnunetv2_ptv")
_init()
