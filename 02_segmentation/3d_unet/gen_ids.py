# -*- coding: utf-8 -*-
"""
自动生成 train/val/test 病例清单。

用法：
    python gen_ids.py --c1 <中心1目录> --c2 <中心2目录> [--val_ratio 0.1] [--out configs/run.yaml]

按方案约定：中心1 全部用于训练（随机划出一小部分做验证），中心2 全部用于外部测试。
输出直接写回 config 的 train_ids / val_ids / test_ids（用 PyYAML）。
"""
import argparse
import os
import random

import yaml


def list_cases(d):
    return sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c1", required=True, help="中心1 病例目录")
    ap.add_argument("--c2", required=True, help="中心2 病例目录")
    ap.add_argument("--val_ratio", type=float, default=0.1, help="训练集中划出做验证的比例")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="configs/run.yaml")
    args = ap.parse_args()

    c1 = list_cases(args.c1)
    c2 = list_cases(args.c2)
    random.seed(args.seed)
    random.shuffle(c1)
    n_val = max(1, int(round(len(c1) * args.val_ratio)))
    val_ids = c1[:n_val]
    train_ids = c1[n_val:]

    # 写回 config
    with open(args.out, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["train_ids"] = train_ids
    cfg["val_ids"] = val_ids
    cfg["test_ids"] = c2
    with open(args.out, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    print("train=%d  val=%d  test=%d  (written to %s)" % (len(train_ids), len(val_ids), len(c2), args.out))


if __name__ == "__main__":
    main()
