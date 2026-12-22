# -*- coding: utf-8 -*-
"""
search_centroid_hyperparams.py
================================================================================
可微质心损失的超参搜索（λ, μ）。

策略：
    每个 (λ, μ) 组合用缩短版训练（默认 300 epoch），训练完成后在验证集上
    评估 PTV 质心误差（d_pred_gt 中位数），以此作为选择标准。最后汇总各组合，
    选出质心误差最低的组合，供完整训练（1000 epoch）使用。

为什么在验证集选：test 集（C2）是最终外部评估，不能用它调参，否则过拟合。

用法：
    python search_centroid_hyperparams.py \
        --config configs/run_centroid.yaml \
        --grid "0.05,0.5,1.0:0.0,0.1" \
        --epochs 300

    --grid 格式：lambda1,lambda2:mu1,mu2（笛卡尔积）
"""
import os
import sys
import shutil
import argparse
import subprocess
import tempfile

import yaml

PYTHON = sys.executable
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_grid(grid_str):
    lam_s, mu_s = grid_str.split(":")
    lams = [float(x) for x in lam_s.split(",") if x.strip()]
    mus = [float(x) for x in mu_s.split(",") if x.strip()]
    return [(l, m) for l in lams for m in mus]


def make_config(base_cfg_path, lam, mu, epochs, out_path):
    with open(base_cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["centroid_lambda"] = lam
    cfg["centroid_mu"] = mu
    cfg["max_epochs"] = epochs
    # workdir / dataset_dir 用绝对路径，避免相对临时 config 目录解析出错
    base_dir = os.path.dirname(os.path.abspath(base_cfg_path))
    cfg["workdir"] = os.path.join(base_dir, f"workdir_centroid_l{lam}_m{mu}")
    ds = cfg.get("dataset_dir") or os.path.join(base_dir, "workdir", "dataset")
    cfg["dataset_dir"] = ds if os.path.isabs(ds) else os.path.join(base_dir, ds)
    # centers / data_root 也转绝对路径，防止相对临时目录解析错
    cfg["data_root"] = os.path.abspath(cfg.get("data_root", base_dir))
    for c in cfg.get("centers", []):
        if c.get("dir") and not os.path.isabs(c["dir"]):
            c["dir"] = os.path.join(base_dir, c["dir"])
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return out_path


def run_train(config_path):
    cmd = [PYTHON, os.path.join(BASE_DIR, "main.py"),
           "--config", config_path, "--stage", "train"]
    print(f"  [train] {cmd}")
    r = subprocess.run(cmd, cwd=BASE_DIR)
    return r.returncode == 0


def run_val_centroid(config_path):
    cmd = [PYTHON, os.path.join(BASE_DIR, "eval_val_centroid.py"),
           "--config", config_path]
    print(f"  [eval] {cmd}")
    r = subprocess.run(cmd, cwd=BASE_DIR, capture_output=True, text=True)
    # 从输出里解析中位数
    import re
    m = re.search(r"中位数 = ([\d.]+) mm", r.stdout + r.stderr)
    median = float(m.group(1)) if m else None
    return median, (r.stdout + r.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/run_centroid.yaml")
    ap.add_argument("--grid", default="0.05,0.5,1.0:0.0,0.1")
    ap.add_argument("--epochs", type=int, default=300)
    args = ap.parse_args()

    combos = parse_grid(args.grid)
    print(f"超参搜索：{len(combos)} 个组合，每个 {args.epochs} epoch")
    print("组合:", combos)

    tmpdir = tempfile.mkdtemp(prefix="hpsearch_", dir=BASE_DIR)
    results = []
    for i, (lam, mu) in enumerate(combos, 1):
        print(f"\n{'='*60}\n[{i}/{len(combos)}] λ={lam}, μ={mu}")
        cfg_path = os.path.join(tmpdir, f"cfg_l{lam}_m{mu}.yaml")
        make_config(args.config, lam, mu, args.epochs, cfg_path)

        ok = run_train(cfg_path)
        if not ok:
            print(f"  [fail] 训练失败，跳过 λ={lam} μ={mu}")
            results.append({"lambda": lam, "mu": mu, "val_median_mm": None, "status": "train_fail"})
            continue

        median, logtxt = run_val_centroid(cfg_path)
        status = "ok" if median is not None else "eval_fail"
        results.append({"lambda": lam, "mu": mu, "val_median_mm": median, "status": status})
        print(f"  [result] λ={lam} μ={mu} -> val质心中位 {median} mm")

    # 汇总
    print("\n" + "=" * 60)
    print("超参搜索结果汇总（验证集 d_pred_gt 中位数，mm）：")
    ok_results = [r for r in results if r["val_median_mm"] is not None]
    for r in sorted(ok_results, key=lambda x: x["val_median_mm"]):
        print(f"  λ={r['lambda']:>5}  μ={r['mu']:>5}  ->  {r['val_median_mm']:.2f} mm")
    if ok_results:
        best = min(ok_results, key=lambda x: x["val_median_mm"])
        print(f"\n最优组合：λ={best['lambda']}, μ={best['mu']}（质心中位 {best['val_median_mm']:.2f} mm）")
        print(f"建议用该组合跑完整 1000 epoch。")
    fails = [r for r in results if r["val_median_mm"] is None]
    if fails:
        print(f"\n失败组合：{[(r['lambda'], r['mu']) for r in fails]}")

    # 清理临时配置
    shutil.rmtree(tmpdir, ignore_errors=True)
    print(f"\n临时配置已清理。搜索结果见上。")


if __name__ == "__main__":
    main()
