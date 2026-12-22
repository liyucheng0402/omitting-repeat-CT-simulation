# -*- coding: utf-8 -*-
"""
宫颈癌放疗靶区/危及器官分割 + PTV 质心预测 —— 主入口。

用法：
    python main.py --config configs/run.yaml --stage <stage>

stage:
    index       只做数据索引与划分检查（不训练），输出 workdir/split.csv|json + data_index.json
    preprocess  原始 DICOM -> 统一 npy/npz 数据集
    train       C1 训练（内部再划 train/val），含训练前数据检查
    predict     外部测试中心 C2 推理，保存每例预测
    centroid    由预测 PTV mask 算质心，输出 d2 与汇总
    evaluate    C2 独立评估（逐结构 Dice/HD95/ASD），不参与模型选择
    all         preprocess -> train -> predict -> centroid（评估请单独跑 evaluate）
"""
import argparse

from common import log


STAGES = ["index", "preprocess", "train",  "predict", "centroid", "evaluate", "all"]


def main():
    ap = argparse.ArgumentParser(description="iso-center segmentation & centroid pipeline")
    ap.add_argument("--config", default="configs/run.yaml", help="yaml 配置文件路径")
    ap.add_argument("--stage", default="all", choices=STAGES, help="只跑某一步")
    ap.add_argument("--resume", action="store_true",
                    help="训练阶段强制续训：等价于把 config 里的 resume 设为 true")
    ap.add_argument("--resume-from", default="",
                    help="训练阶段指定检查点路径续训（优先于 --resume 与 config.resume）")
    args = ap.parse_args()

    from config import load_config
    cfg = load_config(args.config)
    if args.resume_from:
        cfg["resume_from"] = args.resume_from
        cfg["resume"] = True
    elif args.resume:
        cfg["resume"] = True
    log.info("config loaded: %s", args.config)

    if args.stage == "index":
        import dataset_index
        idx = dataset_index.build_index(cfg)
        sp = dataset_index.make_splits(cfg, idx)
        dataset_index.assert_nonempty(sp, require_val=True)
        dataset_index.save_splits(cfg, idx, sp)
        log.info("train=%d val=%d test=%d", len(sp["train"]), len(sp["val"]), len(sp["test"]))
        return

    if args.stage in ("preprocess", "all"):
        import preprocess
        preprocess.run(cfg)
    if args.stage in ("train", "all"):
        import train
        train.run(cfg)
    if args.stage in ("predict", "all"):
        import predict
        predict.run(cfg)
    if args.stage in ("centroid", "all"):
        import centroid
        centroid.run(cfg)
    if args.stage == "evaluate":
        import evaluate
        evaluate.run(cfg)

    log.info("done.")


if __name__ == "__main__":
    main()
