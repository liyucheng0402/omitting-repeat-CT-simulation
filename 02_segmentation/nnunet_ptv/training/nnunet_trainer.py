# -*- coding: utf-8 -*-
"""训练器基类（对应 ``nnunetv2.training.nnUNetTrainer.nnUNetTrainer``）。

接口刻意与 nnUNetv2 同名同序，便于日后直接拿官方类替换：

    trainer = nnUNetTrainer(plans, configuration, fold, dataset_json, device)
    trainer.initialize()
    trainer.run_training()

子类只需覆写 ``__init__`` 里的超参或少数钩子（``build_loss_function``、
``get_mirroring_axes``、``_build_augmentation`` …），这是 nnUNetv2 的扩展方式。

与官方实现的差异（都写在 ``docs/MIGRATION.md``）
    1. 不裁剪梯度（旧实现没有；默认 ``grad_clip_norm=0``）
    2. 学习率恒定（旧实现没有 scheduler）
    3. 支持 multi-hot 多标签（逐通道 sigmoid）
    4. 验证走"整卷居中补齐 + 滑窗"，与推理完全同一条路径
    5. checkpoint 里**同时**写 nnUNetv2 的 ``network_weights`` 与旧格式的
       ``state_dict``/``epoch``/``dice`` 等键，两套工具都能读（同一个张量对象，
       torch.save 按 storage 去重，文件不会翻倍）
"""
import csv
import hashlib
import json
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.utils import set_determinism

from ..configuration import DEFAULT_MIRRORING_AXES, PREPROCESS_VERSION, check_and_update_config
from ..dataset.nnunet_dataset import NNUNetDataset
from ..experiment_planning.plans_handler import PlansManager
from ..network_architecture import build_network_from_configuration, count_parameters
from ..paths import (get_dataset_json_path, get_output_folder, get_trainer_run_dir,
                     join_preprocessed, load_splits)
from ..utilities.logging_utils import log, set_log_dir
from .dataloader import (get_train_dataloader, get_val_dataloader,
                         num_iterations_per_epoch)


class nnUNetTrainer:
    # ---- 可被 CLI / 子类覆盖的超参 ----
    num_epochs: int = 1000
    num_samples_per_case: int = 2
    val_every: int = 10
    val_sw_batch_size: int = 2
    initial_lr: float = 1e-4
    weight_decay: float = 1e-5
    num_workers: int = 2
    oversample_foreground_percent: float = 0.5
    grad_clip_norm: float = 0.0
    seed: int = 42
    save_legacy_keys: bool = True
    # "constant" = 恒定学习率（旧行为）；"poly" = initial_lr*(1-epoch/num_epochs)^poly_power
    lr_schedule: str = "constant"
    poly_power: float = 0.9
    # >0 时，连续这么多次验证都没有刷新 best 就提前停（0 = 关闭）
    early_stop_patience: int = 0

    def __init__(self, plans: dict, configuration: str, fold, dataset_json: dict,
                 device: Optional[torch.device] = None, unpack_dataset: bool = True,
                 **kwargs):
        self.plans = plans
        self.configuration_name = configuration
        self.fold = fold
        self.dataset_json = dataset_json
        self.unpack_dataset = bool(unpack_dataset)

        check_and_update_config(verbose=False)
        self.plans_manager = PlansManager(plans, dataset_json)
        self.configuration_manager = self.plans_manager.get_configuration(configuration)
        self.dataset_name = plans["dataset_name"]
        self.trainer_name = self.__class__.__name__

        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # nnUNetv2 布局：<trainer>__<plans>__<config>/ 为 run 目录（放 plans.json、dataset.json），
        # 权重落在其下的 fold_<n>/
        self.output_folder_base = get_trainer_run_dir(self.dataset_name, self.trainer_name,
                                                     self.plans_manager.plans_name,
                                                     configuration)
        self.output_folder = get_output_folder(self.dataset_name, self.trainer_name,
                                               self.plans_manager.plans_name,
                                               configuration, fold)
        os.makedirs(self.output_folder, exist_ok=True)
        set_log_dir(self.output_folder)

        self.current_epoch = 0
        self.current_lr = float(self.initial_lr)
        self.best_dice = -1.0
        self.bad_val_count = 0
        self.last_val: Dict = {"mean": float("nan"), "per_roi": {}, "loss": float("nan")}
        self.logger: Dict[str, list] = {"train_losses": [], "val_losses": [],
                                        "mean_fg_dice": [], "epoch_start": [],
                                        "lrs": [], "dice_per_class": []}
        self.elapsed_seconds = 0.0

        self.network = None
        self.optimizer = None
        self.loss = None
        self.dataloader_train = None
        self.dataloader_val = None
        self.dataset_tr = None
        self.dataset_val = None
        self.splits: List[dict] = []
        self.n_train = self.n_val = 0
        self.num_input_channels = 1
        self.num_output_channels = 2
        self.roi_names: List[str] = []

    # ------------------------------------------------------------------ 初始化
    def _get_splits(self) -> dict:
        self.splits = load_splits(self.dataset_name)
        if str(self.fold) == "all":
            return {"train": self.splits[0]["train"] + self.splits[0]["val"],
                    "val": self.splits[0]["train"] + self.splits[0]["val"]}
        idx = int(self.fold)
        if idx >= len(self.splits):
            raise ValueError("fold %d 不存在（splits_final.json 只有 %d 折）"
                             % (idx, len(self.splits)))
        return self.splits[idx]

    def initialize(self):
        from ..configuration import determine_num_input_channels, determine_num_segmentation_heads
        split = self._get_splits()
        self.n_train, self.n_val = len(split["train"]), len(split["val"])
        if self.n_train == 0:
            raise RuntimeError("fold %s 的训练集为空" % self.fold)
        if self.n_val == 0:
            log.warning("fold %s 的验证集为空：将无法做模型选择（best 不会被更新）", self.fold)

        self.num_input_channels = determine_num_input_channels(self.dataset_json)
        self.num_output_channels = determine_num_segmentation_heads(self.dataset_json)
        labelled = sorted(self.dataset_json["labels"].items(), key=lambda kv: int(kv[1]))
        self.roi_names = [k for k, v in labelled if int(v) != 0]

        pre_dir = join_preprocessed(self.dataset_name)
        data_id = self.plans_manager.get_data_identifier(self.configuration_name)
        self.dataset_tr = NNUNetDataset(os.path.join(pre_dir, data_id), split["train"],
                                        unpack=self.unpack_dataset)
        self.dataset_val = NNUNetDataset(os.path.join(pre_dir, data_id), split["val"],
                                         unpack=self.unpack_dataset) if self.n_val else None

        patch = self.configuration_manager.patch_size
        self.dataloader_train = get_train_dataloader(
            self.dataset_tr, split["train"], patch, self.configuration_manager.batch_size,
            num_samples_per_case=self.num_samples_per_case, num_workers=self.num_workers,
            seed=self.seed)
        self.dataloader_val = (get_val_dataloader(self.dataset_val, split["val"], patch,
                                                  num_workers=self.num_workers)
                               if self.dataset_val is not None else None)

        self.network = build_network_from_configuration(
            self.plans_manager.configurations[self.configuration_name],
            num_input_channels=self.num_input_channels,
            num_output_channels=self.num_output_channels,
            deep_supervision=False).to(self.device)
        self.optimizer = self.configure_optimizers()
        self.loss = self.build_loss_function()

        log.info("训练器 %s | fold=%s | 设备=%s | patch=%s batch=%d",
                 self.trainer_name, self.fold, self.device, patch,
                 self.configuration_manager.batch_size)
        log.info("网络：%s  %.2f M 参数 | 输入 %d 通道 → 输出 %d 通道",
                 type(self.network).__name__, count_parameters(self.network),
                 self.num_input_channels, self.num_output_channels)
        log.info("数据：train %d 例 / val %d 例 | 每步 %d 个 patch | 每例 %d 个 patch",
                 self.n_train, self.n_val, self.configuration_manager.batch_size,
                 self.num_samples_per_case)
        log.info("输出：%s", self.output_folder)
        self._dump_training_config()

    def _dump_training_config(self):
        cfg = {
            "trainer": self.trainer_name,
            "dataset_name": self.dataset_name,
            "configuration": self.configuration_name,
            "fold": self.fold,
            "num_epochs": self.num_epochs,
            "num_samples_per_case": self.num_samples_per_case,
            "val_every": self.val_every,
            "val_sw_batch_size": self.val_sw_batch_size,
            "batch_size": self.configuration_manager.batch_size,
            "patch_size": list(self.configuration_manager.patch_size),
            "spacing": list(self.configuration_manager.spacing),
            "initial_lr": self.initial_lr,
            "weight_decay": self.weight_decay,
            "oversample_foreground_percent": self.oversample_foreground_percent,
            "grad_clip_norm": self.grad_clip_norm,
            "lr_schedule": self.lr_schedule,
            "poly_power": self.poly_power if str(self.lr_schedule) == "poly" else None,
            "early_stop_patience": self.early_stop_patience,
            "num_workers": self.num_workers,
            "seed": self.seed,
            "device": str(self.device),
            "mirroring_axes": list(self.get_mirroring_axes()),
            "n_train": self.n_train,
            "n_val": self.n_val,
            "roi_names": self.roi_names,
            "preprocess_version": PREPROCESS_VERSION,
        }
        with open(os.path.join(self.output_folder, "training_config.json"), "w",
                  encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------ 可覆写钩子
    def configure_optimizers(self):
        return torch.optim.AdamW(self.network.parameters(), lr=float(self.initial_lr),
                                 weight_decay=float(self.weight_decay))

    def build_loss_function(self):
        """逐结构独立 sigmoid + BCE + soft Dice（背景不计）。

        与旧实现同一调用参数：DiceCELoss(sigmoid=True, softmax=False, to_onehot_y=False,
        include_background=False, squared_pred=True, batch=True)。
        """
        return DiceCELoss(sigmoid=True, softmax=False, to_onehot_y=False,
                          include_background=False, squared_pred=True, batch=True)

    def get_mirroring_axes(self) -> Tuple[int, ...]:
        inf = self.plans_manager.configurations[self.configuration_name].get("inference", {})
        axes = inf.get("mirroring_axes", DEFAULT_MIRRORING_AXES)
        return tuple(int(a) for a in axes)

    def set_deep_supervision_enabled(self, enabled: bool):
        return None                      # 单输出网络，保留接口

    # ------------------------------------------------------------------ 训练
    def on_train_epoch_start(self):
        self.network.train()
        self.logger["epoch_start"].append(time.time())
        # 关键：把 epoch 传给 dataset，否则每轮 patch/增强完全一样（见 dataloader.set_epoch）
        ds = getattr(self.dataloader_train, "dataset", None)
        if ds is not None and hasattr(ds, "set_epoch"):
            ds.set_epoch(self.current_epoch)
        self._apply_lr_schedule(self.current_epoch)

    def _apply_lr_schedule(self, epoch: int) -> None:
        """按 ``lr_schedule`` 设定本 epoch 的学习率。

        ``constant``：保持 ``initial_lr``（旧行为，为了复现历史结果而保留默认）。
        ``poly``：``initial_lr * (1 - epoch/num_epochs)^poly_power``，nnUNetv2 官方默认形状。
        恒定学习率在"数据量小 + 无强增强"时不会自己收敛到平坦极小值，这是本数据集
        验证指标在 ep260 之后缓慢下滑的原因之一。
        """
        sched = str(getattr(self, "lr_schedule", "constant") or "constant").lower()
        if sched == "constant":
            lr = float(self.initial_lr)
        elif sched == "poly":
            p = float(getattr(self, "poly_power", 0.9))
            lr = float(self.initial_lr) * max(0.0, 1.0 - epoch / float(self.num_epochs)) ** p
        else:
            raise ValueError("未知 lr_schedule=%r（可选 constant / poly）" % (sched,))
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        self.current_lr = lr
        log_list = self.logger.get("lrs")
        if log_list is not None:
            log_list.append(lr)

    def train_step(self, batch) -> float:
        data = batch["data"].to(self.device).float()
        target = batch["target"].to(self.device).float()
        self.optimizer.zero_grad(set_to_none=True)
        output = self.network(data)
        loss = self.loss(output, target)
        loss.backward()
        if self.grad_clip_norm and self.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.grad_clip_norm)
        self.optimizer.step()
        return float(loss.detach().cpu())

    def validation_step(self, batch):
        data = batch["data"].to(self.device).float()
        target = batch["target"].to(self.device).float()
        with torch.no_grad():
            logits = sliding_window_inference(data, self.configuration_manager.patch_size,
                                              int(self.val_sw_batch_size), self.network)
            prob = torch.sigmoid(logits)
            pred = (prob > 0.5).float()
            val_loss = float(self.loss(logits, target).detach().cpu()) if self.loss else float("nan")
        return pred, target, val_loss

    def on_validation_epoch_end(self, per_class: np.ndarray, val_loss: float):
        mean_dice = float(np.nanmean(per_class)) if per_class.size else float("nan")
        pd_ = {r: (float(per_class[i]) if i < per_class.size else float("nan"))
               for i, r in enumerate(self.roi_names)}
        self.last_val = {"mean": mean_dice, "per_roi": pd_, "loss": val_loss}
        self.logger["val_losses"].append(val_loss)
        self.logger["mean_fg_dice"].append(mean_dice)
        self.logger["dice_per_class"].append(pd_)
        return mean_dice

    def run_epoch(self) -> float:
        self.on_train_epoch_start()
        total, n = 0.0, 0
        for batch in self.dataloader_train:
            total += self.train_step(batch)
            n += 1
        return total / max(1, n)

    def validate(self) -> float:
        if self.dataloader_val is None or self.n_val == 0:
            return float("nan")
        self.network.eval()
        metric = DiceMetric(include_background=False, reduction="mean_batch", get_not_nans=True)
        tot_loss, n = 0.0, 0
        for batch in self.dataloader_val:
            pred, target, vl = self.validation_step(batch)
            metric(y_pred=pred, y=target)
            if np.isfinite(vl):
                tot_loss += vl
                n += 1
        agg = metric.aggregate()
        per_class = agg[0] if isinstance(agg, (tuple, list)) else agg
        per_class = np.asarray(torch.as_tensor(per_class).detach().cpu().numpy(),
                               dtype=float).flatten()
        return self.on_validation_epoch_end(per_class, (tot_loss / n) if n else float("nan"))

    # ------------------------------------------------------------------ 主循环
    def run_training(self):
        if self.network is None:
            self.initialize()
        set_determinism(seed=int(self.seed))

        ckpt_latest = os.path.join(self.output_folder, "checkpoint_latest.pth")
        ckpt_best = os.path.join(self.output_folder, "checkpoint_best.pth")
        metrics_path = os.path.join(self.output_folder, "metrics.csv")
        header = (["epoch", "train_loss", "val_loss", "val_mean_dice"]
                  + ["dice_" + r.replace(" ", "_") for r in self.roi_names])

        start_epoch = 1
        if self.current_epoch > 0:            # --c 续训
            start_epoch = self.current_epoch + 1

        write_header = not (os.path.isfile(metrics_path) and start_epoch > 1)
        if not write_header:
            self._truncate_metrics(metrics_path, header, start_epoch)
        mf = open(metrics_path, "w" if write_header else "a", newline="", encoding="utf-8-sig")
        mw = csv.writer(mf)
        if write_header:
            mw.writerow(header)

        t0 = time.time()
        improved = False
        mean_dice = float("nan")
        val_loss = float("nan")
        for epoch in range(start_epoch, int(self.num_epochs) + 1):
            self.current_epoch = epoch
            epoch_t0 = time.time()
            train_loss = self.run_epoch()
            # 耗时累加：self.elapsed_seconds 只存"到上一轮为止"的总秒数，
            # 这里只加本轮增量。旧写法 elapsed_seconds + (now - t0) 会把总量重复计入，
            # 日志里的"已训练 X min"因此呈平方增长（1000 轮时报成 4000 小时）。
            elapsed = self.elapsed_seconds + (time.time() - epoch_t0)
            log.info("epoch %d/%d  train_loss=%.4f  lr=%.2e  (已训练 %.1f min)",
                     epoch, self.num_epochs, train_loss, float(getattr(self, "current_lr",
                                                                     self.initial_lr)),
                     elapsed / 60)

            val_due = (epoch % int(self.val_every) == 0) or (epoch == int(self.num_epochs))
            improved = False
            if val_due and self.n_val > 0:
                mean_dice = self.validate()
                val_loss = self.last_val["loss"]
                log.info("  val_loss=%.4f  val_mean_dice=%.4f", val_loss, mean_dice)
                for r, v in self.last_val["per_roi"].items():
                    log.info("    %-16s dice=%.4f", r, v)
                mw.writerow([epoch, "%.6f" % train_loss, "%.6f" % val_loss,
                             "%.6f" % mean_dice]
                            + ["%.6f" % self.last_val["per_roi"].get(r, float("nan"))
                               for r in self.roi_names])
                mf.flush()
                if np.isfinite(mean_dice) and mean_dice > self.best_dice:
                    self.best_dice = float(mean_dice)
                    self.bad_val_count = 0
                    improved = True
                else:
                    self.bad_val_count += 1

            self.elapsed_seconds = elapsed
            self.save_checkpoint(ckpt_latest)
            if improved:
                self.save_checkpoint(ckpt_best)
                log.info("  -> checkpoint_best.pth (dice=%.4f)", self.best_dice)

            patience = int(getattr(self, "early_stop_patience", 0) or 0)
            if patience > 0 and self.bad_val_count >= patience:
                log.info("早停：连续 %d 次验证未刷新 best（best=%.4f @ 更早的 epoch），"
                         "在第 %d 轮停止。", patience, self.best_dice, epoch)
                break

        mf.close()
        if not os.path.isfile(ckpt_best):
            self.save_checkpoint(ckpt_best)
            log.warning("从未触发验证/未改进，checkpoint_best.pth 与 latest 相同")
        log.info("训练结束：best val mean dice = %.4f，用时 %.1f min",
                 self.best_dice, (self.elapsed_seconds) / 60)
        log.info("权重：%s ; %s", ckpt_best, ckpt_latest)
        return self.best_dice

    @staticmethod
    def _truncate_metrics(path: str, header, start_epoch: int):
        """续训时删掉 >= start_epoch 的旧行，避免重复/错序。"""
        try:
            with open(path, newline="", encoding="utf-8-sig") as f:
                rows = list(csv.reader(f))
            kept = [r for r in rows[1:] if r and int(float(r[0])) < start_epoch]
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(kept)
        except Exception as e:
            log.warning("整理 metrics.csv 失败（不影响训练）：%s", e)

    # ------------------------------------------------------------------ 权重
    def _checkpoint_payload(self) -> dict:
        sd = self.network.state_dict()
        payload = {
            # ---- nnUNetv2 标准字段 ----
            "network_weights": sd,
            "optimizer_state": self.optimizer.state_dict() if self.optimizer else None,
            "current_epoch": int(self.current_epoch),
            "logging": self.logger,
            "inference_allowed_mirroring_axes": list(self.get_mirroring_axes()),
            "patch_size": list(self.configuration_manager.patch_size),
            "trainer_name": self.trainer_name,
            "configuration": self.configuration_name,
            "dataset_name": self.dataset_name,
            "fold": self.fold,
        }
        if self.save_legacy_keys:
            # 旧格式（iso_system / 旧 predict.py / model_registry 都按这些键读）
            payload.update({
                "format": "iso-train-state/2",
                "state_dict": sd,              # 与 network_weights 同一对象
                "epoch": int(self.current_epoch),
                "dice": float(self.last_val["mean"]) if np.isfinite(self.last_val["mean"]) else float("nan"),
                "best_dice": float(self.best_dice),
                "train_loss": None,
                "val_loss": (float(self.last_val["loss"])
                             if np.isfinite(self.last_val["loss"]) else None),
                "per_roi_dice": self.last_val["per_roi"],
                "elapsed_seconds": float(self.elapsed_seconds),
                "rng": self._rng_state(),
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "out_channels": int(self.num_output_channels),
                "roi_names": list(self.roi_names),
                "multi_label": True,
                "patch_size": list(self.configuration_manager.patch_size),
                "channels": list(self.plans_manager.configurations[self.configuration_name]
                                 ["architecture"]["arch_kwargs"]["channels"]),
                "strides": list(self.plans_manager.configurations[self.configuration_name]
                                ["architecture"]["arch_kwargs"]["strides"]),
                "num_res_units": int(self.plans_manager.configurations[self.configuration_name]
                                     ["architecture"]["arch_kwargs"]["num_res_units"]),
                "norm": str(self.plans_manager.configurations[self.configuration_name]
                            ["architecture"]["arch_kwargs"]["norm"]),
                "target_spacing": list(self.configuration_manager.spacing),
                "preprocess_version": PREPROCESS_VERSION,
                "split_fingerprint": self._split_fingerprint(),
                "n_train": self.n_train,
                "n_val": self.n_val,
            })
        return payload

    def save_checkpoint(self, filename: str):
        payload = self._checkpoint_payload()
        tmp = filename + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, filename)

    def load_checkpoint(self, filename: Optional[str] = None):
        path = filename or os.path.join(self.output_folder, "checkpoint_latest.pth")
        if not os.path.isfile(path):
            raise FileNotFoundError("找不到检查点：%s（--c 续训需要它存在）" % path)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        weights = ck.get("network_weights") or ck.get("state_dict")
        if weights is None:
            raise ValueError("%s 里既没有 network_weights 也没有 state_dict" % path)
        missing, unexpected = self.network.load_state_dict(weights, strict=False)
        if missing or unexpected:
            raise RuntimeError("检查点与当前网络结构不符：缺 %d 键 / 多 %d 键（%s）"
                               % (len(missing), len(unexpected), (missing or unexpected)[:3]))
        if ck.get("optimizer_state"):
            try:
                self.optimizer.load_state_dict(ck["optimizer_state"])
            except Exception as e:
                log.warning("优化器状态无法恢复（将用初始 lr 继续）：%s", e)
        self.current_epoch = int(ck.get("current_epoch", ck.get("epoch", 0)))
        self.best_dice = float(ck.get("best_dice", -1.0))
        self.elapsed_seconds = float(ck.get("elapsed_seconds", 0.0))
        self.logger = ck.get("logging", self.logger) or self.logger
        log.info("续训：%s（epoch=%d，best=%.4f，已训练 %.1f min）",
                 os.path.basename(path), self.current_epoch, self.best_dice,
                 self.elapsed_seconds / 60)

    # ------------------------------------------------------------------ 杂项
    def _split_fingerprint(self) -> str:
        s = "|".join(self.splits[0]["train"]) + "#" + "|".join(self.splits[0]["val"])
        return hashlib.md5(s.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _hardlink_or_copy(src: str, dst: str):
        try:
            if os.path.exists(dst):
                os.remove(dst)
            os.link(src, dst)
        except Exception:
            import shutil
            shutil.copy2(src, dst)

    @staticmethod
    def _rng_state() -> dict:
        st = {"python": random.getstate(), "numpy": np.random.get_state(),
              "torch": torch.get_rng_state()}
        if torch.cuda.is_available():
            try:
                st["cuda"] = torch.cuda.get_rng_state_all()
            except Exception:
                pass
        return st

    # ------------------------------------------------------------------ 便捷
    def get_dataloader_train(self):
        return self.dataloader_train

    def get_dataloader_val(self):
        return self.dataloader_val

    @property
    def num_iterations_per_epoch(self) -> int:
        return num_iterations_per_epoch(self.n_train, self.num_samples_per_case,
                                        self.configuration_manager.batch_size)
