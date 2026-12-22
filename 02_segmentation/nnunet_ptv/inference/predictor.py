# -*- coding: utf-8 -*-
"""推理器（对应 ``nnunetv2.inference.predictor.nnUNetPredictor``）。

接口按 nnUNetv2 的用法组织：

    pred = nnUNetPredictor(device=torch.device('cuda'))
    pred.initialize_from_trained_model_folder(
        r"...\\nnUNet_results\\Dataset101_CervixPTV\\nnUNetTrainer_PTV__nnUNetPlans__3d_fullres",
        use_folds=(0,), checkpoint_name='checkpoint_best.pth')
    prob = pred.predict_probabilities(preprocessed_npz_dict)

差异：nnUNetv2 的 ``predict_from_files`` 直接吐 NIfTI 分割；本研究的下游（质心评估）
需要**概率体**与 TTA 投票比例，所以主入口是 ``predict_probabilities``，
另外提供 ``export_segmentation_nifti`` 用于给临床/浏览用。
"""
import os
import warnings
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from ..configuration import DEFAULT_OVERLAP, DEFAULT_BLEND_MODE
from ..dataset.dataset_json import get_label_names, load_dataset_json
from ..experiment_planning.plans_handler import PlansManager
from ..network_architecture import build_network_from_configuration
from ..paths import get_trainer_run_dir
from ..preprocessing.default_preprocessor import PTVDefaultPreprocessor
from ..utilities.geometry import pad_to_min_shape, unpad_to
from ..utilities.logging_utils import log
from .sliding_window import (MODE_LEGACY, MODE_MIRROR, predict_sliding_window_return_logits,
                             mirror_flip_sets, predict_volume, resolve_flip_sets)


class nnUNetPredictor:
    def __init__(self,
                 tile_step_size: float = 0.75,
                 use_gaussian: bool = False,
                 use_mirroring: bool = True,
                 device: Optional[torch.device] = None,
                 verbose: bool = True,
                 allow_tqdm: bool = False,
                 tta_flips: int = 0):
        # tile_step_size 是 nnUNetv2 的写法（步长占 patch 的比例）；overlap = 1 - step。
        self.overlap = float(1.0 - tile_step_size)
        self.mode = "gaussian" if use_gaussian else "constant"
        self.use_mirroring = bool(use_mirroring)
        # tta_flips > 0 时走"旧 predict.py 的翻转顺序"（兼容既有 tta_flips 配置）；
        # 否则走 nnUNetv2 的镜像组合语义（mirroring_axes 的全部组合）。
        self.tta_flips = int(tta_flips or 0)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = verbose
        self.allow_tqdm = allow_tqdm

        self.network = None
        self.plans_manager: Optional[PlansManager] = None
        self.configuration_manager = None
        self.configuration_name: str = "3d_fullres"
        self.dataset_json: dict = {}
        self.label_names: List[str] = []
        self.mirroring_axes: Sequence[int] = ()
        self.patch_size = (128, 128, 128)
        self.sw_batch_size = 2
        self.checkpoint_path: Optional[str] = None
        self.checkpoint_meta: dict = {}

    # ------------------------------------------------------------------ 载入
    def initialize_from_trained_model_folder(self, model_training_output_dir: str,
                                             use_folds: Optional[Sequence] = None,
                                             checkpoint_name: str = "checkpoint_best.pth"):
        run_dir = model_training_output_dir.rstrip("\\/")
        fold_dirs = sorted(d for d in os.listdir(run_dir) if d.startswith("fold_"))
        if not fold_dirs:
            raise FileNotFoundError("%s 下没有 fold_* 目录（是不是指到了上一层？）" % run_dir)
        fold = fold_dirs[0]
        if use_folds is not None and len(list(use_folds)):
            f = list(use_folds)[0]
            fold = "fold_all" if str(f) == "all" else "fold_%s" % f

        # plans/dataset.json 正常在 run 根目录；也允许只搬了 fold_<n>/ 的场景
        plans_path = os.path.join(run_dir, "plans.json")
        dataset_json_path = os.path.join(run_dir, "dataset.json")
        if not os.path.isfile(plans_path):
            alt_plans = os.path.join(run_dir, fold, "plans.json")
            if not os.path.isfile(alt_plans):
                raise FileNotFoundError(
                    "找不到 plans.json：%s（也不在 %s 下）" % (plans_path, fold))
            plans_path = alt_plans
            if not os.path.isfile(dataset_json_path):
                dataset_json_path = os.path.join(run_dir, fold, "dataset.json")
        self.dataset_json = load_dataset_json(dataset_json_path)
        self.plans_manager = PlansManager(plans_path, self.dataset_json)
        self.configuration_name = self.plans_manager.configuration_names[0]
        self.configuration_manager = self.plans_manager.get_configuration(self.configuration_name)
        self.label_names = get_label_names(self.dataset_json)

        inf = self.plans_manager.configurations[self.plans_manager.configuration_names[0]].get(
            "inference", {})
        self.mirroring_axes = tuple(inf.get("mirroring_axes", ())) if self.use_mirroring else ()
        self.patch_size = self.configuration_manager.patch_size
        self.overlap = float(inf.get("overlap", self.overlap))
        self.mode = inf.get("mode", self.mode)

        ckpt_path = os.path.join(run_dir, fold, checkpoint_name)
        if not os.path.isfile(ckpt_path):
            alt = os.path.join(run_dir, fold, "checkpoint_latest.pth")
            if os.path.isfile(alt) and checkpoint_name == "checkpoint_best.pth":
                warnings.warn("没有 checkpoint_best.pth，改用 checkpoint_latest.pth")
                ckpt_path = alt
            else:
                raise FileNotFoundError("找不到权重：%s" % ckpt_path)
        self.checkpoint_path = ckpt_path

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.checkpoint_meta = {
            "path": ckpt_path,
            "epoch": int(ck.get("current_epoch", ck.get("epoch", -1))),
            "val_dice": float(ck.get("dice", float("nan"))),
            "best_dice": float(ck.get("best_dice", float("nan"))),
            "patch_size": ck.get("patch_size"),
            "trainer": ck.get("trainer_name"),
            "fold": fold,
        }
        if ck.get("patch_size") and list(ck["patch_size"]) != list(self.patch_size):
            warnings.warn("权重记录的 patch %s 与 plans %s 不一致，按 plans 推理"
                          % (list(ck["patch_size"]), list(self.patch_size)))

        n_in = len(self.dataset_json["channel_names"])
        n_out = len(self.dataset_json["labels"])
        self.network = build_network_from_configuration(
            self.plans_manager.configurations[self.configuration_name],
            num_input_channels=n_in, num_output_channels=n_out,
            deep_supervision=False)
        weights = ck.get("network_weights") or ck.get("state_dict")
        if weights is None:
            raise ValueError("%s 里没有 network_weights / state_dict" % ckpt_path)
        self.network.load_state_dict(weights, strict=True)
        self.network.to(self.device).eval()
        if self.verbose:
            log.info("推理器就绪：%s | epoch=%s val_dice=%.4f | patch=%s overlap=%.2f "
                     "mode=%s mirroring=%s",
                     os.path.basename(ckpt_path), self.checkpoint_meta["epoch"],
                     self.checkpoint_meta["val_dice"], list(self.patch_size),
                     self.overlap, self.mode, list(self.mirroring_axes) or "off")
        return self

    def initialize_from_checkpoint(self, checkpoint_path: str, plans: dict, dataset_json: dict,
                                   configuration: str = "3d_fullres"):
        """直接从单个 .pt/.pth + plans 初始化（给"换个权重试试"的场景）。"""
        self.dataset_json = dataset_json
        self.plans_manager = PlansManager(plans, dataset_json)
        self.configuration_name = configuration
        self.configuration_manager = self.plans_manager.get_configuration(configuration)
        self.label_names = get_label_names(dataset_json)
        inf = self.plans_manager.configurations[configuration].get("inference", {})
        self.mirroring_axes = tuple(inf.get("mirroring_axes", ())) if self.use_mirroring else ()
        self.patch_size = self.configuration_manager.patch_size
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.checkpoint_meta = {"path": checkpoint_path,
                                "epoch": int(ck.get("current_epoch", ck.get("epoch", -1))),
                                "val_dice": float(ck.get("dice", float("nan")))}
        self.network = build_network_from_configuration(
            self.plans_manager.configurations[configuration],
            num_input_channels=len(dataset_json["channel_names"]),
            num_output_channels=len(dataset_json["labels"]), deep_supervision=False)
        self.network.load_state_dict(ck.get("network_weights") or ck["state_dict"], strict=True)
        self.network.to(self.device).eval()
        self.checkpoint_path = checkpoint_path
        return self

    # ------------------------------------------------------------------ 推理
    def predict_probabilities(self, case_data: dict, sw_batch_size: int = 2):
        """``case_data`` = 预处理 npz 的内容（data/seg/spacing/...）。

        返回 ``(prob (K,D,H,W) float32, vote (D,H,W) float32 或 None, source_shape)``。
        vote 在启用镜像 TTA 时给出（每个体素被判为 PTV 的比例，供质心置信度使用）。
        """
        prob, vote, source_shape, _n = self.predict_detailed(case_data, sw_batch_size)
        return prob, vote, source_shape

    def tta_spec(self):
        """把两套历史配置翻译成 ``iso_tta`` 的三元组 ``(mode, axes, n_flips)``。

        * ``tta_flips > 0``  → 旧 ``predict.py`` 口径：按 8 路顺序取前 N（含 W 轴）
        * 有 ``mirroring_axes`` → nnUNetv2 口径：这些轴的**全部组合**（默认 D/H 共 4 路）
        * 都没有 → 不开 TTA

        ``n_flips`` 在 mirror 模式下只是「要跑几种」，实际轴由 ``axes`` 决定。
        """
        if self.tta_flips > 0:
            return MODE_LEGACY, (), int(self.tta_flips)
        if self.mirroring_axes:
            return MODE_MIRROR, tuple(self.mirroring_axes), len(mirror_flip_sets(self.mirroring_axes))
        return MODE_LEGACY, (), 0

    def augmentation_axes(self):
        """本次要试的翻转轴集合（``iso_tta`` 的语义，向后兼容旧调用方）。"""
        mode, axes, n = self.tta_spec()
        return [combo for _name, combo in resolve_flip_sets(n, axes, mode)]

    def predict_detailed(self, case_data: dict, sw_batch_size: int = 2):
        """带 TTA 投票比例的版本（多花一次内存，换取质心置信度）。

        TTA 的翻转/逆翻转/概率平均全部委托给仓库根的 ``iso_tta.predict_volume``，
        与 ``3D_unet`` / ``Swin_UNETR`` 是同一份实现；本函数只负责 pad/unpad 和
        把滑窗函数注入进去（因为 overlap/mode 是 nnUNet 侧口径，不能改动）。
        """
        data = np.asarray(case_data["data"], dtype=np.float32)
        if data.ndim == 3:
            data = data[None]
        source_shape = tuple(int(x) for x in data.shape[1:])
        padded = pad_to_min_shape(data, self.patch_size)

        mode, axes, n_flips = self.tta_spec()
        out = predict_volume(
            self.network, padded, patch_size=self.patch_size,
            sw_batch=int(sw_batch_size), multi_label=True,
            tta_flips=n_flips, tta_axes=axes, tta_mode=mode,
            overlap=self.overlap, blend_mode=self.mode, device=self.device,
            infer_fn=lambda x: predict_sliding_window_return_logits(
                self.network, x, self.patch_size, sw_batch_size,
                overlap=self.overlap, mode=self.mode, device=self.device))

        prob = unpad_to(out["prob"], source_shape).astype(np.float32)
        # vote 图只在真开 TTA 时才给（0 = 无 TTA），与旧 npz 的键集保持一致
        vote = None
        if out["tta_flips"]:
            vote = unpad_to(out["ptv_vote"], source_shape).astype(np.float32)
        return prob, vote, source_shape, max(1, int(out["tta_flips"]))

    # ------------------------------------------------------------------ 便捷
    def index_of_ptv(self) -> int:
        """PTV 在输出通道里的下标（label 1）。"""
        try:
            return int(self.dataset_json["labels"]["PTV"])
        except Exception:
            return 1


def get_run_dir(dataset_name: str, trainer_name: str = "nnUNetTrainer_PTV",
                plans_identifier: str = "nnUNetPlans",
                configuration: str = "3d_fullres") -> str:
    return get_trainer_run_dir(dataset_name, trainer_name, plans_identifier, configuration)
