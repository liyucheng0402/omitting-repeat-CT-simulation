# -*- coding: utf-8 -*-
"""命令行共用的小工具。"""
import os
from typing import Optional

from .. import configuration, paths
from ..dataset.dataset_json import load_dataset_json
from ..experiment_planning.plans_handler import PlansManager


def resolve_dataset(dataset_id, require_plans: bool = False):
    """返回 (dataset_name, preprocessed_dir, dataset_json, plans_manager|None)。"""
    name = paths.find_dataset_folder(dataset_id)
    pre_dir = paths.join_preprocessed(name)
    ds_json = load_dataset_json(os.path.join(pre_dir, "dataset.json")) \
        if os.path.isfile(os.path.join(pre_dir, "dataset.json")) \
        else load_dataset_json(os.path.join(paths.join_raw(name), "dataset.json"))
    pm = None
    plans_path = paths.get_plans_path(name, which="preprocessed")
    if os.path.isfile(plans_path):
        pm = PlansManager(plans_path, ds_json)
    elif require_plans:
        raise FileNotFoundError(
            "找不到 plans：%s\n先运行 nnunetv2_plan_and_preprocess -d %s"
            % (plans_path, dataset_id))
    return name, pre_dir, ds_json, pm


def default_run_dir(dataset_name: str, trainer: str = configuration.DEFAULT_TRAINER,
                    configuration_name: str = configuration.DEFAULT_CONFIGURATION,
                    plans_identifier: str = configuration.DEFAULT_PLANS_IDENTIFIER) -> str:
    return paths.get_trainer_run_dir(dataset_name, trainer, plans_identifier, configuration_name)


def default_predictions_dir(dataset_name: str, trainer: str, configuration_name: str,
                            fold=0, plans_identifier: str = configuration.DEFAULT_PLANS_IDENTIFIER
                            ) -> str:
    return os.path.join(paths.get_output_folder(dataset_name, trainer, plans_identifier,
                                                configuration_name, fold), "predictions")


def case_ids_of_folder(folder: str, file_ending: str = ".nii.gz"):
    return paths.get_case_identifiers(folder, file_ending)


def resolve_case_list(input_path: str, file_ending: str = ".nii.gz",
                      only: Optional[list] = None):
    """``-i`` 可以是目录（imagesTs）或单个文件；返回 [(case_id, [image_path...])]。"""
    if os.path.isdir(input_path):
        ids = paths.get_case_identifiers(input_path, file_ending)
        out = [(c, [os.path.join(input_path, c + "_0000" + file_ending)]) for c in ids]
    elif os.path.isfile(input_path):
        stem = os.path.basename(input_path)
        if stem.endswith(file_ending):
            stem = stem[: -len(file_ending)]
        if stem.endswith("_0000"):
            stem = stem[:-5]
        out = [(stem, [input_path])]
    else:
        raise FileNotFoundError("找不到输入：%s" % input_path)
    if only:
        keep = set(only)
        out = [x for x in out if x[0] in keep]
    if not out:
        raise RuntimeError("%s 下没有可用病例" % input_path)
    return out
