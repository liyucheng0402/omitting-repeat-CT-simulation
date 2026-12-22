# -*- coding: utf-8 -*-
"""``nnUNetPlans.json`` 的读写与访问（对应 ``nnunetv2.experiment_planning.plans_handler``）。

plans 的层级与 nnUNetv2 一致：

    {
      "dataset_name": "Dataset101_CervixPTV",
      "plans_name": "nnUNetPlans",
      "configurations": {
          "3d_fullres": {
              "data_identifier": "nnUNetPlans_3d_fullres",
              "preprocessor_name": "PTVDefaultPreprocessor",
              "patch_size": [128,128,128],
              "batch_size": 4,
              "spacing": [3.0,3.0,3.0],
              "normalization_schemes": ["HUWindowNormalization"],
              "use_mask_for_norm": [false],
              "resampling_fn_data": "resample_data_or_seg_to_shape",
              "architecture": {...},
              ...
          }
      },
      "foreground_intensity_properties_per_channel": {...}
    }
"""
import importlib
import json
import os
from typing import Dict, List, Optional

from ..configuration import DEFAULT_CONFIGURATION, DEFAULT_PLANS_IDENTIFIER


class ConfigurationManager:
    def __init__(self, configuration: dict):
        self.configuration = configuration

    # ---------------------------------------------------------------- 基本项
    @property
    def patch_size(self):
        return tuple(int(x) for x in self.configuration["patch_size"])

    @property
    def batch_size(self):
        return int(self.configuration["batch_size"])

    @property
    def spacing(self):
        return tuple(float(x) for x in self.configuration["spacing"])

    @property
    def data_identifier(self) -> str:
        return self.configuration["data_identifier"]

    @property
    def preprocessor_name(self) -> str:
        return self.configuration.get("preprocessor_name", "PTVDefaultPreprocessor")

    @property
    def normalization_schemes(self) -> List[str]:
        return list(self.configuration["normalization_schemes"])

    @property
    def use_mask_for_norm(self) -> List[bool]:
        return list(self.configuration.get("use_mask_for_norm", [False]))

    @property
    def architecture(self) -> dict:
        return self.configuration["architecture"]

    @property
    def batch_dice(self) -> bool:
        return bool(self.configuration.get("batch_dice", True))

    @property
    def deep_supervision(self) -> bool:
        return bool(self.configuration.get("deep_supervision", False))

    @property
    def pooling_op_kernel_sizes(self):
        return self.configuration.get("pool_op_kernel_sizes")

    @property
    def resampling_fn_data(self) -> str:
        return self.configuration.get("resampling_fn_data", "resample_data_or_seg_to_shape")

    # ---------------------------------------------------------------- 动态导入
    @staticmethod
    def class_from_name(module_name: str, class_name: str):
        mod = importlib.import_module(module_name)
        if not hasattr(mod, class_name):
            raise ImportError("模块 %s 里没有 %s" % (module_name, class_name))
        return getattr(mod, class_name)

    def get_preprocessor(self, preprocessed_dir: str, dataset_json: dict):
        """按名字取预处理器类并实例化（nnUNetv2 的 preprocessor_name 机制）。

        本项目的预处理器在 ``nnunetv2_ptv.preprocessing.default_preprocessor``，
        用 ``recursive_find_python_class`` 语义按类名查找，方便用户放自定义预处理器。
        """
        from ..utilities.json_utils import recursive_find_python_class
        name = self.preprocessor_name
        pkg_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "preprocessing")
        cls = recursive_find_python_class(pkg_dir, name, "nnunetv2_ptv.preprocessing")
        if cls is None:
            raise ImportError(
                "找不到预处理器 %r（在 %s 下按类名检索）。可选：PTVDefaultPreprocessor。"
                % (name, pkg_dir))
        return cls(self, preprocessed_dir)


class PlansManager:
    def __init__(self, plans_file_or_dict, dataset_json: Optional[dict] = None):
        if isinstance(plans_file_or_dict, str):
            with open(plans_file_or_dict, "r", encoding="utf-8") as f:
                self.plans = json.load(f)
            self.plans_path = plans_file_or_dict
        else:
            self.plans = plans_file_or_dict
            self.plans_path = None
        self.dataset_json = dataset_json or {}
        if DEFAULT_CONFIGURATION not in self.plans.get("configurations", {}):
            raise KeyError(
                "plans 里没有 %r 配置（现有：%s）"
                % (DEFAULT_CONFIGURATION, list(self.plans.get("configurations", {}))))

    # ---------------------------------------------------------------- 访问
    @property
    def plans_name(self) -> str:
        return self.plans.get("plans_name", DEFAULT_PLANS_IDENTIFIER)

    @property
    def dataset_name(self) -> str:
        return self.plans.get("dataset_name", "")

    @property
    def configuration_names(self) -> List[str]:
        return list(self.plans["configurations"].keys())

    @property
    def configurations(self) -> Dict[str, dict]:
        return self.plans["configurations"]

    def get_configuration(self, configuration_name: str = DEFAULT_CONFIGURATION) -> ConfigurationManager:
        if configuration_name not in self.configurations:
            raise KeyError("不存在的配置 %r（现有：%s）"
                           % (configuration_name, self.configuration_names))
        return ConfigurationManager(self.configurations[configuration_name])

    def get_data_identifier(self, configuration_name: str = DEFAULT_CONFIGURATION,
                            folder_with_segs_from_previous_stage: bool = False) -> str:
        cm = self.get_configuration(configuration_name)
        if folder_with_segs_from_previous_stage:
            return cm.data_identifier + "_prev_stage"
        return cm.data_identifier

    # ---------------------------------------------------------------- 保存
    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.plans, f, indent=4, ensure_ascii=False)
            f.write("\n")
        return path


def load_plans(path: str, dataset_json: Optional[dict] = None) -> PlansManager:
    if not os.path.isfile(path):
        raise FileNotFoundError("找不到 plans：%s\n先运行 nnUNetv2_plan_and_preprocess。" % path)
    return PlansManager(path, dataset_json)


def get_plans_path(preprocessed_dir: str, plans_identifier: str = DEFAULT_PLANS_IDENTIFIER) -> str:
    return os.path.join(preprocessed_dir, plans_identifier + ".json")


def get_configuration_manager(plans: dict, configuration_name: str = DEFAULT_CONFIGURATION) -> ConfigurationManager:
    return ConfigurationManager(plans["configurations"][configuration_name])
