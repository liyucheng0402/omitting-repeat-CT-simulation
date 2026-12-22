# -*- coding: utf-8 -*-
"""预处理调度（对应 ``nnunetv2.preprocessing.preprocessing`` 的 PreprocessRunner）。

遍历 ``imagesTr``，逐例写 ``nnUNet_preprocessed/<Dataset>/<data_identifier>/<case>.npz``。
``imagesTs`` 默认不预处理（nnUNetv2 的约定）：推理时按需现算，结果也会缓存到同一目录。
"""
import concurrent.futures as cf
import os
import traceback
from typing import List, Optional

from ..dataset.nnunet_dataset import NNUNetDataset
from ..paths import get_dataset_json_path
from ..utilities.json_utils import load_json
from ..utilities.logging_utils import log
from .default_preprocessor import PTVDefaultPreprocessor


class PreprocessRunner:
    def __init__(self, dataset_name: str, plans_manager, dataset_json: dict,
                 preprocessed_dir: str, num_processes: int = 4):
        self.dataset_name = dataset_name
        self.plans_manager = plans_manager
        self.dataset_json = dataset_json
        self.preprocessed_dir = preprocessed_dir
        self.num_processes = max(1, int(num_processes))
        self.output_dir = os.path.join(preprocessed_dir,
                                       plans_manager.get_data_identifier())
        os.makedirs(self.output_dir, exist_ok=True)
        self.cm = plans_manager.get_configuration()
        self.preprocessor = self.cm.get_preprocessor(preprocessed_dir, dataset_json)
        if not isinstance(self.preprocessor, PTVDefaultPreprocessor):
            log.warning("使用自定义预处理器 %s", type(self.preprocessor).__name__)

    # ------------------------------------------------------------------ 病例清单
    def _case_list(self) -> List[dict]:
        fe = self.dataset_json.get("file_ending", ".nii.gz")
        raw = os.path.dirname(get_dataset_json_path(self.dataset_name))

        def _abs(p: str) -> str:
            """dataset.json 里的路径可以是 ``imagesTr/x_0000.nii.gz``（相对数据集根），
            也可以只是文件名（相对 imagesTr）——两种都接受。"""
            p = str(p)
            if os.path.isabs(p):
                return p
            if p.replace("\\", "/").startswith(("imagesTr/", "imagesTs/", "labelsTr/")):
                return os.path.join(raw, p)
            return os.path.join(raw, "imagesTr", p)

        out = []
        for e in self.dataset_json.get("images", []):
            img = e["image"] if isinstance(e.get("image"), (list, tuple)) else [e.get("image")]
            if not img or img[0] is None:
                continue
            # 只预处理训练病例（imagesTr）；imagesTs 由 predict 按需现算并缓存。
            # 逐例判断，因为 dataset.json 里 imagesTs 可能带 labelsTs 标注（本研究要算
            # 测试集指标，所以特意保留），不能拿"有没有标注"当训练集判据。
            rel = str(img[0]).replace("\\", "/")
            if rel.startswith("imagesTs/") or "/imagesTs/" in "/" + rel:
                continue
            cid = os.path.basename(img[0])[: -len(fe)]
            if cid.endswith("_0000"):
                cid = cid[:-5]
            out.append({"case_id": cid,
                        "image": [_abs(p) for p in img],
                        "label": (_abs(e["label"]) if e.get("label") else None),
                        "meta": {"iso": e.get("iso"), "center": e.get("center")}})
        return out

    # ------------------------------------------------------------------ 主流程
    def run(self, overwrite: bool = False, case_ids: Optional[List[str]] = None,
            unpack: bool = True) -> List[str]:
        cases = self._case_list()
        if case_ids:
            want = set(case_ids)
            cases = [c for c in cases if c["case_id"] in want]
            if not cases:
                raise RuntimeError("指定的病例都不在 imagesTr 中：%s" % sorted(want)[:8])
        log.info("预处理：%d 例 → %s（spacing=%s，进程数=%d）",
                 len(cases), self.output_dir, list(self.cm.spacing), self.num_processes)

        done, failed = [], []

        def _one(c):
            out_path = os.path.join(self.output_dir, c["case_id"] + ".npz")
            if os.path.isfile(out_path) and not overwrite:
                return "skip", c["case_id"]
            try:
                # 每例新建预处理器实例：run_case 内部会记录 output_filename，避免串例
                prep = self.cm.get_preprocessor(self.preprocessed_dir, self.dataset_json)
                prep.run_case(c["image"], c["label"], out_path, case_meta=c["meta"])
                return "ok", c["case_id"]
            except Exception as e:
                return "fail:%s: %s" % (type(e).__name__, e), c["case_id"]

        with cf.ThreadPoolExecutor(max_workers=self.num_processes) as ex:
            futs = {ex.submit(_one, c): c for c in cases}
            for i, fu in enumerate(cf.as_completed(futs), 1):
                status, cid = fu.result()
                if status.startswith("fail"):
                    failed.append(cid)
                    log.error("[%d/%d] %s 失败：%s", i, len(cases), cid, status[5:])
                elif status == "skip":
                    if i % 20 == 0 or i == len(cases):
                        log.info("[%d/%d] 已存在，跳过", i, len(cases))
                else:
                    done.append(cid)
                    log.info("[%d/%d] %s OK", i, len(cases), cid)

        if failed:
            raise RuntimeError("预处理有 %d 例失败：%s" % (len(failed), failed[:10]))

        if unpack:
            ds = NNUNetDataset(self.output_dir, [c["case_id"] for c in cases])
            ds.unpack_dataset(cpu_cores=self.num_processes)
        log.info("预处理完成：新处理 %d 例，跳过 %d 例", len(done), len(cases) - len(done))
        return [c["case_id"] for c in cases]


def preprocess_case_to_npz(dataset_name: str, plans_manager, dataset_json: dict,
                           preprocessed_dir: str, image_files, seg_file=None,
                           case_meta=None, cache: bool = True) -> dict:
    """单例即时预处理（推理时用）：有缓存就直接读，没有就算。"""
    fe = dataset_json.get("file_ending", ".nii.gz")
    img0 = image_files[0] if isinstance(image_files, (list, tuple)) else image_files
    cid = os.path.basename(img0)[: -len(fe)]
    if cid.endswith("_0000"):
        cid = cid[:-5]
    out_dir = os.path.join(preprocessed_dir, plans_manager.get_data_identifier())
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, cid + ".npz")
    if cache and os.path.isfile(out_path):
        with np_load(out_path) as z:
            return {k: z[k] for k in z.files}
    cm = plans_manager.get_configuration()
    prep = cm.get_preprocessor(preprocessed_dir, dataset_json)
    return prep.run_case(image_files, seg_file, out_path, case_meta=case_meta)


def np_load(path):
    import numpy as np
    return np.load(path, allow_pickle=False)
