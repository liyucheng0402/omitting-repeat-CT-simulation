# -*- coding: utf-8 -*-
"""预处理数据集的访问层（对应 ``nnunetv2.dataset.nnunet_dataset.NNUNetDataset``）。

每个病例在 ``nnUNet_preprocessed/<Dataset>/<data_identifier>/`` 下有一个 ``{case}.npz``：

    data            (C, D, H, W) float32   已重采样到 plan.spacing、已归一化
    seg             (K, D, H, W) uint8     multi-hot（K = 背景 + 结构数）；argmax 模式下为 (D,H,W)
    spacing         (3,) float64           推理网格间距（= plan.spacing）
    original_spacing(3,) float64           原始间距 [sy,sx,sz]
    origin          (3,) float64           原始原点 [x0,y0,z0]
    iso             (3,) float64 或 nan    计划等中心
    preprocess_version int32
    source_shape    (3,) int               重采样后、未 padding 的 (D,H,W)

可选 ``{case}_data.npy`` / ``{case}_seg.npy``（``--unpack`` 生成）：存在则优先用，
避免每次训练都解压 npz。
"""
import os
from typing import Dict, List, Optional

import numpy as np

from ..utilities.logging_utils import log


class NNUNetDataset:
    def __init__(self, folder: str, case_identifiers: Optional[List[str]] = None,
                 file_ending: str = ".nii.gz", num_images_per_case: int = 1,
                 unpack: bool = True):
        self.folder = folder
        self.file_ending = file_ending
        self.num_images_per_case = num_images_per_case
        if not os.path.isdir(folder):
            raise FileNotFoundError("预处理目录不存在：%s\n先运行 nnUNetv2_plan_and_preprocess。" % folder)

        all_ids = sorted(f[:-4] for f in os.listdir(folder) if f.endswith(".npz"))
        self.case_identifiers = sorted(case_identifiers) if case_identifiers else all_ids
        missing = [c for c in self.case_identifiers if not os.path.isfile(self.get_case_path(c))]
        if missing:
            extra = sorted(set(all_ids) - set(self.case_identifiers))
            raise FileNotFoundError(
                "以下病例没有预处理文件（共 %d 个）：%s\n目录：%s\n"
                "该目录现有 %d 例（如 %s）。常见原因：splits_final.json 陈旧——病例增删或改名"
                "（例如 GYN_* → ZJGYN_*）后没有重划，train/val 里还留着旧病例名。\n"
                "修复：python -m nnunetv2_ptv.run.nnunetv2_plan_and_preprocess -d <ID> "
                "--overwrite --no-preprocess"
                % (len(missing), missing[:8], folder, len(all_ids), all_ids[:3])
                + ("\n注意：目录里有 %d 例没被 split 用到（%s ...），通常是 imagesTs"
                   " 测试病例，属正常。" % (len(extra), extra[:3]) if extra else ""))
        self.unpack = unpack
        self._keys: Dict[str, dict] = {}

    # ------------------------------------------------------------------ 基本
    def get_case_path(self, case_id: str) -> str:
        return os.path.join(self.folder, case_id + ".npz")

    def __len__(self):
        return len(self.case_identifiers)

    def __getitem__(self, case_id: str) -> dict:
        if case_id in self._keys:
            return self._keys[case_id]
        npy_data = os.path.join(self.folder, case_id + "_data.npy")
        npy_seg = os.path.join(self.folder, case_id + "_seg.npy")
        payload = {}
        if self.unpack and os.path.isfile(npy_data) and os.path.isfile(npy_seg):
            payload["data"] = np.load(npy_data, mmap_mode="r")
            payload["seg"] = np.load(npy_seg, mmap_mode="r")
            with np.load(self.get_case_path(case_id), allow_pickle=False) as z:
                for k in z.files:
                    if k not in ("data", "seg"):
                        payload[k] = z[k]
        else:
            with np.load(self.get_case_path(case_id), allow_pickle=False) as z:
                for k in z.files:
                    payload[k] = z[k]
        if "seg" not in payload:
            raise ValueError("预处理文件缺少 seg：%s" % self.get_case_path(case_id))
        self._keys[case_id] = payload
        return payload

    # ------------------------------------------------------------------ 元信息
    def properties(self, case_id: str) -> dict:
        d = self[case_id]
        return {k: d[k] for k in ("spacing", "original_spacing", "origin", "iso",
                                  "preprocess_version", "source_shape") if k in d}

    def spacing(self, case_id: str):
        return np.asarray(self[case_id]["spacing"], dtype=np.float64)

    def shape(self, case_id: str):
        seg = self[case_id]["seg"]
        if seg.ndim == 4:
            return tuple(int(x) for x in seg.shape[1:])
        return tuple(int(x) for x in seg.shape)

    def is_multi_hot(self, case_id: str) -> bool:
        return self[case_id]["seg"].ndim == 4

    # ------------------------------------------------------------------ 批量操作
    def load_case(self, case_id: str) -> dict:
        d = self[case_id]
        return {"data": np.asarray(d["data"], dtype=np.float32),
                "seg": np.asarray(d["seg"]),
                **{k: d[k] for k in ("spacing", "original_spacing", "origin", "iso",
                                     "preprocess_version", "source_shape") if k in d}}

    def unpack_dataset(self, cpu_cores: int = 4, force: bool = False) -> int:
        """把 npz 里的 data/seg 摊成 .npy，训练时读得快 2~3 倍。"""
        import concurrent.futures as cf
        n = 0

        def _one(cid):
            nd = os.path.join(self.folder, cid + "_data.npy")
            ns = os.path.join(self.folder, cid + "_seg.npy")
            if not force and os.path.isfile(nd) and os.path.isfile(ns):
                return 0
            d = self[cid]
            np.save(nd, np.asarray(d["data"], dtype=np.float32))
            np.save(ns, np.asarray(d["seg"]))
            return 1

        with cf.ThreadPoolExecutor(max_workers=max(1, int(cpu_cores))) as ex:
            for r in ex.map(_one, self.case_identifiers):
                n += r
        log.info("unpack：本次写出 %d 个病例的 .npy（目录 %s）", n, self.folder)
        return n
