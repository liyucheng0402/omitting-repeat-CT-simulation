# -*- coding: utf-8 -*-
"""3D 全分辨率预处理器（对应 ``nnunetv2.preprocessing.preprocessors.default_preprocessor``）。

一个病例做的事（与 ``prediction_iso/3D_unet/preprocess.py`` 逐步对应）：

    1. 读 imagesTr 的 NIfTI，转到数组轴序 (D,H,W) = (z,y,x)
    2. 读 labelsTr：4D multi-hot → (K,D,H,W)；3D label map → one-hot
    3. 按 plans.spacing 重采样：图像 order=1、标签 order=0（逐通道）
    4. HU 窗裁剪 + 线性归一化到 [0,1]
    5. 背景通道 = 所有结构取并集后取反
    6. 写 ``{case}.npz``（data/seg + 几何元信息）

输出的 ``data`` / ``seg`` 与旧数据集 ``*_img.npy`` / ``*_lbl.npy`` **逐体素相同**，
这是"换框架不换结果"的关键（见 tests/test_pipeline_equivalence.py）。
"""
import os
from typing import Optional

import numpy as np

from ..configuration import PREPROCESS_VERSION
from ..utilities.logging_utils import log
from .normalizations import get_normalization_scheme
from .resampling import compute_new_shape, resample_data_or_seg_to_shape


def read_nifti_dhw(path: str):
    """读 NIfTI → ((D,H,W) 数组, spacing[sy,sx,sz], origin[x0,y0,z0])。"""
    import nibabel as nib
    img = nib.load(path)
    arr = np.asanyarray(img.dataobj)
    # nibabel 是 (X,Y,Z)：i=列(x)、j=行(y)、k=层(z) → 转成 (D,H,W)
    arr = np.transpose(arr, (2, 1, 0))
    zoom_xyz = tuple(float(z) for z in img.header.get_zooms()[:3])
    spacing = np.array([zoom_xyz[1], zoom_xyz[0], zoom_xyz[2]], dtype=np.float64)
    A = img.affine
    origin = np.array([-A[0, 3], -A[1, 3], A[2, 3]], dtype=np.float64)
    return arr, spacing, origin


def read_nifti_multi_hot(path: str):
    """读 labelsTr：支持 4D multi-hot (X,Y,Z,K) 与 3D label map。返回 (K,D,H,W) uint8。"""
    import nibabel as nib
    arr = np.asanyarray(nib.load(path).dataobj)
    if arr.ndim == 4:
        arr = np.transpose(arr, (3, 2, 1, 0))          # (K,D,H,W)
        return (arr > 0).astype(np.uint8)
    if arr.ndim != 3:
        raise ValueError("labelsTr 必须是 3D label map 或 4D multi-hot，实际 ndim=%d（%s）"
                         % (arr.ndim, path))
    lab = np.transpose(arr, (2, 1, 0)).astype(np.int64)    # (D,H,W)
    k = int(lab.max()) + 1
    out = np.zeros((k,) + lab.shape, dtype=np.uint8)
    for c in range(k):
        out[c] = (lab == c)
    return out


class PTVDefaultPreprocessor:
    """按 plans 的配置预处理单个病例，产出 ``{case}.npz``。"""

    def __init__(self, configuration_manager, preprocessed_dir: str):
        self.cm = configuration_manager
        self.preprocessed_dir = preprocessed_dir
        self.spacing = self.cm.spacing                             # [sy,sx,sz]
        self.norm_scheme_names = self.cm.normalization_schemes
        self.use_mask_for_norm = self.cm.use_mask_for_norm
        self.output_filename: Optional[str] = None

    # ------------------------------------------------------------------ 归一化
    def _normalizer(self, channel_idx: int = 0):
        name = self.norm_scheme_names[0]
        if name == "HUWindowNormalization":
            return get_normalization_scheme("HUWindowNormalization")
        return get_normalization_scheme(name)

    # ------------------------------------------------------------------ 主流程
    def run_case(self, image_files, seg_file: Optional[str] = None,
                 output_filename: Optional[str] = None, case_meta: Optional[dict] = None) -> dict:
        if isinstance(image_files, str):
            image_files = [image_files]
        if len(image_files) != 1:
            raise NotImplementedError("本项目是单通道 CT，image_files 只能有 1 个")

        data, orig_spacing, origin = read_nifti_dhw(image_files[0])
        data = np.asarray(data, dtype=np.float32)

        # ---- 重采样（轴序：数组 (z,y,x)）----
        cur_dhw = np.asarray(orig_spacing, float)[[2, 0, 1]]       # [sz,sy,sx]
        tgt_dhw = np.asarray(self.spacing, float)[[2, 0, 1]]       # [sz,sy,sx]
        new_shape = compute_new_shape(data.shape, cur_dhw, tgt_dhw)

        if seg_file is not None:
            seg = read_nifti_multi_hot(seg_file)                   # (K,D,H,W)
            seg_r = np.stack([
                resample_data_or_seg_to_shape(seg[k], None, cur_dhw, tgt_dhw, is_seg=True)
                for k in range(seg.shape[0])
            ], axis=0).astype(np.uint8)
            seg_r = _fit(seg_r, new_shape)
        else:
            seg_r = None

        data_r = resample_data_or_seg_to_shape(data, new_shape, cur_dhw, tgt_dhw,
                                              is_seg=False, order=1)
        data_r = np.asarray(data_r, dtype=np.float32)

        # ---- 归一化（重采样之后，与旧实现顺序一致）----
        norm = self._normalizer()
        data_n = norm.run(data_r).astype(np.float32)

        # ---- 背景通道 ----
        if seg_r is not None and seg_r.shape[0] >= 2:
            fg = seg_r[1:].sum(axis=0) > 0
            seg_r = seg_r.copy()
            seg_r[0] = (~fg).astype(np.uint8)

        out = {
            "data": data_n[None].astype(np.float32),               # (1,D,H,W)
            "spacing": np.asarray(self.spacing, dtype=np.float64),
            "original_spacing": np.asarray(orig_spacing, dtype=np.float64),
            "origin": np.asarray(origin, dtype=np.float64),
            "preprocess_version": np.int32(PREPROCESS_VERSION),
            "source_shape": np.asarray(data_n.shape, dtype=np.int32),
        }
        if seg_r is not None:
            out["seg"] = seg_r
        iso = (case_meta or {}).get("iso")
        if iso is not None and len(iso) == 3 and np.isfinite(np.asarray(iso, float)).all():
            out["iso"] = np.asarray(iso, dtype=np.float64)
        else:
            out["iso"] = np.full(3, np.nan, dtype=np.float64)

        if output_filename:
            self.output_filename = output_filename
            self._save(out, output_filename)
        return out

    def run_case_from_arrays(self, data_dhw, seg_multi_hot=None, spacing=None, origin=None,
                             case_meta=None) -> dict:
        """不经过 NIfTI 直接预处理内存数组（给"已有 DICOM 数组"的路径用）。"""
        data = np.asarray(data_dhw, dtype=np.float32)
        orig_spacing = np.asarray(spacing if spacing is not None else self.spacing, float)
        cur_dhw = orig_spacing[[2, 0, 1]]
        tgt_dhw = np.asarray(self.spacing, float)[[2, 0, 1]]
        new_shape = compute_new_shape(data.shape, cur_dhw, tgt_dhw)

        data_r = resample_data_or_seg_to_shape(data, new_shape, cur_dhw, tgt_dhw,
                                              is_seg=False, order=1)
        data_n = self._normalizer().run(np.asarray(data_r, np.float32))
        out = {
            "data": data_n[None].astype(np.float32),
            "spacing": np.asarray(self.spacing, dtype=np.float64),
            "original_spacing": orig_spacing.astype(np.float64),
            "origin": (np.zeros(3) if origin is None else np.asarray(origin, np.float64)),
            "preprocess_version": np.int32(PREPROCESS_VERSION),
            "source_shape": np.asarray(data_n.shape, dtype=np.int32),
            "iso": (np.asarray(case_meta["iso"], float) if (case_meta or {}).get("iso")
                    else np.full(3, np.nan)),
        }
        if seg_multi_hot is not None:
            seg = np.asarray(seg_multi_hot, dtype=np.uint8)
            seg_r = np.stack([
                _fit(resample_data_or_seg_to_shape(seg[k], None, cur_dhw, tgt_dhw, is_seg=True),
                     new_shape) for k in range(seg.shape[0])
            ], axis=0).astype(np.uint8)
            fg = seg_r[1:].sum(axis=0) > 0
            seg_r[0] = (~fg).astype(np.uint8)
            out["seg"] = seg_r
        return out

    @staticmethod
    def _save(payload: dict, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(path, **payload)


def _fit(arr, shape):
    """把 (…,D,H,W) 末尾三维对齐到 shape（不齐才动）。"""
    if tuple(arr.shape[-3:]) == tuple(shape):
        return arr
    from .resampling import _fit_shape
    return _fit_shape(arr, shape)
