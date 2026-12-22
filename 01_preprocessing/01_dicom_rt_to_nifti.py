# -*- coding: utf-8 -*-
"""
dicom_rt_to_nifti.py
================================================================================
DICOM 放疗数据高精度转换为 NIfTI 的完整程序
================================================================================

功能概述
--------
递归扫描输入目录中的 DICOM 文件，依据 SOPClassUID / Modality / StudyInstanceUID /
SeriesInstanceUID / FrameOfReferenceUID 识别并分组 CT、RTSTRUCT、RTDOSE、RTPLAN，
完成以下转换：

  1. CT         -> 具有正确物理空间信息的三维 NIfTI（HU 强度值）。
  2. RTSTRUCT   -> 每个有效 ROI 独立生成与参考 CT 网格完全一致的三维二值掩膜。
  3. RTDOSE     -> 恢复真实剂量值（DoseGridScaling * pixel_array），
                   先保存原始剂量网格，再重采样到 CT 物理空间。
  4. RTPLAN     -> 解析治疗计划与引用关系，输出 JSON 元数据（不当作图像转换）。

坐标约定
--------
* DICOM 患者坐标 = LPS（x=Left, y=Posterior, z=Superior）。
* NIfTI 世界坐标 = RAS（x=Right, y=Anterior, z=Superior）。
* 程序内部统一用 LPS 做物理坐标运算，仅在写 NIfTI 时做一次 LPS->RAS 翻转
  （M_ras = diag(-1,-1,1) @ M_lps），避免左右/前后/上下镜像。

数组轴约定
----------
* CT / 掩膜 / 对齐剂量数组形状均为 (Rows, Cols, Slices) = (行 j, 列 i, 层 k)。
* affine 的第 0/1/2 列分别对应行轴、列轴、层轴方向。

运行方式
--------
    python dicom_rt_to_nifti.py --input "D:\\Workbuddy\\test" \
        --output "D:\\Workbuddy\\test\\nifti_output"

依赖
----
    pip install pydicom numpy nibabel scipy scikit-image matplotlib pandas SimpleITK
"""

import os
import sys
import json
import csv
import argparse
import logging
import warnings
import hashlib
import re
from collections import defaultdict, OrderedDict
from pathlib import Path

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError
import nibabel as nib
from scipy.ndimage import map_coordinates

# 可选依赖：用于额外的几何交叉验证（缺失也不影响核心功能）
try:
    import SimpleITK as sitk
    _HAVE_SITK = True
except Exception:  # pragma: no cover
    sitk = None
    _HAVE_SITK = False

try:
    from skimage import draw as sk_draw
    from skimage import measure as sk_measure
    _HAVE_SKIMAGE = True
except Exception:  # pragma: no cover
    sk_draw = None
    sk_measure = None
    _HAVE_SKIMAGE = False

# 屏蔽 nibabel 对方向/量纲的冗余警告
warnings.filterwarnings("ignore", category=UserWarning, module="nibabel")


# ==============================================================================
# 常量：DICOM SOP Class UID
# ==============================================================================
SOP_CT = "1.2.840.10008.5.1.4.1.1.2"
SOP_RTSTRUCT = "1.2.840.10008.5.1.4.1.1.481.3"
SOP_RTDOSE = "1.2.840.10008.5.1.4.1.1.481.2"
SOP_RTPLAN = "1.2.840.10008.5.1.4.1.1.481.5"
SOP_RTIONPLAN = "1.2.840.10008.5.1.4.1.1.481.8"
SOP_RTIONBEAMS = "1.2.840.10008.5.1.4.1.1.481.9"

MODALITY_OF_SOP = {
    SOP_CT: "CT",
    SOP_RTSTRUCT: "RTSTRUCT",
    SOP_RTDOSE: "RTDOSE",
    SOP_RTPLAN: "RTPLAN",
    SOP_RTIONPLAN: "RTIONPLAN",
    SOP_RTIONBEAMS: "RTIONBEAMS",
}

# 几何一致性比较容差（体素物理坐标单位 mm）
GEOM_ATOL = 1e-3
GEOM_RTOL = 1e-4


# ==============================================================================
# 工具函数
# ==============================================================================
def safe_filename(name, max_len=180):
    """把任意字符串清洗为安全的文件名字段（保留中文/字母/数字/连字符等）。"""
    name = str(name).strip()
    name = re.sub(r"[\\/:*?\"<>|\r\n\t]+", "_", name)
    name = re.sub(r"\s+", "_", name)
    name = name.strip("._ ")
    if not name:
        name = "unnamed"
    if len(name) > max_len:
        name = name[:max_len]
    return name


def sop_class_of(ds):
    """优先用 file_meta 的 MediaStorageSOPClassUID，回退到 SOPClassUID。"""
    meta = getattr(ds, "file_meta", None)
    if meta is not None:
        uid = getattr(meta, "MediaStorageSOPClassUID", None)
        if uid:
            return str(uid)
    return str(getattr(ds, "SOPClassUID", ""))


def iop_to_directions(iop):
    """由 ImageOrientationPatient 得到三个方向向量（均为单位向量，LPS）。"""
    iop = np.asarray(iop, dtype=np.float64)
    F = iop[0:3]          # 第一行方向余弦 => 列索引增加方向
    S = iop[3:6]          # 第一列方向余弦 => 行索引增加方向
    F = F / (np.linalg.norm(F) + 1e-12)
    S = S / (np.linalg.norm(S) + 1e-12)
    N = np.cross(F, S)
    n = np.linalg.norm(N)
    if n < 1e-9:
        raise ValueError("ImageOrientationPatient 退化：行/列方向共线")
    N = N / n
    return F, S, N


def build_lps_affine(ipp, iop, row_spacing, col_spacing, slice_normal, slice_step):
    """
    构建 voxel(行 j, 列 i, 层 k) -> LPS 的 4x4 affine。
      - 第 0 列 = 行轴方向 (S = IOP[3:6]) * row_spacing
      - 第 1 列 = 列轴方向 (F = IOP[0:3]) * col_spacing
      - 第 2 列 = 层轴方向 slice_normal * slice_step
      - 第 3 列 = 首个像素中心位置 IPP
    """
    F, S, _ = iop_to_directions(iop)
    M = np.eye(4)
    M[:3, 0] = S * row_spacing
    M[:3, 1] = F * col_spacing
    M[:3, 2] = np.asarray(slice_normal, dtype=np.float64) * slice_step
    M[:3, 3] = np.asarray(ipp, dtype=np.float64)
    return M


def lps_to_ras(M_lps):
    """LPS affine -> RAS affine：RAS = diag(-1,-1,1) @ LPS。"""
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    return flip @ M_lps


def save_nifti(data, affine_lps, out_path, dtype=None):
    """
    将数组以正确 RAS affine 写为 NIfTI。
    data 形状约定 (Rows, Cols, Slices)；affine_lps 是 voxel->LPS。
    """
    data = np.asarray(data)
    if dtype is not None:
        data = data.astype(dtype)
    M_ras = lps_to_ras(affine_lps)
    img = nib.Nifti1Image(data, M_ras)
    img.header.set_qform(M_ras, code=1)
    img.header.set_sform(M_ras, code=1)
    nib.save(img, str(out_path))
    return str(out_path)


def read_nifti_geometry(path):
    """读取 NIfTI 的 shape 与 RAS affine，供几何验证。"""
    img = nib.load(str(path))
    return img.shape, np.asarray(img.affine, dtype=np.float64)


def bbox_corners_lps(M_lps, shape):
    """返回网格 8 个顶角在 LPS 下的最小/最大坐标（近似包围盒）。"""
    r, c, s = shape
    idx = np.array([[0, 0, 0, 1], [r - 1, 0, 0, 1], [0, c - 1, 0, 1],
                    [r - 1, c - 1, 0, 1], [0, 0, s - 1, 1], [r - 1, 0, s - 1, 1],
                    [0, c - 1, s - 1, 1], [r - 1, c - 1, s - 1, 1]], dtype=np.float64)
    pts = (M_lps @ idx.T).T[:, :3]
    return pts.min(axis=0), pts.max(axis=0)


def uid_short(uid, n=8):
    """生成 UID 的短可读摘要，便于报告。"""
    if not uid:
        return ""
    return str(uid)[:n]


def _detect_transfer_syntax(path):
    """
    对缺少 file_meta 的文件，按首标签的字节结构探测 VR 编码：
      * 偏移后第 5-6 字节为大写字母 => 显式 VR；
      * 否则（4 字节长度）=> 隐式 VR。
    返回 pydicom TransferSyntaxUID 或 None。
    """
    try:
        with open(path, "rb") as f:
            head = f.read(132)
            off = 132 if (len(head) >= 132 and head[128:132] == b"DICM") else 0
            f.seek(off)
            b = f.read(8)
    except Exception:
        return None
    if len(b) < 8:
        return None
    vr = b[4:6]
    if all(65 <= c <= 90 for c in vr):   # 两个大写字母 => 显式 VR
        return pydicom.uid.ExplicitVRLittleEndian
    return pydicom.uid.ImplicitVRLittleEndian


def read_dicom(path):
    """
    以容错方式读取 DICOM：force=True 兼容无 preamble 的老文件；
    若 file_meta 缺 TransferSyntaxUID，按字节结构探测隐式/显式 VR 并补全，
    避免 pixel_array 解码失败与 VR 猜测告警。
    """
    ds = pydicom.dcmread(str(path), force=True)
    ts = getattr(ds.file_meta, "TransferSyntaxUID", None)
    if ts is None or str(ts) == "":
        detected = _detect_transfer_syntax(path)
        if detected is not None:
            ds.file_meta.TransferSyntaxUID = detected
        elif getattr(ds, "is_implicit_VR", True):
            ds.file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
        else:
            ds.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    return ds


def _looks_like_dicom(path):
    """
    轻量头部检查，判断文件是否「像」DICOM（不依赖扩展名）：
      * 128 字节 preamble 后跟 "DICM"；或
      * 无 preamble 时，首个标签组号为偶数且属于常见起始组 (0002/0008)。
    仅用于避免对脚本/文本等强制解析产生噪声，真正分类仍由 pydicom 元数据决定。
    """
    try:
        with open(path, "rb") as f:
            head = f.read(132)
    except Exception:
        return False
    if len(head) >= 132 and head[128:132] == b"DICM":
        return True
    if len(head) >= 8:
        group = int.from_bytes(head[0:2], "little")
        if group % 2 == 0 and group in (0x0002, 0x0008):
            return True
    return False


class _suppress_pydicom_logs:
    """临时同时抑制 pydicom 的 logging 与 warnings（仅用于探测非 DICOM 文件时的噪声）。"""

    def __enter__(self):
        self._lg = logging.getLogger("pydicom")
        self._old = self._lg.level
        self._lg.setLevel(logging.ERROR)
        self._cm = warnings.catch_warnings()
        self._cm.__enter__()
        warnings.filterwarnings("ignore", message=".*VR.*")
        return self

    def __exit__(self, *exc):
        self._lg.setLevel(self._old)
        self._cm.__exit__(*exc)
        return False


# ==============================================================================
# 1. 扫描与分组
# ==============================================================================
def scan_dicom_files(input_dir):
    """
    递归扫描目录，返回 dict: path -> dict(meta)。只保留可被 pydicom 解析且
    带有效 SOPClassUID 的对象，其余记录为无法识别的文件。
    """
    input_dir = Path(input_dir)
    records = {}          # path -> meta dict
    errors = []           # 无法解析 / 无法识别的文件
    non_dicom = []        # 非 DICOM 文件（无 SOPClassUID 且无 Modality）
    for root, _dirs, files in os.walk(input_dir):
        # 跳过输出目录，避免重复扫描已生成内容
        if "nifti_output" in root or "reports" in os.path.basename(root):
            continue
        for fn in files:
            p = Path(root) / fn
            if not _looks_like_dicom(p):
                # 头部不像 DICOM（脚本/文本/图片等）：静默探测，避免解析噪声
                with _suppress_pydicom_logs():
                    try:
                        ds = read_dicom(p)
                    except Exception:
                        non_dicom.append(str(p))
                        continue
                if not sop_class_of(ds) and not str(getattr(ds, "Modality", "")).strip():
                    non_dicom.append(str(p))
                    continue
            else:
                try:
                    ds = read_dicom(p)
                except Exception as e:  # 损坏
                    errors.append({"file": str(p), "error": str(e)})
                    continue
            sop = sop_class_of(ds)
            modality = str(getattr(ds, "Modality", "")).strip()
            if not sop and not modality:
                # 非 DICOM 对象（如脚本/文本被 force 解析但无有效 DICOM 标识）
                non_dicom.append(str(p))
                continue
            if sop not in MODALITY_OF_SOP:
                # 其他 DICOM 对象（如普通图像）——记录但仅识别目标四类
                modality = str(getattr(ds, "Modality", "?"))
                records[str(p)] = {
                    "path": str(p), "sop": sop, "modality": modality,
                    "kind": "OTHER",
                    "study": str(getattr(ds, "StudyInstanceUID", "")),
                    "series": str(getattr(ds, "SeriesInstanceUID", "")),
                    "fref": str(getattr(ds, "FrameOfReferenceUID", "")),
                }
                continue
            kind = MODALITY_OF_SOP[sop]
            # 若 file_meta 缺 SOPClass 但 Modality 明确，以 Modality 兜底
            if kind == "RTSTRUCT" and str(getattr(ds, "Modality", "")) != "RTSTRUCT":
                kind = "OTHER"
            records[str(p)] = {
                "path": str(p),
                "sop": sop,
                "modality": str(getattr(ds, "Modality", "?")),
                "kind": kind,
                "study": str(getattr(ds, "StudyInstanceUID", "")),
                "series": str(getattr(ds, "SeriesInstanceUID", "")),
                "fref": str(getattr(ds, "FrameOfReferenceUID", "")),
                "sop_inst": str(getattr(ds, "SOPInstanceUID", "")),
            }
    return records, errors, non_dicom


def group_dicom_series(records):
    """
    按 StudyInstanceUID 分组；在每个 study 内再按 kind + SeriesInstanceUID 聚合。
    返回 OrderedDict: study_uid -> { 'ct_series': {series_uid: [paths]},
                                     'rtstruct': [paths], 'rtdose': [paths],
                                     'rtplan': [paths], 'other': [...] }
    """
    studies = OrderedDict()
    for path, meta in records.items():
        study = meta["study"] or "<no_study>"
        st = studies.setdefault(study, {"ct_series": defaultdict(list),
                                        "rtstruct": [], "rtdose": [],
                                        "rtplan": [], "other": []})
        kind = meta["kind"]
        if kind == "CT":
            st["ct_series"][meta["series"] or "<no_series>"].append(path)
        elif kind == "RTSTRUCT":
            st["rtstruct"].append(path)
        elif kind == "RTDOSE":
            st["rtdose"].append(path)
        elif kind == "RTPLAN":
            st["rtplan"].append(path)
        else:
            st["other"].append(path)
    return studies


def select_reference_ct(study_dict, rtstruct_path=None, rtdose_path=None):
    """
    依据 FrameOfReferenceUID 为 RTSTRUCT / RTDOSE 选择参考 CT series。
    返回 (ref_ct_series_uid, ref_ct_paths) 或 (None, [])，以及关联说明。
    """
    ct_series = study_dict["ct_series"]
    if not ct_series:
        return None, [], "该 study 无 CT series"

    # 收集候选 CT 的 FrameOfReferenceUID
    def fref_of_series(paths):
        ds = pydicom.dcmread(paths[0], force=True)
        return str(getattr(ds, "FrameOfReferenceUID", ""))

    fref = None
    src = None
    if rtstruct_path is not None:
        try:
            ds = pydicom.dcmread(rtstruct_path, force=True)
            rfrs = ds.ReferencedFrameOfReferenceSequence
            fref = str(rfrs[0].FrameOfReferenceUID)
            src = "RTSTRUCT ReferencedFrameOfReferenceSequence"
        except Exception:
            fref = None
    if fref is None and rtdose_path is not None:
        try:
            ds = pydicom.dcmread(rtdose_path, force=True)
            fref = str(ds.FrameOfReferenceUID)
            src = "RTDOSE FrameOfReferenceUID"
        except Exception:
            fref = None

    if fref is None:
        # 无引用信息：若只有一个 CT series 则直接采用，否则无法唯一确定
        if len(ct_series) == 1:
            suid, paths = next(iter(ct_series.items()))
            return suid, paths, "无显式 FoR 引用，唯一 CT series 被采用"
        return None, [], "无显式 FoR 引用且存在多个 CT series，无法唯一确定参考 CT"

    # 找 FoR 匹配的 CT series
    matches = [suid for suid, paths in ct_series.items() if fref_of_series(paths) == fref]
    if len(matches) == 1:
        return matches[0], ct_series[matches[0]], f"FoR({src}) 精确匹配 CT series"
    if len(matches) == 0:
        # FoR 不一致：若仅一个 CT，仍采用但发出警告（由调用方决定是否继续）
        if len(ct_series) == 1:
            suid, paths = next(iter(ct_series.items()))
            return suid, paths, "FoR 与 CT 不一致，但仅一个 CT series，谨慎采用"
        return None, [], f"FoR({src}) 与任何 CT series 均不一致"
    return None, [], "存在多个 CT series 匹配同一 FoR，无法唯一确定"


# ==============================================================================
# 3. CT 转换
# ==============================================================================
def convert_ct_to_nifti(series_paths, logger=None):
    """
    将一组 CT 切片（同一 SeriesInstanceUID）转换为三维 NIfTI。
    返回 dict: data, affine_lps, M_lps, F, S, N, row_sp, col_sp,
                slice_positions, warnings, hu_min, hu_max, shape
    """
    log = logger or logging.getLogger(__name__)
    # 读取切片元数据 + 像素
    slices = []
    for p in series_paths:
        ds = read_dicom(p)
        if "ImagePositionPatient" not in ds or "ImageOrientationPatient" not in ds \
                or "PixelSpacing" not in ds:
            raise ValueError(f"CT 切片缺少关键几何标签: {p}")
        ipp = np.asarray(ds.ImagePositionPatient, dtype=np.float64)
        iop = np.asarray(ds.ImageOrientationPatient, dtype=np.float64)
        ps = np.asarray(ds.PixelSpacing, dtype=np.float64)
        arr = ds.pixel_array.astype(np.float64)
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        arr = arr * slope + intercept  # 恢复 HU
        slices.append({
            "ds": ds, "ipp": ipp, "iop": iop, "ps": ps,
            "data": arr.astype(np.float32),
            "instance": int(getattr(ds, "InstanceNumber", 0) or 0),
        })

    if not slices:
        raise ValueError("空 CT series")

    # 校验所有切片的行列尺寸、方向一致
    ref_shape = slices[0]["data"].shape
    ref_iop = slices[0]["iop"]
    ref_ps = slices[0]["ps"]
    for s in slices[1:]:
        if s["data"].shape != ref_shape:
            raise ValueError("CT series 内切片尺寸不一致")
        if not np.allclose(s["iop"], ref_iop, atol=1e-6):
            log.warning("CT series 内存在不同 ImageOrientationPatient，可能导致几何错误")
        if not np.allclose(s["ps"], ref_ps, atol=1e-6):
            log.warning("CT series 内 PixelSpacing 不一致")

    F, S, N = iop_to_directions(ref_iop)
    row_sp = float(ref_ps[0])   # 行间距
    col_sp = float(ref_ps[1])   # 列间距

    # 沿法向量投影排序（依据实际物理位置，而非文件名/InstanceNumber）
    proj = [float(np.dot(s["ipp"], N)) for s in slices]
    order = np.argsort(proj)  # 升序（最小投影在最前）
    slices = [slices[i] for i in order]
    proj_sorted = [proj[i] for i in order]

    # 检测重复 / 异常层间距
    warnings_out = []
    if len(proj_sorted) != len(set(round(p, 5) for p in proj_sorted)):
        warnings_out.append("CT 存在重复切片位置")
    diffs = np.diff(np.asarray(proj_sorted, dtype=np.float64))
    if len(diffs) > 0:
        med = float(np.median(diffs))
        step = med
        if np.abs(med) < 1e-9:
            raise ValueError("CT 切片间距为 0，无法建立三维几何")
        # 异常层间距检测
        rel = np.abs(diffs - med) / (np.abs(med) + 1e-12)
        if rel.max() > 0.05:
            warnings_out.append(
                f"CT 层间距非均匀（最大相对偏差 {rel.max():.2%}），"
                "affine 采用中位间距近似，请人工复核")
    else:
        step = 1.0
        warnings_out.append("CT 仅含单张切片，无法确定层间距，已用 1mm 占位")

    # 堆叠为 (Rows, Cols, Slices)
    volume = np.stack([s["data"] for s in slices], axis=-1).astype(np.float32)
    first_ipp = slices[0]["ipp"]
    slice_positions = np.asarray(proj_sorted, dtype=np.float64)

    M_lps = build_lps_affine(first_ipp, ref_iop, row_sp, col_sp, N, step)

    return {
        "data": volume,
        "affine_lps": M_lps,
        "F": F, "S": S, "N": N,
        "row_sp": row_sp, "col_sp": col_sp,
        "slice_step": step,
        "slice_positions": slice_positions,
        "shape": volume.shape,
        "hu_min": float(volume.min()), "hu_max": float(volume.max()),
        "warnings": warnings_out,
    }


# ==============================================================================
# 4. RTSTRUCT 解析与栅格化
# ==============================================================================
def fill_polygon_evenodd(j_idx, i_idx, shape):
    """
    矢量化扫描线偶奇（even-odd）多边形填充。

    判定规则：体素中心 (行 r, 列 i) 在多边形内 <=> 水平射线向右与
    多边形边界的交点数为奇数。对闭合多边形，等价于逐行对交点做
    前缀和奇偶校验，可用 numpy 完全向量化（比 skimage.draw.polygon
    快一个数量级以上）。

    参数
    ----
    j_idx, i_idx : 多边形顶点的连续行/列索引（自动闭合）。
    shape : (H, W) 输出形状。

    返回
    ----
    bool 数组，True 表示该体素中心在多边形内。
    """
    H, W = shape
    jv = np.asarray(j_idx, dtype=np.float64)
    iv = np.asarray(i_idx, dtype=np.float64)
    if len(jv) < 3 or not (np.isfinite(jv).all() and np.isfinite(iv).all()):
        return np.zeros(shape, dtype=bool)
    j2 = np.roll(jv, -1)
    i2 = np.roll(iv, -1)
    keep = jv != j2                    # 水平边不产生交点，剔除
    jv, iv, j2, i2 = jv[keep], iv[keep], j2[keep], i2[keep]
    if len(jv) == 0:
        return np.zeros(shape, dtype=bool)

    y0 = max(int(np.floor(min(jv.min(), j2.min()))), 0)
    y1 = min(int(np.ceil(max(jv.max(), j2.max()))), H - 1)
    if y0 > y1:
        return np.zeros(shape, dtype=bool)
    rows = np.arange(y0, y1 + 1, dtype=np.float64)

    # 交点条件（半开区间避免顶点重复计数）：
    # (j1 <= r < j2) 或 (j2 <= r < j1)
    cond = ((jv[:, None] <= rows) & (rows < j2[:, None])) | \
           ((j2[:, None] <= rows) & (rows < jv[:, None]))
    if not cond.any():
        return np.zeros(shape, dtype=bool)
    t = (rows[None, :] - jv[:, None]) / (j2[:, None] - jv[:, None])
    xc = iv[:, None] + t * (i2[:, None] - iv[:, None])

    # cond 形状为 (边数 E, 行数 R)；nonzero 返回 (边索引, 行索引)
    edge_i, row_i = np.nonzero(cond)
    xs = xc[edge_i, row_i]
    rows_g = row_i + y0
    finite = np.isfinite(xs)
    xs = xs[finite]
    rows_g = rows_g[finite]
    if len(xs) == 0:
        return np.zeros(shape, dtype=bool)

    # 精确的像素中心判据：体素中心 i 在内部 <=> 向右射线交点数 (# x_c > i) 为奇数。
    # 交点 x_c 对像素 i 的贡献区间为 i <= ceil(x_c)-1，故按 bin=ceil(x_c)-1 计数后
    # 做后缀和即得每个像素向右的交点数。
    bins = np.clip((np.ceil(xs) - 1).astype(np.int64), 0, W - 1)
    flat = rows_g.astype(np.int64) * W + bins
    hist = np.bincount(flat, minlength=H * W).reshape(H, W)
    suffix = np.cumsum(hist[:, ::-1], axis=1)[:, ::-1]
    return (suffix % 2) == 1


def parse_rtstruct(path, logger=None):
    """
    解析 RTSTRUCT：返回按 ROINumber 关联的 ROI 定义、轮廓、观察信息。
    返回 list[dict]: { number, name, contours:[np.ndarray(N,3)], geom_types:[..],
                       observation:{...}, ref_fofr }
    """
    log = logger or logging.getLogger(__name__)
    ds = pydicom.dcmread(path, force=True)

    roi_defs = {}
    if hasattr(ds, "StructureSetROISequence"):
        for r in ds.StructureSetROISequence:
            roi_defs[int(r.ROINumber)] = {
                "name": str(r.ROIName),
                "ref_fofr": str(getattr(r, "ReferencedFrameOfReferenceUID", "")),
                "number": int(r.ROINumber),
            }

    roi_contours = {}   # number -> list of (geom_type, pts)
    if hasattr(ds, "ROIContourSequence"):
        for rc in ds.ROIContourSequence:
            num = int(rc.ReferencedROINumber)
            contours = []
            if hasattr(rc, "ContourSequence"):
                for c in rc.ContourSequence:
                    gtype = str(getattr(c, "ContourGeometricType", "CLOSED_PLANAR"))
                    data = np.asarray(list(c.ContourData), dtype=np.float64).reshape(-1, 3)
                    contours.append((gtype, data))
            roi_contours[num] = contours

    roi_obs = {}
    if hasattr(ds, "RTROIObservationsSequence"):
        for o in ds.RTROIObservationsSequence:
            roi_obs[int(o.ReferencedROINumber)] = {
                "rt_roi_interpreted_type": str(getattr(o, "RTROIInterpretedType", "")),
                "roi_observation_label": str(getattr(o, "ROIObservationLabel", "")),
            }

    result = []
    for num, d in roi_defs.items():
        contours = roi_contours.get(num, [])
        result.append({
            "number": num,
            "name": d["name"],
            "ref_fofr": d["ref_fofr"],
            "contours": [c[1] for c in contours],
            "geom_types": [c[0] for c in contours],
            "observation": roi_obs.get(num, {}),
        })
    result.sort(key=lambda r: r["number"])
    return result


def rasterize_roi(contours, geom_types, ct_geom, logger=None):
    """
    将一个 ROI 的轮廓栅格化为与 CT 网格一致的三维二值掩膜 (Rows, Cols, Slices)。

    算法要点：
      * 将每个轮廓点的 LPS 物理坐标投影为 CT 连续索引 (行 j, 列 i)；
      * 依据轮廓法向投影定位到最近 CT 层 k；
      * 对 CLOSED_PLANAR 用 skimage.draw.polygon 逐层填充；
      * 同一层多个轮廓采用偶奇（even-odd / XOR）填充，正确处理孔洞与嵌套；
      * OPEN_PLANAR / POINT 等非闭合轮廓跳过并记警告。
    """
    log = logger or logging.getLogger(__name__)
    shape = ct_geom["shape"]
    M_lps = ct_geom["affine_lps"]
    F, S, N = ct_geom["F"], ct_geom["S"], ct_geom["N"]
    row_sp, col_sp = ct_geom["row_sp"], ct_geom["col_sp"]
    slice_positions = ct_geom["slice_positions"]
    origin = M_lps[:3, 3]

    mask = np.zeros(shape, dtype=np.uint8)
    warnings_out = []
    skip_count = 0
    per_slice_count = defaultdict(int)

    if sk_draw is None:
        raise RuntimeError("缺少 scikit-image，无法栅格化 ROI 轮廓")

    for gi, pts in zip(geom_types, contours):
        if pts.shape[0] < 3:
            skip_count += 1
            continue
        if gi != "CLOSED_PLANAR":
            warnings_out.append(f"非闭合轮廓类型 {gi} 被跳过（未按闭合区域填充）")
            skip_count += 1
            continue

        rel = pts - origin
        j_idx = rel @ S / row_sp          # 行连续索引（相对首像素）
        i_idx = rel @ F / col_sp          # 列连续索引（相对首像素）
        # 层位置必须用绝对投影（与 slice_positions = dot(IPP, N) 同一基准），
        # 不能减去 origin，否则整体错层
        z_proj = pts @ N

        # 定位到最近 CT 层
        k = int(np.argmin(np.abs(slice_positions - z_proj.mean())))
        if k < 0 or k >= shape[2]:
            skip_count += 1
            continue
        # 轮廓平面与 CT 层偏离过大时警告
        residual = abs(float(z_proj.mean()) - slice_positions[k])
        if residual > abs(ct_geom["slice_step"]) * 0.6:
            warnings_out.append(
                f"轮廓平面与最近 CT 层偏离 {residual:.2f} mm，已就近栅格化")

        # 偶奇填充（XOR）：逐多边形填充后与当前层做异或，
        # 正确处理孔洞、嵌套与 XOR 轮廓组合语义
        poly = fill_polygon_evenodd(j_idx, i_idx, shape[:2])
        if not poly.any():
            continue
        mask[:, :, k] ^= poly.astype(np.uint8)
        per_slice_count[k] += 1

    # 检测潜在嵌套/孔洞层
    nested_slices = [k for k, c in per_slice_count.items() if c > 1]
    if nested_slices:
        warnings_out.append(
            f"存在 {len(nested_slices)} 层同一 ROI 含多个轮廓（偶奇填充，可能表示孔洞）")

    return mask, warnings_out, skip_count


def rasterize_rtstruct_to_ct(rois, ct_geom, logger=None):
    """为每个 ROI 生成掩膜，返回 list[dict]。"""
    log = logger or logging.getLogger(__name__)
    masks = []
    for roi in rois:
        try:
            m, warns, skipped = rasterize_roi(
                roi["contours"], roi["geom_types"], ct_geom, logger=log)
            voxel_count = int(m.sum())
            masks.append({
                "number": roi["number"],
                "name": roi["name"],
                "mask": m,
                "voxel_count": voxel_count,
                "skipped_contours": skipped,
                "warnings": warns,
                "status": "ok" if voxel_count > 0 else "empty",
            })
        except Exception as e:
            masks.append({
                "number": roi["number"], "name": roi["name"], "mask": None,
                "voxel_count": 0, "skipped_contours": -1,
                "warnings": [str(e)], "status": "error",
            })
    return masks


# ==============================================================================
# 5. RTDOSE 转换
# ==============================================================================
def build_rtdose_physical_geometry(ds, logger=None):
    """
    解析 RTDOSE 几何，返回：
      { F,S,N, row_sp, col_sp, frame_offsets(np.ndarray), origin, M_lps,
        frames_uniform(bool), frame_step }
    严格按 GridFrameOffsetVector 建立逐帧物理位置，不用 SliceThickness 替代。
    """
    log = logger or logging.getLogger(__name__)
    ipp = np.asarray(ds.ImagePositionPatient, dtype=np.float64)
    iop = np.asarray(ds.ImageOrientationPatient, dtype=np.float64)
    ps = np.asarray(ds.PixelSpacing, dtype=np.float64)
    F, S, N = iop_to_directions(iop)

    nframes = int(ds.NumberOfFrames)
    if hasattr(ds, "GridFrameOffsetVector"):
        offsets = np.asarray(list(ds.GridFrameOffsetVector), dtype=np.float64)
    else:
        raise ValueError("RTDOSE 缺少 GridFrameOffsetVector，无法确定逐帧位置")

    if len(offsets) != nframes:
        raise ValueError(
            f"GridFrameOffsetVector 长度({len(offsets)})与 NumberOfFrames({nframes})不一致")

    # 检查单调性与重复帧
    diffs = np.diff(offsets)
    if len(diffs) > 0:
        if np.any(diffs <= 0):
            raise ValueError("GridFrameOffsetVector 非严格单调递增，存在重复或乱序帧")
        uniform = bool(np.allclose(diffs, diffs[0], rtol=1e-6, atol=1e-6))
        frame_step = float(diffs[0]) if uniform else None
    else:
        uniform = True
        frame_step = 1.0

    # 帧 k 的物理位置 = IPP + N * offset[k]（偏移为相对第一帧，沿法向量）
    row_sp = float(ps[0])
    col_sp = float(ps[1])
    M_lps = build_lps_affine(ipp, iop, row_sp, col_sp, N,
                             frame_step if frame_step else float(np.median(diffs) if len(diffs) else 1.0))
    return {
        "F": F, "S": S, "N": N,
        "row_sp": row_sp, "col_sp": col_sp,
        "frame_offsets": offsets,
        "origin": ipp,
        "M_lps": M_lps,
        "frames_uniform": uniform,
        "frame_step": frame_step,
    }


def _make_z_to_k(frame_offsets):
    """返回函数：法向投影 z(mm) -> 连续帧索引 k（支持非均匀帧间距）。"""
    offsets = np.asarray(frame_offsets, dtype=np.float64)
    if len(offsets) == 1:
        return lambda z: np.zeros_like(np.asarray(z, dtype=np.float64))
    diffs = np.diff(offsets)
    if np.allclose(diffs, diffs[0], rtol=1e-6, atol=1e-6):
        step = float(diffs[0])
        return lambda z: np.asarray(z, dtype=np.float64) / step
    else:
        ks = np.arange(len(offsets), dtype=np.float64)
        def f(z):
            z = np.asarray(z, dtype=np.float64)
            return np.interp(z.ravel(), offsets, ks).reshape(z.shape)
        return f


def convert_rtdose_to_original_nifti(
    path, out_dir, logger=None, study_key=None
):
    """
    读取 RTDOSE，恢复真实剂量（pixel_array * DoseGridScaling），
    保存原始剂量网格 NIfTI。返回 dict（含 geometry、dose 数组、单位等）。
    """
    log = logger or logging.getLogger(__name__)
    ds = read_dicom(path)

    if "DoseGridScaling" not in ds:
        raise ValueError("RTDOSE 缺少 DoseGridScaling")
    dgs = float(ds.DoseGridScaling)
    if dgs <= 0:
        raise ValueError(f"DoseGridScaling 无效: {dgs}")

    raw = ds.pixel_array  # (NumberOfFrames, Rows, Columns)
    dose = raw.astype(np.float64) * dgs  # 保留浮点精度

    dose_units = str(getattr(ds, "DoseUnits", ""))
    unit_scale = 1.0
    unit_note = ""
    if dose_units == "GY":
        pass  # 保持 Gy
    elif dose_units == "CGY":
        dose = dose / 100.0   # cGy -> Gy
        unit_scale = 1.0 / 100.0
        unit_note = "cGy 已换算为 Gy（/100）"
        dose_units = "GY"
    elif dose_units == "":
        log.warning("DoseUnits 缺失，按 Gy 解释（如有疑问请人工复核）")
        dose_units = "GY"
    else:
        log.warning(f"未知 DoseUnits={dose_units}，未做单位换算，保持原始数值")

    geom = build_rtdose_physical_geometry(ds, logger=log)

    # pydicom 多帧数组 (frame, row, col) -> (row, col, frame)
    dose_reordered = np.transpose(dose, (1, 2, 0)).astype(np.float32)
    shape = dose_reordered.shape  # (Rows, Cols, Frames)

    name = safe_filename(study_key or Path(path).stem)

    out_path = (
            out_dir / "RTDOSE" /
            f"{name}_RTDOSE_original.nii.gz"
    )
    save_nifti(dose_reordered, geom["M_lps"], out_path, dtype=np.float32)

    return {
        "path": path,
        "sop_inst": str(getattr(ds, "SOPInstanceUID", "")),
        "dose_units": dose_units,
        "unit_scale": unit_scale,
        "unit_note": unit_note,
        "dose_type": str(getattr(ds, "DoseType", "")),
        "dose_summation": str(getattr(ds, "DoseSummationType", "")),
        "dose_grid_scaling": dgs,
        "data": dose_reordered,
        "geometry": geom,
        "shape": shape,
        "out_original": str(out_path),
        "dose_min": float(dose.min()),
        "dose_max": float(dose.max()),
        "dose_mean": float(dose.mean()),
    }


def resample_rtdose_to_ct(dose_info, ct_geom, out_path, logger=None):
    """
    将原始剂量网格通过物理坐标重采样到 CT 网格（线性插值，CT 范围外填 0）。
    逐体素中心：CT voxel -> LPS -> 剂量连续索引 -> 三线性插值。
    返回 dict（重采样后数组 + 统计 + 覆盖情况）。
    """
    log = logger or logging.getLogger(__name__)
    dose_data = dose_info["data"]            # (Rows_d, Cols_d, Frames_d)
    g = dose_info["geometry"]
    Fd, Sd, Nd = g["F"], g["S"], g["N"]
    row_sp_d, col_sp_d = g["row_sp"], g["col_sp"]
    origin_d = g["origin"]
    frame_offsets = g["frame_offsets"]
    z_to_k = _make_z_to_k(frame_offsets)

    M_ct = ct_geom["affine_lps"]
    ct_shape = ct_geom["shape"]              # (Rows_c, Cols_c, Slices_c)
    Rc, Cc, Kc = ct_shape

    # CT 网格 voxel(整数索引) -> 剂量连续索引的仿射系数
    #   j_d = a0 + a1*j + a2*i + a3*k   (行)
    #   i_d = b0 + b1*j + b2*i + b3*k   (列)
    #   z_d = c0 + c1*j + c2*i + c3*k   (法向投影 mm)
    d = origin_d
    a0 = float(np.dot(M_ct[:3, 3] - d, Sd) / row_sp_d)
    a1 = float(np.dot(M_ct[:3, 0], Sd) / row_sp_d)
    a2 = float(np.dot(M_ct[:3, 1], Sd) / row_sp_d)
    a3 = float(np.dot(M_ct[:3, 2], Sd) / row_sp_d)
    b0 = float(np.dot(M_ct[:3, 3] - d, Fd) / col_sp_d)
    b1 = float(np.dot(M_ct[:3, 0], Fd) / col_sp_d)
    b2 = float(np.dot(M_ct[:3, 1], Fd) / col_sp_d)
    b3 = float(np.dot(M_ct[:3, 2], Fd) / col_sp_d)
    c0 = float(np.dot(M_ct[:3, 3] - d, Nd))
    c1 = float(np.dot(M_ct[:3, 0], Nd))
    c2 = float(np.dot(M_ct[:3, 1], Nd))
    c3 = float(np.dot(M_ct[:3, 2], Nd))

    out = np.zeros(ct_shape, dtype=np.float32)
    jj, ii = np.meshgrid(np.arange(Rc, dtype=np.float64),
                         np.arange(Cc, dtype=np.float64), indexing="ij")
    inside = 0
    for k in range(Kc):
        j_d = a0 + a1 * jj + a2 * ii + a3 * k
        i_d = b0 + b1 * jj + b2 * ii + b3 * k
        z_d = c0 + c1 * jj + c2 * ii + c3 * k
        k_d = z_to_k(z_d)
        slab = map_coordinates(dose_data, [j_d, i_d, k_d],
                               order=1, mode="constant", cval=0.0)
        out[:, :, k] = slab.astype(np.float32)
        # 覆盖统计（基于该层是否落在剂量网格内）
        inside += int(np.sum((j_d >= 0) & (j_d < dose_data.shape[0] - 1) &
                             (i_d >= 0) & (i_d < dose_data.shape[1] - 1) &
                             (k_d >= 0) & (k_d < dose_data.shape[2] - 1)))

    total = int(np.prod(ct_shape))
    save_nifti(out, M_ct, out_path, dtype=np.float32)

    # 覆盖范围（物理包围盒）
    ct_min, ct_max = bbox_corners_lps(M_ct, ct_shape)
    dose_min, dose_max = bbox_corners_lps(g["M_lps"], dose_data.shape)
    overlap = (min(ct_max[0], dose_max[0]) - max(ct_min[0], dose_min[0]),
               min(ct_max[1], dose_max[1]) - max(ct_min[1], dose_min[1]),
               min(ct_max[2], dose_max[2]) - max(ct_min[2], dose_min[2]))

    return {
        "data": out,
        "out_on_ct": str(out_path),
        "dose_min": float(out.min()),
        "dose_max": float(out.max()),
        "dose_mean": float(out.mean()),
        "n_nonfinite": int(np.sum(~np.isfinite(out))),
        "n_negative": int(np.sum(out < 0)),
        "inside_frac": inside / total,
        "ct_bbox_lps": [ct_min.tolist(), ct_max.tolist()],
        "dose_bbox_lps": [dose_min.tolist(), dose_max.tolist()],
        "overlap_mm": [float(x) for x in overlap],
    }


# ==============================================================================
# 6. RTPLAN 解析
# ==============================================================================
def _seq_items(ds, attr):
    seq = getattr(ds, attr, None)
    return seq if seq is not None else []


def parse_rtplan_metadata(path, logger=None):
    """解析 RTPLAN 的结构化信息为 dict。"""
    log = logger or logging.getLogger(__name__)
    ds = pydicom.dcmread(path, force=True)

    def g(attr, default=""):
        v = getattr(ds, attr, None)
        return v if v is not None else default

    meta = OrderedDict()
    meta["file"] = str(path)
    meta["sop_instance_uid"] = str(g("SOPInstanceUID"))
    meta["rt_plan_label"] = str(g("RTPlanLabel"))
    meta["rt_plan_name"] = str(g("RTPlanName"))
    meta["rt_plan_geometry"] = str(g("RTPlanGeometry"))
    meta["modality"] = str(g("Modality"))

    # 引用结构集
    meta["referenced_structure_set"] = [
        str(getattr(r, "ReferencedSOPInstanceUID", ""))
        for r in _seq_items(ds, "ReferencedStructureSetSequence")]
    # 引用剂量
    meta["referenced_dose"] = [
        str(getattr(r, "ReferencedSOPInstanceUID", ""))
        for r in _seq_items(ds, "ReferencedDoseSequence")]
    # 剂量参考
    meta["dose_reference"] = []
    for r in _seq_items(ds, "DoseReferenceSequence"):
        meta["dose_reference"].append({
            "dose_reference_number": int(getattr(r, "DoseReferenceNumber", 0)),
            "dose_reference_type": str(getattr(r, "DoseReferenceType", "")),
            "target_prescription_dose": float(getattr(r, "TargetPrescriptionDose", 0.0) or 0.0),
            "dose_reference_structure_type": str(getattr(r, "DoseReferenceStructureType", "")),
            "roi_number": int(getattr(r, "ReferencedROINumber", 0)) if hasattr(r, "ReferencedROINumber") else None,
        })

    # 分次组
    meta["fraction_groups"] = []
    for fg in _seq_items(ds, "FractionGroupSequence"):
        beams = [int(getattr(b, "ReferencedBeamNumber", 0))
                 for b in _seq_items(fg, "ReferencedBeamSequence")]
        meta["fraction_groups"].append({
            "fraction_group_number": int(getattr(fg, "FractionGroupNumber", 0)),
            "number_of_fractions_planned": int(getattr(fg, "NumberOfFractionsPlanned", 0) or 0),
            "referenced_beams": beams,
        })

    # 射束
    meta["beams"] = []
    for b in _seq_items(ds, "BeamSequence"):
        cps = _seq_items(b, "ControlPointSequence")
        isocenter = None
        if cps:
            iso = getattr(cps[0], "IsocenterPosition", None)
            if iso is not None:
                isocenter = [float(x) for x in iso]
        beam_limiting = []
        for cp in cps:
            for bld in _seq_items(cp, "BeamLimitingDeviceSequence"):
                beam_limiting.append({
                    "type": str(getattr(bld, "RTBeamLimitingDeviceType", "")),
                    "jaws": [float(x) for x in getattr(bld, "LeafJawPositions", [])],
                })
        meta["beams"].append({
            "beam_number": int(getattr(b, "BeamNumber", 0)),
            "beam_name": str(getattr(b, "BeamName", "")),
            "beam_type": str(getattr(b, "BeamType", "")),
            "radiation_type": str(getattr(b, "RadiationType", "")),
            "isocenter_position": isocenter,
            "number_of_control_points": len(cps),
            "beam_limiting_devices": beam_limiting,
        })

    return meta


# ==============================================================================
# 10. 验证
# ==============================================================================
def validate_nifti_geometry(path, ref_affine_ras, ref_shape, atol=GEOM_ATOL, rtol=GEOM_RTOL):
    """读取 NIfTI 并检查 shape / affine（RAS）与参考是否一致。"""
    shape, affine = read_nifti_geometry(path)
    shape_ok = tuple(shape) == tuple(ref_shape)
    aff_ok = np.allclose(affine, ref_affine_ras, atol=atol, rtol=rtol)
    return {"path": str(path), "shape_ok": shape_ok, "affine_ok": aff_ok,
            "shape": list(shape), "ref_shape": list(ref_shape),
            "affine": affine.tolist(), "ref_affine": ref_affine_ras.tolist()}


def validate_dose_values(resampled):
    """检查重采样后剂量的 NaN/Inf、负值、范围。"""
    d = resampled["data"]
    finite = np.isfinite(d)
    return {
        "min": float(np.nanmin(d)),
        "max": float(np.nanmax(d)),
        "mean": float(np.nanmean(d)),
        "n_nonfinite": int(np.sum(~finite)),
        "n_negative": int(np.sum(d < 0)),
        "n_over_50gy": int(np.sum(d > 50.0)),
    }


# ==============================================================================
# 11. 质控报告与可视化
# ==============================================================================
def generate_qc_figures(ct_geom, roi_masks, dose_on_ct, out_dir, study_key, logger=None):
    """生成轴/冠/矢三视图叠加质控图（CT 灰度 + ROI 轮廓 + 剂量叠加）。"""
    log = logger or logging.getLogger(__name__)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        log.warning(f"无法导入 matplotlib，跳过质控图: {e}")
        return []

    ct = ct_geom["data"]
    R, C, K = ct.shape
    # 选择可视化范围：CT 有效体素（HU > -900）的包围盒
    body = np.argwhere(ct > -900)
    if len(body) == 0:
        log.warning("CT 内无有效体素，跳过质控图")
        return []
    r0, r1 = body[:, 0].min(), body[:, 0].max()
    c0, c1 = body[:, 1].min(), body[:, 1].max()
    k0, k1 = body[:, 2].min(), body[:, 2].max()

    # 供轮廓显示的 ROI 列表（最多取 10 个，避免图例过密）
    shown_rois = [m for m in roi_masks if m.get("mask") is not None][:10]
    dose = dose_on_ct["data"] if dose_on_ct is not None else None

    fig_paths = []

    def slice_of(arr, name, i):
        """按视图从三维数组中取出对应的二维切片。"""
        if name == "axial":
            return arr[r0:r1 + 1, c0:c1 + 1, i]
        if name == "coronal":
            return arr[r0:r1 + 1, i, k0:k1 + 1]
        return arr[i, c0:c1 + 1, k0:k1 + 1]

    views = {
        "axial": (k0 + k1) // 2,
        "coronal": (c0 + c1) // 2,
        "sagittal": (r0 + r1) // 2,
    }
    for name, mid in views.items():
        cimg = slice_of(ct, name, mid)
        dimg = slice_of(dose, name, mid) if dose is not None else None
        fig, axes = plt.subplots(1, 3 if dimg is not None else 2, figsize=(16, 6))
        if not hasattr(axes, "__len__"):
            axes = [axes]
        # CT 灰度
        axes[0].imshow(cimg, cmap="gray", origin="lower")
        axes[0].set_title(f"{name} CT")
        # ROI 轮廓（逐 ROI 分色）
        ax = axes[1]
        ax.imshow(cimg, cmap="gray", origin="lower")
        cmap = plt.get_cmap("tab10")
        n_legend = 0
        for ci, m in enumerate(shown_rois):
            mimg = slice_of(m["mask"], name, mid)
            try:
                contours = sk_measure.find_contours(mimg.astype(float), 0.5)
            except Exception:
                continue
            if not contours:
                continue
            color = cmap(ci % 10)
            for cnt in contours:
                ax.plot(cnt[:, 1], cnt[:, 0], color=color, linewidth=1.0,
                        label=m["name"] if n_legend < 10 and cnt is contours[0] else None)
            n_legend += 1
        if n_legend:
            ax.legend(fontsize=6, loc="upper right", framealpha=0.6)
        ax.set_title(f"{name} ROI contours")
        # 剂量叠加
        if dimg is not None:
            axes[2].imshow(cimg, cmap="gray", origin="lower")
            im = axes[2].imshow(dimg, cmap="jet", alpha=0.5, origin="lower",
                                vmin=0, vmax=max(float(dimg.max()), 1e-6))
            fig.colorbar(im, ax=axes[2], fraction=0.046)
            axes[2].set_title(f"{name} Dose")
        for a in axes:
            a.axis("off")
        fig.tight_layout()
        out = out_dir / f"QC_{study_key}_{name}.png"
        fig.savefig(str(out), dpi=110, bbox_inches="tight")
        plt.close(fig)
        fig_paths.append(str(out))
    return fig_paths


# ==============================================================================
# 12. 主流程
# ==============================================================================
def process_study(study_key, study_uid, study_dict, output_root, opts, logger):
    """处理单个 study：CT -> RTSTRUCT -> RTDOSE -> RTPLAN。返回报告条目。"""
    log = logger
    study_out = output_root / study_key
    for sub in ["CT", "RTSTRUCT", "RTDOSE", "RTPLAN"]:
        (study_out / sub).mkdir(parents=True, exist_ok=True)

    entry = {
        "study_key": study_key,
        "study_instance_uid": study_uid,
        "ct_series": [],
        "rtstruct": [],
        "rtdose": [],
        "rtplan": [],
        "warnings": [],
        "errors": [],
    }

    # --- CT ---
    ct_results = []
    for series_uid, paths in study_dict["ct_series"].items():
        try:
            ct = convert_ct_to_nifti(paths, logger=log)
            # 序列基础名：文件名最长公共前缀
            base = _series_base_name(paths)
            out_path = study_out / "CT" / f"{study_key}_CT.nii.gz"

            save_nifti(
                ct["data"],
                ct["affine_lps"],
                out_path,
                dtype=np.float32
            )
            ct["out_path"] = str(out_path)
            ct["series_uid"] = series_uid
            ct["base_name"] = base
            ct_results.append(ct)
            entry["warnings"].extend(ct["warnings"])
        except Exception as e:
            entry["errors"].append({"type": "CT", "series": series_uid, "error": str(e)})
            log.error(f"CT 转换失败 [{series_uid}]: {e}")

    entry["ct_series"] = [
        {"series_uid": c["series_uid"], "base_name": c["base_name"],
         "out_path": c["out_path"], "shape": list(c["shape"]),
         "hu_min": c["hu_min"], "hu_max": c["hu_max"],
         "warnings": c["warnings"]}
        for c in ct_results]

    if not ct_results:
        entry["errors"].append({"type": "CT", "series": "-", "error": "无可用 CT，跳过后续处理"})
        return entry

    # 每个 CT series 都作为一次参考网格分别处理 RTSTRUCT / RTDOSE
    for ct in ct_results:
        ct_geom = ct
        ref_affine_ras = lps_to_ras(ct["affine_lps"])
        ref_shape = ct["shape"]
        accumulated_masks = []   # 供质控图叠加（含 mask 数组）
        dose_for_qc = None       # 该 CT 上重采样后的剂量

        # --- RTSTRUCT ---
        for rs_path in study_dict["rtstruct"]:
            try:
                rois = parse_rtstruct(rs_path, logger=log)
                # 选择参考 CT（优先用 RTSTRUCT 的引用）
                ref_suid, ref_paths, why = select_reference_ct(
                    study_dict, rtstruct_path=rs_path)
                if ref_suid != ct["series_uid"]:
                    log.warning(f"RTSTRUCT 引用 CT {uid_short(ref_suid)} 与当前 CT "
                                f"{uid_short(ct['series_uid'])} 不一致，仍按当前 CT 栅格化")
                masks = rasterize_rtstruct_to_ct(rois, ct_geom, logger=log)
                accumulated_masks.extend(masks)
                used_names = {}
                for m in masks:
                    raw_name = m["name"]
                    safe = safe_filename(raw_name)
                    # 去重
                    if safe in used_names:
                        used_names[safe] += 1
                        safe = f"{safe}_{used_names[safe]}"
                    else:
                        used_names[safe] = 0
                    if m["mask"] is not None:
                        out_path = study_out / "RTSTRUCT" / \
                                   f"{study_key}_{safe}.nii.gz"

                        save_nifti(
                            m["mask"],
                            ct["affine_lps"],
                            out_path,
                            dtype=np.uint8
                        )
                        m["out_path"] = str(out_path)
                        m["voxel_volume_cc"] = float(
                            m["voxel_count"] * ct["row_sp"] * ct["col_sp"] * ct["slice_step"] / 1000.0)
                        # 几何一致性验证
                        m["geom_check"] = validate_nifti_geometry(
                            m["out_path"], ref_affine_ras, ref_shape)
                entry["rtstruct"].append({
                    "source": str(rs_path),
                    "reference_ct_series": ct["series_uid"],
                    "n_roi_total": len(masks),
                    "rois": [
                        {"number": m["number"], "name": m["name"],
                         "status": m["status"], "voxel_count": m["voxel_count"],
                         "voxel_volume_cc": m.get("voxel_volume_cc"),
                         "out_path": m.get("out_path"),
                         "geom_ok": (m.get("geom_check", {}).get("shape_ok") and
                                     m.get("geom_check", {}).get("affine_ok")) if "geom_check" in m else None,
                         "warnings": m["warnings"]}
                        for m in masks],
                })
            except Exception as e:
                entry["errors"].append({"type": "RTSTRUCT", "file": rs_path, "error": str(e)})
                log.error(f"RTSTRUCT 处理失败: {e}")

        # --- RTDOSE ---
        for rd_path in study_dict["rtdose"]:
            try:
                d = convert_rtdose_to_original_nifti(
                    rd_path,
                    study_out,
                    logger=log,
                    study_key=study_key
                )
                # 检查 FrameOfReferenceUID 一致性
                ct_ds = pydicom.dcmread(study_dict["ct_series"][ct["series_uid"]][0], force=True)
                ct_fref = str(getattr(ct_ds, "FrameOfReferenceUID", ""))
                dose_ds = pydicom.dcmread(rd_path, force=True)
                dose_fref = str(getattr(dose_ds, "FrameOfReferenceUID", ""))
                fofr_consistent = (ct_fref == dose_fref)
                if not fofr_consistent:
                    log.warning("CT 与 RTDOSE 的 FrameOfReferenceUID 不一致，"
                                "仍按患者坐标重采样（如无可靠配准变换请人工复核）")

                on_ct_path = study_out / "RTDOSE" / \
                             f"{study_key}_RTDOSE_on_CT.nii.gz"
                res = resample_rtdose_to_ct(d, ct_geom, on_ct_path, logger=log)
                dose_for_qc = res
                val = validate_dose_values(res)
                geom_check = validate_nifti_geometry(res["out_on_ct"], ref_affine_ras, ref_shape)
                entry["rtdose"].append({
                    "source": str(rd_path),
                    "sop_inst": d["sop_inst"],
                    "dose_units": d["dose_units"],
                    "unit_note": d["unit_note"],
                    "dose_type": d["dose_type"],
                    "dose_summation": d["dose_summation"],
                    "dose_grid_scaling": d["dose_grid_scaling"],
                    "frame_of_reference_consistent": fofr_consistent,
                    "frames_uniform": d["geometry"]["frames_uniform"],
                    "out_original": d["out_original"],
                    "out_on_ct": res["out_on_ct"],
                    "original_min_max_mean": [d["dose_min"], d["dose_max"], d["dose_mean"]],
                    "resampled_min_max_mean": [res["dose_min"], res["dose_max"], res["dose_mean"]],
                    "validation": val,
                    "inside_frac": res["inside_frac"],
                    "overlap_mm": res["overlap_mm"],
                    "geom_check": geom_check,
                })
            except Exception as e:
                entry["errors"].append({"type": "RTDOSE", "file": rd_path, "error": str(e)})
                log.error(f"RTDOSE 处理失败: {e}")

        # --- 质控图（每个 CT series 生成一次；有剂量则叠加剂量） ---
        if not opts.no_figures:
            try:
                qc_dir = output_root / "reports" / "qc_figures"
                qc_dir.mkdir(parents=True, exist_ok=True)
                fig_paths = generate_qc_figures(
                    ct_geom, accumulated_masks, dose_for_qc,
                    qc_dir, study_key, logger=log)
                entry.setdefault("qc_figures", []).extend(fig_paths)
            except Exception as e:
                log.warning(f"质控图生成失败: {e}")

        # --- RTPLAN ---
        for rp_path in study_dict["rtplan"]:
            try:
                meta = parse_rtplan_metadata(rp_path, logger=log)
                out_path = study_out / "RTPLAN" / \
                    f"{study_key}_RTPLAN_metadata.json"
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2)
                entry["rtplan"].append({
                    "source": str(rp_path),
                    "out_path": str(out_path),
                    "rt_plan_label": meta["rt_plan_label"],
                    "referenced_structure_set": meta["referenced_structure_set"],
                    "referenced_dose": meta["referenced_dose"],
                    "n_beams": len(meta["beams"]),
                    "fraction_groups": meta["fraction_groups"],
                })
            except Exception as e:
                entry["errors"].append({"type": "RTPLAN", "file": rp_path, "error": str(e)})
                log.error(f"RTPLAN 处理失败: {e}")

    return entry


def _series_base_name(paths):
    """取文件名的最长公共前缀作为 CT series 基础名（可追溯）。"""
    names = [Path(p).stem for p in paths]
    if not names:
        return "CT_series"
    common = names[0]
    for n in names[1:]:
        i = 0
        while i < min(len(common), len(n)) and common[i] == n[i]:
            i += 1
        common = common[:i]
        if not common:
            break
    base = common.rstrip("._-")
    if len(base) < 4:
        # 前缀太短，退回用 SeriesInstanceUID 摘要
        ds = pydicom.dcmread(paths[0], force=True)
        base = "CT_" + uid_short(getattr(ds, "SeriesInstanceUID", ""), 16)
    return safe_filename(base)



def main(argv=None):
    # ==================== 路径配置区 ====================
    INPUT_DIR = r"D:\Workbuddy\test2"
    OUTPUT_DIR = r"D:\Workbuddy\test2\nifti_output"
    # ==================================================

    # 命令行参数
    parser = argparse.ArgumentParser(
        description="DICOM 放疗数据 (CT/RTSTRUCT/RTDOSE/RTPLAN) 高精度转换为 NIfTI"
    )
    parser.add_argument("--input", "-i", default=None,
                        help="可选：命令行指定输入目录")
    parser.add_argument("--output", "-o", default=None,
                        help="可选：命令行指定输出目录")
    parser.add_argument("--overwrite", action="store_true",
                        help="允许覆盖已有输出目录中的同名文件")
    parser.add_argument("--no-figures", action="store_true",
                        help="不生成三视图叠加质控图")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    opts = parser.parse_args(argv)

    # 先定义输入、输出目录
    input_dir = Path(opts.input) if opts.input else Path(INPUT_DIR)
    output_root = Path(opts.output) if opts.output else Path(OUTPUT_DIR)

    # 输出目录冲突处理
    if output_root.exists() and any(output_root.iterdir()) and not opts.overwrite:
        import datetime
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        alt = output_root.parent / f"{output_root.name}_run_{ts}"
        print(f"[警告] 输出目录 {output_root} 已存在且非空，改用带时间戳目录: {alt}")
        output_root = alt

    reports_dir = output_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 日志
    log_file = reports_dir / "conversion.log"
    logging.basicConfig(
        level=getattr(logging, opts.log_level),
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(str(log_file), encoding="utf-8")],
    )
    logger = logging.getLogger("dicom_rt_to_nifti")

    logger.info("=" * 70)
    logger.info("DICOM-RT -> NIfTI 转换开始")
    logger.info(f"输入目录: {input_dir}")
    logger.info(f"输出目录: {output_root}")
    logger.info("=" * 70)

    # 1. 扫描
    records, scan_errors, non_dicom = scan_dicom_files(input_dir)
    kind_counter = defaultdict(int)
    for meta in records.values():
        kind_counter[meta["kind"]] += 1
    logger.info(f"扫描完成：共 {len(records)} 个 DICOM 对象，"
                f"CT={kind_counter['CT']}, RTSTRUCT={kind_counter['RTSTRUCT']}, "
                f"RTDOSE={kind_counter['RTDOSE']}, RTPLAN={kind_counter['RTPLAN']}, "
                f"OTHER={kind_counter['OTHER']}")
    if non_dicom:
        logger.info(f"跳过 {len(non_dicom)} 个非 DICOM 文件（如脚本/文本）")
    if scan_errors:
        logger.warning(f"{len(scan_errors)} 个文件无法解析")

    # 2. 分组
    studies = group_dicom_series(records)
    logger.info(f"识别到 {len(studies)} 个 Study")

    # 3. 逐 study 处理
    report_entries = []
    for study_uid, study_dict in studies.items():
        # 跳过无任何目标对象的 study（例如仅含 OTHER 文件）
        if not (study_dict["ct_series"] or study_dict["rtstruct"] or
                study_dict["rtdose"] or study_dict["rtplan"]):
            logger.info(f"跳过 Study {uid_short(study_uid, 12)}... （无 CT/RTSTRUCT/RTDOSE/RTPLAN）")
            continue
        # study key：优先用 PatientID，否则目录名，否则 UID 摘要
        study_key = _study_key(study_dict, study_uid)
        logger.info(f"处理 Study: {study_key} ({uid_short(study_uid, 12)}...)")
        try:
            entry = process_study(study_key, study_uid, study_dict,
                                  output_root, opts, logger)
        except Exception as e:
            logger.exception(f"Study {study_key} 处理异常: {e}")
            entry = {"study_key": study_key, "study_instance_uid": study_uid,
                     "errors": [{"type": "STUDY", "error": str(e)}]}
        report_entries.append(entry)

    # 4. 汇总报告
    report = {
        "input_dir": str(input_dir),
        "output_dir": str(output_root),
        "scan_errors": scan_errors,
        "non_dicom_files": non_dicom,
        "studies": report_entries,
        "summary": _build_summary(report_entries),
    }
    report_json = reports_dir / "conversion_report.json"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    report_csv = reports_dir / "conversion_report.csv"
    _write_csv(report_entries, report_csv)

    logger.info("=" * 70)
    logger.info("转换完成。报告已写入:")
    logger.info(f"  JSON: {report_json}")
    logger.info(f"  CSV : {report_csv}")
    logger.info(f"  LOG : {log_file}")
    logger.info("=" * 70)
    return 0


def _study_key(study_dict, study_uid):
    """生成 study 的显示名。"""
    # 尝试从 CT / RTSTRUCT 取 PatientID
    for key in ["rtstruct", "rtplan", "rtdose"]:
        if study_dict[key]:
            try:
                ds = pydicom.dcmread(study_dict[key][0], force=True)
                pid = str(getattr(ds, "PatientID", "")).strip()
                if pid:
                    return safe_filename(pid)
            except Exception:
                pass
    # 从 CT 取 PatientID
    if study_dict["ct_series"]:
        paths = next(iter(study_dict["ct_series"].values()))
        try:
            ds = pydicom.dcmread(paths[0], force=True)
            pid = str(getattr(ds, "PatientID", "")).strip()
            if pid:
                return safe_filename(pid)
        except Exception:
            pass
    return "study_" + uid_short(study_uid, 10)


def _build_summary(entries):
    n_ct = sum(len(e.get("ct_series", [])) for e in entries)
    n_roi_ok = 0
    n_roi_total = 0
    n_roi_empty = 0
    n_roi_error = 0
    n_dose = sum(len(e.get("rtdose", [])) for e in entries)
    n_plan = sum(len(e.get("rtplan", [])) for e in entries)
    for e in entries:
        for rs in e.get("rtstruct", []):
            for roi in rs.get("rois", []):
                n_roi_total += 1
                if roi["status"] == "ok":
                    n_roi_ok += 1
                elif roi["status"] == "empty":
                    n_roi_empty += 1
                else:
                    n_roi_error += 1
    return {
        "n_studies": len(entries),
        "n_ct_series": n_ct,
        "n_roi_total": n_roi_total,
        "n_roi_ok": n_roi_ok,
        "n_roi_empty": n_roi_empty,
        "n_roi_error": n_roi_error,
        "n_rtdose": n_dose,
        "n_rtplan": n_plan,
    }


def _write_csv(entries, csv_path):
    """把逐文件结果展开为 CSV 便于查看。"""
    rows = []
    for e in entries:
        study = e.get("study_key", "")
        for c in e.get("ct_series", []):
            rows.append({"study": study, "type": "CT", "name": c["base_name"],
                         "out": c["out_path"], "status": "ok", "detail": str(c["shape"])})
        for rs in e.get("rtstruct", []):
            for roi in rs.get("rois", []):
                rows.append({"study": study, "type": "RTSTRUCT",
                             "name": roi["name"], "out": roi.get("out_path", ""),
                             "status": roi["status"],
                             "detail": f"voxels={roi['voxel_count']}"})
        for d in e.get("rtdose", []):
            rows.append({"study": study, "type": "RTDOSE_original",
                         "name": Path(d["source"]).stem, "out": d["out_original"],
                         "status": "ok", "detail": f"{d['dose_units']}"})
            rows.append({"study": study, "type": "RTDOSE_on_CT",
                         "name": Path(d["source"]).stem, "out": d["out_on_ct"],
                         "status": "ok",
                         "detail": f"max={d['resampled_min_max_mean'][1]:.4f}"})
        for p in e.get("rtplan", []):
            rows.append({"study": study, "type": "RTPLAN",
                         "name": p["rt_plan_label"], "out": p["out_path"],
                         "status": "ok", "detail": f"beams={p['n_beams']}"})
        for err in e.get("errors", []):
            rows.append({"study": study, "type": "ERROR", "name": err["type"],
                         "out": "", "status": "error", "detail": err["error"]})
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["study", "type", "name", "out", "status", "detail"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
