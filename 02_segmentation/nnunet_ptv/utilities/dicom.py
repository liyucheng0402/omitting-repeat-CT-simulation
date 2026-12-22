# -*- coding: utf-8 -*-
"""DICOM 读取 + 结构栅格化（原 ``dicom_io.py`` 的 nnUNetv2 版归位）。

为什么不用 GDCM / dcm2niix / SimpleITK：
    中心 1 的文件是 Explicit VR，但 file_meta 里声明 Implicit VR，
    GDCM 系工具会直接抛错或读出空序列。``pydicom.dcmread(..., force=True)``
    能正常读，因此轮廓栅格化自己实现。

轮廓 → 体素：
    ``skimage.draw.polygon`` 逐层填充；``CLOSEDPLANAR_XOR`` 用 XOR 做布尔差（有洞的结构）。
"""
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pydicom
from skimage.draw import polygon as skpoly

# 10 个结构的标准名，顺序即 multi-hot 通道 1..10（PTV 必须第一）
ROI_NAMES = [
    "PTV", "CTV", "Bladder", "Rectum", "Bag_Bowel",
    "Spinal Cord", "Bone_Pelvic", "Femoral Head L", "Femoral Head R", "Body",
]


# --------------------------------------------------------------------------- 读
def read_series(case_dir: str) -> Tuple[List, Optional[str], Optional[str]]:
    """读一个病例目录，按 modality 归类，返回 (ct_datasets, rtstruct_path, rtplan_path)。"""
    cts, rs, rp = [], None, None
    for f in sorted(os.listdir(case_dir)):
        fp = os.path.join(case_dir, f)
        if not os.path.isfile(fp):
            continue
        try:
            ds = pydicom.dcmread(fp, force=True)
        except Exception:
            continue
        m = str(ds.get("Modality", ""))
        if m == "CT":
            cts.append(ds)
        elif m == "RTSTRUCT":
            rs = fp
        elif m == "RTPLAN":
            rp = fp
    if not cts:
        raise RuntimeError("no CT series found in %s" % case_dir)
    cts.sort(key=lambda d: float(d.ImagePositionPatient[2]))
    return cts, rs, rp


def ct_geometry(cts) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回 (image_3d (D,H,W) float32 HU, origin [x0,y0,z0], spacing [sy,sx,sz], zs)。"""
    zs = np.array([float(d.ImagePositionPatient[2]) for d in cts])
    order = np.argsort(zs)
    cts = [cts[i] for i in order]
    zs = zs[order]
    ps = [float(x) for x in cts[0].PixelSpacing]
    dzs = np.diff(zs)
    if len(dzs) and np.all(np.abs(dzs - dzs[0]) < 1e-3):
        dz = float(dzs[0])
    else:
        dz = float(cts[0].SliceThickness)
    rows, cols = int(cts[0].Rows), int(cts[0].Columns)
    img = np.zeros((len(cts), rows, cols), dtype=np.float32)
    for i, d in enumerate(cts):
        img[i] = d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept)
    origin = np.array([float(cts[0].ImagePositionPatient[0]),
                       float(cts[0].ImagePositionPatient[1]),
                       float(zs[0])])
    spacing = np.array([ps[0], ps[1], dz], dtype=np.float64)
    return img, origin, spacing, zs


def _roi_number(rs, name: str) -> Optional[int]:
    for r in getattr(rs, "StructureSetROISequence", []) or []:
        if str(r.ROIName).strip().lower() == name.lower():
            return int(r.ROINumber)
    return None


def _roi_contours(rs, num: int) -> list:
    for rc in getattr(rs, "ROIContourSequence", []) or []:
        if int(rc.ReferencedROINumber) == num:
            return list(getattr(rc, "ContourSequence", []) or [])
    return []


def rasterize(contours, rows: int, cols: int, n_slices: int, zs, spacing, origin) -> np.ndarray:
    """把某结构的全部轮廓栅格化为 (D,H,W) bool。"""
    ps = spacing[:2]
    mask = np.zeros((n_slices, rows, cols), dtype=bool)
    for c in contours:
        pts = np.array(c.ContourData, dtype=float).reshape(-1, 3)
        if pts.shape[0] < 3:
            continue
        z = float(pts[0, 2])
        k = int(np.argmin(np.abs(zs - z)))
        if abs(zs[k] - z) > max(1.0, spacing[2] * 0.75):
            continue                      # 轮廓不在层平面上
        cc = (pts[:, 0] - origin[0]) / ps[1]
        rr = (pts[:, 1] - origin[1]) / ps[0]
        rr = np.clip(rr, 0, rows - 1)
        cc = np.clip(cc, 0, cols - 1)
        ri, ci = skpoly(rr, cc, (rows, cols))
        gtype = str(getattr(c, "ContourGeometricType", "")).upper()
        if gtype.startswith("CLOSEDPLANAR_XOR"):
            mask[k][ri, ci] = ~mask[k][ri, ci]
        else:
            mask[k][ri, ci] = True
    return mask


def load_case(case_dir: str, rois: Optional[List[str]] = None) -> dict:
    """读单个病例。

    返回 dict：
        image    (D,H,W) float32 HU
        labels   {roi_name: (D,H,W) bool}
        spacing  [sy,sx,sz] mm
        origin   [x0,y0,z0]
        iso      计划等中心 (3,) 或 None
        n_slices / rows / cols
        rtstruct_path / rtplan_path
    """
    cts, rs_path, rp_path = read_series(case_dir)
    if rs_path is None:
        raise RuntimeError("no RTSTRUCT in %s" % case_dir)
    img, origin, spacing, zs = ct_geometry(cts)
    rs = pydicom.dcmread(rs_path, force=True)
    rows, cols = int(cts[0].Rows), int(cts[0].Columns)

    labels: Dict[str, np.ndarray] = {}
    for name in (rois or ROI_NAMES):
        num = _roi_number(rs, name)
        if num is None:
            continue
        contours = _roi_contours(rs, num)
        if not contours:
            continue
        labels[name] = rasterize(contours, rows, cols, len(cts), zs, spacing, origin)

    iso = None
    if rp_path:
        try:
            iso = read_isocenter_file(rp_path)[0]
        except Exception:
            iso = None

    return {"image": img, "labels": labels, "spacing": spacing, "origin": origin,
            "iso": iso, "n_slices": len(cts), "rows": rows, "cols": cols,
            "zs": zs, "rtstruct_path": rs_path, "rtplan_path": rp_path}


def read_isocenter_file(rp_path: str) -> Tuple[Optional[np.ndarray], str]:
    """从 RTPLAN 取等中心：(BeamSequence→ControlPoint→IsocenterPosition) 优先。"""
    rp = pydicom.dcmread(rp_path, stop_before_pixels=True, force=True)
    v = []
    for b in getattr(rp, "BeamSequence", []) or []:
        for cp in getattr(b, "ControlPointSequence", []) or []:
            if "IsocenterPosition" in cp:
                v.append([float(x) for x in cp.IsocenterPosition])
    if v:
        return np.asarray(v[0], dtype=np.float64), "ControlPointSequence"
    if "IsocenterPosition" in rp:
        return np.asarray([float(x) for x in rp.IsocenterPosition], dtype=np.float64), "top-level"
    return None, "no IsocenterPosition tag"


def read_isocenter(case_dir: str) -> Tuple[Optional[np.ndarray], str]:
    """只读 RTPLAN 取计划等中心（不加载 CT/RTSTRUCT，快）。"""
    for f in sorted(os.listdir(case_dir)):
        fp = os.path.join(case_dir, f)
        if not os.path.isfile(fp):
            continue
        try:
            ds = pydicom.dcmread(fp, stop_before_pixels=True, force=True,
                                 specific_tags=["Modality", "IsocenterPosition", "BeamSequence"])
        except Exception:
            continue
        if str(ds.get("Modality", "")) == "RTPLAN":
            return read_isocenter_file(fp)
    return None, "no RTPLAN"


def list_case_dirs(root: str) -> List[str]:
    """列出某中心目录下的病例（只看目录名，不读文件）。"""
    if not os.path.isdir(root):
        return []
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
