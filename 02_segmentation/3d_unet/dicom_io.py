# -*- coding: utf-8 -*-
"""
DICOM 读取 + 结构栅格化（绕开 GDCM，自实现轮廓->体素 mask）。

关键点（与前期数据核查结论一致）：
  * 中心 1 的文件是 Explicit VR 但 file_meta 声明 Implicit VR —— 必须用
    pydicom.dcmread(..., force=True) 直接读，不依赖 GDCM/SimpleITK/dcm2niix。
  * 轮廓用 skimage.draw.polygon 栅格化到 CT 体素网格；带洞的
    CLOSEDPLANAR_XOR 轮廓用 XOR 翻转实现布尔运算。
  * 质心一律是体素质心 C = (1/N)·Σxᵢ，N 为 mask 内体素数。
"""
import os

import numpy as np
import pydicom
from skimage.draw import polygon as skpoly


# 10 个结构的标准名（与 ROI命名频次_两中心.csv 一致）
ROI_NAMES = [
    "PTV", "CTV", "Bladder", "Rectum", "Bag_Bowel",
    "Spinal Cord", "Bone_Pelvic", "Femoral Head L", "Femoral Head R", "Body",
]


def _read_series(case_dir):
    """读一个病例目录，按 modality 归类。返回 (cts, rs_path, rp_path)。"""
    cts = []
    rs = None
    rp = None
    for f in os.listdir(case_dir):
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


def _roi_number(rs, name):
    for r in rs.StructureSetROISequence:
        if str(r.ROIName).strip().lower() == name.lower():
            return int(r.ROINumber)
    return None


def _roi_contours(rs, num):
    for rc in rs.ROIContourSequence:
        if int(rc.ReferencedROINumber) == num:
            return list(getattr(rc, "ContourSequence", []) or [])
    return []


def _ct_geometry(cts):
    """返回 (image_3d, origin_xyz, spacing_xyz, zs)。image 形状 (D,H,W)。"""
    zs = np.array([float(d.ImagePositionPatient[2]) for d in cts])
    order = np.argsort(zs)
    cts = [cts[i] for i in order]
    zs = zs[order]
    ps = [float(x) for x in cts[0].PixelSpacing]
    # 层间距：优先 SliceThickness，若逐层均匀则用相邻层差
    dzs = np.diff(zs)
    if np.all(np.abs(dzs - dzs[0]) < 1e-3):
        dz = float(dzs[0])
    else:
        dz = float(cts[0].SliceThickness)
    n = len(cts)
    rows, cols = int(cts[0].Rows), int(cts[0].Columns)
    img = np.zeros((n, rows, cols), dtype=np.float32)
    for i, d in enumerate(cts):
        img[i] = d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept)
    origin = np.array([float(cts[0].ImagePositionPatient[0]),
                       float(cts[0].ImagePositionPatient[1]), float(zs[0])])
    spacing = np.array([ps[0], ps[1], dz], dtype=np.float64)
    return img, origin, spacing, zs


def _rasterize(contours, cts, zs, spacing, origin):
    """把某结构的全部轮廓栅格化为 3D mask (D,H,W) 的 bool 数组。"""
    ps = spacing[:2]
    rows, cols = int(cts[0].Rows), int(cts[0].Columns)
    mask = np.zeros((len(cts), rows, cols), dtype=bool)
    for c in contours:
        pts = np.array(c.ContourData, dtype=float).reshape(-1, 3)
        if pts.shape[0] < 3:
            continue
        z = float(pts[0, 2])
        k = int(np.argmin(np.abs(zs - z)))
        if abs(zs[k] - z) > max(1.0, spacing[2] * 0.75):
            continue  # 轮廓 z 不在层平面上，跳过
        x0 = origin[0]
        y0 = origin[1]
        cc = (pts[:, 0] - x0) / ps[1]
        rr = (pts[:, 1] - y0) / ps[0]
        rr = np.clip(rr, 0, rows - 1)
        cc = np.clip(cc, 0, cols - 1)
        ri, ci = skpoly(rr, cc, (rows, cols))
        gtype = str(getattr(c, "ContourGeometricType", "")).upper()
        if gtype.startswith("CLOSEDPLANAR_XOR"):
            mask[k][ri, ci] = ~mask[k][ri, ci]
        else:
            mask[k][ri, ci] = True
    return mask


def load_case(case_dir, rois=None):
    """
    读单个病例，返回 dict：
      image   : (D,H,W) float32 CT
      labels  : dict{roi_name: (D,H,W) bool}
      spacing : [sy, sx, sz] 体素物理尺寸(mm)
      origin  : [x0, y0, z0]
      iso     : 计划等中心 (3,) 或 None（无 RTPLAN 时）
    """
    cts, rs_path, rp_path = _read_series(case_dir)
    if rs_path is None:
        raise RuntimeError("no RTSTRUCT in %s" % case_dir)
    img, origin, spacing, zs = _ct_geometry(cts)
    rs = pydicom.dcmread(rs_path, force=True)

    rois = rois or ROI_NAMES
    labels = {}
    for name in rois:
        num = _roi_number(rs, name)
        if num is None:
            continue
        contours = _roi_contours(rs, num)
        if not contours:
            continue
        labels[name] = _rasterize(contours, cts, zs, spacing, origin)

    iso = None
    if rp_path:
        rp = pydicom.dcmread(rp_path, stop_before_pixels=True, force=True)
        v = []
        for b in getattr(rp, "BeamSequence", []) or []:
            for cp in getattr(b, "ControlPointSequence", []) or []:
                if "IsocenterPosition" in cp:
                    v.append([float(x) for x in cp.IsocenterPosition])
        if not v and "IsocenterPosition" in rp:
            v.append([float(x) for x in rp.IsocenterPosition])
        if v:
            iso = np.asarray(v[0], dtype=np.float64)

    return {"image": img, "labels": labels, "spacing": spacing,
            "origin": origin, "iso": iso, "n_slices": len(cts)}


def read_isocenter(case_dir):
    """
    只读 RTPLAN 取计划等中心（不加载 CT/RTSTRUCT，速度快）。
    返回 (iso[3] 或 None, 来源说明)。等中心取自 BeamSequence→ControlPointSequence
    →IsocenterPosition (300A,011C)；本数据集顶层 (300A,012C) 不存在。
    """
    rp_path = None
    for f in os.listdir(case_dir):
        fp = os.path.join(case_dir, f)
        if not os.path.isfile(fp):
            continue
        try:
            ds = pydicom.dcmread(fp, stop_before_pixels=True, force=True,
                                 specific_tags=["Modality", "IsocenterPosition",
                                                "BeamSequence"])
        except Exception:
            continue
        if str(ds.get("Modality", "")) == "RTPLAN":
            rp_path = fp
            break
    if rp_path is None:
        return None, "no RTPLAN"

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


def centroid_from_mask(mask, spacing, origin):
    """体素质心（物理坐标 mm）。mask: (D,H,W) bool，索引顺序 (z,y,x)。

    spacing = [sy, sx, sz]（PixelSpacing[0]=行/y, PixelSpacing[1]=列/x, 层距=z）
    origin  = [x0, y0, z0]（ImagePositionPatient 首层 + 首层 z）
    物理坐标：x = x0 + (c+0.5)*sx ; y = y0 + (r+0.5)*sy ; z = z0 + (d+0.5)*sz
    """
    idx = np.argwhere(mask)          # (N,3) -> [d, r, c]
    if len(idx) == 0:
        return None
    sy, sx, sz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    x0, y0, z0 = float(origin[0]), float(origin[1]), float(origin[2])
    d, r, c = idx[:, 0].astype(np.float64), idx[:, 1].astype(np.float64), idx[:, 2].astype(np.float64)
    X = x0 + (c + 0.5) * sx
    Y = y0 + (r + 0.5) * sy
    Z = z0 + (d + 0.5) * sz
    return np.array([X.mean(), Y.mean(), Z.mean()], dtype=np.float64)
