# -*- coding: utf-8 -*-
"""DICOM → ``nnUNet_raw`` 数据集转换。

产出结构与 nnUNetv2 完全一致：

    nnUNet_raw/Dataset101_CervixPTV/
        dataset.json
        imagesTr/ZJGYN_0001_0000.nii.gz     CT，float32，HU
        labelsTr/ZJGYN_0001.nii.gz          标签
        imagesTs/GYN_0001_0000.nii.gz       外部测试中心（无标签）

**唯一的扩展：labelsTr 是 4D multi-hot**（shape = X,Y,Z,K）。
原因：真实数据里结构是重叠的（CTV 几乎完全包含在 PTV 内、Body 覆盖全身），
nnUNetv2 默认的互斥 label map 塞不下，只能二选一（argmax 会把 CTV 全判给 PTV，
Dice 恒为 0）。``--label-encoding argmax`` 可切回 nnUNet 原生单标签，用于试跑官方流程。

NIfTI 仿射约定（保证往返零误差）：
    数组 (X,Y,Z) = 原 (D,H,W) 的 transpose(2,1,0)，
    affine = [[-sx,0,0,-x0],[0,-sy,0,-y0],[0,0,sz,z0],[0,0,0,1]]
    即 x_RAS = -(x0 + i*sx)，与 DICOM 的 LPS 原点/间距一一对应。
"""
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..configuration import DEFAULT_DATASET_ID, DEFAULT_DATASET_NAME, dataset_folder_name
from ..dataset.dataset_json import build_dataset_json, save_dataset_json
from ..utilities import dicom as dicom_utils
from ..utilities.logging_utils import log


def case_id_of_image_path(path: str, file_ending: str = ".nii.gz") -> str:
    """``imagesTs/GYN_0001_0000.nii.gz`` → ``GYN_0001``。"""
    stem = os.path.basename(path)
    if stem.endswith(file_ending):
        stem = stem[: -len(file_ending)]
    if stem.endswith("_0000"):
        stem = stem[:-5]
    return stem


def build_affine(spacing, origin) -> np.ndarray:
    sy, sx, sz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    x0, y0, z0 = float(origin[0]), float(origin[1]), float(origin[2])
    return np.array([[-sx, 0.0, 0.0, -x0],
                     [0.0, -sy, 0.0, -y0],
                     [0.0, 0.0, sz, z0],
                     [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)


def save_nifti(array_xyz: np.ndarray, affine: np.ndarray, path: str, dtype=None):
    import nibabel as nib
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arr = np.asarray(array_xyz)
    if dtype is not None:
        arr = arr.astype(dtype)
    img = nib.Nifti1Image(arr, affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    img.header.set_data_dtype(arr.dtype)
    nib.save(img, path)
    return path


def convert_one_case(case_dir: str, case_id: str, out_dir: str, rois: Sequence[str],
                     image_folder: str = "imagesTr", label_folder: Optional[str] = None,
                     label_encoding: str = "multi_hot", dataset_name: str = "") -> dict:
    """转换单个病例，返回 dataset.json 里的一条 images 记录。

    ``image_folder`` / ``label_folder`` 分开传：训练病例是
    ``("imagesTr", "labelsTr")``，外部测试病例是 ``("imagesTs", None)``——但本研究要在
    测试中心算 d_pred_gt / Dice，标注必须留着，所以允许 ``("imagesTs", "labelsTs")``。
    nnUNet 原生的 imagesTs 不带标注，这一步是有意的偏差，只为让指标可算，
    不影响训练（splits 只从 imagesTr 来）。
    """
    case = dicom_utils.load_case(case_dir, rois=list(rois))
    img_dhw = np.asarray(case["image"], dtype=np.float32)          # (D,H,W) HU
    affine = build_affine(case["spacing"], case["origin"])

    img_path = os.path.join(image_folder, case_id + "_0000.nii.gz")
    save_nifti(np.transpose(img_dhw, (2, 1, 0)), affine, os.path.join(out_dir, img_path),
               dtype=np.float32)

    entry = {"image": img_path}
    meta = {"center": None, "iso": case["iso"].tolist() if case["iso"] is not None else None}
    if label_folder:
        k = len(rois) + 1
        multi = np.zeros((k,) + img_dhw.shape, dtype=np.uint8)
        present = {}
        for i, name in enumerate(rois, start=1):
            m = case["labels"].get(name)
            if m is None or int(m.sum()) == 0:
                continue
            multi[i] = m.astype(np.uint8)
            present[name] = int(m.sum())
        fg = multi[1:].sum(axis=0) > 0
        multi[0] = (~fg).astype(np.uint8)

        lbl_rel = os.path.join(label_folder, case_id + ".nii.gz")
        if label_encoding == "argmax":
            seg_xyz = np.transpose(np.argmax(multi, axis=0), (2, 1, 0)).astype(np.uint8)
        else:
            seg_xyz = np.transpose(multi, (3, 2, 1, 0))            # (K,D,H,W) -> (X,Y,Z,K)
        save_nifti(seg_xyz, affine, os.path.join(out_dir, lbl_rel), dtype=np.uint8)
        entry["label"] = lbl_rel
        meta["ptv_present"] = present.get("PTV", 0) > 0
        meta["voxel_count"] = present
        meta["fg_voxel"] = int(fg.sum())

    entry.update({k: v for k, v in meta.items() if v is not None})
    return entry


def convert_dataset(centers: List[Tuple[str, str]], test_center: str,
                    dataset_id: int = DEFAULT_DATASET_ID,
                    dataset_name: str = DEFAULT_DATASET_NAME,
                    rois: Optional[Sequence[str]] = None,
                    label_encoding: str = "multi_hot",
                    overwrite: bool = False,
                    only_cases: Optional[Sequence[str]] = None,
                    num_processes: int = 1,
                    test_labels: bool = False) -> str:
    """把多个中心目录转成一份 nnUNet_raw 数据集；``test_center`` 进 imagesTs。

    ``test_labels=True`` 时外部测试中心的标注写进 ``labelsTs/``（见 convert_one_case 说明）。
    """
    import concurrent.futures as cf
    from .. import configuration
    rois = list(rois or dicom_utils.ROI_NAMES)
    fe = ".nii.gz"
    name = dataset_folder_name(dataset_id, dataset_name)
    out_dir = os.path.join(configuration.nnUNet_raw, name)
    for sub in ("imagesTr", "labelsTr", "imagesTs"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    if test_labels:
        os.makedirs(os.path.join(out_dir, "labelsTs"), exist_ok=True)

    jobs = []
    for center_name, center_dir in centers:
        if not os.path.isdir(center_dir):
            log.warning("跳过不存在的中心目录：%s (%s)", center_name, center_dir)
            continue
        is_test = (center_name == test_center)
        has_label = (not is_test) or bool(test_labels)
        for cid in dicom_utils.list_case_dirs(center_dir):
            if only_cases and cid not in set(only_cases):
                continue
            dst_img = os.path.join(out_dir, "imagesTs" if is_test else "imagesTr",
                                   cid + "_0000" + fe)
            dst_lbl = os.path.join(out_dir, "labelsTs" if is_test else "labelsTr",
                                   cid + fe)
            done = os.path.isfile(dst_img) and (os.path.isfile(dst_lbl) or not has_label)
            if done and not overwrite:
                log.info("%s 已存在，跳过", cid)
                continue
            jobs.append((cid, center_name, os.path.join(center_dir, cid), is_test))

    def _one(job):
        cid, center_name, case_dir, is_test = job
        try:
            e = convert_one_case(case_dir, cid, out_dir, rois,
                                 image_folder=("imagesTs" if is_test else "imagesTr"),
                                 label_folder=(("labelsTs" if test_labels else None)
                                               if is_test else "labelsTr"),
                                 label_encoding=label_encoding, dataset_name=name)
        except Exception as ex:
            return None, "%s 转换失败：%s: %s" % (cid, type(ex).__name__, ex)
        e["center"] = center_name
        return (e, is_test), None

    records, ts_records, failures = [], [], []
    if jobs:
        with cf.ThreadPoolExecutor(max_workers=max(1, int(num_processes))) as ex:
            futs = [ex.submit(_one, j) for j in jobs]
            for i, fu in enumerate(cf.as_completed(futs), 1):
                (payload, err) = fu.result()
                if err:
                    failures.append(err)
                    log.error("[%d/%d] %s", i, len(jobs), err)
                    continue
                (e, is_test) = payload
                (ts_records if is_test else records).append(e)
                log.info("[%d/%d] %s -> %s", i, len(jobs), e["image"].split(os.sep)[0] + "/" +
                         case_id_of_image_path(e["image"], fe),
                         ("imagesTs" + ("+labelsTs" if e.get("label") else "（无标注）"))
                         if is_test else "imagesTr")

    # 若本次只转了一部分，保留 dataset.json 里原有的其它条目
    ds_path = os.path.join(out_dir, "dataset.json")
    if only_cases and os.path.isfile(ds_path):
        from ..dataset.dataset_json import load_dataset_json
        old = load_dataset_json(ds_path)
        have = {case_id_of_image_path(e["image"], fe) for e in records + ts_records}
        for e in old.get("images", []):
            cid = case_id_of_image_path(e["image"], fe)
            if cid in have:
                continue
            is_ts = str(e["image"]).replace("\\", "/").startswith("imagesTs")
            # 训练/测试按**路径**分，不按"有没有标注"分——测试病例也可能带 labelsTs
            if is_ts:
                lbl_rel = os.path.join("labelsTs", cid + fe)
                if os.path.isfile(os.path.join(out_dir, lbl_rel)):
                    e["label"] = lbl_rel            # 补回首轮漏写/后补的标注
                ts_records.append(e)
            else:
                records.append(e)
        records.sort(key=lambda e: case_id_of_image_path(e["image"], fe))
        ts_records.sort(key=lambda e: case_id_of_image_path(e["image"], fe))

    labels = {"background": 0}
    for i, r in enumerate(rois, start=1):
        labels[r] = i
    ds = build_dataset_json(
        channel_names={"0": "CT"},
        labels=labels,
        num_training=len(records),
        file_ending=fe,
        description="宫颈癌放疗靶区/OAR 分割 + PTV 质心预测（multi-hot 多标签）",
        reference="prediction_iso",
        multi_label=(label_encoding != "argmax"),
        label_encoding=label_encoding,
        external_test={"center": test_center,
                       "cases": [case_id_of_image_path(e["image"], fe) for e in ts_records]},
        images=records + ts_records,
    )
    ds["numTraining"] = len(records)
    save_dataset_json(ds, ds_path)
    log.info("转换完成：imagesTr %d 例，imagesTs %d 例，失败 %d 例 -> %s",
             len(records), len(ts_records), len(failures), out_dir)
    if failures:
        raise RuntimeError("有 %d 例转换失败：\n  %s" % (len(failures), "\n  ".join(failures[:10])))
    return out_dir
