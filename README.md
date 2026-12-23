# Upfront isocentre definition in cervical cancer radiotherapy using deep learning

Code accompanying the manuscript:

> **Upfront isocentre definition in cervical cancer radiotherapy using deep learning: a feasibility study of omitting repeat CT simulation**

The study evaluates whether the centroid of a deep-learning-segmented planning target volume (PTV) can serve as the planned isocentre from the outset in cervical cancer radiotherapy, using 220 planning CTs from two centres. Three segmentation models (3D U-Net, Swin UNETR and official nnU-Net) were compared; centroid error was analysed by axis, with a 3×3×3 mm isotropic grid control and a 0.977×0.977×3 mm in-plane refinement; a second centre served as external test; four physicians delineated the PTV in 25 cases to define inter-observer variability; and PTV D95/D98 were recomputed on the original dose grid after applying the centroid displacement.

## Repository layout

```
01_preprocessing/        DICOM → NIfTI conversion, batch centroid extraction, normalisation, isocentre-vs-centroid checks
02_segmentation/
    3d_unet/             3D U-Net training, inference and evaluation (PyTorch + MONAI)
    swin_unetr/          Swin UNETR training, inference and evaluation
    nnunet_ptv/          nnU-Net-style package for 10-structure segmentation and PTV centroid analysis
    official_nnunet/     Dataset building and evaluation scripts for official nnU-Net
03_dosimetry/            Dose-grid translation analysis (r1a_dose_translation.py) and TTA utilities
04_analysis/
    reanalysis/          Re-analysis scripts (model accuracy, observer variability, dosimetry, statistics)
    observer_study/      Case selection, blinded package construction and analysis for the observer study
    model_comparison/    Three-model comparison statistics
    experiment_scripts/  Scripts for resolution/slice-thickness experiments
```

The figure-generation scripts for Fig. 1–4 and Figs. S1–S2 are not included in this repository and are available from the corresponding author on reasonable request.

## Data availability

The de-identified DICOM data (CT, RTSTRUCT, RTPLAN, RTDOSE) from the two centres cannot be redistributed in this repository because they contain patient imaging. They are available from the corresponding author upon reasonable request. Aggregated results are reported in the article (Table 1) and in Additional file 1 (Supplementary Methods S1, Figs. S1–S2 and Table S1); the per-case metric tables, split files and derived statistics needed to reproduce every number in the manuscript are available from the corresponding author upon reasonable request.

The scripts were developed on Windows with Python 3.10–3.13 and GPU execution; paths such as `D:\LYC\Prediction_iso` appear in configuration files (`config.py`, `paths.py`, `reanalysis/data.py`) and must be adapted to the local environment.

## Environment

```bash
# 1) Install PyTorch matching the local CUDA version first, e.g.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
# 2) Then install the remaining dependencies
pip install -r requirements.txt
# 3) Verify that CUDA is visible (MONAI versions may replace the CUDA build of torch)
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

See `requirements.txt` for the full list and `02_segmentation/3d_unet/README.md`, `02_segmentation/swin_unetr/README.md`, `02_segmentation/nnunet_ptv/README.md` for model-specific notes.

## Typical workflow

1. Convert DICOM series to NIfTI and extract structure centroids (`01_preprocessing/01_dicom_rt_to_nifti.py`, `batch_convert_and_centroid.py`, `normalize_centroids.py`).
2. Build the dataset index and splits (`gen_ids.py`, `dataset_index.py`), then train/evaluate the three models (`3d_unet/`, `swin_unetr/`, `nnunet_ptv/`, `official_nnunet/`).
3. Run the observer study (`04_analysis/observer_study/`) and the dose-grid translation analysis (`03_dosimetry/r1a_dose_translation.py`).
4. Recompute all statistics and figures (`04_analysis/reanalysis/`, `05_figures/`).

## Licence

This repository is licensed under the MIT License (see [LICENSE](LICENSE)).

