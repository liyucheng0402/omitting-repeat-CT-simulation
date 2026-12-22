# nnunetv2 — 宫颈癌 10 结构分割（nnUNetv2 风格重写）

把 `../code` 下的原始实现（12 个平铺脚本，2508 行）重写为 **nnUNetv2 的项目结构、命名规范与接口约定**，
**推理数值与旧实现逐值一致**（详见文末"数值一致性"）。

| 项目 | 旧实现 | 新实现 |
|---|---|---|
| 入口 | `main.py preprocess/predict/evaluate` | `python -m nnunetv2_ptv.run.nnunetv2_*`（6 个独立 CLI） |
| 数据布局 | `workdir/dataset/*_img.npy` | `nnUNet_raw/Dataset101_CervixPTV/{imagesTr,labelsTr,imagesTs}` |
| 配置 | `configs/run.yaml` 单文件 | `dataset.json` + `nnUNetPlans.json` + `splits_final.json` |
| 路径 | 写死在 yaml | 环境变量 `nnUNet_raw / nnUNet_preprocessed / nnUNet_results` |
| 权重 | `checkpoints/best_model.pt` | `nnUNet_results/.../fold_0/checkpoint_best.pth` |
| 代码量 | 2508 行 | 4403 行（含 docstring 与类型注解） |

**没有依赖官方 `nnunetv2` PyPI 包**，是一个同名风格的独立包 `nnunetv2_ptv`。原因见
[docs/MIGRATION.md](docs/MIGRATION.md) 第 0 节——装官方包会强升 `torch` 到 2.15 并引入 `blosc2`/`batchgeneratorsv2`，
直接破坏本机 `torch 2.9.1+cu128` 环境。

---

## 1. 目录

```
nnunetv2/
├─ env.bat                    三个环境变量（Windows 下先跑一次）
├─ requirements.txt
├─ pyproject.toml             console_scripts（可选安装）
├─ README.md
├─ docs/MIGRATION.md          逐文件映射 + 改造要点 + 依赖变更
├─ nnunetv2_ptv/              包头（= 官方 nnunetv2/ 的角色）
│  ├─ configuration.py        目录常量、默认 patch/batch/spacing、PREPROCESS_VERSION
│  ├─ paths.py                数据集名 ↔ 目录
│  ├─ dataset/                dataset.json 读写、NNUNetDataset（npz/npy 读取）
│  ├─ experiment_planning/    fingerprint、plans 生成、splits、ConfigurationManager
│  ├─ preprocessing/          重采样、归一化、DefaultPreprocessor、DICOM→NIfTI
│  ├─ network_architecture/   MONAIUNet + get_network_from_plans
│  ├─ training/               nnUNetTrainer 及其变体、dataloader、增强
│  ├─ inference/              nnUNetPredictor、滑窗、TTA、导出
│  ├─ evaluation/             质心误差、Dice/HD95/ASD
│  ├─ run/                    ★ 6 个命令行入口
│  └─ utilities/              几何、DICOM、日志、JSON、CLI 辅助
├─ tests/
│  ├─ test_prediction_equivalence.py   等价性回归（基准=旧代码现算）
│  └─ compare_with_legacy.py           与历史 npz 批量比对（PASS/NEAR/FAIL 三档）
├─ logs/                      本次全流程跑通的日志（转换/预处理/推理/训练）
├─ nnUNet_raw/                Dataset101_CervixPTV（135 训练 + 85 测试）、Dataset199_Probe（2 例探针）
├─ nnUNet_preprocessed/
└─ nnUNet_results/
```

`nnUNet_raw / nnUNet_preprocessed / nnUNet_results` 未设环境变量时回退到本目录下的同名子目录，所以**开箱即用**。

## 2. 环境

```bash
# 本机用这个解释器（torch 2.9.1+cu128 / monai 1.6.1 / numpy 1.26.4 / scipy 1.13.1）
D:\miniforge3\envs\pytorch\python.exe
```

依赖与旧实现相同，**只新增 `nibabel`**（NIfTI 读写），见 `requirements.txt`。

## 3. 六步流水线

所有命令都在本目录下执行。

```bash
# ① DICOM → nnUNet_raw（复用旧 run.yaml 里的中心路径与测试中心）
python -m nnunetv2_ptv.run.nnunetv2_convert_raw -d 101 --dataset-name CervixPTV \
    --from-legacy-config ..\3D_unet\configs\run.yaml --num-processes 4

# ② fingerprint → splits → plans → 预处理（沿用旧划分以保证可复现）
python -m nnunetv2_ptv.run.nnunetv2_plan_and_preprocess -d 101 \
    --splits-from ..\3D_unet\configs\workdir\split.json

# ③ 训练
python -m nnunetv2_ptv.run.nnunetv2_train -d 101 -c 3d_fullres -f 0 -tr nnUNetTrainer_PTV

# ④ 推理（imagesTs 或任意病例目录）
#    论文口径：三模型统一开 D/H 4 路 TTA（与 3D_unet / Swin_UNETR 的
#    tta_flips=4 + tta_mode=mirror + tta_axes=[0,1] 逐项同序）
python -m nnunetv2_ptv.run.nnunetv2_predict -d 101 -i nnUNet_raw/Dataset101_CervixPTV/imagesTs \
    -tr nnUNetTrainer_PTV --tta

# ⑤ PTV 质心误差（主指标 d_pred_gt）
python -m nnunetv2_ptv.run.nnunetv2_centroid -d 101 -tr nnUNetTrainer_PTV

# ⑥ 分割指标 Dice / HD95 / ASD
python -m nnunetv2_ptv.run.nnunetv2_evaluate -d 101 -tr nnUNetTrainer_PTV
```

**TTA 口径（2026-11-13 起统一）**：翻转枚举与概率平均已抽到仓库根 `iso_tta.py`，
与 `3D_unet` / `Swin_UNETR` 是**同一份实现**，三模型并列比较不再有口径分叉。

| 用法 | 翻转数 | 说明 |
|---|---|---|
| `--tta` | 4 | **默认**。恒等 + D + H + D&H，与另两套 `tta_mode=mirror / tta_axes=[0,1]` 逐项同序 |
| `--tta --mirroring-axes 0 1 2` | 8 | 再加 W 轴四个组合。**仅作敏感性分析**：W 镜像会左右互换，实测股骨头 Dice 0.63→0.06、10-ROI 平均 0.710→0.595 |
| `--tta-flips N` | N | 旧 `predict.py` 的顺序取前 N；`N=4` 是「恒等+三单轴（含 W）」，**不等于**上面的 4 路 |
| 不加 | 0 | 纯滑窗，用于复现历史数值 |

`tta_flips=4` 与 `mirroring_axes=[0,1]` **不是同一组翻转**（前者含 W），不要互相替代，见 MIGRATION 第 2.7 条。
翻转枚举与概率平均在仓库根 `iso_tta.py`，与 `3D_unet` / `Swin_UNETR` 是同一份实现。

## 4. 训练器

在 `training/nnUNetTrainer/` 下加一个类即可，`-tr` 按类名查找（`recursive_find_python_class`，与官方一致）。

| 类名 | 说明 |
|---|---|
| `nnUNetTrainer_PTV` | 正式训练（1000 epoch、每例 2 patch、val_every 10、AdamW lr 1e-4） |
| `nnUNetTrainer_PTV_Smoke` | 2 epoch，跑通链路用 |

## 5. 与官方 nnUNetv2 的差异（重要）

这个包**结构像** nnUNetv2，但下面这些地方**刻意不同**，因为它们是为了保住旧数值：

1. **多标签而非 argmax**。CTV 几乎完全包含在 PTV 内、Body 覆盖全身，argmax 会把 CTV 全部判给 PTV。
   因此逐结构独立 `sigmoid` + `DiceCELoss(sigmoid=True)`，通道 0 为背景。
2. **归一化是 HU 窗 [-1000,1000] → [0,1]**，不是 Z-Score。`plans.json` 里写的是
   `normalization_schemes: ["HUWindow"]`，自实现的 `HUWindowNormalization`。
3. **重采样用 `scipy.ndimage.zoom`**（数据 order=1、标签 order=0），不是 `torch.nn.functional.interpolate`。
   几何口径 `PREPROCESS_VERSION=2`。
4. **滑窗 overlap=0.25、mode=constant、不用 gaussian**（MONAI `sliding_window_inference` 默认值，
   也是旧 `predict.py` 实际口径）。nnUNet 常用 0.5 + gaussian，但那会改边界像素、进而动质心。
5. **不做 plans 自动规划**。patch 128³ / batch 4 / spacing 3 mm 是权重训练时的配置，写死为默认；
   `--auto` 才按显存预算估算。
6. **patch 采样在 Dataset 内部做**（等价于旧 `RandCropByPosNegLabeld(pos=1, neg=1, num_samples=2)`：
   50% 从前景体素取中心、50% 全图随机），不是 nnUNet 的 `DataLoader`+`batchgenerators` 那套
   （后者为省内存只把 patch 拷出来，我们的数据量小，整卷常驻更简单）。
7. **校验用整卷滑窗**（旧口径），不是 nnUNet 的"按 patch 验证"。
8. **额外保留 `labelsTs/`**。nnUNet 约定 `imagesTs` 不带标注，但本研究的主指标 `d_pred_gt` 和测试集
   Dice 都要 GT，所以外部测试中心的标注另存 `labelsTs/`（由 `--test-labels` 控制，默认开）。
   `predict` 会自动找 `labelsTr/` 或 `labelsTs/` 下的同名标注并写进预处理 npz，下游才算得出 GT。
   这两处都不影响训练：`splits_final.json` 只从 `imagesTr` 来。

## 6. 数值一致性

**基准取"旧代码现算"，不取历史 npz**。旧 `3D_unet/configs/workdir/predictions/*.npz` 是 2026-11-06 在 GPU 上
跑的，与今天用 CPU 重跑同一份旧代码本身就差 1.3e-03（cuDNN 与 oneDNN 的 float32 累加顺序不同），
所以拿它当基准会把浮点差异误当成回归。

| 检查项 | 方法 | 结果 |
|---|---|---|
| DICOM → NIfTI → 回读 | 图像 `max abs diff`、spacing/origin、10 个结构体素数 | `0.0` / 完全一致 |
| 预处理 | 与旧 `*_img.npy` / `*_lbl.npy` 逐体素比 | `img max diff = 0.0`；`label mismatch = 0 / 68,411,717`（ZJGYN_0001）、`0 / 59,511,672`（GYN_0001） |
| 推理（非 TTA） | 旧 `best_model.pt`，**旧代码现算** vs 新 `nnUNetPredictor` | `0.000e+00`（同进程比对）/ `8.34e-07`（跨进程）—— 都是 float32 末位抖动；PTV 体素 39856 vs 39856 |
| 推理（旧 `tta_flips=4`） | 4 种翻转取均值 | `0.000e+00`（prob 与 vote 图均一致） |
| 推理（`mirroring_axes=[0,1]`） | nnUNet 语义 4 种翻转 | `0.000e+00` |
| 质心主指标（当时 89 例，旧数据集） | 新流程 vs 旧 `centroid_summary.json` | **逐项相同**：中位 4.73、IQR [3.15, 7.42]、均值 6.75±6.27、P90 14.31、≤3/5/10 mm 22.5/53.9/84.3% |
| GT PTV 体素（原始网格） | 逐例比 | 完全相同（如 237989 / 556157 / 409858） |
| 旧 npz（GPU 历史产物） | 与"旧代码现算"比 | `1.3e-03` —— 旧 npz 与旧代码自己就不逐值一致，属历史产物差异 |
| 旧 Dice 汇总 | 与本次比 | 旧表 `test_metrics_summary.json` 是 **2026-10-31** 产的，早于 `best_model.pt`（11-06 15:06），不是同一版权重，不可比；当时 89 例 PTV Dice 0.8047 |

**当前结果**（数据集清洗后 C2 固定 85 例，`checkpoint_best.pth`，epoch 840）：
PTV Dice **0.8020±0.0422**（HD95 17.14 mm）、CTV 0.7398、Body 0.9854，10 结构平均 **0.8328**；
质心主指标中位 **4.92 mm**、IQR [3.25, 8.45]、P90 10.38、≤3/5/10 mm 为 22.4/50.6/88.2%。

更早的 89 例版本（2026-10-31 权重）为 PTV 0.8047±0.0419 / CTV 0.7342 / Body 0.9876
——**标准差几乎一致（0.0419 vs 0.0422）说明数据与评价口径未变**，差异来自权重与例数。
该版记录里的“总体平均 0.7372”按当时的聚合方式统计，与现在的 10 结构平均 0.8328 不可直接比较。

回归测试：

```bash
python tests\test_prediction_equivalence.py     # 新旧代码逐值比对（基准=旧代码现算）
python tests\compare_with_legacy.py             # 与历史 npz 批量比对（判 NEAR 属正常）
```

## 7. 常见坑（都已在代码里处理，改代码时别退回去）

- **MONAI `SpatialPadd` 是居中补齐**，还原必须按 `diff//2` 裁，不能从下标 0 裁，否则整体偏移。
- **轴序是 `(C, D, H, W)`**。翻转 H 是轴 1、W 是轴 2；`np.rot90` 必须作用在 `(1,2)` 上
  （MONAI `RandRotate90d` 的 `spatial_axes=(0,1)` 指的是"去掉通道维之后的第 0/1 个"）。
- **`tta_flips=4` 与 `mirroring_axes=[0,1]` 不是同一组翻转**，不要互相替代。
- **权重里同时写了新旧两套键**（`network_weights`/`current_epoch`/`logging` + `state_dict`/`epoch`/`dice`），
  所以旧 `best_model.pt` 能直接挂、新 `checkpoint_best.pth` 也能被旧脚本读。
- 网络张量名保持 MONAI `UNet` 原样（`model.0.conv.unit0.conv.weight`），`MONAIUNet` 只是**继承**改参数名，
  没有重写 `forward`，否则 state_dict 键名一对不上就白训了。

## 8. 已知未迁移项

- `gen_ids.py`（生成病例 ID 清单）——功能并入 `nnunetv2_convert_raw`。
- `dataset_index.py` 的 `audit_report.json` 审计报告——未迁移，需要时直接读旧实现产物。
- 旧的 `main.py` 总控入口——由 6 个独立 CLI + `README` 流水线替代。
