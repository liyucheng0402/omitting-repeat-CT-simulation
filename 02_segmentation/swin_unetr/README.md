# Swin UNETR —— 分割 + PTV 质心预测（对比模型）

这是「PTV 中心点预测研究」的**对比模型**实现，与 `code/`（朴素 3D U-Net）形成对照。

## 与 code/ 的关系

| 模块 | 说明 |
|---|---|
| `train.py` | Swin UNETR 专用（网络 + 续训 meta 校验字段换成 swin 相关）|
| `predict.py` | Swin UNETR 专用（load_model 用 SwinUNETR 重建；含 TTA + ckpt 元信息）|
| `config.py` | Swin UNETR 专用（patch_size 默认 128，新增 swin 超参，校验每维能被 32 整除）|
| `main.py` | 与原版相同（stage 入口）|
| 其余模块 | **直接复用 code/ 原版**（`dicom_io` / `preprocess` / `dataset_index` / `data_transforms` / `centroid` / `evaluate` / `common`），保证数据链路、坐标链、评估口径与原版完全一致 |

> 复用同一套 `preprocess` / `centroid` / `evaluate` 是**关键**：这样两个模型只在
> 「网络架构」上不同，数据、几何、质心计算、评估指标全部一致，对比才公平。

## 模型

MONAI `SwinUNETR`（Transformer + U-Net 混合，3D 医学分割 SOTA 之一）：

- 输入 1 通道 CT → 输出 11 通道（背景 + 10 结构），multi-label 逐结构 sigmoid
- 4 个 Swin stage：`depths=[2,2,2,2]`、`num_heads=[3,6,12,24]`、`window_size=7`、`feature_size=24`
- 与朴素 3D UNet（channels=[32,64,128,256]、2 ResBlock/层）对比维度：**CNN vs Transformer**

## 环境

与 `code/` 完全相同（torch + monai>=1.6）。无需额外依赖。

## 运行

```bash
# 0) 检查划分与数据（复用已预处理的 v2 数据集）
python main.py --config configs/run.yaml --stage index

# 1) 训练（C1 训练；数据已复用 3D_unet 的 v2 dataset，无需再 preprocess）
python main.py --config configs/run.yaml --stage train

# 2) 外部测试集推理（TTA 由 run.yaml 控制：tta_flips=4 + tta_mode=mirror + tta_axes=[0,1]）
python main.py --config configs/run.yaml --stage predict

# 3) PTV 质心误差（主指标 d_pred_gt）
python main.py --config configs/run.yaml --stage centroid

# 4) 外部测试集分割指标（Dice/HD95/ASD）—— 与 predict 同口径（同读 tta_flips）
python main.py --config configs/run.yaml --stage evaluate
```

TTA 的翻转枚举/逆翻转/概率平均在仓库根 `iso_tta.py`，与 `3D_unet`、`nnunetv2` 共用
同一份实现；`predict` 与 `evaluate` 都调它的 `predict_volume()`，不会各算一套。

### 关键配置差异（对比 3D_unet/run.yaml）

| 项 | 朴素 3D UNet | Swin UNETR |
|---|---|---|
| patch_size | [128,128,128] | [128,128,128]（需被 32 整除，96 亦可）|
| batch_size | 4 | 1（Swin 更吃显存）|
| 网络超参 | channels/strides/num_res_units | feature_size/depths/num_heads/window_size |

### 显存不足时

- `batch_size` 已固定为 1（Swin 比朴素 UNet 吃显存，128³ 下再大就 OOM）；
- 开 `use_checkpoint: true`（用时间换显存）；
- 保持 patch_size=128（Swin UNETR 下采样 5 次，需能被 2^5=32 整除；96 也可，但当前权重是 128³ 训练的，
  改 patch 需从头重训，`last_model.pt` 的兼容性校验会直接报错）。

## 输出

与 code/ 完全同构，产出在 `Swin_UNETR/configs/workdir/`：
`split.csv|json`、`checkpoints/best_model.pt|last_model.pt`、`metrics.csv`、
`predictions/*.npz`（含 ckpt 元信息与 TTA 结果）、`centroid_results.csv|summary.json`、
`test_metrics_per_case.csv|summary.json`。

## 对比时的注意

- 两个模型的 `d_pred_gt`（质心误差）务必用**同一套 centroid/evaluate** 跑出来再比，
  不要只比 Dice——质心误差才是本研究主指标。
- 建议记录每个模型的 `ckpt_epoch`（已自动写进 predictions npz 与 centroid_results.csv），
  确保"报告指标 ↔ 权重"对得上。
