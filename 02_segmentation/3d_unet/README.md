# 靶区/危及器官分割 + PTV 质心预测 —— 运行说明

「中心 1（C1）训练 → 中心 2（C2）外部测试」的完整流程：MONAI 3D UNet 分割
10 个结构（PTV + 9 个 OAR），再由**预测 PTV mask 的体素质心**与**医师勾画 PTV 的质心**
比较，输出主指标 `d_pred_gt`（mm）；与计划等中心的距离（旧 d2 口径）作为辅助对照。

> **2026-10-31 修订（重要）**
> 1. **几何修复**：`preprocess._resample` 的轴序错误已修正（z 与 x 的缩放比例被弄反），
>    数据集版本升到 **v2**。v1 数据集的 z/x 物理比例失真，任何 mm 距离都不可信，
>    必须重新 `--stage preprocess`（`centroid.py` 会直接拦截 v1 数据）。
> 2. **padding 对齐修复**：MONAI `SpatialPadd` 是**居中补齐**（前置 = diff//2），
>    旧代码按“从下标 0 裁”处理，只要某维小于 `patch_size` 就会整体偏移
>    `(diff//2)×spacing` mm。现已统一走 `data_transforms.unpad_to()`。
> 3. **指标口径**：主指标改为 `d_pred_gt = ||C_pred − C_GT||`（真实 PTV 中心 vs 预测 PTV 中心），
>    不再以计划等中心为主指标。
> 4. **断点续训**：完整实现（模型/优化器/epoch/历史最优/随机数状态/兼容性校验）。
> 5. 历史修订：修复 `num_samples=0`（清单为空）、补数据校验与训练前检查、
>    改为 multi-label 标签口径（原因见第七节）、新增独立外部测试脚本。

---

## 一、目录结构

```
code/
├── main.py               # 主入口：index/preprocess/train/predict/centroid/evaluate/all
├── config.py             # 配置加载 + 默认值补齐 + 校验 + 设备解析
├── common.py             # 日志（stdout + workdir/run.log）
├── dataset_index.py      # 病例索引、数据校验、train/val/test 划分（核心）
├── data_transforms.py    # 模块级变换 + padding 居中还原（unpad_to）
├── dicom_io.py           # DICOM 读取 + 轮廓栅格化 + 质心 + 等中心（绕开 GDCM）
├── preprocess.py         # DICOM -> 统一 npy/npz（含几何版本 v2）
├── train.py              # 训练（训练前检查、逐 ROI Dice、best/last、断点续训）
├── predict.py            # C2 推理
├── centroid.py           # 主指标 d_pred_gt（真实中心 vs 预测中心）
├── evaluate.py           # C2 独立评估（Dice/HD95/ASD），不参与模型选择
├── gen_ids.py            # （旧）手工生成清单，新流程已不需要
├── configs/
│   ├── run.yaml              # 正式配置
│   ├── local_cpu_verify.yaml # 本机跑通性验证（非正式实验参数）
│   ├── workdir/              # 正式产物
│   └── workdir_verify/       # 验证产物
├── _backup_20261029/     # 2026-10-29 修改前的原始代码备份
├── _backup_*             # 每次改动前的自动备份（含日期时间）
├── requirements.txt
└── README.md
```

---

## 二、环境准备（在服务器上）

**安装顺序很关键**：先装 CUDA 版 PyTorch，再装 MONAI。
`monai>=1.6` 要求 `torch>=2.8`，pip 会把你装好的 CUDA torch 换成 CPU 版
（本机就踩过这个坑）。因此 requirements 里固定 `monai==1.3.1`。

```bash
conda create -n iso python=3.10 -y && conda activate iso

# 1) PyTorch（示例 CUDA 11.8，按服务器实际 CUDA 改）
pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu118

# 2) 其余依赖
pip install -r requirements.txt

# 3) 必须回查设备（若为 False 说明装成了 CPU 版，不要继续训练）
python -c "import torch, monai; print(torch.__version__, torch.cuda.is_available(), monai.__version__)"
```

---

## 三、数据与划分

原始 DICOM 按中心分目录（保持结构不变）：

```
<prediction_iso>/data_dcm/
├── center1_anony10ROI/   # C1，135 例（ZJGYN_0001–0135）
└── center2_anony_10ROI/  # C2，85 例（GYN_0001–0092，缺 0002/0008/0009/0021/0045/0046/0055）
```

中心归属由 `configs/run.yaml` 的 **`center_prefix` 显式映射**决定，不靠文件名猜：

```yaml
center_prefix:
  "ZJGYN_": "C1"
  "GYN_": "C2"
train_center: "C1"      # 训练/验证只能来自 C1
test_center:  "C2"      # C2 只做外部测试
val_ratio: 0.15         # C1 内部按病例级、固定种子划 15% 做验证
split_seed: 42
```

划分逻辑（`dataset_index.py`）：
1. 扫描 `dataset_dir/*_img.npy`，逐一配对 `*_lbl.npy`；
2. 校验：文件存在可读、image 3D、label 4D、空间维一致、通道数 = 1 + len(roi_names)、
   标签二值、前景非空、PTV 非空（可关）、`.npz` 存在；
3. 不合格的病例**剔除并写明原因**（不静默跳过），明细落盘 `workdir/data_index.json`；
4. C1 → train/val（`random.Random(split_seed)`，保证两边都非空）；C2 → test；
5. 断言三者两两无交叉，并落盘 `workdir/split.csv` 与 `split.json` 供论文复现。

也可以在 yaml 里用 `train_ids / val_ids / test_ids` **显式指定**，此时会强制校验
「train/val 只能是 C1、test 只能是 C2、三者不交叉」，写错直接报错。

---

## 四、运行

```bash
# 0) 只做索引与划分检查，不训练（推荐先跑，确认例数）
python main.py --config configs/run.yaml --stage index

# 1) 预处理（已有 dataset 可跳过）
python main.py --config configs/run.yaml --stage preprocess

# 2) 训练（内含训练前数据检查）
python main.py --config configs/run.yaml --stage train

# 3) 外部测试集推理
python main.py --config configs/run.yaml --stage predict

# 4) PTV 质心 d2
python main.py --config configs/run.yaml --stage centroid

# 5) 外部测试集分割指标（Dice/HD95/ASD）
python main.py --config configs/run.yaml --stage evaluate
```

`--stage index` 的典型输出：

```
有效病例: 220  无效/剔除: 0
中心 C1: 135 例 ; 中心 C2: 85 例
train=115 val=20 test=85
```

> 早期版本 C2 有 91 例、剔除 `GYN_0008`/`GYN_0009` 两例标注全空后为 89 例；
> 2026-11 数据清洗后 C2 固定为 85 例，`data_index.json` 中 `invalid` 为空。

---

## 五、产出文件（都在 `workdir/`）

| 文件 | 内容 |
|---|---|
| `data_index.json` | 全部病例的校验结果与剔除原因（含形状、PTV 体素数） |
| `split.csv` / `split.json` | train/val/test 划分（含中心、形状、PTV 体素数） |
| `checkpoints/best_model.pt` | 验证集 Dice 最优权重（外部测试用它），完整训练状态格式 |
| `checkpoints/last_model.pt` | **每个 epoch** 更新一次的完整训练状态（断点续训用） |
| `metrics.csv` | 每个验证点的 train_loss / val_loss / 各 ROI Dice |
| `predictions/*.npz` | 每例 prob(C,D,H,W)、pred、ptv 二值 mask；另含 **ckpt 元信息**（ckpt_epoch / ckpt_val_dice / ckpt_best_dice / preprocess_version）与 TTA 开关（tta_flips）；TTA 开启时额外存 prob_tta_mean 与 ptv_vote_fraction |
| `centroid_results.csv` / `centroid_summary.json` | 每例 `d_pred_gt`、err_x/y/z、C_pred、C_GT、tta_confidence、ckpt_epoch；汇总中位数/IQR/P90/≤3·5·10 mm 比例；`plan_reference` 段落放 d_pred_plan / d_gt_plan |
| `test_metrics_per_case.csv` / `test_metrics_summary.json` | 外部测试集逐例逐结构 Dice/HD95/ASD 与汇总 |
| `run.log` | 完整运行日志 |

`centroid_summary.json` 结构（主指标）：

```json
{
  "metric": {"name": "d_pred_gt", "definition": "||C_pred - C_GT||_2 ...", "unit": "mm"},
  "d_pred_gt_median": 4.79, "d_pred_gt_iqr": [2.86, 6.94], "d_pred_gt_p90": 11.06,
  "d_pred_gt_le3mm_pct": 25.9, "d_pred_gt_le5mm_pct": 54.1, "d_pred_gt_le10mm_pct": 87.1,
  "err_x_mean_sd": [0.64, 1.31], "err_y_mean_sd": [-0.13, 2.42], "err_z_mean_sd": [-2.65, 7.81],
  "plan_reference": {"d_pred_plan_median": ..., "d_gt_plan_median": ...},
  "tta_confidence": {"n": 85, "mean": 0.97, "median": 0.97, "min": 0.94,
                     "note": "PTV 体素在 TTA 各次翻转中被多数判为 PTV 的平均比例"}
}
```

> `plan_reference` 只作对照：`d_gt_plan` 反映“医师摆位中心离 PTV 几何中心多远”
> （前期实测 C2 中位数约 17 mm），`d_pred_plan` 是旧 d2 口径。两者**都不进主汇总**。

### TTA（测试时增强）与置信度

TTA 用**确定性轴向翻转**：各翻转推理后把概率翻回原坐标系再**取平均**，各 ROI
（含 PTV）统一按「平均概率 > 0.5」二值化。相比单次预测：

- 质心更稳（平均掉方向不稳定性，通常能略微降低 d_pred_gt）；
- 副产品 `ptv_vote_fraction`：每个体素被 TTA 各次判为 PTV 的比例，取 PTV 内均值即
  `tta_confidence`（越接近 1 越确定）。注意它是**置信度**，不参与二值化。

**实现位置（2026-11-13 起）**：翻转枚举、逆翻转、概率平均统一在仓库根 `iso_tta.py`，
`predict.py` 与 `evaluate.py` 都调它的 `predict_volume()`——因此

- 两个阶段不会各算一套（此前 `evaluate.py` 自己重跑推理且完全不支持 TTA，是隐患）；
- 与 `Swin_UNETR`、`nnunetv2` 共用同一份，三模型并列比较时口径不会被悄悄改掉。

**两种口径别混用**（由 `tta_mode` / `tta_axes` 决定）：

| 配置 | 翻转数 | 含义 |
|---|---|---|
| `tta_mode: mirror` + `tta_axes: [0,1]` | 4 | 恒等 + D + H + D&H（**默认**，训练增强见过的轴）|
| `tta_mode: mirror` + `tta_axes: [0,1,2]` | 8 | 再加 W 轴四个组合 |
| `tta_mode: legacy` + `tta_flips: N` | N | 旧 `predict.py` 顺序取前 N（`N=4` 是「恒等+含 W 的三单轴」，**不等于**上表第二行的 4 路）|

W 轴镜像 = 左右互换，会把股骨头这类偏侧结构毁掉：实测 nnUNet 用 8 路时
`Femoral Head L` 的 Dice 从 0.63 掉到 0.06（预测体素 1523→142），换回 D/H 4 路立刻恢复。
所以默认只翻 D/H。推理耗时约 ×翻转次数。

**注意**：只用翻转（不用旋转），因为翻转精确可逆、无插值误差，质心还原后零偏差。

### 预测结果与权重的可追溯

每个 `predictions/*.npz` 都记录了生成它的权重元信息（`ckpt_epoch` / `ckpt_val_dice` /
`ckpt_best_dice` / `preprocess_version`），`centroid_results.csv` 也带 `ckpt_epoch` 列。
避免“predictions 是老模型跑出来的、但 best_model.pt 已被覆盖”导致的指标对不上账。


---

## 六、训练前自动检查（失败即中止，不会等到 DataLoader 报错）

`train.preflight()` 依次检查并打印 `[OK]`：

1. `dataset_dir` 存在；
2. 有效病例数 > 0；
3. train/val/test 均非空；
4. 三者两两无交叉；
5. train+val 逐例文件存在、通道数 == 1 + len(roi_names)；
6. 抽 1 例跑一次真实变换，核对裁剪后 `image (1,*patch)` / `label (C,*patch)`；
7. 真实 `DataLoader` 取 1 个 batch；
8. 模型前向 + loss 可算且为有限值。

任一步失败都会给出**病例 ID、文件路径、失败原因**。

---

## 七、标签口径：为什么是 multi-label

实测 220 例中，**绝大多数病例的 CTV 100% 落在 PTV 内**（包含比中位数 1.000），
且 Body 与各结构天然重叠（每体素最多命中 4 个标签）。若沿用 `argmax` 单标签：

* CTV 的体素全部被判给 PTV（通道 1 下标更小），**CTV 永远学不出来、Dice 恒为 0**；
* Body 也会吃掉大量 OAR 体素。

因此默认 `multi_label: true`：每个结构独立 sigmoid 二分类，loss/metric 忽略背景通道，
预测时 `PTV = sigmoid(p)[1] > 0.5`。这与 nnU-Net 处理重叠区域的思路一致。
`multi_label: false` 保留为对照口径（旧行为），不建议用于正式结果。

---

## 八、断点续训

`last_model.pt` 在**每个 epoch 结束**都原子写一次（先 `.tmp` 再 `os.replace`），
所以中断最多损失 1 个 epoch。检查点内含：模型权重、优化器状态、epoch、
**历史最优 best_dice**、累计耗时、随机数状态（python/numpy/torch/cuda）、
数据结构 meta（通道数/ROI 顺序/patch/网络结构/几何版本/划分指纹）。

三种用法：

```yaml
# configs/run.yaml
resume: true       # 必须存在 last_model.pt，否则报错
resume: auto       # 存在就续，不存在就从头
resume_from: ""    # 显式指定检查点路径（优先于 resume）
```

```bash
python main.py --config configs/run.yaml --stage train --resume
python main.py --config configs/run.yaml --stage train --resume-from configs/workdir/checkpoints/last_model.pt
```

行为说明：

* 续训时 `start_epoch = ck["epoch"] + 1`，`best` 从 `ck["best_dice"]` 恢复
  —— 旧实现用“本轮 dice”当 best，续训后更差的模型会覆盖 `best_model.pt`，已修正；
* `metrics.csv` 会删掉 `epoch >= start_epoch` 的旧行再追加，不会出现重复行；
* 恢复随机数状态，增强序列可复现；恢复失败只警告，不中断训练；
* **兼容性校验**：通道数 / ROI 顺序 / multi_label / patch / 网络结构 / 数据集几何版本
  任一不符就给出可读错误，而不是崩在 `load_state_dict`。几何版本不符时**禁止续训**
  （体素网格已变，旧权重无意义）；
* `resume: false` 但检测到 `last_model.pt` 时，日志会提示如何续训。

---

## 九、常见问题

- **`RuntimeError: 数据集几何版本 v1 < v2`**：数据集是旧的（轴序错误），把 `overwrite`
  设为 `true` 重跑 `--stage preprocess`。220 例约 15 min（6 进程并行）。
- **`num_samples=0` / DataLoader 报错**：已修复。若仍出现，先跑 `--stage index` 看
  有效病例与划分；检查 `center_prefix` 是否能匹配到你的文件名。
- **CUDA out of memory**：降 `patch_size`（如 `[96,96,96]`）或 `batch_size=1`。
- **日志显示 `设备: cpu` 且你是 `device: cuda`**：说明 torch 是 CPU 版，
  按第二节重装；想让程序直接报错可设 `require_cuda: true`。
- **某例被剔除**：看 `workdir/data_index.json` 的 `invalid`。历史上 `GYN_0008`/`GYN_0009`
  因原始轮廓层错配导致标签全空，已在数据清洗中移除；当前 220 例全部通过校验（`invalid` 为空）。
- **Windows 多进程**：`num_workers>=1` 要求变换可 pickle，本项目已把变换类放在
  `data_transforms.py` 模块顶层；若自定义变换，不要在函数内部定义类。
- **续训报“不兼容”**：多半是改了 `patch_size`/网络结构，或重新 preprocess 过数据集
  （几何版本变了）。备份 `last_model.pt` 后从头训练。

---

## 十、结果解读注意

- 外部测试集（C2）**不参与**训练、验证、早停与超参选择；`evaluate.py` 只做最终报告。
- 主指标 `d_pred_gt` 衡量**分割几何精度**：PTV 形状系统性偏大/偏小、边界偏移都会反映在
  质心距离上，因此必须与 Dice/HD95 一起看，不能单独用 d_pred_gt 评价分割质量。
- `d_gt_plan`（真实 PTV 中心 ↔ 计划等中心）是“医师摆位偏好”的量化，前期实测 C2
  中位数约 17 mm —— 它衡量的是**人**，不是模型，别和 `d_pred_gt` 混为一谈。
- 质心的 mm 值依赖几何版本 v2；v1 数据集的 mm 数全部作废（已归档在
  `configs/workdir/*_v1_axisbug/`，仅供追溯，不要再用于任何结论）。
