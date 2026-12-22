# 观察者研究（Obs-1）· 操作台

**当前状态**：抽样完成（25 例）· 管线自测通过（13/13）· 等待生成数据包并交医师

## 执行顺序

```bash
# 0) 改脚本后先自测，13 项必须全过
python 04_selftest.py

# 1) 演练：只看体量与文件构成，不写盘（约 1.8 GB）
python 02_build_blind_package.py

# 2) 确认后真正生成 package/OBS-01..25
python 02_build_blind_package.py --execute

# 3) 医师勾完，把结构集放到 returns/OBS-xx/<观察者>.dcm
#    收到第 2 人就可以先看量级
python 03_analyze_observers.py --min-obs 2

# 4) 收齐后正式分析
python 03_analyze_observers.py
```

## 文件

| 文件 | 说明 |
|---|---|
| `observer_protocol.md` | **研究方案（先读这个）**：设计、样本量论证、统计计划、三种结果的写法、Methods 草稿 |
| `01_select_cases.py` | 分层抽样（中心 × 体积三分位），seed=20261212 |
| `02_build_blind_package.py` | 只拷 CT、剔 RTSTRUCT/RTPLAN，默认 dry-run |
| `03_analyze_observers.py` | 两两距离、分轴、ICC(2,1)、Bland–Altman、整群 bootstrap、出图 |
| `04_selftest.py` | 管线自测（ICC 性质 / 质心平移不变性 / 端到端伪观察者） |
| `common.py` | 质心与统计函数 |
| `observer_sample.csv` | 25 例清单（盲法编号）→ 分析用 |
| `key_map.csv` | **盲底**，勿与 package/ 同处分发 |

## 输出（分析后）

`summary.md`（可直接进论文）、`summary.json`、`observer_pairwise.csv`、`per_case_summary.csv`、`fig_observer_dist.png`

## 三条纪律

1. 医师只拿 `package/`；`key_map.csv` 自己留着。
2. 同一观察者不要一次勾完 25 例（风格漂移会人为抬高变异）。
3. 违反盲法的数据要作废并如实记录，不要"修一下继续用"。

## 环境

`D:/LYC/miniforge3/envs/pytorch/python.exe`（pydicom 2.4.4 / numpy 1.26.4 / matplotlib 3.8.4）
`3D_unet/dicom_io.py` 提供 ROI 解析，路径由 `common.py` 注入。
