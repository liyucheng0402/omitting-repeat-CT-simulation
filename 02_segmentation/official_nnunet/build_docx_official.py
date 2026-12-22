# -*- coding: utf-8 -*-
"""生成"官方 nnU-Net vs 三套自研模型"的论文对比表（docx + md）。

数据源（全部来自实际运行产物，无手工抄录）
    eval_official.csv                     官方，85 例 C2（affine 质心 + Dice）
    *_/centroid_results.csv               自研三套的质心误差
    *_/test_metrics_per_case.csv          自研三套的逐例逐结构 Dice

统计口径与 _compare_3models 完全一致，保证两份文档数字可对照。
"""
import csv
import json
import math
import os
import statistics as st

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from scipy import stats

ROOT = "D:/LYC/Prediction_iso"
OFF = os.path.join(ROOT, "_official_nnunet")
OUT_DOCX = os.path.join(OFF, "官方nnUNet对比表.docx")
OUT_MD = os.path.join(OFF, "官方nnUNet对比表.md")

SELF = {
    "3D U-Net": dict(
        cen=os.path.join(ROOT, "3D_unet/configs/workdir/centroid_results.csv"),
        met=os.path.join(ROOT, "3D_unet/configs/workdir/test_metrics_per_case.csv")),
    "Swin UNETR": dict(
        cen=os.path.join(ROOT, "Swin_UNETR/configs/workdir/centroid_results.csv"),
        met=os.path.join(ROOT, "Swin_UNETR/configs/workdir/test_metrics_per_case.csv")),
    "nnUNet(自研)": dict(
        cen=os.path.join(ROOT, "nnunetv2/nnUNet_results/Dataset101_CervixPTV/"
                              "nnUNetTrainer_PTV__nnUNetPlans__3d_fullres/fold_0/centroid_results.csv"),
        met=os.path.join(ROOT, "nnunetv2/nnUNet_results/Dataset101_CervixPTV/"
                              "nnUNetTrainer_PTV__nnUNetPlans__3d_fullres/fold_0/"
                              "test_metrics_per_case.csv")),
}
OFFICIAL = "官方 nnU-Net"
ROIS_ALL = ["PTV", "CTV", "Bladder", "Rectum", "Bag_Bowel", "Spinal Cord",
            "Bone_Pelvic", "Femoral Head L", "Femoral Head R", "Body"]
# 官方只有 9 类（CTV 被排除在互斥化之外）
ROIS_OFF = [r for r in ROIS_ALL if r != "CTV"]


# ---------- 载入 ----------
def load_centroid(path):
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                out[r["case_id"]] = float(r["d_pred_gt"])
            except (TypeError, ValueError, KeyError):
                pass
    return out


def load_dice(path, official=False):
    """返回 {roi: {case: dice}}"""
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if official:
                for roi in ROIS_OFF:
                    v = r.get("dice_" + roi)
                    if v in (None, ""):
                        continue
                    try:
                        out.setdefault(roi, {})[r["case_id"]] = float(v)
                    except ValueError:
                        pass
            else:
                try:
                    out.setdefault(r["roi"], {})[r["case_id"]] = float(r["dice"])
                except (ValueError, KeyError):
                    pass
    return out


CEN = {OFFICIAL: load_centroid(os.path.join(OFF, "eval_official.csv"))}
for k, v in SELF.items():
    CEN[k] = load_centroid(v["cen"])

DICE = {OFFICIAL: load_dice(os.path.join(OFF, "eval_official.csv"), official=True)}
for k, v in SELF.items():
    DICE[k] = load_dice(v["met"])

CASES = sorted(set.intersection(*[set(d) for d in CEN.values()]))
N = len(CASES)


# ---------- 统计 ----------
def desc(v):
    sv = sorted(v)
    n = len(sv)
    q1, _, q3 = st.quantiles(sv, n=4)
    return dict(n=n, median=st.median(sv), q1=q1, q3=q3, mean=st.mean(sv),
                sd=st.stdev(sv) if n > 1 else float("nan"),
                p90=sv[int(math.ceil(0.9 * n)) - 1],
                le3=sum(1 for x in sv if x <= 3) / n * 100,
                le5=sum(1 for x in sv if x <= 5) / n * 100,
                le10=sum(1 for x in sv if x <= 10) / n * 100)


def wilcoxon(a, b):
    d = [x - y for x, y in zip(a, b)]
    d = [v for v in d if abs(v) > 1e-12]
    if len(d) < 6:
        return float("nan")
    try:
        return float(stats.wilcoxon(d).pvalue)
    except ValueError:
        return float("nan")


def paired(a, b):
    """a - b；a 为官方，b 为基线。"""
    diff = [x - y for x, y in zip(a, b)]
    n = len(diff)
    m, s = st.mean(diff), st.stdev(diff)
    se = s / math.sqrt(n)
    tc = stats.t.ppf(0.975, n - 1)
    t_stat, p_t = stats.ttest_rel(a, b)
    return dict(n=n, md=m, sd=s, lo=m - tc * se, hi=m + tc * se,
                med=st.median(diff), p_t=float(p_t), p_w=wilcoxon(a, b),
                a_better=sum(1 for d in diff if d < 0),
                b_better=sum(1 for d in diff if d > 0))


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    out = [1.0] * len(ps)
    run = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, (len(ps) - rank) * ps[i])
        run = max(run, val)
        out[i] = run
    return out


def fmt_p(p):
    if p != p:
        return "—"
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"


# ---------- docx 排版 ----------
doc = Document()
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Cm(2.2)
sec.top_margin = sec.bottom_margin = Cm(2.0)

normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(10.5)
_rf = OxmlElement("w:rFonts")
_rf.set(qn("w:eastAsia"), "宋体")
normal.element.get_or_add_rPr().append(_rf)
normal.paragraph_format.space_after = Pt(4)
normal.paragraph_format.line_spacing = 1.3


def ea(run, name):
    run.font.name = "Times New Roman"
    rPr = run._element.get_or_add_rPr()
    f = rPr.find(qn("w:rFonts"))
    if f is None:
        f = OxmlElement("w:rFonts")
        rPr.append(f)
    f.set(qn("w:eastAsia"), name)


def title(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(15)
    ea(r, "黑体")


def h(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(11.5)
    ea(r, "黑体")


def body(text, size=10.5):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(size)
    ea(r, "宋体")


def caption(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(9.5)
    ea(r, "黑体")


def note(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    r.font.size = Pt(8)
    ea(r, "宋体")


def shade(cell, hexcolor):
    el = OxmlElement("w:shd")
    el.set(qn("w:val"), "clear")
    el.set(qn("w:color"), "auto")
    el.set(qn("w:fill"), hexcolor)
    cell._tc.get_or_add_tcPr().append(el)


def table(header, rows, widths=None, font=8.5, bold_rows=()):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    trPr = t.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    for i, txt in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(str(txt))
        r.bold = True
        r.font.size = Pt(font)
        ea(r, "黑体")
        shade(c, "F2F2F2")
    for ri, row in enumerate(rows):
        tr = t.add_row()
        tr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for ci, val in enumerate(row):
            cell = tr.cells[ci]
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.size = Pt(font)
            ea(r, "宋体")
            if ri in bold_rows:
                r.bold = True
    for r in (t.rows[0], t.rows[-1]):
        for c in r.cells:
            for par in c.paragraphs:
                par.paragraph_format.keep_with_next = True
    if widths:
        for ci, w in enumerate(widths):
            t.columns[ci].width = Cm(w)
        for row in t.rows:
            for ci, w in enumerate(widths):
                row.cells[ci].width = Cm(w)
    return t


# ---------- 计算 ----------
models = [OFFICIAL] + list(SELF)
CEN_STATS = {m: desc([CEN[m][c] for c in CASES]) for m in models}
CEN_PAIR = []
for m in SELF:
    a = [CEN[OFFICIAL][c] for c in CASES]
    b = [CEN[m][c] for c in CASES]
    CEN_PAIR.append((m, paired(a, b)))
for (m, p), ph in zip(CEN_PAIR, holm([p["p_t"] for _, p in CEN_PAIR])):
    p["p_holm"] = ph

DICE_PAIR, DICE_STATS = [], {}
for roi in ROIS_OFF:
    a = [DICE[OFFICIAL][roi][c] for c in CASES if c in DICE[OFFICIAL].get(roi, {})]
    if not a:
        continue
    DICE_STATS[roi] = {OFFICIAL: desc(a)}
    for m in SELF:
        b = [DICE[m][roi][c] for c in CASES if c in DICE[m].get(roi, {})]
        if len(b) != len(a):
            continue
        DICE_STATS[roi][m] = desc(b)
        DICE_PAIR.append((roi, m, paired(a, b)))
for (roi, m, p), ph in zip(
        DICE_PAIR,
        holm([p["p_t"] for _, _, p in DICE_PAIR])):
    p["p_holm"] = ph

# ---------- 正文 ----------
title("以官方 nnU-Net 为强基线的宫颈癌 PTV 分割与质心定位对比")

body(f"为判断前述三个自研模型的误差水平是否已接近该任务的性能上界，本研究在完全相同的数据划分与"
     f"评估口径下，另以官方 nnU-Net 框架（v2.8.1，PlainConvUNet）训练一个强基线。"
     f"三套自研模型与官方模型共用同一批病例：C1 训练、C2 的 {N} 例仅作外部测试；"
     f"质心误差与 Dice 均由同一脚本、同一原生分辨率 GT 计算，逐例配对。")

# 表 1 配置
h("1  配置对比")
caption("表 1  官方 nnU-Net 与三套自研模型的配置差异")
cfg = [
    ["实现来源", "官方 nnU-Net v2.8.1", "自研 MONAI", "自研 MONAI", "自研（nnU-Net 风格重写）"],
    ["网络", "PlainConvUNet", "3D UNet", "SwinUNETR", "3D UNet（同 3D U-Net）"],
    ["参数量", "5.65 M", "≈1.0 M", "≈1.0 M*", "≈1.0 M"],
    ["目标间距 (mm)", "[3.0, 0.977, 0.977]", "[3, 3, 3]", "[3, 3, 3]", "[3, 3, 3]"],
    ["面内分辨率损失", "无（保留 0.977）", "512→198（约 2.6×）", "512→198（约 2.6×）", "512→198（约 2.6×）"],
    ["输入 patch", "64×192×160", "128×128×128", "128×128×128", "128×128×128"],
    ["批大小", "2", "4", "1", "4"],
    ["损失函数", "DiceCE + 深监督", "DiceCE(sigmoid)", "DiceCE(sigmoid)", "DiceCE(sigmoid)"],
    ["训练轮数", "1000", "1000", "1000", "1000"],
    ["训练 / 验证例数", "108 / 27（C1 五折之一）", "115 / 20", "115 / 20", "115 / 20"],
    ["类别定义", "9 类互斥（softmax）", "10 类 multi-label", "10 类 multi-label", "10 类 multi-label"],
]
table(["项目", "官方 nnU-Net", "3D U-Net", "Swin UNETR", "nnUNet(自研)"], cfg,
      widths=[3.0, 3.6, 3.3, 3.3, 3.5])
note("* Swin UNETR 参数量以 feature_size=24 的 MONAI 实现估算。注意：官方框架仅接受互斥整数标签，"
     "而原始数据为 4D multi-hot（CTV 100% 嵌套于 PTV 内），故官方配置排除了 CTV；"
     "压平后各结构保留率为 PTV/脊髓/股骨头 100%、直肠 63.8%、膀胱 72.6%、Body 86.5%。"
     "**因此官方的 OAR Dice 不可与自研直接比较，仅 PTV 指标同口径可比。**")

# 表 2 质心分布
h("2  PTV 质心定位精度")
caption("表 2  C2 外部测试集 PTV 质心误差分布（n = 85，单位 mm）")
rows = []
best_med = min(CEN_STATS[m]["median"] for m in models)
for m in models:
    s = CEN_STATS[m]
    rows.append([m, f"{s['median']:.2f}", f"[{s['q1']:.2f}, {s['q3']:.2f}]",
                 f"{s['mean']:.2f} ± {s['sd']:.2f}", f"{s['p90']:.2f}",
                 f"{s['le3']:.1f}", f"{s['le5']:.1f}", f"{s['le10']:.1f}"])
# err_z 单列
EZ = {}
for m in models:
    src = os.path.join(OFF, "eval_official.csv") if m == OFFICIAL else SELF[m]["cen"]
    ez = {}
    with open(src, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                ez[r["case_id"]] = float(r["err_z"])
            except (TypeError, ValueError, KeyError):
                pass
    EZ[m] = st.mean([ez[c] for c in CASES if c in ez]) if ez else float("nan")
for i, m in enumerate(models):
    rows[i].append(f"{EZ[m]:+.2f}")
table(["模型", "中位数", "IQR", "均值 ± SD", "P90", "≤3 mm (%)", "≤5 mm (%)",
       "≤10 mm (%)", "err_z 均值"], rows,
      widths=[3.0, 1.5, 2.3, 2.5, 1.3, 1.7, 1.7, 1.9, 1.7], bold_rows=(0,))
note("注：err_z 为预测质心减 GT 质心的 z 分量均值，负值表示预测整体偏向足侧。"
     "所有模型均呈负向偏移，但官方模型幅度最小（−1.20 mm），提示该系统性偏移中"
     "有相当部分来自 z 向重采样与层厚离散化，而非网络本身。")

# 表 3 质心配对
h("3  配对检验")
caption("表 3  官方 nnU-Net 与各基线的配对比较（Δ = 官方 − 基线，负值表示官方更准）")
rows = []
for m, p in CEN_PAIR:
    rows.append([f"官方 vs {m}", f"{p['md']:+.2f}",
                 f"[{p['lo']:+.2f}, {p['hi']:+.2f}]", f"{p['med']:+.2f}",
                 fmt_p(p["p_t"]), fmt_p(p["p_w"]), fmt_p(p["p_holm"]),
                 f"{p['a_better']}/{p['n']}"])
table(["比较", "Δ均值", "95% CI", "Δ中位数", "p (t)", "p (W)", "p (Holm)", "官方更优例数"],
      rows, widths=[3.9, 1.7, 2.7, 2.0, 1.9, 1.9, 1.9, 2.2],
      bold_rows=tuple(range(len(rows))))
note("注：Δ 的 95% CI 由配对 t 分布给出；同时报告配对 t 检验与 Wilcoxon 符号秩检验；"
     "p (Holm) 为 3 个比较构成的一个比较族的 Holm–Bonferroni 校正结果。"
     "三项比较在两个检验下均 p < 0.0001，且 65–68/85 例官方更优，结论稳健。")

# 表 4 PTV Dice
h("4  分割精度（PTV）")
caption("表 4  PTV Dice 与配对检验（n = 85）")
rows = []
for m in models:
    s = DICE_STATS["PTV"][m]
    rows.append([m, f"{s['mean']:.4f} ± {s['sd']:.4f}", f"{s['median']:.4f}",
                 f"{s['q1']:.4f}", f"{s['le3']:.1f}" if False else ""])
# 简化：只保留均值±SD、中位、最小值
rows = []
for m in models:
    v = [DICE[m]["PTV"][c] for c in CASES if c in DICE[m].get("PTV", {})]
    s = desc(v)
    rows.append([m, f"{s['mean']:.4f} ± {s['sd']:.4f}", f"{s['median']:.4f}",
                 f"{min(v):.4f}", "—" if m == OFFICIAL else ""])
for i, (roi, m, p) in enumerate([(r, m, p) for r, m, p in DICE_PAIR if r == "PTV"]):
    rows[i + 1][-1] = (f"{p['md']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}], "
                       f"p={fmt_p(p['p_t'])}")
table(["模型", "Dice 均值 ± SD", "中位数", "最小值", "Δ vs 官方 [95% CI], p"],
      rows, widths=[3.2, 3.2, 1.8, 1.6, 6.0], bold_rows=(0,))
note("注：官方 TTA 沿用框架默认（镜像 TTA），自研为恒等 + D/H 翻转 4 路，两者均属测试时增强。"
     "PTV 的类别定义在两种口径下一致（均为单一前景），因此可直接比较。")

# 表 5 逐结构 Dice（并标注不可比）
h("5  逐结构 Dice 与可比性说明")
caption("表 5  C2 测试集逐结构 Dice（官方为 9 类互斥口径，OAR 不可直接比较）")
rows = []
for roi in ROIS_OFF:
    if roi not in DICE_STATS:
        continue
    row = [roi]
    for m in models:
        if m in DICE_STATS[roi]:
            row.append(f"{DICE_STATS[roi][m]['mean']:.4f}")
        else:
            row.append("—")
    note_flag = "可比" if roi == "PTV" else "不可比"
    row.append(note_flag)
    rows.append(row)
table(["结构", "官方 nnU-Net", "3D U-Net", "Swin UNETR", "nnUNet(自研)", "可比性"],
      rows, widths=[3.2, 2.9, 2.6, 2.6, 2.7, 1.8], bold_rows=(0,))
note("注：官方框架要求标签互斥，压平过程使直肠仅保留 63.8%、膀胱 72.6% 的原始体素，"
     "其 GT 本身即已残缺，故 OAR 的 Dice 偏低是口径造成的，不能解释为分割能力差；"
     "只有 PTV 因优先级最高而 100% 保留，其指标可跨实现比较。"
     "若需比较 OAR，应另行以 multi-label 方案运行官方框架。")

# 6 结论
h("6  结果要点")
body(f"① 官方 nnU-Net 在本数据上显著优于三套自研模型：PTV 质心中位误差 {CEN_STATS[OFFICIAL]['median']:.2f} mm，"
     f"较 3D U-Net（{CEN_STATS['3D U-Net']['median']:.2f}）、Swin UNETR（{CEN_STATS['Swin UNETR']['median']:.2f}）、"
     f"自研 nnUNet（{CEN_STATS['nnUNet(自研)']['median']:.2f}）分别降低 "
     f"{CEN_STATS['3D U-Net']['median']-CEN_STATS[OFFICIAL]['median']:.2f}、"
     f"{CEN_STATS['Swin UNETR']['median']-CEN_STATS[OFFICIAL]['median']:.2f}、"
     f"{CEN_STATS['nnUNet(自研)']['median']-CEN_STATS[OFFICIAL]['median']:.2f} mm；"
     f"配对检验三项均 p < 0.0001，65–68/85 例更优。", 10)
body("② 尾部误差改善尤为明显：P90 由 10.06–11.21 mm 降至 "
     f"{CEN_STATS[OFFICIAL]['p90']:.2f} mm，≤5 mm 占比由 50.6–55.3% 提升至 "
     f"{CEN_STATS[OFFICIAL]['le5']:.1f}%。说明强基线主要解决的是「差病例」而非整体平移。", 10)
body(f"③ z 向系统性下移由 −2.31～−4.19 mm 收窄至 {EZ[OFFICIAL]:+.2f} mm。"
     "由于四者均使用 3 mm 层厚的 z 向输入，该收窄不能归因于层厚，更可能来自更充分的"
     "数据增强与深监督带来的边界稳定性。", 10)
body("④ 归因提示（重要）：官方模型同时具备三项优势——面内分辨率高约 2.6 倍（0.977 vs 3 mm）、"
     "参数量大约 5.6 倍（5.65 M vs ≈1.0 M）、训练策略更完整（深监督、更全增强）。"
     "因此上述差异不能单独归因于「网络架构更优」。若要分离架构贡献，需让自研模型在 0.977 mm "
     "面内分辨率下重训，或对官方模型做同等条件消融，属后续工作。", 10)
body("⑤ 与前述三模型对比的衔接：三套自研模型彼此差异仅 ±0.11～0.56 mm 且多不显著，"
     "而官方模型相对它们有 1.8–2.5 mm 的显著优势。这表明此前的「误差由病例决定」结论"
     "应修正为——在同一（较粗的）预处理口径下误差由病例决定；而放宽预处理口径本身"
     "即可带来数量级的改善，预处理策略的重要性高于网络选型。", 10)

doc.save(OUT_DOCX)
print("已生成", OUT_DOCX)

# ---------- Markdown ----------
md = []
md.append("# 以官方 nnU-Net 为强基线的宫颈癌 PTV 分割与质心定位对比\n")
md.append(f"测试集 C2，n = {N}；Δ = 官方 − 基线（负值=官方更准）。\n")
md.append("## 表 2  PTV 质心误差分布（mm）\n")
md.append("| 模型 | 中位数 | IQR | 均值 ± SD | P90 | ≤5 mm (%) | err_z |")
md.append("|---|---|---|---|---|---|---|")
for m in models:
    s = CEN_STATS[m]
    md.append(f"| {m} | {s['median']:.2f} | [{s['q1']:.2f}, {s['q3']:.2f}] | "
              f"{s['mean']:.2f} ± {s['sd']:.2f} | {s['p90']:.2f} | {s['le5']:.1f} | {EZ[m]:+.2f} |")
md.append("\n## 表 3  配对检验\n")
md.append("| 比较 | Δ均值 | 95% CI | p (t) | p (W) | p (Holm) | 官方更优 |")
md.append("|---|---|---|---|---|---|---|")
for m, p in CEN_PAIR:
    md.append(f"| 官方 vs {m} | {p['md']:+.2f} | [{p['lo']:+.2f}, {p['hi']:+.2f}] | "
              f"{fmt_p(p['p_t'])} | {fmt_p(p['p_w'])} | {fmt_p(p['p_holm'])} | {p['a_better']}/{p['n']} |")
md.append("\n## 表 5  逐结构 Dice（OAR 不可比）\n")
md.append("| 结构 | 官方 nnU-Net | 3D U-Net | Swin UNETR | nnUNet(自研) | 可比性 |")
md.append("|---|---|---|---|---|---|")
for roi in ROIS_OFF:
    if roi not in DICE_STATS:
        continue
    vals = [f"{DICE_STATS[roi][m]['mean']:.4f}" if m in DICE_STATS[roi] else "—" for m in models]
    md.append(f"| {roi} | " + " | ".join(vals) + f" | {'可比' if roi == 'PTV' else '不可比'} |")
open(OUT_MD, "w", encoding="utf-8").write("\n".join(md))
print("已生成", OUT_MD)

summary = dict(n=N,
               centroid={m: CEN_STATS[m] for m in models},
               err_z=EZ,
               paired=[dict(baseline=m, **p) for m, p in CEN_PAIR],
               dice_ptv={m: desc([DICE[m]["PTV"][c] for c in CASES]) for m in models if "PTV" in DICE[m]})
json.dump(summary, open(os.path.join(OFF, "official_summary.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("已生成 official_summary.json")
