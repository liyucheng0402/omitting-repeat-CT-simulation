"""生成论文用对比表（Word + Markdown），数据来自 stats_summary.json。"""
import json, os
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

OUT = r"D:\LYC\Prediction_iso\_compare_3models"
S = json.load(open(os.path.join(OUT, "stats_summary.json"), encoding="utf-8"))
N = S["n_cases"]
ROIS = [r["roi"] for r in S["per_roi"]]


def pf(p):
    if p != p:
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def d3(x):
    return f"{x:.3f}"


def md_table(header, rows, align=None):
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join(["---"] * len(header)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


# ---------------- Word ----------------
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.0)
sec.top_margin = sec.bottom_margin = Cm(2.2)

normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(10.5)
ea_normal = normal.element.get_or_add_rPr()
_rf = OxmlElement("w:rFonts")
_rf.set(qn("w:eastAsia"), "宋体")
ea_normal.append(_rf)
normal.paragraph_format.space_after = Pt(4)
normal.paragraph_format.line_spacing = 1.3


def ea(run, name):
    run.font.name = "Times New Roman"
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), name)


def title(text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(15)
    ea(r, "黑体")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)


def h(text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(11.5)
    ea(r, "黑体")
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True


def body(text, size=10.5):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(size)
    p.paragraph_format.first_line_indent = Pt(21)
    return p


def caption(text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(9.5)
    ea(r, "黑体")
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True


def note(text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(8.5)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15


def shade(cell, hexcolor):
    el = OxmlElement("w:shd")
    el.set(qn("w:val"), "clear")
    el.set(qn("w:color"), "auto")
    el.set(qn("w:fill"), hexcolor)
    cell._tc.get_or_add_tcPr().append(el)


def table(header, rows, widths=None, font=8.5, bold_rows=(), bold_cols=()):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader"); trPr.append(th)
    for i, txt in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(str(txt))
        r.bold = True
        r.font.size = Pt(font)
        r.font.name = "Times New Roman"
        ea(r, "黑体")
        shade(c, "F2F2F2")
    for ri, row in enumerate(rows):
        tr = t.add_row()
        cant = OxmlElement("w:cantSplit")
        tr._tr.get_or_add_trPr().append(cant)
        cells = tr.cells
        for ci, val in enumerate(row):
            cells[ci].text = ""
            p = cells[ci].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.size = Pt(font)
            ea(r, "宋体")
            if ri in bold_rows or ci in bold_cols:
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


title("宫颈癌 PTV 自动分割与质心预测：三模型对比结果")
body(f"数据集为双中心宫颈癌 CT：C1（135 例）按病例级固定种子划分为训练 {115} 例 / 验证 {20} 例，"
     f"C2（{N} 例，另 2 例原始标注为空被剔除）仅作外部测试。三个模型共用同一套预处理数据"
     "（3 mm 等间距、HU 窗 [−1000, 1000]、10 结构 multi-label）、同一划分与同一 TTA 实现"
     "（恒等 + D/H 翻转共 4 路），评估脚本同源，因此差异仅来自网络与训练实现。"
     "统计均在 C2 逐例配对水平进行：Δ 为配对差，95% CI 由配对 t 分布给出，"
     "同时报告配对 t 检验与 Wilcoxon 符号秩检验；同一比较族（10 个结构）用 Holm–Bonferroni 校正。")

# 表1
h("1  模型与训练配置")
caption("表 1  三个模型的网络结构与训练配置")
cfg_rows = [
    ["网络", "MONAI 3D UNet", "MONAI SwinUNETR", "MONAI 3D UNet"],
    ["核心超参", "channels 32/64/128/256，2 ResBlock/层", "feature 24，depths 2×4，heads 3/6/12/24，window 7",
     "channels 32/64/128/256，2 ResBlock/层"],
    ["类型", "CNN", "Transformer + CNN 混合", "CNN"],
    ["输入 patch", "128×128×128", "128×128×128", "128×128×128"],
    ["批大小", "4", "1", "4"],
    ["优化器 / 学习率", "AdamW / 1e-4，恒定", "AdamW / 1e-4，恒定", "AdamW / 1e-4，恒定"],
    ["损失函数", "DiceCE（逐结构 sigmoid）", "DiceCE（逐结构 sigmoid）", "DiceCE（逐结构 sigmoid）"],
    ["训练轮数", "1000", "1000", "1000"],
    ["最优 epoch（验证集）", "980", "950", "840"],
    ["验证集平均 Dice", "0.8659", "0.8718", "0.8651"],
]
table(["项目", "3D U-Net", "Swin UNETR", "nnUNet（重写实现）"], cfg_rows,
      widths=[3.0, 4.4, 4.8, 4.4])
note("注：配置取自各项目 configs/run.yaml 与 nnUNet training_config.json；“nnUNet”为本项目按 nnUNetv2 "
     "风格重写的独立实现（未使用官方 PyPI 包），其网络参数与 3D U-Net 完全一致，二者的差别仅在工程实现。")

# 表2
h("2  分割精度")
caption("表 2  C2 外部测试集逐结构 Dice 与 HD95（n = 85）")
rows2 = []
for r in S["per_roi"]:
    rows2.append([r["roi"],
                  f"{d3(r['3D U-Net']['dice'])}±{r['3D U-Net']['sd']:.3f}",
                  f"{d3(r['Swin UNETR']['dice'])}±{r['Swin UNETR']['sd']:.3f}",
                  f"{d3(r['nnUNet']['dice'])}±{r['nnUNet']['sd']:.3f}",
                  f"{r['3D U-Net']['hd95']:.1f}",
                  f"{r['Swin UNETR']['hd95']:.1f}",
                  f"{r['nnUNet']['hd95']:.1f}"])
avg = [sum(r[m]["dice"] for r in S["per_roi"]) / len(S["per_roi"]) for m in
       ("3D U-Net", "Swin UNETR", "nnUNet")]
rows2.append(["10 结构平均", f"{avg[0]:.3f}", f"{avg[1]:.3f}", f"{avg[2]:.3f}", "—", "—", "—"])
table(["结构", "Dice 3D U-Net", "Dice Swin", "Dice nnUNet",
       "HD95 3D", "HD95 Swin", "HD95 nn"], rows2,
      widths=[3.0, 2.8, 2.5, 2.7, 1.9, 2.0, 1.9], bold_rows=(len(rows2) - 1,))
note("注：Dice 为逐例计算后取均值 ± 样本标准差；HD95 单位 mm。个别病例预测为空时 HD95 不可计算，"
     "按可用例数（≥84）汇总。PTV/CTV 为靶区，其余为危及器官。")

for tag, key, label in (("3", "Swin UNETR|3D U-Net", "Swin UNETR"), ("4", "nnUNet|3D U-Net", "nnUNet")):
    caption(f"表 {tag}  {label} 与 3D U-Net 的配对比较（ΔDice，n = 85）")
    rows = []
    bold = []
    for i, r in enumerate(S["per_roi"]):
        c = r[key]
        rows.append([r["roi"],
                     f"{c['mean_diff']:+.4f} [{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}]",
                     pf(c["p_t"]), pf(c["p_w"]), f"{c['r']:+.2f}",
                     f"{c['n_up']}/{r['n']}"])
        if c.get("p_holm", 1) < 0.05 and c["p_w"] < 0.05:
            bold.append(i)
    table(["结构", f"ΔDice ({label} − 3D U-Net) [95% CI]", "p (t)", "p (W)",
           "r", "前者更优例数"], rows,
          widths=[2.6, 6.2, 1.6, 1.6, 1.4, 2.2], bold_rows=tuple(bold))
    note("注：ΔDice 为逐例配对差（正值表示该模型 Dice 更高），[95% CI] 由配对 t 分布给出；"
         "效应量 r 为匹配对 rank-biserial 相关；加粗结构名表示该结构在 Holm–Bonferroni "
         "校正后仍显著（α = 0.05，10 个结构为一个比较族）。p (t) 与 p (W) 不一致时（如股骨头，差异由少数离群病例主导），"
         "以未达共识视为不稳健，不计入结论。")

# 表5
h("3  PTV 质心预测精度（主指标）")
caption("表 5  C2 外部测试集 PTV 质心误差 d_pred_gt（n = 85）")
rows5 = []
for r in S["centroid"]:
    rows5.append([r["model"], f"{r['median']:.2f}（{r['q1']:.2f}–{r['q3']:.2f}）",
                  f"{r['mean']:.2f}±{r['sd']:.2f}", f"{r['p90']:.2f}",
                  f"{r['le3']:.1f}", f"{r['le5']:.1f}", f"{r['le10']:.1f}",
                  f"{r['errz']:+.2f}"])
table(["模型", "中位数 (IQR)", "均值 ± SD", "P90", "≤3 mm", "≤5 mm", "≤10 mm",
       "err_z"], rows5,
      widths=[2.9, 3.2, 2.5, 1.3, 1.5, 1.5, 1.6, 1.7])
note("注：d_pred_gt = ‖C_pred − C_GT‖₂，C 为 PTV 体素的物理坐标质心，单位为 mm；真值取自医师勾画 PTV "
     "（与预测同网格）。err_z 为 z 方向系统偏差均值（负值 = 预测质心向足侧偏移）。"
     "三模型 TTA 均为 4 路 D/H。")

caption("表 6  PTV 质心误差的配对比较（n = 85）")
rows6 = []
for r in S["centroid_pairs"]:
    rows6.append([f"{r['a']} − {r['b']}",
                  f"{r['mean_diff']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]",
                  f"{r['med_diff']:+.2f} [{r['med_ci'][0]:+.2f}, {r['med_ci'][1]:+.2f}]",
                  pf(r["p_t"]), pf(r["p_w"]), pf(r["p_holm"]),
                  f"{r['n_down']}/{r['n']}"])
table(["比较", "Δ均值 [95% CI] (mm)", "Δ中位数 [bootstrap CI]", "p (t)",
       "p (W)", "p (Holm)", "更优例数"], rows6,
      widths=[3.7, 3.3, 3.3, 1.4, 1.5, 1.5, 1.5])
note("注：Δ = 前者 − 后者，负值表示前者质心误差更小（更优）；① Δ均值 CI 用 t 分布，Δ中位数 CI 用 "
     "10 000 次 bootstrap 百分位法；② Holm 校正族为表内 3 组比较；③ “更优例数”统计前者误差更小的病例数。")

h("4  结果要点")
for t in [
    "分割：Swin UNETR 的 10 结构平均 Dice 最高（0.840 vs 0.831 / 0.833），优势集中在直肠"
    f"（+0.033，95% CI [+0.021, +0.044]）与小肠（+0.025），但在股骨头 R、骨盆骨与 Body 上略低（≤0.008）。",
    f"质心（主指标）：三者中位数 4.75 / 4.79 / 4.92 mm，两两配对差均 ≤0.7 mm；Swin 与 3D U-Net 差异"
    f"无统计学意义（Δ = −0.11 mm，95% CI [−0.54, +0.32]，p = 0.614），nnUNet 略差"
    f"（Δ = +0.56 mm，95% CI [+0.11, +1.00]，Holm 校正后 p = 0.043）。",
    "三模型逐例误差高度相关（r = 0.90–0.95），11 例 >10 mm 的病例贡献了总误差的 38%，"
    "其中 6 例三模型同时 >10 mm，提示瓶颈在标注/几何而非网络结构。",
    "三模型均存在 z 方向系统偏移（−2.3 ~ −4.2 mm），且预测 PTV 体积约为真值的 1.2 倍，"
    "说明共同的下界过包倾向，建议在质心后处理或损失函数中针对性约束。",
]:
    p = doc.add_paragraph(t, style="List Bullet")
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.35

p = doc.add_paragraph()
r = p.add_run("数据与脚本：全部数值由 _compare_3models/compute_stats.py 从三个模型的项目产物"
              "（centroid_results.csv、test_metrics_per_case.csv）直接计算生成；"
              "明细见 stats_centroid.csv、stats_per_roi.csv。")
r.font.size = Pt(8.5)
p.paragraph_format.space_before = Pt(12)

path_docx = os.path.join(OUT, "三模型对比表.docx")
doc.save(path_docx)
print("saved", path_docx)

# ---------------- Markdown ----------------
md = [f"# 三模型对比表（C2 外部测试集，n = {N}）", "", "## 表 1 模型与训练配置", "",
      md_table(["项目", "3D U-Net", "Swin UNETR", "nnUNet（重写实现）"], cfg_rows), "",
      "## 表 2 逐结构 Dice / HD95", "",
      md_table(["结构", "Dice 3D", "Dice Swin", "Dice nn", "HD95 3D", "HD95 Swin", "HD95 nn"], rows2), ""]

for tag, key, label in (("3", "Swin UNETR|3D U-Net", "Swin UNETR"), ("4", "nnUNet|3D U-Net", "nnUNet")):
    rows = []
    for r in S["per_roi"]:
        c = r[key]
        rows.append([r["roi"], f"{c['mean_diff']:+.4f} [{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}]",
                     pf(c["p_t"]), pf(c["p_w"]), f"{c['r']:+.2f}", f"{c['n_up']}/{r['n']}"])
    md += [f"## 表 {tag} {label} vs 3D U-Net（ΔDice）", "",
           md_table(["结构", "ΔDice（95% CI）", "p (t)", "p (W)", "r", "更优例数"], rows), ""]

md += ["## 表 5 PTV 质心误差 d_pred_gt", "",
       md_table(["模型", "中位数（IQR）", "均值 ± SD", "P90", "≤3mm %", "≤5mm %", "≤10mm %", "err_z"], rows5), "",
       "## 表 6 质心误差配对比较", "",
       md_table(["比较", "Δ均值 [95% CI]", "Δ中位数 [bootstrap CI]", "p (t)", "p (W)", "p (Holm)",
                 "前者更优"], rows6), ""]
open(os.path.join(OUT, "三模型对比表.md"), "w", encoding="utf-8").write("\n".join(md))
print("saved md")
