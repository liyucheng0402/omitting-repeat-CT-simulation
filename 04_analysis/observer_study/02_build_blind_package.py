# -*- coding: utf-8 -*-
"""02 生成盲法数据包：每例只保留 CT 序列，剔除 RTSTRUCT / RTPLAN / RTDOSE。

盲法的关键不是"让医师看不见原勾画"，而是让**导入工具里根本不存在**原勾画——
否则任何人手一抖就会"顺手参考"，观察者间变异被系统性压缩。

默认 dry-run，只统计体量并列出计划；加 --execute 才真正拷贝：
    python 02_build_blind_package.py --execute
"""
import os
import csv
import sys
import shutil
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, case_dir

OUT = os.path.join(ROOT, "package")

GUIDE = """盲法勾画说明 | 病例 {bid}

一、本包内容
   仅含定位 CT 图像序列，**不含任何既往勾画或治疗计划**。原勾画已按研究设计移除以保证盲法。

二、勾画任务
   1. 在治疗计划系统（或经认定的勾画软件）中导入本目录 CT；
   2. 勾画 **PTV**（临床靶区外扩后的计划靶区）；
   3. 危及器官不需勾画（本研究的终点仅为 PTV 中心位置）；
   4. 每例目标用时 8–15 分钟，超时不必强求精细，按你日常临床判断即可。

三、勾画依据
   与本中心日常计划设计完全相同的临床规范（同一套 PTV 外扩边界、同一窗宽窗位）。
   请**不要**为"看起来更准"而偏离日常习惯——本研究测的就是日常实践本身的变异。

四、命名与交付
   - ROI 名称必须为：PTV（大小写一致，不要写成 ptv、PTV_1、CTV+margin 等）
   - 结构集导出为 DICOM RTSTRUCT，**文件名保持病例号不变**，如 {bid}.dcm
   - 全部 25 例的结构集放进**同一个文件夹**，勾完后一起交回研究者
   - 不需要自己评估质量，也不需要写报告

五、总工作量与分批（请照此执行，不要一次做完）
   - 本任务共 **25 例**，每例 8–15 分钟，合计约 4–6 小时
   - 建议**分 4 次**完成，每次 6–7 例；单次连续勾画**不超过 8 例**（约 2 小时）
   - 请勿一次连续做完：连续勾画会产生"风格漂移"，人为放大变异，正是本研究要避免的
   - 每次勾画前请固定窗宽窗位，中途不要更换

六、四个"不要"
   1. 不要与他人讨论任何一例的勾画范围；
   2. 不要查看既往病例的同类勾画作为参考；
   3. 不要回看自己已完成的病例去"统一风格"；
   4. 不要在勾画过程中查看模型输出或任何自动分割结果。

有任何流程问题请联系研究者，不要在组内自行商定。
"""


def scan_case(cd):
    """返回 (CT 文件列表, 非 CT 文件数, 总字节)。"""
    import pydicom
    ct, other, nbytes = [], 0, 0
    for f in sorted(os.listdir(cd)):
        fp = os.path.join(cd, f)
        if not os.path.isfile(fp):
            continue
        try:
            ds = pydicom.dcmread(fp, stop_before_pixels=True, force=True)
            mod = str(ds.get("Modality", ""))
        except Exception:
            other += 1
            continue
        if mod == "CT":
            ct.append(f)
            nbytes += os.path.getsize(fp)
        else:
            other += 1
    return ct, other, nbytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="真正拷贝（默认只演练）")
    ap.add_argument("--sample", default=os.path.join(ROOT, "observer_sample.csv"))
    ap.add_argument("--observers", default="A,B,C,D", help="回收目录的观察者代号")
    args = ap.parse_args()

    with open(args.sample, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    tot_bytes = 0
    print("=" * 82)
    print("%s：%d 例" % ("正在拷贝" if args.execute else "演练模式（不写盘）", len(rows)))
    print("=" * 82)
    print("%-9s %-9s %-11s %6s %8s  %s" % ("盲法号", "中心", "真实病例", "层数", "体量MB", "剔除的非CT文件"))
    for r in rows:
        cd = case_dir(r["center"], r["case"])
        if not os.path.isdir(cd):
            print("  !! 目录不存在：", cd)
            continue
        ct, other, nb = scan_case(cd)
        tot_bytes += nb
        print("%-9s %-9s %-11s %6d %8.1f  %d 个"
              % (r["blind_id"], r["center"], r["case"], len(ct), nb / 1e6, other))

        if args.execute:
            dst = os.path.join(OUT, r["blind_id"])
            os.makedirs(dst, exist_ok=True)
            for f in ct:
                src = os.path.join(cd, f)
                tgt = os.path.join(dst, f)
                if not os.path.exists(tgt):
                    shutil.copy2(src, tgt)
            with open(os.path.join(dst, "勾画说明.txt"), "w", encoding="utf-8-sig") as g:
                g.write(GUIDE.format(bid=r["blind_id"]))

    print("-" * 82)
    print("合计体量约 %.2f GB" % (tot_bytes / 1e9))
    if args.execute:
        # 回收目录：一人一个文件夹，文件名保持病例号（见 GUIDE 第四条）
        for code in args.observers.split(","):
            code = code.strip()
            if not code:
                continue
            rd = os.path.join(ROOT, "returns", code)
            os.makedirs(rd, exist_ok=True)
            with open(os.path.join(rd, "放这里.txt"), "w", encoding="utf-8-sig") as g:
                g.write("把该观察者的全部结构集放在本文件夹，文件名保持病例号（OBS-01.dcm … OBS-25.dcm）。\n")
        print("已写入：", OUT)
        print("回收目录已建好：", os.path.join(ROOT, "returns"), "（%s）" % args.observers)
        print("请只把 package/ 交给医师；key_map.csv 与 observer_sample.csv 属盲底，务必分开保管。")
        print("注意：4 位观察者各需一份完整包，合计约 %.1f GB 传输量；宁可拷贝，不要让他们共用一个目录实时读写。"
              % (tot_bytes * 4 / 1e9))
    else:
        print("确认体量可接受后，加 --execute 重跑即可真正生成。")
        print("注意：拷贝后请抽查 1 例，确认目录内**没有** RTSTRUCT / RTPLAN 文件。")


if __name__ == "__main__":
    main()
