# -*- coding: utf-8 -*-
import pandas as pd, json, os

ROOT = r"D:/LYC/Prediction_iso/_exp_977"
os.chdir(ROOT)

rois = ["PTV", "CTV", "Bladder", "Rectum", "Bag_Bowel", "Spinal Cord",
        "Bone_Pelvic", "Femoral Head L", "Femoral Head R", "Body"]

wds = {
    "UNet 3mm": None,
    "UNet 0.977": "workdir_unet",
    "Swin 3mm": None,
    "Swin 0.977 w7": "workdir_swin",
    "Swin 0.977 isoW": "workdir_swin_isoW",
    "Swin 0.977 z96": "workdir_swin_z96",
}
base = pd.read_csv("final_comparison_5way.csv", encoding="utf-8-sig").set_index("model")

print("=== 6 sets: overall raw / side-fixed ===")
print("%-18s %8s %8s %8s %8s %8s" % ("model", "ov_raw", "ov_fix", "FHL_raw", "FHL_fix", "FHR_fix"))
out = []
for name, wd in wds.items():
    if wd is None:
        r = base.loc[name]
        out.append((name, r.overall, r.overall, r.Femoral_Head_L, r.Femoral_Head_L, r.Femoral_Head_R))
        continue
    d = json.load(open(os.path.join(wd, "test_metrics_summary.json"), encoding="utf-8"))
    pr = d["per_roi"]
    raw = [pr[r]["dice_mean"] for r in rois]
    L, R = pr["Femoral Head L"]["dice_mean"], pr["Femoral Head R"]["dice_mean"]
    sf = os.path.join(wd, "side_fh_results.csv")
    Lf, Rf = L, R
    if os.path.exists(sf):
        s = pd.read_csv(sf)
        Lf = s[s.roi == "Femoral Head L"].dice_fix.mean()
        Rf = s[s.roi == "Femoral Head R"].dice_fix.mean()
    fix = raw[:7] + [Lf, Rf] + [pr["Body"]["dice_mean"]]
    out.append((name, sum(raw) / 10, sum(fix) / 10, L, Lf, Rf))
for r in out:
    print("%-18s %8.4f %8.4f %8.4f %8.4f %8.4f" % r)

print()
print("=== z96 side_fh detail ===")
s = pd.read_csv("workdir_swin_z96/side_fh_results.csv")
print(s.groupby("roi").agg(n=("case", "count"), dice_raw=("dice_raw", "mean"),
                            dice_fix=("dice_fix", "mean"), hd_raw=("hd95_raw", "mean"),
                            hd_fix=("hd95_fix", "mean")).round(4))

print()
print("=== w7 side_fh detail ===")
s2 = pd.read_csv("workdir_swin/side_fh_results.csv")
print(s2.groupby("roi").agg(dice_raw=("dice_raw", "mean"), dice_fix=("dice_fix", "mean"),
                            hd_raw=("hd95_raw", "mean"), hd_fix=("hd95_fix", "mean")).round(4))

print()
print("=== Bladder HD95>100 counts per model ===")
for name, wd in wds.items():
    if wd is None:
        continue
    p = os.path.join(wd, "test_metrics_per_case.csv")
    if not os.path.exists(p):
        continue
    df = pd.read_csv(p)
    b = df[df.roi == "Bladder"]
    print("%-18s n=%d  hd95>100:%2d  hd95_mean=%.1f  dice_mean=%.4f" %
          (name, len(b), int((b.hd95_mm > 100).sum()), b.hd95_mm.mean(), b.dice.mean()))
