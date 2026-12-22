# -*- coding: utf-8 -*-
"""冒烟：单例上验证 iso_tta 接进 3D_unet / Swin 后，不开 TTA 与开 8 路都能算对。

    python _smoke_tta.py 3D_unet GYN_0001
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def main(proj="3D_unet", cid="GYN_0001"):
    proj_dir = os.path.join(ROOT, proj)
    os.chdir(proj_dir)
    sys.path.insert(0, proj_dir)

    import numpy as np
    from monai.data import Dataset

    from config import load_config, resolve_device
    from data_transforms import build_infer_transforms, unpad_to
    from iso_tta import predict_volume
    from predict import load_model

    cfg = load_config("configs/run.yaml")
    dev = resolve_device(cfg)
    model, out_ch, roi_names, ckpt, ck = load_model(cfg, dev)
    print("ckpt=%s epoch=%s out_ch=%d rois=%d patch=%s" %
          (os.path.basename(ckpt), ck.get("epoch"), out_ch, len(roi_names), cfg.patch_size))

    ds = Dataset([{"image": os.path.join(cfg.dataset_dir, cid + "_img.npy")}],
                 transform=build_infer_transforms(cfg))
    x = ds[0]["image"][None]
    gt = np.load(os.path.join(cfg.dataset_dir, cid + "_lbl.npy"))
    print("img(5D)=%s  gt=%s" % (tuple(x.shape), gt.shape))

    res = {}
    for n in (0, 8):
        out = predict_volume(model, x, patch_size=cfg.patch_size,
                             sw_batch=int(cfg.val_sw_batch), multi_label=True,
                             tta_flips=n, device=dev)
        p = unpad_to(out["prob"], gt.shape[1:])
        pr = p[1] > 0.5
        g = gt[1].astype(bool)
        inter = np.logical_and(pr, g).sum()
        d = 2.0 * inter / max(1, (pr.sum() + g.sum()))
        res[n] = d
        print("  tta_flips=%d (n_tta=%d)  PTV vox=%6d  Dice(prob>0.5)=%.4f  "
              "vote_mean=%.3f  |Δprob| vs prev=%s"
              % (n, out["tta_flips"], int(pr.sum()), d, float(out["ptv_vote"].mean()),
                 "-" if n == 0 else "%.4f" % np.abs(out["prob"] - prev).mean()))
        prev = out["prob"]

    print("Dice: 不开=%.4f  8路=%.4f  差=%+.4f" % (res[0], res[8], res[8] - res[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
