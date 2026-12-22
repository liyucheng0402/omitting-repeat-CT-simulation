# -*- coding: utf-8 -*-
"""派生 2 轮的冒烟配置，验证深监督 + poly + 0.977 数据通路。"""
import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
s = io.open(os.path.join(HERE, "run_nnlike.yaml"), encoding="utf-8").read()
s = s.replace('workdir: "./workdir_nnlike"', 'workdir: "./_smoke_nnlike"')
s = s.replace("max_epochs: 1000", "max_epochs: 2")
s = s.replace("val_every: 20", "val_every: 1")
s = s.replace("num_samples: 2", "num_samples: 1")
out = os.path.join(HERE, "run_nnlike_smoke.yaml")
io.open(out, "w", encoding="utf-8").write(s)
print("wrote", out)
