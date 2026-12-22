# -*- coding: utf-8 -*-
"""统计工具：描述统计、置信区间、效应量、多重比较校正。

只做本项目需要的几件事，公式都写清，避免"某个库默认这么算"的隐性口径。
"""
import sys
import numpy as np
from scipy import stats as sps

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ------------------------------------------------------------------ 描述
def describe(v):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    n = len(v)
    if n == 0:
        return {}
    q1, q3 = np.percentile(v, [25, 75])
    return dict(n=n, mean=float(v.mean()), sd=float(v.std(ddof=1)) if n > 1 else np.nan,
                median=float(np.median(v)), q1=float(q1), q3=float(q3),
                p90=float(np.percentile(v, 90)), p95=float(np.percentile(v, 95)),
                min=float(v.min()), max=float(v.max()),
                skew=float(sps.skew(v, bias=False)) if n > 2 else np.nan)


def proportion_le(v, thr):
    """<=thr 的例数与比例，附 Wilson 95% CI。"""
    v = np.asarray(v, dtype=float)
    k, n = int((v <= thr).sum()), len(v)
    lo, hi = wilson_ci(k, n)
    return k, n, k / n, lo, hi


def wilson_ci(k, n, z=1.959963985):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


# ------------------------------------------------------------------ bootstrap
def boot_ci(values, stat=np.median, n_boot=5000, seed=20261213, alpha=0.05):
    """普通 bootstrap（观测独立时用）。"""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    bs = np.array([stat(v[i]) for i in idx])
    return float(np.percentile(bs, 100 * alpha / 2)), float(np.percentile(bs, 100 * (1 - alpha / 2)))


def boot_ci_cluster(values, groups, stat=np.median, n_boot=5000, seed=20261213, alpha=0.05):
    """整群 bootstrap：按 groups（病例）重采样。同一病例的多对观测不独立，必须用这个。"""
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    by = {g: values[groups == g] for g in uniq}
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        bs[b] = stat(np.concatenate([by[g] for g in pick]))
    return float(np.percentile(bs, 100 * alpha / 2)), float(np.percentile(bs, 100 * (1 - alpha / 2)))


# ------------------------------------------------------------------ 效应量
def holm(pvals, labels=None):
    """Holm-Bonferroni 校正，返回校正后 p（保持输入顺序）。"""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * p[i]
        run = max(run, val)
        adj[i] = min(1.0, run)
    return adj


def kendall_w(chi2, n, k):
    """Friedman 的 Kendall's W。k=条件数，n=受试者数。"""
    return float(chi2 / (n * (k - 1)))


def rbc_from_wilcoxon(x, y):
    """配对秩二列相关：r = (W+ - W-) / (n(n+1)/2)。符号指向 x>y 为正。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 0.0
    r = sps.rankdata(np.abs(d))
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (n * (n + 1) / 2))


def rbc_from_mwu(u, n1, n2):
    """独立样本秩二列相关：r = 2U/(n1·n2) − 1，U 取第一组的统计量
    （scipy 默认 U 属于第一个样本）。正值表示第一组整体偏大。"""
    return float(2 * u / (n1 * n2) - 1)


def epsilon_sq_kw(h, n):
    """Kruskal-Wallis 的效应量 ε² = (H - k + 1)/(n - k)，k 为组数。"""
    return float(h / (n - 1)) if n > 1 else np.nan


# ------------------------------------------------------------------ 报告格式
def apa_p(p):
    if not np.isfinite(p):
        return "p = NA"
    if p < 0.001:
        return "p < .001"
    return "p = %.3f" % p


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return ("%." + str(nd) + "f") % x


def ci_str(lo, hi, nd=2):
    return "[%s, %s]" % (fmt(lo, nd), fmt(hi, nd))
