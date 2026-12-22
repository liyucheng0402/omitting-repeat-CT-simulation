import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ['Microsoft YaHei', 'SimHei']:
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams['font.sans-serif'] = [f]
        break
plt.rcParams['axes.unicode_minus'] = False

base = r'D:/LYC/Prediction_iso/_exp_977/'
runs = [
    ('z96 (z-view=96, training)', 'workdir_swin_z96/metrics.csv', '#d62728'),
    ('w7 @ z64 (baseline)',       'workdir_swin/metrics.csv',     '#1f77b4'),
    ('isoW (control)',            'workdir_swin_isoW/metrics.csv', '#2ca02c'),
]

fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={'width_ratios': [2, 1]})

for label, p, c in runs:
    d = pd.read_csv(base + p, encoding='utf-8-sig')
    i = d['val_mean_dice'].idxmax()
    ax[0].plot(d.epoch, d.val_mean_dice, '-', color=c, lw=1.8, label=label)
    ax[0].scatter([d.epoch[i]], [d.val_mean_dice[i]], s=70, color=c, zorder=5,
                  edgecolor='white', linewidth=1.2)
    off = {'z96': (-4, -26), 'w7': (-6, 12), 'isoW': (6, 12)}
    key = 'z96' if 'z96' in label else ('w7' if 'w7' in label else 'isoW')
    ax[0].annotate('ep%d %.4f' % (d.epoch[i], d.val_mean_dice[i]),
                   (d.epoch[i], d.val_mean_dice[i]), textcoords='offset points',
                   xytext=off[key], fontsize=8.5, color=c, fontweight='bold',
                   ha='center')
    m = d[d.epoch <= 360]
    ax[1].plot(m.epoch, m.val_mean_dice, '-', color=c, lw=1.8, label=label)

ax[0].axhline(0.83, color='gray', ls='--', lw=1)
ax[0].text(20, 0.833, 'pre-registered gate 0.83', fontsize=8, color='gray')
ax[0].axhline(0.79, color='#999', ls=':', lw=1.2)
ax[0].text(20, 0.777, 'stop-loss 0.79', fontsize=8, color='#999')
ax[0].set_ylim(0.15, 0.88)
ax[0].set_xlabel('epoch')
ax[0].set_ylabel('val_mean_dice')
ax[0].set_title('Full curve (z96 stops at ep340)', fontsize=10.5, pad=8)
ax[0].legend(fontsize=9, loc='lower right')
ax[0].grid(alpha=0.25)

ax[1].set_xlim(180, 360)
ax[1].set_ylim(0.72, 0.82)
ax[1].axhline(0.83, color='gray', ls='--', lw=1)
ax[1].axhline(0.79, color='#999', ls=':', lw=1.2)
ax[1].set_xlabel('epoch')
ax[1].set_title('ep180-360 zoom: lead only +0.005~0.014', fontsize=10, pad=8)
ax[1].legend(fontsize=8, loc='lower right')
ax[1].grid(alpha=0.25)

fig.suptitle('z-view 64 -> 96 ablation: curve lifts only slightly, no new peak',
             fontsize=12.5, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.93])
out = base + 'logs/z96_curve_compare.png'
fig.savefig(out, dpi=135, bbox_inches='tight')
print('saved', out)
