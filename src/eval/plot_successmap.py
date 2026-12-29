"""成功マップの図(再学習の前後を並べる)を作る。

使い方:  python plot_successmap.py 前のCSV 後のCSV 出力.png
CSV は sweep.py が results/ に書く(列: mass_kg, shift_m, success, rotation_deg)。
"""
import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

for p in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc']:
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=p).get_name()
        break


def load(path):
    rows = list(csv.DictReader(open(path)))
    masses = sorted({float(r['mass_kg']) for r in rows})
    shifts = sorted({float(r['shift_m']) for r in rows})
    grid = {(float(r['mass_kg']), float(r['shift_m'])): int(r['success']) for r in rows}
    return masses, shifts, grid


def draw(ax, path, title):
    masses, shifts, grid = load(path)
    ok = sum(grid.values())
    for i, m in enumerate(masses):
        for j, s in enumerate(shifts):
            good = grid[(m, s)]
            ax.add_patch(plt.Rectangle((j, i), 1, 1, color='#2e8b57' if good else '#c0392b', ec='white', lw=2))
            ax.text(j + .5, i + .5, 'O' if good else 'x', ha='center', va='center', color='white', fontsize=16, weight='bold')
    ax.set_xlim(0, len(shifts)); ax.set_ylim(len(masses), 0)
    ax.set_xticks([j + .5 for j in range(len(shifts))]); ax.set_xticklabels([f'{s * 100:+.0f}' for s in shifts])
    ax.set_yticks([i + .5 for i in range(len(masses))]); ax.set_yticklabels([f'{m:g}' for m in masses])
    ax.set_xlabel('重心の前後ずれ [cm](+が前)'); ax.set_title(f'{title}  成功 {ok}/{len(grid)}')


fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
draw(axes[0], sys.argv[1], '再学習の前(stand 1600)')
draw(axes[1], sys.argv[2], '再学習の後(wide 2100)')
axes[0].set_ylabel('追加質量 [kg]')
fig.suptitle('荷物(数値の近似)でのバク宙の成功マップ', fontsize=14)
fig.tight_layout()
fig.savefig(sys.argv[3], dpi=160)
print('ok', sys.argv[3])
