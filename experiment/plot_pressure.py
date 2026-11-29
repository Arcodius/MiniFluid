"""Residual vs. GPU time figure from pressure_bench output."""
from pathlib import Path
HERE = Path(__file__).resolve().parent
RES, DOC = HERE / 'results', HERE.parent / 'doc'
import csv, sys
from collections import defaultdict
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else RES / 'pressure_128.csv')))
c = defaultdict(list)
for r in rows:
    if r['start'] == 'warm' and float(r['gpu_ms']) > 0:
        c[r['method']].append((float(r['gpu_ms']), float(r['rel_residual_l2'])))
series = [('multigrid V(2;2)', 'Multigrid V-cycle (6 levels)', '#257de0'),
          ('red-black SOR w=1.9', 'Red-black SOR, ω = 1.9', '#00b894'),
          ('red-black GS', 'Red-black Gauss–Seidel', '#f2a600'),
          ('Jacobi', 'Jacobi', '#f47230')]
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK})
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
for key, label, col in series:
    pts = [p for p in c[key] if p[0] <= 1000]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=2, label=label)
target = c['multigrid V(2;2)'][1][1]  # exactly what 2 V-cycles reach
ax.axhline(target, color=INK2, lw=1, ls='--')
ax.text(990, target * 0.8,'residual after the 2 V-cycles\nused in each simulation step', color=INK2, fontsize=8.5, ha='right', va='top')
for key, label, col in series:
    hit = next(p for p in c[key] if p[1] <= target)
    ax.plot([hit[0]], [target], 'o', color=col, ms=8, mec='white', mew=2, zorder=5)
    off = {'red-black GS': (-6, -16, 'right'), 'Jacobi': (6, 7, 'left')}.get(key, (0, 9, 'center'))
    ax.annotate(f'{hit[0]:.1f} ms', (hit[0], target), textcoords='offset points', xytext=off[:2], ha=off[2], fontsize=8.5, color=INK)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('Cumulative GPU time (ms)'); ax.set_ylabel('Relative residual  ‖b − Ap‖ / ‖b‖')
ax.set_title('Pressure solve on one real frame (128×192×128, warm start)', loc='left', color=INK)
ax.legend(frameon=False, fontsize=9, loc='lower left')
fig.tight_layout(); fig.savefig(sys.argv[2] if len(sys.argv) > 2 else DOC / 'pressure-convergence.png', dpi=150, facecolor='white'); print('saved')
