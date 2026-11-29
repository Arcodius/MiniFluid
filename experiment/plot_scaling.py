"""Figure "step time vs. grid size, CPU vs. GPU" from results/gpu_sweep.txt and results/cpu_sweep.txt."""
from pathlib import Path
HERE = Path(__file__).resolve().parent
RES, DOC = HERE / 'results', HERE.parent / 'doc'
import re, sys, csv, statistics as st
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
out = sys.argv[1] if len(sys.argv) > 1 else DOC / 'scaling-cpu-gpu.png'
gpu = {}
for line in open(RES / 'gpu_sweep.txt', encoding='utf-8-sig'):
    m = re.search(r'grid=(\d+)x\d+x\d+ cells=(\d+).*wall_ms_per_step=([\d.]+)', line)
    if m: gpu.setdefault(int(m[1]), []).append((int(m[2]), float(m[3])))
cpu = {}
for line in open(RES / 'cpu_sweep.txt', encoding='utf-8-sig'):
    m = re.search(r'grid=(\d+)x\d+x\d+ cells=(\d+) ms_per_step=([\d.]+)', line)
    if m: cpu[int(m[1])] = (int(m[2]), float(m[3]))
W = sorted(set(gpu) & set(cpu))
cells = [cpu[w][0] / 1e6 for w in W]
c_ms = [cpu[w][1] for w in W]
g_ms = [st.mean(v for _, v in gpu[w]) for w in W]
print('W cells(M) cpu_ms gpu_ms speedup')
for w, n, c, g in zip(W, cells, c_ms, g_ms): print(w, f'{n:.3f}', f'{c:.1f}', f'{g:.3f}', f'{c/g:.0f}')

BLUE, ORANGE, INK, INK2, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2})
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={'width_ratios': [1.35, 1]})
for ax in (a, b):
    ax.grid(True, which='major', color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
a.plot(cells, c_ms, '-o', color=ORANGE, lw=2, ms=8, mec='white', mew=2, label='CPU, single thread (cpu_baseline)')
a.plot(cells, g_ms, '-o', color=BLUE, lw=2, ms=8, mec='white', mew=2, label='CUDA (RTX 3070)')
a.axhline(1000/60, color=INK2, lw=1, ls='--'); a.text(cells[0], 1000/60*1.15, '60 steps/s budget (16.7 ms)', color=INK2, fontsize=8.5)
a.set_xscale('log'); a.set_yscale('log')
a.set_xlabel('Grid cells (millions)'); a.set_ylabel('Time per simulation step (ms)')
a.set_xticks(cells); a.set_xticklabels([f'{n:.2g}' if n < 1 else f'{n:.1f}' for n in cells], fontsize=8)
a.minorticks_off()
a.text(cells[-1], c_ms[-1]*1.35, 'CPU', color=INK, ha='right', fontsize=9)
a.text(cells[-1], g_ms[-1]*1.35, 'CUDA', color=INK, ha='right', fontsize=9)
a.legend(loc='upper left', frameon=False, fontsize=8.5)
a.set_title('Step time vs. grid size', loc='left', color=INK)
sp = [c / g for c, g in zip(c_ms, g_ms)]
b.bar(range(len(W)), sp, color=BLUE, width=0.7)
for i, v in enumerate(sp): b.text(i, v + 6, f'{v:.0f}×', ha='center', fontsize=8.5, color=INK)
b.set_xticks(range(len(W))); b.set_xticklabels([str(w) for w in W]); b.set_xlabel('Grid width W  (grid is W × 1.5W × W)')
b.set_ylabel('Speedup (CPU time / CUDA time)'); b.set_title('CUDA speedup', loc='left', color=INK)
fig.tight_layout(); fig.savefig(out, dpi=150, facecolor='white'); print('saved', out)
