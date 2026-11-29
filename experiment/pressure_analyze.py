"""Prints the GPU time each pressure solver needs to reach the multigrid residual, 1e-3 and 1e-4."""
from pathlib import Path
HERE = Path(__file__).resolve().parent
RES, DOC = HERE / 'results', HERE.parent / 'doc'
import csv, sys
from collections import defaultdict
rows=list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else RES / 'pressure_128.csv')))
c=defaultdict(list)
for r in rows: c[(r['start'],r['method'])].append((int(r['iterations']),float(r['gpu_ms']),float(r['rel_residual_l2']),float(r['rel_residual_max'])))
mg='multigrid V(2;2)'
for s in ('warm','cold'):
    print(s, 'MG per cycle:', [(i,round(t,2),f'{l2:.3g}') for i,t,l2,_ in c[(s,mg)][:8]])
mg2=[x for x in c[('warm',mg)] if x[0]==2][0]
print('MG warm 2 cycles:', mg2)
for target in [mg2[2], 1e-3, 1e-4]:
    print(f'\n target rel L2 <= {target:.3g}')
    for k,v in c.items():
        hit=next((x for x in v if x[2]<=target), None)
        print('  ',k, f'iters={hit[0]} ms={hit[1]:.2f}' if hit else f'not reached (best {min(x[2] for x in v):.3g} after {v[-1][1]:.0f} ms)')
