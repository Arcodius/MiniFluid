"""Per-stage GPU ms/step for every bench_gpu CSV (plus any in-app --profile-record CSVs given as arguments)."""
from pathlib import Path
HERE = Path(__file__).resolve().parent
RES, DOC = HERE / 'results', HERE.parent / 'doc'
import csv, sys, glob, os, statistics as st
def load(p):
    lines=[l for l in open(p,encoding='utf-8') if not l.startswith('#') and l.strip()]
    return list(csv.DictReader(lines))
groups={'advect':['gpu_advect_velocity_ms','gpu_advect_scalars_ms'],'sources':['gpu_sources_ms'],'forces':['gpu_forces_ms'],
 'pressure':['gpu_pressure_ms'],'div+proj+bnd':['gpu_divergence_ms','gpu_projection_ms','gpu_boundary_ms']}
stages=['gpu_advect_velocity_ms','gpu_sources_ms','gpu_forces_ms','gpu_boundary_ms','gpu_divergence_ms','gpu_pressure_ms','gpu_projection_ms','gpu_advect_scalars_ms']
files=[RES/f'gpu_{w}.csv' for w in (32,64,96,128,160,192,224)]+[RES/'gpu_128_rep.csv']+sys.argv[1:]  # extra args: in-app recordings
print('file'.ljust(18),' '.join(s.replace('gpu_','').replace('_ms','')[:9].rjust(9) for s in stages),'  total  | groups', list(groups))
for f in files:
    r=[x for x in load(f) if x['sim_steps']=='1']  # one step per frame, so per-frame = per-step
    m={s:st.mean(float(x[s]) for x in r) for s in stages}
    tot=sum(m.values())
    g={k:sum(m[s] for s in v) for k,v in groups.items()}
    print(Path(f).name[:18].ljust(18),' '.join(f'{m[s]:9.3f}' for s in stages), f'{tot:7.3f} |', ' '.join(f'{v:.3f}' for v in g.values()))
