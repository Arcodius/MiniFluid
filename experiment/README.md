# Experiments

Benchmark harnesses, run scripts and raw results behind the numbers and figures in the main [README](../README.md#results-preliminary). The harnesses compile the solver sources in `../src` unchanged, so they measure the same code the app runs.

| Experiment | Program | Raw results | Figure / analysis |
| --- | --- | --- | --- |
| Step time per stage at grid widths 32–224 (CUDA, headless) | `bench_gpu.cpp` | `results/gpu_<W>.csv`, `results/gpu_sweep.txt` | `stage_table.py`, `plot_scaling.py` |
| Step time per stage, CPU reference solver (`cpu_baseline` branch) | `bench_cpu.cpp` | `results/cpu_sweep.txt`, `results/cpu_pinned_*.txt` | `plot_scaling.py` → `doc/scaling-cpu-gpu.png` |
| Multigrid vs. red-black GS/SOR vs. Jacobi on one right-hand side | `pressure_bench.cu` | `results/pressure_128.csv` | `pressure_analyze.py`, `plot_pressure.py` → `doc/pressure-convergence.png` |
| TAAU image quality per render scale | `taau_shots.ps1` (drives the app) | `results/taau/scale<N>.png` | `plot_taau.py` → `doc/taau-quality.png` |

All results were recorded on an RTX 3070 (driver 617.14) and an i7-11700F.

## Build

The CUDA harnesses link DirectXTK12 from the main Release build, so build the app first (`cmake --preset release`, `cmake --build --preset release`). Then, from the repository root:

```powershell
cmake -S experiment -B experiment/build -G "Visual Studio 18 2026"
cmake --build experiment/build --config Release

# CPU reference: needs a checkout of the cpu_baseline branch, e.g.
#   git worktree add ../MiniFluid-cpu cpu_baseline
.\experiment\build_cpu.ps1 -CpuSrc ..\MiniFluid-cpu\src
```

The CUDA architecture defaults to `75`, the same as the main build, so the timings are comparable. Pass `-DCMAKE_CUDA_ARCHITECTURES=...` to change it (for the laptop, also use the CUDA 12.9 / v143 toolset as in `CMakePresets.json`).

## Run

```powershell
.\experiment\run_sweeps.ps1 -Gpu        # about 2 min
.\experiment\run_sweeps.ps1 -Cpu        # about 6 min, single-threaded
.\experiment\run_sweeps.ps1 -Pressure   # about 15 s
.\experiment\taau_shots.ps1             # starts the app 4 times; leave the window in front
python experiment\plot_scaling.py; python experiment\plot_pressure.py; python experiment\plot_taau.py
```

Run the CPU and GPU sweeps one after the other, not at the same time. The plot scripts write into `doc/` by default.

### Programs

- `bench_gpu <W> <warmup> <steps> <out.csv> [preset 1-4] [pressure cycles]`
  - Grid is W × 1.5W × W, Buoyant plume by default.
  - Prints `wall_ms_per_step`: back-to-back steps, one synchronize at the end, profiler off.
  - Writes per-stage CUDA-event times in the app's profiler CSV format, so `src/log_profile.py` can read them as well.
- `bench_cpu <W> <warmup> <steps>`
  - Hooks the CPU solver's `TIME()` macro to print time per stage.
  - Also prints max/RMS divergence before and after its 100 Jacobi iterations.
- `pressure_bench <W> <warmup> <out.csv> [max sweeps]`
  - Runs the scene for `<warmup>` steps, then stops the next step just before the pressure solve.
  - Solves that system with each method, from the warm start (the previous pressure) and from zero.
  - Records relative residual ‖b − Ap‖/‖b‖ against GPU time.
  - It `#include`s `src/cuda/cuda_fluid_solver.cu` to reach the multigrid internals, with `private` redefined as `public` for the solver header only. This is test code; nothing in `src` is changed.

## Notes

- **CPU timings are noisy.** At 128 × 192 × 128, single steps range from 2.5 to 4.5 s even when pinned to one core. Most of the spread is in the memory-bound Jacobi solve. Report means over several runs.
- **Large grids become unstable.** From 160 × 240 × 160 upward, the plume becomes unstable within 10 s of simulated time (max speed above 19, CFL above 60). Step timings are unaffected, since every stage costs the same whatever the values are.
- **TAAU figures are best-case.** `taau_shots.ps1` captures a paused scene after about 4 s of accumulation, so motion is not covered.
