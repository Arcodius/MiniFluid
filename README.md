# MiniFluid: Real-Time 3D Smoke Simulation and Volume Rendering on the GPU

*CSCI 596 Final Project (preliminary)*

MiniFluid is an interactive smoke simulator written in C++ and CUDA. It solves the incompressible Euler equations on a 3D grid with about 3.1 million cells (128 × 192 × 128), and it renders the smoke with lighting and shadows, all on the GPU, at interactive frame rates.

<table align="center">
  <tr>
    <td align="center" width="25%"><a href="doc/scene1.gif"><img src="doc/scene1.gif" alt="Buoyant plume" width="100%"></a><br><em>Buoyant plume</em></td>
    <td align="center" width="25%"><a href="doc/scene2.gif"><img src="doc/scene2.gif" alt="Colliding jets" width="100%"></a><br><em>Colliding jets</em></td>
    <td align="center" width="25%"><a href="doc/scene3.gif"><img src="doc/scene3.gif" alt="Smoke rings" width="100%"></a><br><em>Smoke rings</em></td>
    <td align="center" width="25%"><a href="doc/scene4.gif"><img src="doc/scene4.gif" alt="Wandering source" width="100%"></a><br><em>Wandering source</em></td>
  </tr>
  <tr>
    <td align="center" width="25%"><a href="doc/scene6.gif"><img src="doc/scene6.gif" alt="Leapfrogging vortex rings" width="100%"></a><br><em>Leapfrogging vortex rings</em></td>
    <td align="center" width="25%"><a href="doc/scene7.gif"><img src="doc/scene7.gif" alt="Colliding smoke spheres" width="100%"></a><br><em>Colliding smoke spheres</em></td>
    <td align="center" width="25%"><a href="doc/scene8.gif"><img src="doc/scene8.gif" alt="Flow past twin spheres" width="100%"></a><br><em>Flow past twin spheres</em></td>
    <td align="center" width="25%"><a href="doc/scene9.gif"><img src="doc/scene9.gif" alt="Twin orbiting plumes" width="100%"></a><br><em>Twin orbiting plumes</em></td>
  </tr>
</table>

## Problem

Grid-based fluid simulation is expensive. Every time step advects several fields over millions of cells and then solves a Poisson equation for pressure, the step that keeps the flow incompressible. A single-threaded CPU solver takes seconds per step at this resolution. Rendering the result adds more work, because each pixel marches a ray through the volume and each sample needs the light reaching it through the smoke.

**Goal:** run both the simulation and the lit volume rendering at real-time rates (≥ 60 simulation steps/s) by mapping every stage onto the GPU with CUDA, and measure where the time goes.

## Method

### Simulation (one CUDA step)

The solver uses a staggered MAC grid. Velocity components live on cell faces; pressure, smoke density and temperature live at cell centers.

1. **Advect velocity:** semi-Lagrangian advection with an RK2 (midpoint) backtrace.
2. **Apply emitters:** spherical or disk sources whose density, temperature and velocity are modulated by animated noise.
3. **Add forces:** Boussinesq buoyancy `f = βT − αs` and vorticity confinement, which puts back small swirls that numerical dissipation removes.
4. **Pressure projection:** solve `∇²p = (ρ/Δt) ∇·u*`, then subtract `∇p`, using a warm-started **geometric multigrid V-cycle**.
5. **Advect scalars:** MacCormack advection for density and temperature, with a limiter, so smoke edges stay sharp.

Boundaries are open (smoke leaves through the top and sides) with a solid floor. Static obstacles are described by signed distance fields (SDFs); the default setup places a solid sphere in the domain.

### Parallelization strategy

| Stage | How it is parallelized |
| --- | --- |
| Advection, forces, divergence, gradient | One CUDA thread per cell or face. Every thread is independent (a stencil or gather), so there are no atomics |
| Pressure solve | **Red-black Gauss–Seidel** smoothing: same-color cells do not depend on each other, so each half-sweep updates all of them in parallel. Grids are restricted down to a 4 × 6 × 4 coarse level, and the correction is interpolated back trilinearly. Two V-cycles per step reduce max divergence from ~26 to ~0.06 |
| Diagnostics | GPU parallel reductions (max/RMS divergence, residual, energy, mass), sampled without stalling the pipeline |
| Light volume | One thread per cell marches toward the sun (self-shadowing). Sky occlusion uses a parallel prefix sum along each column. The volume is rebuilt only when the density or the light changes |
| Ray marching | One thread per pixel. Density is bound to a 3D CUDA texture, so the hardware does trilinear filtering |
| Temporal upsampling (TAAU) | The image is ray-marched at 1/N resolution with per-frame sub-pixel jitter. History is reprojected with camera and fluid motion vectors and accumulated at full resolution, with rejection of stale history |
| Display | **CUDA–D3D11 graphics interop**: the finished frame is copied device-to-device into the texture that SDL draws, so it never crosses PCIe to the host and back. The copy is asynchronous, so the CPU no longer stalls on it |

Lighting uses a Henyey–Greenstein phase function, a 3-octave multiple-scattering approximation, sky ambient light, floor shadows and ACES tone mapping.

### Tools

CUDA C++17, C++20, CMake, SDL3 (window and input), Dear ImGui (in-app profiler), CUDA events and Nsight Systems for timing.

## Results (preliminary)

All timings are on an NVIDIA RTX 3070 with the 128 × 192 × 128 grid and a 768 × 768 output, unless noted otherwise. The benchmark harnesses, scripts and raw data are in [`experiment/`](experiment/README.md).

### Simulation cost per step

Buoyant plume scene, running in the app: rendering capped at 60 FPS, simulation unthrottled (about 64 steps/s), 10 s recording (635 steps). Times are CUDA-event averages per step:

| Stage | GPU time (ms) |
| --- | --- |
| Velocity + scalar advection | 2.38 (velocity 0.99 + scalars 1.39) |
| Emitters | 0.33 |
| Forces (buoyancy, vorticity) | 1.22 |
| Pressure solve (2 V-cycles) | 4.13 |
| Divergence, projection, boundaries | 0.70 (0.12 + 0.44 + 0.14) |
| **Total per step** | **8.76** |

- The pressure solve takes 47% of the step and advection takes 27%.
- Not included: the diagnostic reductions (0.95 ms). They only run when the profiler samples a step, which was every frame in this recording.
- A headless run without rendering gives 8.4–8.6 ms/step wall-clock, with each stage within about 3% of the in-app numbers. Rendering in the same frame therefore barely inflates these timings.

### CPU vs. GPU

| Grid | CPU 3D solver (ms/step) | CUDA solver (ms/step) | Speedup |
| --- | --- | --- | --- |
| 64 × 96 × 64 | 316 | 2.18 | ~145× |
| 128 × 192 × 128 | ~3,270 (2,490–4,510 per step) | 8.5 | ~385× |

**How these were measured**

- **CPU:** the `cpu_baseline` branch's `FluidSolver3D`, built in Release (`/O2`), single-threaded, on an Intel i7-11700F. The value is the mean of 3 runs after warm-up. At 128 × 192 × 128 single steps vary widely; most of the variance is in the memory-bound Jacobi solve.
- **CUDA:** headless back-to-back steps of the Buoyant plume scene after a 600-step warm-up, timed wall-clock with one synchronize at the end.

<!-- **Caveat: the two solvers do different work.** The CPU baseline uses forward-Euler semi-Lagrangian advection, no buoyancy or vorticity, density only, no obstacle, and 100 cold-started Jacobi iterations. The CUDA solver adds RK2 backtracing, MacCormack advection of two scalars, forces, a solid sphere and a warm-started multigrid solve. The speedup therefore compares the two implementations as they stand, not the same algorithm. One stage does identical work on both sides: the divergence takes 13–16 ms on the CPU and 0.12 ms on the GPU, about 120×. -->

<p align="center">
  <img src="doc/scaling-cpu-gpu.png" alt="Step time vs. grid size for CPU and CUDA, and CUDA speedup per grid size" width="900">
</p>

- **Small grids (≲ 0.4 M cells):** the GPU is latency-bound. At 32 × 48 × 32, 1.1 ms of the 1.3 ms step is the multigrid solve, which is many small kernel launches.
- **From about 1 M cells upward:** CUDA step time grows linearly, at about 2.6–2.7 ns per cell.
- **Speedup:** it grows from 32× to about 400× and then levels off once the GPU is saturated.
- **Real-time limit:** the largest grid that still fits the 60 steps/s budget is about 160 × 240 × 160 (6.1 M cells, 16.0 ms/step).

### Pressure solver: multigrid vs. single-level relaxation

All methods solve the same Poisson system on the GPU: the right-hand side of one real step of the plume at 128 × 192 × 128 (after 600 steps). They share the same boundary conditions and solids, and start from the same warm-start pressure as the app. Times are CUDA-event GPU time; the residual is measured outside the timed region.

<p align="center">
  <img src="doc/pressure-convergence.png" alt="Relative residual vs. GPU time for multigrid, red-black SOR, red-black Gauss-Seidel and Jacobi" width="760">
</p>

| Method | GPU time to reach the residual of 2 V-cycles (2.7e-3) | Cold start, GPU time to 1e-4 |
| --- | --- | --- |
| **Multigrid V(2,2), 6 levels** | **4.3 ms** (2 cycles) | **12.6 ms** (6 cycles) |
| Red-black SOR, ω = 1.9 | 17.6 ms (~63 sweeps), 4.1× slower | 147 ms |
| Red-black Gauss–Seidel | 49.9 ms (~187 sweeps), 11.7× slower | 1,347 ms |
| Jacobi | 55.7 ms (~326 sweeps), 13× slower | not reached in 1 s (6,000 sweeps) |

- The relaxation methods damp only short-wavelength error. They plateau on the long-wavelength part that the coarse levels remove.
- Sweep counts are approximate (±15%), because the residual was sampled at geometrically spaced iterations.
- Multigrid levels off at about 1e-6, the float32 limit.

### Rendering: effect of TAAU render scale

Paused simulation, ray-march step of 1 cell, 10 s average. Measured before interop was added (host readback into pageable memory):

| Render scale | Ray march (ms) | FPS | 1% low FPS |
| --- | --- | --- | --- |
| 1/1 (native) | 1.67 | 343 | 246 |
| 1/2 | 1.08 | 437 | 325 |
| 1/3 | 0.66 | 542 | 331 |
| 1/4 | 0.60 | 565 | 330 |

<p align="center">
  <img src="doc/taau-quality.png" alt="The same frame rendered at render scales 1/1 to 1/4, with zoomed crops and PSNR/SSIM against native" width="900">
</p>

**Image quality against native, static case.** Each image was taken after 300 pre-rolled steps, with the scene paused and the camera still, after about 4 s of TAAU accumulation. Metrics are computed against the native 1/1 image:

| Render scale | PSNR, full frame (dB) | SSIM, full frame | PSNR, smoke crop (dB) | SSIM, smoke crop |
| --- | --- | --- | --- | --- |
| 1/2 | 58.0 | 0.9995 | 52.6 | 0.999 |
| 1/3 | 50.7 | 0.998 | 45.1 | 0.996 |
| 1/4 | 46.7 | 0.996 | 42.8 | 0.992 |

- These numbers are the best case for TAAU: with nothing moving, history accumulates without limit.
- The visible loss at 1/3 and 1/4 is blockiness along the sphere's silhouette. The smoke itself is low-frequency and survives well.
- Quality during camera or fluid motion has not been measured yet.

### Rendering: host readback vs. CUDA–D3D11 interop

Originally every frame was copied to the host (`cudaMemcpy`), then uploaded back to the GPU into the SDL texture. With interop, CUDA writes into that texture directly.

**Before and after.** Same settings as the table above. The "before" column is the pageable-memory build, so the gain includes switching the host buffer to pinned memory as well as interop:

| Render scale | Frame time, before (ms) | Frame time, interop (ms) | FPS, before → interop | Speedup |
| --- | --- | --- | --- | --- |
| 1/1 (native) | 2.92 | 1.39 | 343 → 717 | 2.1× |
| 1/2 | 2.29 | 1.01 | 437 → 992 | 2.3× |
| 1/3 | 1.85 | 0.93 | 542 → 1075 | 2.0× |
| 1/4 | 1.77 | 0.88 | 565 → 1136 | 2.0× |

**Interop alone (controlled A/B).** One build, run with and without `--no-interop` (pinned-memory readback). Runs alternated A/B/A/B, twice per mode. Each run pre-rolls 300 steps, then stays paused with the render limit off for 10 s. GPU clocks were logged with `nvidia-smi`.

| Render scale | Frame time, readback (ms) | Frame time, interop (ms) | Speedup | Ray march, readback → interop (ms) |
| --- | --- | --- | --- | --- |
| 1/1 (native) | 2.08 | 1.52 | 1.37× | 1.07 → 0.74 |
| 1/4 | 1.51 | 0.90 | 1.68× | 0.56 → 0.24 |

- **Copy and upload:** readback dropped from 0.25–0.27 ms (pinned) to 0.017 ms, and upload from 0.27–0.29 ms to 0.09–0.14 ms.
- **No CPU stall:** the CPU no longer waits on the copy, so the UI and present overlap with GPU work.
- **Ray march also got faster, though its kernel did not change.** It is not a clock effect: both modes held the same 1935–1950 MHz (P2). The likely cause is that, with readback, the previous frame's D3D11 work (texture upload, draw, present) is still on the GPU when the next ray march starts. The two contexts then time-slice, and the CUDA event timing includes that time. Not yet confirmed with Nsight Systems.
- **1% low:** above about 1000 FPS, 1% low FPS depends on occasional present stalls of about 3 ms, not on rendering cost.

### Expected results

- The whole simulation step runs in a few milliseconds, which leaves room for real-time simulation plus rendering.
- The CUDA solver runs orders of magnitude faster than the CPU reference solver, and the speedup grows with grid size.
- The multigrid pressure solve keeps divergence low at a fixed, small cost per step. Plain Jacobi iteration would need many more iterations for the same result.
- TAAU lowers ray-marching cost by about 3× with little visible loss in quality.

## Build and Run

**Requirements:** Windows, an NVIDIA GPU, CUDA Toolkit, Visual Studio 2026 (C++ workload), CMake ≥ 3.21 and Git.

```powershell
git clone --recurse-submodules https://github.com/Arcodius/MiniFluid.git
cd MiniFluid
# If external/SDL is empty:
git clone https://github.com/libsdl-org/SDL.git external/SDL

cmake --preset release
cmake --build --preset release
.\build\Release\Release\MiniFluid.exe
```

For older (Pascal) GPUs, use the `-laptop` presets (CUDA 12.9, v143 toolset, `sm_61`).

**Useful options**

| Option | Effect |
| --- | --- |
| `--preset <1-9>` | Start with the given scene (see the scene list below) |
| `--capture <steps> [file.png]` | Simulate `<steps>` steps offline, save one frame, print timings and exit |
| `--start-steps <N>` / `--exit-steps <M>` | Pre-roll `N` steps, then start paused / exit after `M` steps |
| `--profile` / `--profile-record <file.csv>` | Open the profiler / record per-frame timings to CSV |
| `--no-interop` | Use the host readback path instead of CUDA–D3D11 interop (for comparison, or when interop is unavailable) |
| `--render-scale <1-4>` | Ray-march at 1/N resolution (TAAU) |
| `--no-render-limit` | Start with the render frame-rate limit off |
| `--exit-after <seconds>` | Exit after this much wall-clock time, also while paused (unattended benchmarks) |

`python src/log_profile.py <file.csv>` summarizes a recording and plots charts of it.

**Controls:** `WASD` + right-drag moves the camera · `1`–`9` change the scene · `Space` pauses · `R` resets · arrow keys / `PgUp` / `PgDn` move the sun · `L` toggles lit/unlit · `F` toggles emission · `P` saves a screenshot.

**Panels:** a tab bar across the top holds the panels: `F3` Scene, `F2` Render (frame rate, quality, lighting), `F1` Profiler. Pressing the key of the open tab, or clicking it, folds the panel; `F4` hides the bar.

**Editing the scene:** the Scene tab adds, duplicates and deletes solids (sphere, box, capsule, cylinder, ellipsoid; up to 16) and smoke emitters (up to 8), and edits their parameters. Left-click an object in the view to select it: it gets an outline and a translation gizmo. Drag an arrow to move along one axis, a square to move in that plane, the center dot or the object itself to move in the view plane. `Delete` removes the selection, `Ctrl+D` duplicates it. A dragged solid moves at most *Max solid speed* cells per step and pushes the smoke: the faces next to it take its velocity, so the pressure solve sends the fluid around it.

**Scenes**

| Key | Scene | What it shows |
| --- | --- | --- |
| `1` | Buoyant plume | A hot plume rising into a sphere |
| `2` | Colliding jets | Two horizontal jets meeting below the sphere |
| `3` | Smoke rings | Periodic puffs rolling up into vortex rings |
| `4` | Wandering source | A plume whose source circles the floor |
| `5` | Head-on vortex rings | Two rings fired at each other: they slow down, widen and spread sideways |
| `6` | Leapfrogging vortex rings | Two coaxial rings fired one after the other take turns passing through each other |
| `7` | Colliding smoke spheres | Two puffs shot at each other flatten into a sheet that rolls up at its rim |
| `8` | Flow past twin spheres | A stream dyed in four bands, split and mixed by two spheres side by side |
| `9` | Twin orbiting plumes | Two sources half a turn apart wind into a double helix |

Scenes 5–9 use colored smoke. The solver then also advects a density-weighted RGB color (only while some emitter is not white, so the other scenes cost nothing extra), and the renderer tints the scattered light by it.

## Repository Layout

```text
src/
├── main.cpp                # App loop, controls, command-line options
├── scene_presets.*         # Built-in scenes
├── editor/                 # Scene editor: picking, gizmo, solid and emitter panels
├── geometry/               # Solid shapes and their signed distance functions
├── fluid_solver_2d/3d.*    # CPU reference solvers
├── profile/                # Frame profiler and ImGui window
├── log_profile.py          # Profiler CSV analysis
└── cuda/
    ├── cuda_fluid_solver.* # CUDA simulation and multigrid pressure solve
    └── cuda_renderer.*     # Light volume, ray marching, TAAU
experiment/                 # Benchmark harnesses, run scripts, raw results
```

## References

1. R. Fedkiw, J. Stam, H. W. Jensen. *Visual Simulation of Smoke.* SIGGRAPH 2001.
2. R. Bridson. *Fluid Simulation for Computer Graphics*, 2nd ed. CRC Press, 2015.
3. A. Selle et al. *An Unconditionally Stable MacCormack Method.* J. Sci. Comput., 2008.
4. B. Karis. *High-Quality Temporal Supersampling.* SIGGRAPH 2014 Advances in Real-Time Rendering.
