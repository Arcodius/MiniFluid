// Headless benchmark of CudaFluidSolver::step. Uses the app's own profiler (CUDA events per stage).
// usage: bench_gpu <W> <warmup_steps> <measured_steps> <out.csv> [preset 1-4] [pressure_cycles]
#include "cuda/cuda_fluid_solver.h"
#include "cuda/cuda_check.h"
#include "profile/profiler.h"
#include "scene_presets.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
    if (argc < 5) { std::printf("usage: bench_gpu W warmup steps out.csv [preset] [cycles]\n"); return 1; }
    const int W = std::atoi(argv[1]);
    const int warmup = std::atoi(argv[2]);
    const int steps = std::atoi(argv[3]);
    const std::string csv = argv[4];
    const int preset = argc > 5 ? std::atoi(argv[5]) - 1 : 0;
    const int nx = W, ny = static_cast<int>(W * 1.5), nz = W;
    const float dt = 1.0f / 60.0f;

    CudaFluidSolver solver(nx, ny, nz, 1.0f / nx, 1.0f);
    solver.setSphereSolid(make_float3(0.5f, 0.75f, 0.5f), 0.25f);  // same order as main.cpp: OnInit, then applyPreset
    auto presets = makeScenePresets();
    solver.parameters() = presets[preset].parameters;
    if (argc > 6) solver.parameters().pressureCycles = std::atoi(argv[6]);
    solver.setEmitters(presets[preset].emitters);
    solver.reset();

    cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    size_t freeB = 0, totalB = 0; CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));

    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    for (int s = 0; s < warmup; ++s) solver.step(dt);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = Clock::now();

    // (a) Wall-clock throughput, profiler off: back-to-back steps, one sync at the end.
    for (int s = 0; s < steps; ++s) solver.step(dt);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t2 = Clock::now();
    const double wallMs = std::chrono::duration<double, std::milli>(t2 - t1).count() / steps;

    // (b) Per-stage GPU time, one profiler frame per step, diagnostics off.
    FrameProfiler& p = profiler();
    p.setDiagnosticsInterval(0);
    p.setMetadata({{"scene", presets[preset].name},
                   {"grid", std::to_string(nx) + "x" + std::to_string(ny) + "x" + std::to_string(nz)},
                   {"dt", std::to_string(dt)},
                   {"pressure_cycles", std::to_string(solver.parameters().pressureCycles)},
                   {"multigrid_levels", std::to_string(solver.multigridLevels())},
                   {"gpu", prop.name}, {"mode", "headless bench_gpu"},
                   {"warmup_steps", std::to_string(warmup + steps)}});
    if (!p.startRecording(csv)) { std::printf("cannot open %s\n", csv.c_str()); return 1; }
    for (int s = 0; s < steps; ++s) {
        p.beginFrame();
        solver.step(dt);
        p.endFrame(1);
    }
    p.stopRecording();

    // (c) One diagnostics sample at the end (quality of the projection at this size).
    p.setWindowVisible(true);
    p.beginFrame();
    solver.requestDiagnostics();
    solver.step(dt);
    p.endFrame(1);
    SolverDiagnostics d{};
    solver.fetchDiagnostics(d);
    double stageSum = 0; float diagMs = 0;
    {
        const FrameRecord& r = p.history().back();
        diagMs = r.gpuMs[static_cast<int>(GpuStage::Diagnostics)];
    }
    std::printf("RESULT grid=%dx%dx%d cells=%d levels=%d wall_ms_per_step=%.4f warmup_s=%.2f vram_used_mib=%zu "
                "div_before_max=%.4g div_after_max=%.4g div_after_rms=%.4g residual=%.4g max_speed=%.4g cfl=%.4g diag_ms=%.3f\n",
                nx, ny, nz, nx * ny * nz, solver.multigridLevels(), wallMs,
                std::chrono::duration<double>(t1 - t0).count(), (totalB - freeB) >> 20,
                d.divergenceBeforeMax, d.divergenceAfterMax, d.divergenceAfterRms, d.pressureResidual, d.maxSpeed, d.cfl, diagMs);
    p.releaseGpuResources();
    return 0;
}
