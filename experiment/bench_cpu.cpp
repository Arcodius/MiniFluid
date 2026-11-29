// Headless benchmark of the cpu_baseline FluidSolver3D::step (single-threaded).
// The solver's TIME() macro calls write_to_log; this file supplies it and accumulates per stage.
// usage: bench_cpu <W> <warmup_steps> <measured_steps>
// FluidSolver3D comes from the cpu_baseline branch; build_cpu.ps1 force-includes its fluid_solver_3d.h (/FI).
// It is not on the include path because that branch has a src/math.h that would shadow <math.h>.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>

static bool gMeasure = false;
static std::map<std::string, double> gStageUs;
static std::vector<std::string> gOrder;
void write_to_log(const std::string& name, float us) {
    if (!gMeasure) return;
    if (!gStageUs.count(name)) gOrder.push_back(name);
    gStageUs[name] += us;
}

int main(int argc, char** argv) {
    const int W = std::atoi(argv[1]);
    const int warmup = std::atoi(argv[2]);
    const int steps = std::atoi(argv[3]);
    const int nx = W, ny = static_cast<int>(W * 1.5), nz = W;
    const float dt = 1.0f / 60.0f;
    auto* solver = new FluidSolver3D(nx, ny, nz, 1.0f / nx, 1.0f);
    for (int s = 0; s < warmup; ++s) solver->step(dt);
    gMeasure = true;
    std::vector<double> per;
    for (int s = 0; s < steps; ++s) {
        auto a = std::chrono::steady_clock::now();
        solver->step(dt);
        auto b = std::chrono::steady_clock::now();
        per.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    double sum = 0, mn = 1e30, mx = 0;
    for (double v : per) { sum += v; mn = v < mn ? v : mn; mx = v > mx ? v : mx; }
    std::printf("\nRESULT grid=%dx%dx%d cells=%d ms_per_step=%.2f min=%.2f max=%.2f steps=%d\n",
                nx, ny, nz, nx * ny * nz, sum / steps, mn, mx, steps);
    // After step(), solver->divergence still holds div(u*) from before the projection.
    auto stats = [&](double& mx, double& rms) {
        mx = 0; double sq = 0;
        for (int k = 0; k < nz; ++k) for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) {
            const double d = solver->divergence(i, j, k); mx = std::max(mx, std::abs(d)); sq += d * d; }
        rms = std::sqrt(sq / (double(nx) * ny * nz)); };
    double bmx, brms, amx, arms;
    stats(bmx, brms);
    solver->computeDivergence();
    stats(amx, arms);
    std::printf("DIV before_max=%.4g before_rms=%.4g after_max=%.4g after_rms=%.4g\n", bmx, brms, amx, arms);
    for (auto& n : gOrder) std::printf("STAGE %s %.3f\n", n.c_str(), gStageUs[n] / 1000.0 / steps);
    return 0;
}
