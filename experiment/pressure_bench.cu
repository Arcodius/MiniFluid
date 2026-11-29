// Test-only harness: compares the app's multigrid V-cycle with single-level red-black GS/SOR and
// Jacobi on the SAME right-hand side (a real step of the Buoyant plume scene).
// It #includes the solver translation unit unchanged to reach its kernels and private state.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <cuda_runtime.h>
#include "fluid_math.h"
#include "grid.h"
#define private public
#include "cuda/cuda_fluid_solver.h"
#undef private
#include "cuda/cuda_fluid_solver.cu"
#include "scene_presets.h"

__global__ void jacobiKernel(GridView3D<float> out, GridView3D<const float> in, GridView3D<const float> rhs,
                             float rhs_scale, float omega, BoundaryWeights weights, GridView3D<const float> solid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= out.nx || j >= out.ny || k >= out.nz) return;
    if (isSolid(solid, i, j, k)) { out(i, j, k) = 0.0f; return; }
    const PoissonNeighbors n = gatherNeighbors(in, i, j, k, weights, solid);
    if (n.count == 0) { out(i, j, k) = 0.0f; return; }
    const float jac = (n.sum - rhs_scale * rhs(i, j, k)) / n.count;
    out(i, j, k) = in(i, j, k) + omega * (jac - in(i, j, k));
}

int main(int argc, char** argv) {
    const int W = argc > 1 ? std::atoi(argv[1]) : 128;
    const int warmup = argc > 2 ? std::atoi(argv[2]) : 600;
    const std::string csvPath = argc > 3 ? argv[3] : "pressure.csv";
    const int maxSweeps = argc > 4 ? std::atoi(argv[4]) : 6000;
    const int nx = W, ny = static_cast<int>(W * 1.5), nz = W;
    const float dt = 1.0f / 60.0f;

    CudaFluidSolver solver(nx, ny, nz, 1.0f / nx, 1.0f);
    solver.setSphereSolid(make_float3(0.5f, 0.75f, 0.5f), 0.25f);
    auto presets = makeScenePresets();
    solver.parameters() = presets[0].parameters;
    solver.setEmitters(presets[0].emitters);
    solver.reset();
    for (int s = 0; s < warmup; ++s) solver.step(dt);
    // The next step up to the pressure solve: divergence_ is the right-hand side, pressure the warm start.
    solver.advectVelocity(dt);
    solver.addSources(dt);
    solver.addForces(dt);
    solver.enforceBoundaryVelocity();
    solver.computeDivergence();
    CUDA_CHECK(cudaDeviceSynchronize());

    const float h = solver.spacing();
    std::vector<PoissonLevel> levels;  // Same construction as CudaFluidSolver::solvePressure
    levels.push_back(PoissonLevel{solver.macgrid_.pressure().view(), constView(solver.divergence_), GridView3D<float>(),
        solver.residual_.view(), constView(solver.solid_), h * h * solver.macgrid_.rho() / dt, boundaryWeights(solver.params_, 1.0f)});
    float ratio = 1.0f;
    for (auto& level : solver.coarse_levels_) {
        ratio *= 2.0f;
        levels.push_back(PoissonLevel{level.pressure.view(), constView(level.rhs), level.rhs.view(),
            level.residual.view(), constView(level.solid), 4.0f, boundaryWeights(solver.params_, ratio)});
    }
    const PoissonLevel& L0 = levels[0];
    GridView3D<float> P = L0.pressure;
    const size_t N = P.size();
    DeviceGrid3D warm(nx, ny, nz), temp(nx, ny, nz), scratch(nx, ny, nz);
    CUDA_CHECK(cudaMemcpy(warm.view().data, P.data, N * sizeof(float), cudaMemcpyDeviceToDevice));
    std::vector<float> host(N);
    const dim3 threads(8, 8, 4);
    const dim3 blocks = blocksFor(nx, ny, nz, threads);

    auto residualNorm = [&]() {
        residualKernel<<<blocks, threads>>>(scratch.view(), GridView3D<const float>(P.data, nx, ny, nz),
            L0.rhs, L0.rhs_scale, L0.weights, L0.solid);
        CUDA_CHECK(cudaMemcpy(host.data(), scratch.view().data, N * sizeof(float), cudaMemcpyDeviceToHost));
        double s = 0, m = 0;
        for (float r : host) { s += double(r) * r; m = std::max(m, double(std::abs(r))); }
        return std::make_pair(std::sqrt(s), m);
    };
    // ||b||: the residual of p = 0.
    CUDA_CHECK(cudaMemset(P.data, 0, N * sizeof(float)));
    const auto b = residualNorm();

    FILE* csv = std::fopen(csvPath.c_str(), "w");
    std::fprintf(csv, "grid,start,method,iterations,gpu_ms,rel_residual_l2,rel_residual_max\n");
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    struct Method { std::string name; int itersPerUnit; int maxUnits; std::function<void()> unit; };
    std::vector<Method> methods = {
        {"multigrid V(2;2)", 1, 40, [&] { vCycle(levels, 0); }},
        {"red-black GS", 1, maxSweeps, [&] { smooth(L0, 1, 1.0f); }},
        {"red-black SOR w=1.9", 1, maxSweeps, [&] { smooth(L0, 1, 1.9f); }},
        {"red-black SOR w=1.97", 1, maxSweeps, [&] { smooth(L0, 1, 1.97f); }},
        {"Jacobi", 2, maxSweeps / 2, [&] {
            jacobiKernel<<<blocks, threads>>>(temp.view(), GridView3D<const float>(P.data, nx, ny, nz), L0.rhs, L0.rhs_scale, 1.0f, L0.weights, L0.solid);
            jacobiKernel<<<blocks, threads>>>(P, constView(temp), L0.rhs, L0.rhs_scale, 1.0f, L0.weights, L0.solid); }},
    };
    char grid[64];
    std::snprintf(grid, sizeof(grid), "%dx%dx%d", nx, ny, nz);
    for (int start = 0; start < 2; ++start) {
        const char* startName = start == 0 ? "warm" : "cold";
        for (auto& m : methods) {
            if (start == 0) CUDA_CHECK(cudaMemcpy(P.data, warm.view().data, N * sizeof(float), cudaMemcpyDeviceToDevice));
            else CUDA_CHECK(cudaMemset(P.data, 0, N * sizeof(float)));
            auto r = residualNorm();
            std::fprintf(csv, "%s,%s,%s,0,0,%.6g,%.6g\n", grid, startName, m.name.c_str(), r.first / b.first, r.second / b.second);
            double ms = 0;
            int units = 0, next = 1;
            while (units < m.maxUnits) {
                const int batch = next - units;  // Time a batch of units; measure the residual outside the timing.
                CUDA_CHECK(cudaEventRecord(e0));
                for (int u = 0; u < batch; ++u) m.unit();
                CUDA_CHECK(cudaEventRecord(e1));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float t = 0;
                CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
                ms += t;
                units = next;
                r = residualNorm();
                std::fprintf(csv, "%s,%s,%s,%d,%.4f,%.6g,%.6g\n", grid, startName, m.name.c_str(), units * m.itersPerUnit, ms, r.first / b.first, r.second / b.second);
                next = std::min(m.maxUnits, std::max(units + 1, static_cast<int>(units * 1.15)));
            }
            std::printf("%s %s %-22s %6d iters %9.2f ms  rel L2 %.3g\n", grid, startName, m.name.c_str(), units * m.itersPerUnit, ms, r.first / b.first);
        }
    }
    std::fclose(csv);
    return 0;
}
