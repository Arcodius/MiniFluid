# Benchmark harnesses for the CUDA solver. They compile the solver sources in ../src unchanged.
#   cmake -S experiment -B experiment/build -G "Visual Studio 18 2026"
#   cmake --build experiment/build --config Release
# The CUDA architecture defaults to 75, the value the main build uses, so timings are comparable.
cmake_minimum_required(VERSION 3.20)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()
project(MiniFluidExperiments LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 17)

set(MF ${CMAKE_CURRENT_SOURCE_DIR}/..)
# The solver needs DirectXTK12 (SimpleMath). Reuse the library from the main Release build.
set(MINIFLUID_BUILD_DIR ${MF}/build/Release CACHE PATH "Main MiniFluid build directory (for DirectXTK12.lib)")

set(SOLVER_SUPPORT
    ${MF}/src/cuda/cuda_check.cpp
    ${MF}/src/profile/profiler.cpp
    ${MF}/src/scene_presets.cpp
    ${MF}/src/grid.cpp
    ${MF}/src/fluid_math.cpp)

function(add_bench name)
    add_executable(${name} ${ARGN} ${SOLVER_SUPPORT})
    target_include_directories(${name} PRIVATE ${MF}/src ${MF}/external/DirectXTK12/Inc)
    target_link_libraries(${name} PRIVATE ${MINIFLUID_BUILD_DIR}/lib/Release/DirectXTK12.lib)
    target_compile_definitions(${name} PRIVATE NOMINMAX)
    set_target_properties(${name} PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endfunction()

# Step time per stage at any grid size (headless, the app's CUDA-event profiler).
add_bench(bench_gpu bench_gpu.cpp ${MF}/src/cuda/cuda_fluid_solver.cu)
# Multigrid vs. red-black GS/SOR vs. Jacobi on one real right-hand side.
# pressure_bench.cu #includes cuda_fluid_solver.cu itself, so that file is not listed again.
add_bench(pressure_bench pressure_bench.cu)
