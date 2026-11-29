# Builds bench_cpu.exe against the CPU reference solver of the cpu_baseline branch (Release, /O2, single-threaded).
#   .\experiment\build_cpu.ps1 -CpuSrc D:\Projects\MiniFluid-cpu\MiniFluid\src
# CpuSrc is the src folder of a cpu_baseline checkout (e.g. a git worktree).
param(
    [Parameter(Mandatory = $true)][string]$CpuSrc,
    [string]$Vs = "C:\Program Files\Microsoft Visual Studio\18\Community"
)
$out = Join-Path $PSScriptRoot "build"
New-Item -ItemType Directory -Force $out | Out-Null
$src = Join-Path $PSScriptRoot "bench_cpu.cpp"
# /FI pulls in the solver header by absolute path; the branch's src/math.h must not be on the include path.
$cmd = "`"$Vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && cd /d `"$out`" && cl /nologo /O2 /Ob2 /DNDEBUG /EHsc /std:c++20 " +
       "/FI`"$CpuSrc\fluid_solver_3d.h`" `"$src`" `"$CpuSrc\fluid_solver_3d.cpp`" `"$CpuSrc\grid.cpp`" `"$CpuSrc\math.cpp`" /Fe:bench_cpu.exe"
cmd /c $cmd
