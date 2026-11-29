# Runs the grid-size sweeps behind the "CPU vs. GPU" section of the README and the pressure-solver comparison.
# Build first (see README.md in this folder). Run the CPU and GPU parts one after the other, never in parallel.
param(
    [switch]$Gpu,
    [switch]$Cpu,
    [switch]$Pressure
)
$bin = Join-Path $PSScriptRoot "build\Release"
$res = Join-Path $PSScriptRoot "results"
New-Item -ItemType Directory -Force $res | Out-Null

if ($Gpu) {
    # 600 warm-up steps (10 s of simulated time), then 300 measured steps per grid width.
    Remove-Item "$res\gpu_sweep.txt" -ErrorAction SilentlyContinue
    foreach ($w in 32, 64, 96, 128, 160, 192, 224) {
        & "$bin\bench_gpu.exe" $w 600 300 "$res\gpu_$w.csv" | Out-File -Append -Encoding utf8 "$res\gpu_sweep.txt"
    }
    & "$bin\bench_gpu.exe" 128 600 300 "$res\gpu_128_rep.csv" | Out-File -Append -Encoding utf8 "$res\gpu_sweep.txt"
}

if ($Cpu) {
    # Warm-up / measured steps per grid width. Single steps at large grids vary by up to ±30 %.
    $cpuExe = Join-Path $PSScriptRoot "build\bench_cpu.exe"
    $plan = @{32 = @(20, 20); 64 = @(10, 10); 96 = @(5, 5); 128 = @(5, 5); 160 = @(3, 3); 192 = @(3, 3); 224 = @(2, 3)}
    Remove-Item "$res\cpu_sweep.txt" -ErrorAction SilentlyContinue
    foreach ($w in 32, 64, 96, 128, 160, 192, 224) {
        "=== $w warm=$($plan[$w][0])" | Out-File -Append -Encoding utf8 "$res\cpu_sweep.txt"
        & $cpuExe $w $plan[$w][0] $plan[$w][1] | Out-File -Append -Encoding utf8 "$res\cpu_sweep.txt"
    }
}

if ($Pressure) {
    & "$bin\pressure_bench.exe" 128 600 "$res\pressure_128.csv" 6000
}
