# Takes one converged screenshot per TAAU render scale: pre-roll 300 steps, stay paused, press P after 4 s.
# Uses the main Release build. The app window must be able to take focus (P is sent as a keystroke).
param([string]$Out = (Join-Path $PSScriptRoot "results\taau"),
      [string]$ExeDir = (Join-Path $PSScriptRoot "..\build\Release\Release"))
$exeDir = (Resolve-Path $ExeDir).Path
$wsh = New-Object -ComObject WScript.Shell
New-Item -ItemType Directory -Force $Out | Out-Null
foreach ($s in 1,2,3,4) {
  $before = @(Get-ChildItem "$exeDir\screenshot_*.png" -ErrorAction SilentlyContinue | ForEach-Object Name)
  $p = Start-Process -FilePath "$exeDir\MiniFluid.exe" -ArgumentList "--start-steps 300 --render-scale $s --exit-after 7" -WorkingDirectory $exeDir -PassThru
  Start-Sleep -Seconds 4
  $null = $wsh.AppActivate($p.Id)
  Start-Sleep -Milliseconds 300
  $wsh.SendKeys("p")
  $p.WaitForExit(15000) | Out-Null
  $new = Get-ChildItem "$exeDir\screenshot_*.png" | Where-Object { $before -notcontains $_.Name }
  if ($new) { Move-Item $new[0].FullName "$Out\scale$s.png" -Force; "scale $s ok" } else { "scale ${s} no screenshot" }
}
