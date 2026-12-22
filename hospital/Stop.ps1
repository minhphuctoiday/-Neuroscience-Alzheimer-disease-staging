$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$expected=(Resolve-Path -LiteralPath ".venv\Scripts\python.exe").Path
$process=Get-Process -Id ([int](Get-Content private/server.pid)) -ErrorAction SilentlyContinue
if ($process -and $process.Path -eq $expected) {
  $child=Get-CimInstance Win32_Process -Filter "ParentProcessId = $($process.Id)" | Where-Object { $_.CommandLine -match 'launch.py' -and $_.Name -eq 'python.exe' }
  foreach($c in $child){ Stop-Process -Id $c.ProcessId }
  if (!$process.WaitForExit(4000)) { Stop-Process -Id $process.Id }
}
.\.venv\Scripts\python.exe launch.py stop
