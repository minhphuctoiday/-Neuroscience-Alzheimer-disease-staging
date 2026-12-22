$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
if (!(Test-Path private)){New-Item -ItemType Directory private | Out-Null}
$url = 'http://127.0.0.1:8765'
function Test-HospitalApp {
  try { return (Invoke-WebRequest "$url/" -UseBasicParsing -TimeoutSec 2).Content.Contains('bv-mri-local') } catch { return $false }
}
if (-not (Test-HospitalApp)) {
 $proc = Start-Process -FilePath "$PSScriptRoot\.venv\Scripts\python.exe" -ArgumentList '-u','launch.py' -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput "$PSScriptRoot\private\server.log" -RedirectStandardError "$PSScriptRoot\private\error.log"
 $proc.Id | Set-Content private/server.pid
 for ($i=0;$i -lt 45;$i++) {
   Start-Sleep -Seconds 1
   if (Test-HospitalApp) { break }
   if ($proc.HasExited){ break }
 }
}
if (-not (Test-HospitalApp)) {Get-Content private/server.log,private/error.log -Tail 20; throw 'Startup failed.'}
Write-Output $url
