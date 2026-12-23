# SPDX-License-Identifier: AGPL-3.0-only
<#
Short test of the NPU in an AMD Ryzen AI laptop (XDNA 2: Ryzen AI 300 series), about 3 minutes.

  powershell -ExecutionPolicy Bypass -File .\tidal-npu.ps1

Downloads nothing, installs nothing and changes no settings. It needs tidal.exe next to this file
and, for the prompt test, the OLMoE pack that tidal-laptop.ps1 made in the work folder. The only
thing it may ask for is a newer NPU driver, which you would install yourself. Results: npu.json
and npu.log in the work folder's results.
#>
param(
  [string]$Work = $(if(Test-Path 'X:\'){ 'X:\tidal-kit' } else { "$env:USERPROFILE\tidal-kit" })
)
$ErrorActionPreference = 'Stop'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Tidal = Join-Path $Here 'tidal.exe'
$Pack = Join-Path $Work 'pack-olmoe'
$Res = Join-Path $Work 'results'
$MinDriver = [version]'32.0.203.311' # what FastFlowLM's NPU programs ask for
if(!(Test-Path $Tidal)){ throw "tidal.exe is not next to this script ($Here)" }
New-Item -ItemType Directory -Force $Res | Out-Null
$Log = Join-Path $Res 'npu.log'
function Log($m){ $l = "[$(Get-Date -Format HH:mm:ss)] $m"; Write-Host $l; Add-Content $Log $l }

Log "$(& $Tidal --version)"
$npu = Get-CimInstance Win32_PnPSignedDriver | Where-Object { $_.DeviceName -match 'NPU Compute Accelerator' } | Select-Object -First 1
if(!$npu){ Log 'No AMD NPU driver found. The NPU test needs it: see AMD''s Ryzen AI driver page or Windows Update.'; exit 2 }
Log "NPU driver $($npu.DriverVersion)"
if([version]$npu.DriverVersion -lt $MinDriver){ Log "This driver is older than $MinDriver. The test may fail; a newer one comes from ASUS, AMD or Windows Update." }

$argv = @('npu')
$free = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1e6,1)
if(!(Test-Path (Join-Path $Pack 'tidal.json'))){ Log "No OLMoE pack in $Pack; testing the NPU alone" }
elseif($free -lt 9){ Log "Only $free GB of RAM free, the prompt test needs 9. Testing the NPU alone; close other apps to run it" }
else { $argv += @('--pack',"`"$Pack`"",'--cache-mb','1700') }
$out = Join-Path $Res 'npu.json'; $err = Join-Path $Res 'npu.err'
$p = Start-Process $Tidal -ArgumentList $argv -NoNewWindow -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
$null = $p.Handle # without this, Windows PowerShell leaves ExitCode empty
# a wrong instruction can hang the NPU; Windows resets it when the program ends
if(!$p.WaitForExit(600000)){ $p.Kill(); Log 'Stopped after 10 minutes'; exit 1 }
Get-Content $err | ForEach-Object { Log "  $_" }
if($p.ExitCode -ne 0){ Log "The test failed (exit $($p.ExitCode))"; exit 1 }
Log "Done. Results: $out"
