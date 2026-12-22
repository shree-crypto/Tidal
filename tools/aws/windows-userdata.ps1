<powershell>
# SPDX-License-Identifier: AGPL-3.0-only
# Tidal AWS test, Windows Server (c6id.2xlarge). Filled in by launch.py.
# Runs the laptop kit, uploads its results, then shuts down (the instance terminates). Hard stop after 3 h.
shutdown /s /t 10800
$ErrorActionPreference = 'Continue'
$KitUrl = '__KIT_URL__'; $PutRes = '__PUT_RES__'; $PutLog = '__PUT_LOG__'
Start-Transcript C:\tidal-transcript.txt
$d = Get-Disk | Where-Object PartitionStyle -eq 'RAW' | Select-Object -First 1
if($d){ Initialize-Disk -Number $d.Number -PartitionStyle GPT -PassThru | New-Partition -UseMaximumSize -DriveLetter T | Format-Volume -FileSystem NTFS -Confirm:$false | Out-Null; $Root = 'T:\' } else { $Root = 'C:\' }
$Kit = Join-Path $Root 'kit'; New-Item -ItemType Directory -Force $Kit | Out-Null
curl.exe -s -o (Join-Path $Root 'kit.zip') $KitUrl
Expand-Archive (Join-Path $Root 'kit.zip') $Kit -Force
& powershell -ExecutionPolicy Bypass -File (Join-Path $Kit 'tidal-laptop.ps1') -Step all -Work (Join-Path $Root 'tidal-kit') -Threads 8
& powershell -ExecutionPolicy Bypass -File (Join-Path $Kit 'tidal-laptop.ps1') -Step quality -Work (Join-Path $Root 'tidal-kit') -Threads 8
Stop-Transcript
Compress-Archive (Join-Path $Root 'tidal-kit\results') (Join-Path $Root 'res.zip') -Force
curl.exe -s -X PUT -T (Join-Path $Root 'res.zip') $PutRes
curl.exe -s -X PUT -T C:\tidal-transcript.txt $PutLog
shutdown /s /t 0
</powershell>
