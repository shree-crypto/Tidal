# SPDX-License-Identifier: AGPL-3.0-only
<#
Tidal PC kit. Runs the Tidal engine (tidal.exe, from a release or `cargo build --release`) on this PC and
compares it with llama.cpp on the same model (OLMoE-1B-7B). Nothing is uploaded; results stay in
the results folder.

Run in PowerShell from the folder holding this file and tidal.exe:
  powershell -ExecutionPolicy Bypass -File .\tidal-laptop.ps1 -Step all
Steps: check | setup | pack | bench | gpu | gpuquick | gpusweep | quality | llama | glimmer | power | tasks | summary | all
  all = check, setup, pack, bench, gpu, llama, summary (Tidal's tests don't need llama.cpp; if it can't be downloaded or run, only the comparison is skipped)
  gpu = the same benches with experts on the GPU (llama.cpp's Vulkan code, and Tidal's wgpu shaders once; release tidal.exe has both)   (quality is slower; run it after)
  gpuquick = GPU speed only, on the pack and GGUF already in -Work: downloads nothing. Tidal's whole
             forward pass on the GPU and llama.cpp's Vulkan llama-bench, alternating, -Repeats times, with
             the power state of each round, then one profile of the GPU's shader time. Example:
             .\tidal-laptop.ps1 -Step gpuquick -Work X:\tidal-kit -Repeats 3
  gpusweep = GPU speed only, downloads nothing: Tidal's whole forward pass and llama.cpp's Vulkan
             llama-bench under each of llama.cpp's Vulkan switches in turn (integer-dot matrix-vector on
             or off, fused ops off, cooperative matrices off, host-visible memory off), then the cost of
             one pass of 1-8 tokens in Tidal (both expert kernels) and llama.cpp. About 20 minutes; plug
             the laptop in. Example:
             .\tidal-laptop.ps1 -Step gpusweep -Work X:\tidal-kit
  glimmer = optional: Muse-Glimmer 1.5 30B (dense, 10.7 GB download) on llama.cpp CPU and iGPU
  tasks = optional: tool-call tasks for selective escalation, then 40 of them on battery for energy
Disk: about 25 GB free (14 GB checkpoint, 3.7 GB pack, 6.6 GB GGUF files, 0.2 GB llama.cpp),
plus 11 GB for the optional glimmer step.
#>
param(
  [ValidateSet('check','setup','pack','bench','gpu','gpuquick','gpusweep','quality','llama','glimmer','power','tasks','summary','all')][string]$Step = 'all',
  [string]$Work = "$env:USERPROFILE\tidal-kit",
  [int]$Threads = 4,
  [int]$Tokens = 64,
  [int]$Repeats = 3
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Tidal = Join-Path $Here 'tidal.exe'
$Models = Join-Path $Work 'models'; $Ck = Join-Path $Models 'olmoe'; $Pack = Join-Path $Work 'pack-olmoe'
$Bin = Join-Path $Work 'llama'; $BinVk = Join-Path $Work 'llama-vulkan'; $Res = Join-Path $Work 'results'; $Spill = Join-Path $Work 'spill'
New-Item -ItemType Directory -Force $Work,$Models,$Ck,$Bin,$BinVk,$Res,$Spill | Out-Null
$Text = Join-Path $Work 'eval-text.txt'
function Log($m){ $l = "[$(Get-Date -Format HH:mm:ss)] $m"; Write-Host $l; Add-Content (Join-Path $Res 'log.txt') $l }
function Exe($n, $dir = $Bin){ $p = Get-ChildItem $dir -Recurse -Filter "$n.exe" | Select-Object -First 1; if(!$p){ throw "$n.exe not found, run -Step llama" }; $p.FullName }
function Fetch($url, $out){
  if(Test-Path $out){ return }
  curl.exe -f -L -C - --retry 5 -s -S -o "$out.part" $url
  if($LASTEXITCODE -ne 0){ throw "Download failed: $url (rerun the step to resume)" }
  Move-Item "$out.part" $out
}
# Run `tidal bench`, keep its JSON line, and record peak RAM of the process.
function Run-Tidal([string[]]$argv, $name){
  $out = Join-Path $Res "$name.json"; $err = Join-Path $Res "$name.err"
  $p = Start-Process $Tidal -ArgumentList (@('bench') + $argv) -NoNewWindow -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
  $null = $p.Handle # without this, Windows PowerShell leaves ExitCode empty and every run looks failed
  $peak = 0
  while(-not $p.HasExited){ Start-Sleep -Milliseconds 500; try { $p.Refresh(); if($p.PeakWorkingSet64 -gt $peak){ $peak = $p.PeakWorkingSet64 } } catch {} }
  $p.WaitForExit()
  if($p.ExitCode -ne 0){ Log "  $name failed (exit $($p.ExitCode)); see $err"; return $null }
  $j = Get-Content $out -Raw | ConvertFrom-Json
  $j | Add-Member -NotePropertyName run -NotePropertyValue $name -Force
  $j | Add-Member -NotePropertyName peak_ram_GB -NotePropertyValue ([math]::Round($peak/1e9,2)) -Force
  ($j | ConvertTo-Json -Compress) | Add-Content (Join-Path $Res 'tidal.jsonl')
  $j
}

function Step-Check {
  if(!(Test-Path $Tidal)){ throw "tidal.exe is not next to this script ($Here)" }
  Log 'Checking hardware'
  $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
  $mem = Get-CimInstance Win32_PhysicalMemory
  $os  = Get-CimInstance Win32_OperatingSystem
  $disk = Get-PhysicalDisk | Select-Object FriendlyName,BusType,@{n='SizeGB';e={[math]::Round($_.Size/1e9)}}
  $drive = Get-PSDrive ($Work.Substring(0,1))
  $info = [ordered]@{
    tidal = "$(& $Tidal --version)"
    cpu = $cpu.Name; cores = $cpu.NumberOfCores; threads = $cpu.NumberOfLogicalProcessors
    ram_total_GB = [math]::Round(($mem | Measure-Object Capacity -Sum).Sum/1e9,1)
    ram_modules = ($mem | ForEach-Object { "$($_.DeviceLocator) $([math]::Round($_.Capacity/1e9))GB $($_.ConfiguredClockSpeed)MT/s" }) -join '; '
    ram_free_GB = [math]::Round($os.FreePhysicalMemory/1e6,1)
    disks = ($disk | ForEach-Object { "$($_.FriendlyName) $($_.BusType) $($_.SizeGB)GB" }) -join '; '
    free_disk_GB = [math]::Round($drive.Free/1e9)
    power = (Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | ForEach-Object { "battery $($_.EstimatedChargeRemaining)% status $($_.BatteryStatus)" }) -join ''
  }
  $info | ConvertTo-Json | Set-Content (Join-Path $Res 'hardware.json')
  $info.GetEnumerator() | ForEach-Object { Log ("  {0}: {1}" -f $_.Key,$_.Value) }
  if($info.free_disk_GB -lt 30){ Log 'WARNING: under 30 GB free; setup needs about 25 GB.' }
  if($info.power -match 'status 1'){ Log 'NOTE: running on battery. Plug in for steady numbers.' }
}

function Step-Setup {
  Log 'Downloading OLMoE-1B-7B checkpoint (14 GB, resumable)'
  $hf = 'https://huggingface.co/allenai/OLMoE-1B-7B-0924/resolve/main'
  foreach($f in 'config.json','tokenizer.json','model.safetensors.index.json','model-00001-of-00003.safetensors','model-00002-of-00003.safetensors','model-00003-of-00003.safetensors'){
    Log "  $f"; Fetch "$hf/$f" (Join-Path $Ck $f)
  }
  if(!(Test-Path $Text)){
    Log 'Downloading evaluation text (Pride and Prejudice, public domain, Project Gutenberg)'
    $raw = Join-Path $Work 'pg1342.txt'
    Fetch 'https://www.gutenberg.org/cache/epub/1342/pg1342.txt' $raw
    $t = Get-Content $raw -Raw
    $i = $t.IndexOf('Chapter I.'); if($i -lt 0){ $i = 0 }
    $t.Substring($i, [math]::Min(60000, $t.Length - $i)) | Set-Content $Text -Encoding UTF8
  }
  Log 'Setup done'
}

# llama.cpp is only here to compare against; Tidal does not use it.
function Get-LlamaCpp {
  if((Get-ChildItem $Bin -Recurse -Filter 'llama-bench.exe') -and (Get-ChildItem $BinVk -Recurse -Filter 'llama-bench.exe')){ return }
  Log 'Downloading llama.cpp (newest Windows CPU build from GitHub)'
  # not releases/latest: that can be a release without programs, such as v1.2.0
  $rels = Invoke-RestMethod 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=50' -Headers @{ 'User-Agent'='tidal-kit' }
  $rel = $rels | Where-Object { $_.assets | Where-Object name -match 'bin-win-cpu-x64\.zip$' } | Select-Object -First 1
  if(!$rel){ throw 'None of the 50 newest llama.cpp releases has a Windows CPU build (bin-win-cpu-x64.zip). See https://github.com/ggml-org/llama.cpp/releases' }
  $asset = $rel.assets | Where-Object name -match 'bin-win-cpu-x64\.zip$' | Select-Object -First 1
  $zip = Join-Path $Work $asset.name
  Fetch $asset.browser_download_url $zip
  Expand-Archive $zip -DestinationPath $Bin -Force
  Log "  llama.cpp $($rel.tag_name) ready"
  $vk = $rel.assets | Where-Object name -match 'bin-win-vulkan-x64\.zip$' | Select-Object -First 1
  if($vk){
    $zv = Join-Path $Work $vk.name
    Fetch $vk.browser_download_url $zv
    Expand-Archive $zv -DestinationPath $BinVk -Force
    Log "  llama.cpp Vulkan build ready (to test the integrated GPU)"
  } else { Log '  no Vulkan build in this release; the iGPU test is skipped' }
}

function Step-Pack {
  $ErrorActionPreference = 'Continue' # with Stop, Windows PowerShell ends the script at the first line a program writes to a redirected stderr
  if(Test-Path (Join-Path $Pack 'tidal.json')){ Log 'Pack exists'; return }
  Log 'Packing OLMoE into the Tidal layout (2-bit base planes + 2-bit refinement planes, llama.cpp Q4_K dense weights)'
  & $Tidal pack --src $Ck --out $Pack --dense q4k 2>&1 | ForEach-Object { Log "  $_" }
  if($LASTEXITCODE -ne 0){ throw 'pack failed' }
}

function Step-Bench {
  $c = @('--pack',$Pack,'--threads',"$Threads",'--tokens',"$Tokens",'--spill-dir',$Spill)
  Log 'Bench: 1 agent, exact 4-bit, every refinement plane in RAM (cache 1.7 GB)'
  Run-Tidal ($c + @('--agents','1','--mode','full','--cache-mb','1700','--pause-every','0')) 'b1-full-allram' | Out-Null
  Log 'Bench: 1 agent, exact 4-bit, refinements stream from SSD (cache 200 MB)'
  Run-Tidal ($c + @('--agents','1','--mode','full','--cache-mb','200','--pause-every','0')) 'b2-full-ssd' | Out-Null
  Log 'Bench: 1 agent, 2-bit base planes only'
  Run-Tidal ($c + @('--agents','1','--mode','base','--cache-mb','0','--pause-every','0')) 'b3-base' | Out-Null
  foreach($b in 6,25){
    Log "Bench: 1 agent, Tidal, cache 200 MB, SSD budget $b MB/token"
    Run-Tidal ($c + @('--agents','1','--mode','tidal','--cache-mb','200','--budget-mb',"$b",'--pause-every','0')) "b4-tidal-$b" | Out-Null
  }
  foreach($lend in 'off','on'){
    Log "Bench: 4 agents with tool-call pauses, Tidal 25 MB/token, memory lending $lend"
    Run-Tidal ($c + @('--agents','4','--mode','tidal','--budget-mb','25','--mem-gb','3.85','--ctx','4096','--pause-every','16','--pause-len','12','--lending',$lend)) "b5-agents4-lend-$lend" | Out-Null
  }
  foreach($b in 'off','on'){
    Log "Bench: 4 agents at once, exact 4-bit in RAM, batching $b"
    Run-Tidal ($c + @('--agents','4','--mode','full','--cache-mb','1700','--pause-every','0','--batch',$b)) "b6-agents4-batch-$b" | Out-Null
  }
  foreach($pc in 'off','on'){
    Log "Bench: 4 agents with the same system prompt, shared-prefix KV cache $pc"
    Run-Tidal ($c + @('--agents','4','--mode','full','--cache-mb','1700','--pause-every','0','--batch','on','--shared-prefix','on','--prefix-cache',$pc)) "b7-agents4-prefix-$pc" | Out-Null
  }
  $a4 = @('--agents','4','--mode','tidal','--budget-mb','25','--mem-gb','3.85','--ctx','4096','--pause-every','12','--pause-len','12')
  foreach($pr in 'off','on'){
    Log "Bench: 4 agents, agent priority $pr (agent 0 is the one you wait on)"
    Run-Tidal ($c + $a4 + @('--priority',$pr)) "b8-agents4-priority-$pr" | Out-Null
  }
  Log 'Bench: 4 agents with 64-token tool results: plain, prefill forecast, resume-time restore'
  Run-Tidal ($c + $a4 + @('--tool-tokens','64')) 'b9-tool-plain' | Out-Null
  Run-Tidal ($c + $a4 + @('--tool-tokens','64','--forecast-slots','96')) 'b9-tool-forecast' | Out-Null
  Run-Tidal ($c + $a4 + @('--tool-tokens','64','--restore','on')) 'b9-tool-restore' | Out-Null
  Get-Content (Join-Path $Res 'tidal.jsonl') -ErrorAction SilentlyContinue | ForEach-Object { $j = $_ | ConvertFrom-Json; Log ("  {0}: {1:N2} tok/s, SSD {2:N1} MB/token, top-2 refined {3:N0}%, peak RAM {4} GB" -f $j.run,$j.decode_tok_s,$j.ssd_mb_per_token,$j.cand_refined_pct,$j.peak_ram_GB) }
}

function Step-Gpu {
  $ErrorActionPreference = 'Continue' # see Step-Pack
  & $Tidal devices --gpu 2>&1 | Set-Content (Join-Path $Res 'gpu-devices.txt')
  if($LASTEXITCODE -ne 0){ Log "  GPU step skipped: $(Get-Content (Join-Path $Res 'gpu-devices.txt') -Raw)"; return }
  Log "GPUs: $((Get-Content (Join-Path $Res 'gpu-devices.txt')) -join '; ')"
  $c = @('--pack',$Pack,'--threads',"$Threads",'--tokens',"$Tokens",'--spill-dir',$Spill,'--gpu','on','--gpu-slots','128')
  Log 'GPU bench: 1 agent, exact 4-bit, every refinement plane in RAM'
  Run-Tidal ($c + @('--agents','1','--mode','full','--cache-mb','1700','--pause-every','0')) 'g1-full-allram' | Out-Null
  Log "GPU bench: 1 agent, exact 4-bit in RAM, Tidal's own wgpu shaders instead of llama.cpp's"
  Run-Tidal ($c + @('--agents','1','--mode','full','--cache-mb','1700','--pause-every','0','--gpu-backend','wgpu')) 'g2-full-allram-wgpu' | Out-Null
  Log 'GPU bench: 1 agent, Tidal, cache 200 MB, SSD budget 25 MB/token'
  Run-Tidal ($c + @('--agents','1','--mode','tidal','--cache-mb','200','--budget-mb','25','--pause-every','0')) 'g4-tidal-25' | Out-Null
  Log 'GPU bench: 1 agent, Tidal, half the experts on the CPU at the same time (--gpu-share 0.5)'
  Run-Tidal ($c + @('--agents','1','--mode','tidal','--cache-mb','200','--budget-mb','25','--pause-every','0','--gpu-share','0.5')) 'g5-tidal-25-share50' | Out-Null
  Log 'GPU bench: whole forward pass on the GPU (--gpu-graph), 1 agent, exact 4-bit'
  Run-Tidal ($c + @('--agents','1','--mode','full','--cache-mb','1700','--pause-every','0','--gpu-graph','on','--gpu-ctx','2048')) 'g7-graph-full' | Out-Null
  Log 'GPU bench: whole forward pass on the GPU, 1 agent, Tidal, cache 200 MB, SSD budget 25 MB/token'
  Run-Tidal ($c + @('--agents','1','--mode','tidal','--cache-mb','200','--budget-mb','25','--pause-every','0','--gpu-graph','on','--gpu-ctx','2048')) 'g8-graph-tidal-25' | Out-Null
  Log 'GPU bench: 4 agents at once, exact 4-bit in RAM, batching on'
  Run-Tidal ($c + @('--agents','4','--mode','full','--cache-mb','1700','--pause-every','0','--batch','on')) 'g6-agents4-batch-on' | Out-Null
  Log 'GPU check: perplexity, mode tidal, cache 300 MB (several minutes)'
  $out = Join-Path $Res 'ppl-gpu-tidal-300-25.json'
  & $Tidal ppl --pack $Pack --threads $Threads --text $Text --ctx 512 --prefix 256 --max-tokens 1536 --mode tidal --cache-mb 300 --budget-mb 25 --gpu on 2> "$out.err" | Set-Content $out
  Log "  $(Get-Content $out -Raw)"
  Log 'GPU check: perplexity with the whole forward pass on the GPU, mode tidal'
  $out = Join-Path $Res 'ppl-gpu-graph-tidal-300-25.json'
  & $Tidal ppl --pack $Pack --threads $Threads --text $Text --ctx 512 --prefix 256 --max-tokens 1536 --mode tidal --cache-mb 300 --budget-mb 25 --gpu-graph on --gpu-ctx 1024 2> "$out.err" | Set-Content $out
  Log "  $(Get-Content $out -Raw)"
  Get-Content (Join-Path $Res 'tidal.jsonl') | ForEach-Object { $j = $_ | ConvertFrom-Json; if($j.run -like 'g*'){ Log ("  {0}: {1:N2} tok/s, SSD {2:N1} MB/token, peak RAM {3} GB" -f $j.run,$j.decode_tok_s,$j.ssd_mb_per_token,$j.peak_ram_GB) } }
}

function Power-State {
  $b = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | Select-Object -First 1
  if(!$b){ return 'no battery' }
  if($b.BatteryStatus -eq 1){ "on battery ($($b.EstimatedChargeRemaining)%)" } else { "plugged in ($($b.EstimatedChargeRemaining)%)" }
}

# GPU speed only, for testing one GPU fix quickly. Uses the pack and GGUF already in -Work and the
# llama.cpp Vulkan build from an earlier run; downloads nothing.
function Step-GpuQuick {
  if(!(Test-Path (Join-Path $Pack 'tidal.json'))){ throw "no Tidal pack in $Pack (this step downloads nothing; run -Step pack first)" }
  if($Work -like 'C:*'){ Log 'NOTE: -Work is on C:. Pass -Work X:\tidal-kit to keep results off C:.' }
  $q4 = Join-Path $Models 'olmoe-q4_k_m.gguf'
  $vb = Get-ChildItem $BinVk -Recurse -Filter 'llama-bench.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
  Log "GPU quick: tidal $(& $Tidal --version 2>&1), $Repeats rounds, $Tokens tokens, $(Power-State)"
  & $Tidal devices --gpu 2>&1 | ForEach-Object { Log "  $_" }
  $ErrorActionPreference = 'Continue'
  $c = @('--pack',$Pack,'--threads',"$Threads",'--tokens',"$Tokens",'--spill-dir',$Spill,'--agents','1','--pause-every','0','--gpu-graph','on','--gpu-ctx','1024')
  $rows = @()
  for($r = 1; $r -le $Repeats; $r++){
    $pw = Power-State
    foreach($v in @(@('full','1700','graph-full'), @('tidal','200','graph-tidal-25'))){
      $j = Run-Tidal ($c + @('--mode',$v[0],'--cache-mb',$v[1],'--budget-mb','25')) "gq-$($v[2])-r$r"
      if($j){
        $pp = if($j.prefill_s -gt 0){ $j.prefill_tokens / $j.prefill_s } else { 0 }
        $rows += [pscustomobject]@{ round = $r; run = "tidal $($v[2])"; decode_tok_s = [math]::Round($j.decode_tok_s,2); prompt_tok_s = [math]::Round($pp,1); power = $pw }
      }
    }
    if($vb -and (Test-Path $q4)){
      $csv = Join-Path $Res "gq-llama-vk-r$r.csv"
      & $vb.FullName -m $q4 -p 64 -n $Tokens -r 1 -ngl 99 -o csv 2> "$csv.err" | Set-Content $csv
      $t = Import-Csv $csv -ErrorAction SilentlyContinue
      $tg = ($t | Where-Object { [int]$_.n_gen -gt 0 } | Select-Object -First 1).avg_ts
      $pp = ($t | Where-Object { [int]$_.n_prompt -gt 0 } | Select-Object -First 1).avg_ts
      $rows += [pscustomobject]@{ round = $r; run = 'llama.cpp vulkan q4_k_m'; decode_tok_s = $tg; prompt_tok_s = $pp; power = $pw }
    } elseif($r -eq 1) { Log '  llama.cpp Vulkan build or Q4_K_M GGUF missing; Tidal only' }
  }
  $rows | Export-Csv (Join-Path $Res 'gpuquick.csv') -NoTypeInformation
  $rows | ForEach-Object { Log ("  round {0}: {1}: decode {2} tok/s, prompt {3} tok/s, {4}" -f $_.round,$_.run,$_.decode_tok_s,$_.prompt_tok_s,$_.power) }
  $rows | Group-Object run | ForEach-Object {
    $d = @($_.Group | ForEach-Object { [double]$_.decode_tok_s } | Sort-Object)
    Log ("  median {0}: decode {1} tok/s over {2} rounds" -f $_.Name, $d[[int][math]::Floor(($d.Count - 1) / 2)], $d.Count)
  }
  Log 'GPU quick: profile, 16 tokens with ggml Vulkan shader timings (gq-profile.txt)'
  $env:GGML_VK_PERF_LOGGER = '1'
  & $Tidal run --pack $Pack --threads $Threads --prompt 'The history of the city' --n 16 --mode full --cache-mb 1700 --gpu-graph on --gpu-ctx 256 *> (Join-Path $Res 'gq-profile.txt')
  Remove-Item Env:\GGML_VK_PERF_LOGGER
  Get-Content (Join-Path $Res 'gq-profile.txt') -Tail 3 | ForEach-Object { Log "  $_" }
}

# Which of llama.cpp's Vulkan switches makes this GPU fastest, for Tidal and for llama.cpp (the
# GPU plan's step 2), and what a pass of 1-8 tokens costs (steps 3 and 4).
function Step-GpuSweep {
  if(!(Test-Path (Join-Path $Pack 'tidal.json'))){ throw "no Tidal pack in $Pack (this step downloads nothing; run -Step pack first)" }
  if($Work -like 'C:*'){ Log 'NOTE: -Work is on C:. Pass -Work X:\tidal-kit to keep results off C:.' }
  $q4 = Join-Path $Models 'olmoe-q4_k_m.gguf'
  $vb = Get-ChildItem $BinVk -Recurse -Filter 'llama-bench.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
  $vbb = Get-ChildItem $BinVk -Recurse -Filter 'llama-batched-bench.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
  Log "GPU sweep: tidal $(& $Tidal --version 2>&1), $Tokens tokens, $(Power-State)"
  & $Tidal devices --gpu 2>&1 | ForEach-Object { Log "  $_" }
  $ErrorActionPreference = 'Continue'
  $c = @('--pack',$Pack,'--threads',"$Threads",'--tokens',"$Tokens",'--spill-dir',$Spill,'--agents','1','--pause-every','0','--gpu-graph','on','--gpu-ctx','1024','--mode','full','--cache-mb','1700')
  $switches = @('', 'GGML_VK_FORCE_MMVQ', 'GGML_VK_DISABLE_MMVQ', 'GGML_VK_DISABLE_FUSION', 'GGML_VK_DISABLE_COOPMAT', 'GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM')
  $rows = @()
  foreach($sw in $switches){
    $label = if($sw){ $sw } else { 'default' }
    if($sw){ Set-Item "Env:\$sw" '1' }
    $pw = Power-State
    # two rounds each, Tidal and llama.cpp alternating, so drift hits both alike
    for($r = 1; $r -le 2; $r++){
      $j = Run-Tidal $c "gs-$label-r$r"
      if($j){ $rows += [pscustomobject]@{ switch = $label; round = $r; engine = 'tidal graph full'; decode_tok_s = [math]::Round($j.decode_tok_s,2); power = $pw } }
      if($vb -and (Test-Path $q4)){
        $csv = Join-Path $Res "gs-llama-$label-r$r.csv"
        & $vb.FullName -m $q4 -p 0 -n $Tokens -r 1 -ngl 99 -o csv 2> "$csv.err" | Set-Content $csv
        $tg = (Import-Csv $csv -ErrorAction SilentlyContinue | Where-Object { [int]$_.n_gen -gt 0 } | Select-Object -First 1).avg_ts
        $rows += [pscustomobject]@{ switch = $label; round = $r; engine = 'llama.cpp vulkan q4_k_m'; decode_tok_s = $tg; power = $pw }
      }
    }
    if($sw){ Remove-Item "Env:\$sw" }
  }
  $rows | Export-Csv (Join-Path $Res 'gpusweep.csv') -NoTypeInformation
  $rows | Group-Object switch,engine | ForEach-Object {
    $d = @($_.Group | ForEach-Object { [double]$_.decode_tok_s })
    Log ("  {0}: {1} tok/s" -f $_.Name, (($d | ForEach-Object { '{0:N2}' -f $_ }) -join ' / '))
  }
  # Tidal's cost of one pass of n tokens (what guess-ahead pays to check n guesses), with the
  # matrix-vector expert kernel up to 8 tokens (upstream) and with the matrix-matrix one from 2
  foreach($mx in @('8','1')){
    $env:GGML_VK_MUL_MAT_VEC_ID_MAX = $mx
    $out = Join-Path $Res "gs-tidal-pass-cost-vecmax$mx.json"
    & $Tidal pass-cost --pack $Pack --threads $Threads --ns 1,2,3,4,5,8 --reps 5 --mode full --cache-mb 1700 --gpu-graph on --gpu-ctx 1024 2> "$out.err" | Set-Content $out
    Log "  Tidal pass cost (expert kernel vec up to $mx tokens): $(Get-Content $out -Raw)"
  }
  Remove-Item Env:\GGML_VK_MUL_MAT_VEC_ID_MAX
  if($vbb -and (Test-Path $q4)){
    Log 'GPU sweep: llama.cpp pass cost at 1, 2, 4 and 8 tokens at once (gs-llama-batched.txt)'
    & $vbb.FullName -m $q4 -c 4096 -npp 64 -ntg 32 -npl 1,2,4,8 -ngl 99 *> (Join-Path $Res 'gs-llama-batched.txt')
    Get-Content (Join-Path $Res 'gs-llama-batched.txt') | Select-String '^\|\s+64' | ForEach-Object { Log "  $_" }
  } else { Log '  llama.cpp Vulkan build or Q4_K_M GGUF missing; skipped the pass-cost run' }
}

# Power- and heat-aware SSD budget (untested on a laptop until this runs): readings on the charger
# and on battery, then a long 4-agent run on battery that reads the SSD hard enough to warm it.
function Step-Power {
  $c = @('--pack',$Pack,'--threads',"$Threads",'--spill-dir',$Spill)
  Log 'Power: reading on the charger'
  & $Tidal power | Tee-Object -FilePath (Join-Path $Res 'power-charger.json') | ForEach-Object { Log "  $_" }
  Read-Host 'Unplug the charger now, then press Enter'
  & $Tidal power | Tee-Object -FilePath (Join-Path $Res 'power-battery.json') | ForEach-Object { Log "  $_" }
  Log 'Power: 4 agents on battery, power- and heat-aware budget on, 256 tokens each'
  Run-Tidal ($c + @('--agents','4','--tokens','256','--mode','tidal','--budget-mb','50','--mem-gb','3.85','--pause-every','0','--power-aware','on','--power-every','8')) 'p1-battery-aware' | Out-Null
  & $Tidal power | Tee-Object -FilePath (Join-Path $Res 'power-after.json') | ForEach-Object { Log "  $_" }
  Log 'Plug the charger back in.'
}

function Step-Quality {
  $ErrorActionPreference = 'Continue' # see Step-Pack
  # same scoring as llama-perplexity --chunks 3: three 512-token windows, second half of each
  $c = @('--pack',$Pack,'--threads',"$Threads",'--text',$Text,'--ctx','512','--prefix','256','--max-tokens','1536')
  foreach($r in @(@('full','1700','25'),@('tidal','300','25'),@('tidal','300','6'),@('base','0','0'))){
    Log "Perplexity: mode $($r[0]), cache $($r[1]) MB, budget $($r[2]) MB/token (several minutes)"
    $out = Join-Path $Res "ppl-$($r[0])-$($r[1])-$($r[2]).json"
    & $Tidal ppl @c --mode $r[0] --cache-mb $r[1] --budget-mb $r[2] 2> "$out.err" | Set-Content $out
    Log "  $(Get-Content $out -Raw)"
  }
}

function Step-Llama {
  Get-LlamaCpp
  Log 'Downloading the same model as GGUF for llama.cpp (Q4_K_M 4.2 GB, Q2_K 2.6 GB)'
  $gg = 'https://huggingface.co/allenai/OLMoE-1B-7B-0924-GGUF/resolve/main'
  foreach($q in 'q4_k_m','q2_k'){ Fetch "$gg/olmoe-1b-7b-0924-$q.gguf" (Join-Path $Models "olmoe-$q.gguf") }
  $ErrorActionPreference = 'Continue' # see Step-Pack
  foreach($q in 'q4_k_m','q2_k'){
    $m = Join-Path $Models "olmoe-$q.gguf"; if(!(Test-Path $m)){ Log "skip $q"; continue }
    Log "llama-bench $q (CPU, $Threads threads): 64-token prompt and $Tokens generated tokens"
    & (Exe 'llama-bench') -m $m -p 64 -n $Tokens -r 2 -t $Threads -ngl 0 -o csv 2> (Join-Path $Res "llama-bench-$q.err") | Set-Content (Join-Path $Res "llama-bench-$q.csv")
    if($LASTEXITCODE -ne 0){ Log "  llama-bench failed on $q, skipped; see llama-bench-$q.err"; continue }
    Get-Content (Join-Path $Res "llama-bench-$q.csv") | ForEach-Object { Log "  $_" }
    Log "llama-batched-bench ${q}: 1 and 4 agents at once"
    & (Exe 'llama-batched-bench') -m $m -c 4096 -npp 64 -ntg $Tokens -npl 1,4 -t $Threads -ngl 0 *> (Join-Path $Res "llama-batched-$q.txt")
    $vb = Get-ChildItem $BinVk -Recurse -Filter 'llama-bench.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
    if($vb){
      Log "llama-bench $q on the integrated GPU (Vulkan, all layers on the GPU)"
      & $vb.FullName -m $m -p 64 -n $Tokens -r 2 -ngl 99 -o csv 2> (Join-Path $Res "llama-bench-vk-$q.err") | Set-Content (Join-Path $Res "llama-bench-vk-$q.csv")
      Get-Content (Join-Path $Res "llama-bench-vk-$q.csv") | ForEach-Object { Log "  $_" }
    }
    Log "llama-perplexity $q on the same text"
    & (Exe 'llama-perplexity') -m $m -f $Text -c 512 -t $Threads -ngl 0 --chunks 3 *> (Join-Path $Res "llama-ppl-$q.txt")
    (Get-Content (Join-Path $Res "llama-ppl-$q.txt") | Select-String 'Final estimate') | ForEach-Object { Log "  $($_.Line)" }
  }
}

# Optional: Muse-Glimmer 1.5 30B, a dense 30B model (not mixture-of-experts, so Tidal cannot run it
# yet). Unsloth's 2-bit dynamic quant is the largest that fits in 16 GB; this measures real laptop
# speed on the CPU and on the iGPU.
function Step-Glimmer {
  Get-LlamaCpp
  $m = Join-Path $Models 'Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf'
  Log 'Downloading Muse-Glimmer 1.5 30B, Unsloth UD-IQ2_XXS (10.7 GB, resumable)'
  Fetch 'https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf' $m
  $ErrorActionPreference = 'Continue' # see Step-Pack
  Log "llama-bench Muse-Glimmer on the CPU ($Threads threads), 32 generated tokens"
  & (Exe 'llama-bench') -m $m -p 64 -n 32 -r 1 -t $Threads -ngl 0 -o csv 2> (Join-Path $Res 'llama-bench-glimmer-cpu.err') | Set-Content (Join-Path $Res 'llama-bench-glimmer-cpu.csv')
  Get-Content (Join-Path $Res 'llama-bench-glimmer-cpu.csv') | ForEach-Object { Log "  $_" }
  $vb = Get-ChildItem $BinVk -Recurse -Filter 'llama-bench.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
  if($vb){
    Log 'llama-bench Muse-Glimmer on the iGPU (Vulkan)'
    & $vb.FullName -m $m -p 64 -n 32 -r 1 -ngl 99 -o csv 2> (Join-Path $Res 'llama-bench-glimmer-vk.err') | Set-Content (Join-Path $Res 'llama-bench-glimmer-vk.csv')
    Get-Content (Join-Path $Res 'llama-bench-glimmer-vk.csv') | ForEach-Object { Log "  $_" }
  }
  Step-Summary
}

# Selective escalation on mock tool-call tasks (tool_calls.jsonl and tool_prompt.txt from the
# repository's tools/tasks, next to this script). Refinement planes stream from the SSD (200 MB
# cache), so 4-bit costs what it costs on a laptop. Then 40 tasks on battery: the battery's
# remaining energy before and after gives the average power, for joules per correct task.
function Battery-mWh {
  $b = Get-CimInstance -Namespace root\wmi -ClassName BatteryStatus -ErrorAction SilentlyContinue | Select-Object -First 1
  if($b){ [int64]$b.RemainingCapacity } else { $null }
}
function Step-Tasks {
  $ErrorActionPreference = 'Continue' # see Step-Pack
  $tasks = Join-Path $Here 'tool_calls.jsonl'; $prompt = Join-Path $Here 'tool_prompt.txt'
  if(!(Test-Path $tasks) -or !(Test-Path $prompt)){ Log 'tasks: tool_calls.jsonl and tool_prompt.txt not next to the script, skipped'; return }
  $c = @('tasks','--pack',$Pack,'--threads',"$Threads",'--tasks',$tasks,'--prompt-file',$prompt,'--cache-mb','200','--pod','0.5,0.9')
  Log 'Tasks: 160 tool calls at 2-bit, 4-bit, selective escalation and per-step escalation, charger on (about an hour)'
  & $Tidal @c --out (Join-Path $Res 'tasks-charger.jsonl') 2> (Join-Path $Res 'tasks-charger.err')
  if($null -eq (Battery-mWh)){ Log 'tasks: no battery reading on this PC, energy skipped'; return }
  Read-Host 'Unplug the charger now, then press Enter'
  $e0 = Battery-mWh; $t0 = Get-Date
  & $Tidal @c --limit 40 --out (Join-Path $Res 'tasks-battery.jsonl') 2> (Join-Path $Res 'tasks-battery.err')
  $e1 = Battery-mWh; $t1 = Get-Date
  $s = ($t1 - $t0).TotalSeconds
  $j = @{ mWh_before = $e0; mWh_after = $e1; seconds = $s; avg_watts = (($e0 - $e1) * 3.6 / $s) } | ConvertTo-Json -Compress
  $j | Set-Content (Join-Path $Res 'tasks-energy.json'); Log "  battery: $j"
  Log 'Plug the charger back in.'
}

function Step-Summary {
  $out = Join-Path $Res 'tidal-results.txt'
  "Tidal laptop kit results $(Get-Date -Format s)" | Set-Content $out
  foreach($f in 'hardware.json','gpu-devices.txt','tidal.jsonl','power-charger.json','power-battery.json','power-after.json','tasks-energy.json','tasks-charger.jsonl','tasks-battery.jsonl'){ $p = Join-Path $Res $f; if(Test-Path $p){ "`n== $f ==" | Add-Content $out; Get-Content $p | Add-Content $out } }
  foreach($f in Get-ChildItem $Res -Filter 'ppl-*.json'){ "`n== $($f.Name) ==" | Add-Content $out; Get-Content $f.FullName | Add-Content $out }
  foreach($f in Get-ChildItem $Res -Filter 'llama-bench-*.csv'){ "`n== $($f.Name) ==" | Add-Content $out; Get-Content $f.FullName | Add-Content $out }
  foreach($f in Get-ChildItem $Res -Filter 'llama-batched-*.txt'){ "`n== $($f.Name) ==" | Add-Content $out; Get-Content $f.FullName | Select-String '^\|' | ForEach-Object { $_.Line } | Add-Content $out }
  foreach($f in Get-ChildItem $Res -Filter 'llama-ppl-*.txt'){ "`n== $($f.Name) ==" | Add-Content $out; Get-Content $f.FullName | Select-String 'Final estimate' | ForEach-Object { $_.Line } | Add-Content $out }
  foreach($f in Get-ChildItem $Res -Filter '*.err'){ $t = Get-Content $f.FullName -Tail 3 -ErrorAction SilentlyContinue; if($t -match 'error|panick|failed'){ "`n== $($f.Name) (tail) ==" | Add-Content $out; $t | Add-Content $out } }
  Log "Done. Send me this file: $out"
}

switch($Step){
  'check' { Step-Check } 'setup' { Step-Setup } 'pack' { Step-Pack } 'bench' { Step-Bench } 'gpu' { Step-Gpu; Step-Summary } 'gpuquick' { Step-GpuQuick } 'gpusweep' { Step-GpuSweep }
  'quality' { Step-Quality; Step-Summary } 'llama' { Step-Llama } 'summary' { Step-Summary }
  'glimmer' { Step-Glimmer } 'power' { Step-Power; Step-Summary } 'tasks' { Step-Tasks; Step-Summary }
  'all' { Step-Check; Step-Setup; Step-Pack; Step-Bench; Step-Gpu
    try { Step-Llama } catch { Log "llama.cpp comparison skipped: $_" }
    Step-Summary }
}
