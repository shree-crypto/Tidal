$ErrorActionPreference = 'Stop'
"PowerShell $($PSVersionTable.PSVersion)"
Add-Type -Path stub.cs -OutputAssembly "$PWD\tidal.exe" -OutputType ConsoleApplication
$fail = 0
function Kit($name, $script, $step, $gguf) {
  $w = "$env:RUNNER_TEMP\$name"
  mkdir "$w\models\olmoe" -Force | Out-Null
  # present files are not downloaded again, so the 14 GB checkpoint is skipped
  foreach($f in 'config.json','tokenizer.json','model.safetensors.index.json','model-00001-of-00003.safetensors','model-00002-of-00003.safetensors','model-00003-of-00003.safetensors'){ Set-Content "$w\models\olmoe\$f" x }
  Set-Content "$w\eval-text.txt" 'some text'
  if($gguf){ foreach($q in 'q4_k_m','q2_k'){ Set-Content "$w\models\olmoe-$q.gguf" 'not a model' } }
  Write-Host "=== $name"
  $ErrorActionPreference = 'Continue'
  powershell -ExecutionPolicy Bypass -File $script -Step $step -Work $w 2>&1 | ForEach-Object { Write-Host "$_" }
  Write-Host "exit $LASTEXITCODE"
  $script:code = $LASTEXITCODE
  $script:log = Get-Content "$w\results\log.txt" -Raw
  $r = "$w\results\tidal-results.txt"
  $script:res = if(Test-Path $r){ Get-Content $r -Raw } else { '' }
}
function Expect($what, $ok) { if($ok){ "ok: $what" } else { "FAILED: $what"; $script:fail++ } }
$new = Get-Content tools\laptop-kit\tidal-laptop.ps1 -Raw
Set-Content nollama.ps1 ($new -replace 'repos/ggml-org/llama.cpp/releases', 'repos/ggml-org/no-such-repo/releases')
Set-Content new.ps1 $new
Kit 'old-pack' '.\old-kit.ps1' 'pack' $false
"before: pack exit $code"
Kit 'new-pack' '.\new.ps1' 'pack' $false
Expect 'pack survives stderr output' ($code -eq 0)
Kit 'old-all' '.\old-kit.ps1' 'bench' $false
"before: b1 in log: $([regex]::Match($log,'b1-full-allram failed.*').Value)"
Kit 'no-download' '.\nollama.ps1' 'all' $false
Expect 'exit 0' ($code -eq 0)
Expect 'no bench failed' ($log -notmatch ' failed \(exit')
Expect 'comparison skipped is logged' ($log -match 'llama.cpp comparison skipped')
Expect 'CPU and GPU benches in the results' ($res -match 'b1-full-allram' -and $res -match 'b9-tool-restore' -and $res -match 'g6-agents4-batch-on')
Kit 'bad-models' '.\new.ps1' 'all' $true
Expect 'exit 0' ($code -eq 0)
Expect 'both models skipped' ($log -match 'llama-bench failed on q4_k_m' -and $log -match 'llama-bench failed on q2_k')
Expect 'benches in the results' ($res -match 'b1-full-allram' -and $res -match 'g6-agents4-batch-on')
Copy-Item tools\tasks\tool_* .
Kit 'tasks' '.\new.ps1' 'tasks' $false
Expect 'tasks step finishes' ($code -eq 0 -and $log -match 'no battery reading')
if($fail){ exit 1 }
