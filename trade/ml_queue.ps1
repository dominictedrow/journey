# D-035 training queue on native Windows. Runs detached from Claude Code, one job at a time,
# below-normal priority. Every 10 s: Windows commit % (above 92% kill the job, stop the queue)
# and a heartbeat line. Logs in ~\ml_logs: queue.log (events), heartbeat.txt, <job>.log/.err.
# Start: Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',<this>
$py = "C:\Users\blazi\venvs\trader-ml\Scripts\python.exe"
$logs = "C:\Users\blazi\ml_logs"; New-Item -ItemType Directory -Force $logs | Out-Null
$q = "$logs\queue.log"
$env:PYTHONUNBUFFERED = "1"
Set-Location C:\Users\blazi\AI_projects\trade\trader
function Log($m) { "$((Get-Date).ToUniversalTime().ToString('s'))Z $m" | Out-File $q -Append -Encoding utf8 }
function Commit { [math]::Round((Get-Counter '\Memory\% Committed Bytes In Use').CounterSamples[0].CookedValue) }

function Job($name, $argv) {
  Log "START $name"
  $p = Start-Process $py -ArgumentList (@("scripts/ml_run.py") + $argv) -PassThru -NoNewWindow `
    -RedirectStandardOutput "$logs\$name.log" -RedirectStandardError "$logs\$name.err"
  $null = $p.Handle  # cache the handle, or ExitCode reads back empty
  $p.PriorityClass = "BelowNormal"
  [int64]$peak = 0  # int64: [math]::Max(int32, int64) throws past 2 GB
  while (-not $p.HasExited) {
    Start-Sleep 10
    # the venv python.exe is a launcher; the real interpreter is its child
    $kid = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id)" | Select-Object -First 1
    if ($kid) { $peak = [math]::Max($peak, [int64]$kid.PeakPageFileUsage * 1KB) }  # commit, not working set: WDDM charges VRAM to commit
    $pct = Commit
    $last = Get-Content "$logs\$name.log" -Tail 1 -ErrorAction SilentlyContinue
    "$((Get-Date).ToUniversalTime().ToString('s'))Z $name commit=$pct% peak_commit_mb=$([math]::Round($peak / 1MB)) | $last" |
      Out-File "$logs\heartbeat.txt" -Encoding utf8
    if ($pct -gt 92) {
      if ($kid) { Stop-Process -Id $kid.ProcessId -Force -ErrorAction SilentlyContinue }
      Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
      Log "WATCHDOG KILL $name commit=$pct%"
      Log "QUEUE STOPPED"
      exit 1
    }
  }
  Log "END $name rc=$($p.ExitCode) peak_commit_mb=$([math]::Round($peak / 1MB))"
}

Job "svm01_5s_val" @("--design", "svm01_5s", "--tag", "val")
# tfm01_val held: ~weeks at full size, Dom decides its budget first
Log "QUEUE DONE"
