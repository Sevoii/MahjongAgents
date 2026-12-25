# Windows supervisor for the round-format full run (WSL's CUDA layer crashes; Windows eager does not).
# Day 08:00-17:30: below-normal priority, 4 torch threads. Night: normal priority, 8 threads.
# Each launch runs until the window ends (train.max_minutes; the trainer saves a checkpoint and exits 0), then relaunches
# with --resume. A crash (non-zero exit) also relaunches from the latest checkpoint. Stops when max_steps is reached,
# or after 5 failures within 30 minutes.
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path "$PSScriptRoot\..\..\..").Path   # repository root
$Py = "$Repo\.venv\Scripts\python.exe"
$Name = "round_base_1ep"
$RunDir = "$Repo\runs\$Name"
$Args0 = @("-m", "mjtrain_model_s.train.pretrain", "--config", "training/model_s/configs/round_base.toml", "--name", $Name,
    "--set", "loss.head_norm=decisions", "--set", "train.max_steps=101000", "--set", "train.compile=false")
$env:PYTHONUNBUFFERED = "1"
Set-Location $Repo
New-Item -ItemType Directory -Force $RunDir | Out-Null
$Sup = "$RunDir.supervisor.log"; $Log = "$RunDir.log"
function Say($m) { $l = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"; Add-Content -Path $Sup -Value $l; Write-Output $l }

# Single instance: a second supervisor, or one started while this run's trainer is still alive, exits at once.
$mutex = New-Object System.Threading.Mutex($false, "Local\ModelS-supervise-$Name")
try { $owned = $mutex.WaitOne(0) } catch { $owned = $true }  # abandoned by a killed supervisor: we own it now
if (-not $owned) { Say "another supervisor for $Name is running; this one (pid $PID) exits"; exit 3 }
$live = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match "--name\s+$Name(\s|$)" -and $_.CommandLine -notmatch '--probe' })
if ($live.Count) { Say "trainer for $Name is already running (pid $($live.ProcessId -join ', ')); this supervisor (pid $PID) exits"; exit 3 }

function Probe {
    $ErrorActionPreference = "Continue"    # under Stop, PowerShell 5.1 turns the first stderr line of a program into an error
    $j = & $Py @Args0 --probe 2>$null | Select-Object -Last 1
    if ($LASTEXITCODE -ne 0 -or -not $j) { Say "the probe failed (rc=$LASTEXITCODE); run it by hand: $Py $($Args0 -join ' ') --probe"; exit 1 }
    return ($j | ConvertFrom-Json)
}

$fails = @()
while ($true) {
    $p = Probe
    if ($p.step -ge $p.max_steps) { Say "done at step $($p.step)"; break }
    $now = Get-Date
    $ds = $now.Date.AddHours(8); $de = $now.Date.AddHours(17.5)
    if ($now -ge $ds -and $now -lt $de) { $win = "day"; $end = $de; $sys = @("--set", "system.low_priority=true", "--set", "system.torch_threads=4") }
    else { $win = "night"; $end = if ($now -ge $de) { $ds.AddDays(1) } else { $ds }; $sys = @("--set", "system.low_priority=false", "--set", "system.torch_threads=8") }
    $mins = [Math]::Max(1.0, [Math]::Round(($end - $now).TotalMinutes, 1))
    $resume = if ($p.step -ge 0) { @("--resume") } else { @() }
    Say "start $win from checkpoint step $($p.step) for $mins min"
    $a = $Args0 + $sys + @("--set", "train.max_minutes=$mins") + $resume
    # cmd appends stdout+stderr to the live log while the trainer runs (no argument contains spaces)
    # outer quotes: cmd /c strips the first and last quote of the line
    $cmdline = "`"`"$Py`" $($a -join ' ') >> `"$Log`" 2>&1`""
    $proc = Start-Process -FilePath "cmd.exe" -ArgumentList @("/c", $cmdline) -NoNewWindow -PassThru -Wait
    $rc = $proc.ExitCode
    $after = (Probe).step
    Say "exit rc=$rc, checkpoint step $($p.step) -> $after"
    if ($rc -ne 0) {
        $fails = @($fails | Where-Object { $_ -gt (Get-Date).AddMinutes(-30) }) + @(Get-Date)
        if ($fails.Count -ge 5) { Say "5 failures within 30 min; giving up"; exit 1 }
        Start-Sleep -Seconds 20
    }
}
