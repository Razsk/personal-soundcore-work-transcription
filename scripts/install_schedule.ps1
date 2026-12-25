param(
    [string]$TaskName = 'SoundcoreWorkSync',
    [ValidateRange(1, 525600)]
    [int]$IntervalMinutes = 60,
    [switch]$RunNow,
    [switch]$Uninstall
)

$ErrorActionPreference = 'Stop'

$Root         = Split-Path -Parent $PSScriptRoot
$RunnerScript = Join-Path $Root 'scripts\run_sync.ps1'
$LogPath      = Join-Path $Root '.state\sync.log'

if ($Uninstall) {
    $Existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($Existing) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Output "Removed scheduled task '$TaskName'."
    } else {
        Write-Output "Scheduled task '$TaskName' was not found."
    }
    exit 0
}

if (-not (Test-Path $RunnerScript)) {
    throw "Runner script not found: $RunnerScript"
}

$Action = New-ScheduledTaskAction `
    -Execute 'powershell.exe' `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$RunnerScript`"" `
    -WorkingDirectory $Root

$Trigger = New-ScheduledTaskTrigger `
    -Once `
    -At (Get-Date).AddMinutes(2) `
    -RepetitionInterval (New-TimeSpan -Minutes $IntervalMinutes) `
    -RepetitionDuration (New-TimeSpan -Days 3650)

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -RunLevel Limited `
    -Description 'Syncs new Anker Soundcore Work cloud recordings into 01_inbox.' `
    -Force | Out-Null

if ($RunNow) {
    Start-ScheduledTask -TaskName $TaskName
    Write-Output "Started scheduled task '$TaskName'."
}

Write-Output "Registered scheduled task '$TaskName' (every $IntervalMinutes minute(s))."
Write-Output "Runner : $RunnerScript"
Write-Output "Logs   : $LogPath"
