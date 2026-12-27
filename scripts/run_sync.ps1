param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs
)

$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
$StateDir = Join-Path $Root '.state'
$LogPath = Join-Path $StateDir 'sync.log'
$ScriptPath = Join-Path $PSScriptRoot 'sync_soundcore.mjs'
$TranscribeScript = Join-Path $PSScriptRoot 'transcribe_agy.ps1'
$InboxDir = Join-Path $Root '01_inbox'
$QueueDir = Join-Path $Root '02_to_process'
$AudioExtensions = @('.ogg', '.mp3', '.wav', '.m4a')

if (-not (Test-Path $StateDir)) {
    New-Item -ItemType Directory -Path $StateDir -Force | Out-Null
}

function Write-SyncLog {
    param([string]$Message)
    $Line = "[$((Get-Date).ToString('s'))] $Message"
    Write-Output $Line
    Add-Content -Path $LogPath -Value $Line -Encoding UTF8
}

function Get-InboxAudioNames {
    if (-not (Test-Path $InboxDir)) { return @() }
    return @(
        Get-ChildItem -Path $InboxDir -File -ErrorAction SilentlyContinue |
            Where-Object { $AudioExtensions -contains $_.Extension.ToLowerInvariant() } |
            Select-Object -ExpandProperty Name
    )
}

# Filter out --no-transcribe before forwarding remaining flags to sync_soundcore.mjs
$SkipTranscribe = $false
$SyncArgs = @()
foreach ($arg in $ScriptArgs) {
    if ($arg -eq '--no-transcribe') {
        $SkipTranscribe = $true
    } else {
        $SyncArgs += $arg
    }
}

$IsDryRun = $SyncArgs -contains '--dry-run'
$IsLoginOnly = ($SyncArgs -contains '--login') -and -not ($SyncArgs -contains '--sync')

$BeforeNames = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
foreach ($name in (Get-InboxAudioNames)) {
    [void]$BeforeNames.Add($name)
}

Write-SyncLog "--- Starting Soundcore Work sync ($($SyncArgs -join ' ')) ---"

& node $ScriptPath @SyncArgs 2>&1 | ForEach-Object {
    Write-SyncLog $_.ToString()
}

$ExitCode = $LASTEXITCODE
Write-SyncLog "--- Sync finished with exit code $ExitCode ---"

if ($ExitCode -eq 0 -and -not $SkipTranscribe -and -not $IsDryRun -and -not $IsLoginOnly) {
    $NewFiles = @(
        Get-InboxAudioNames | Where-Object { -not $BeforeNames.Contains($_) } | Sort-Object
    )

    if ($NewFiles.Count -eq 0) {
        Write-SyncLog "No new audio files arrived; skipping transcription."
    } elseif (-not (Test-Path $TranscribeScript)) {
        Write-SyncLog "WARNING: $TranscribeScript not found; skipping transcription."
    } else {
        if (-not (Test-Path $QueueDir)) {
            New-Item -ItemType Directory -Path $QueueDir -Force | Out-Null
        }
        Write-SyncLog "Detected $($NewFiles.Count) new recording(s); starting Antigravity CLI transcription..."
        foreach ($name in $NewFiles) {
            $src = Join-Path $InboxDir $name
            $dst = Join-Path $QueueDir $name
            if (-not (Test-Path $src)) { continue }
            Move-Item -Path $src -Destination $dst -Force
            Write-SyncLog "Queued for transcription: 02_to_process/$name"
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $TranscribeScript -File $dst 2>&1 | ForEach-Object {
                Write-SyncLog $_.ToString()
            }
            if ($LASTEXITCODE -ne 0) {
                Write-SyncLog "ERROR: Transcription failed (exit $LASTEXITCODE) for $name"
                $ExitCode = $LASTEXITCODE
            }
        }
        Write-SyncLog "--- Auto-transcription finished ---"
    }
}

exit $ExitCode
