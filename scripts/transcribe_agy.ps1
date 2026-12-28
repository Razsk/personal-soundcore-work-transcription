param(
    [string]$File,
    [switch]$Inbox,
    [int]$Limit = 0,
    [string]$Model,
    [string]$Effort,
    [switch]$DryRun,
    [switch]$NoArchive
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$StateDir = Join-Path $Root '.state'
$LogPath = Join-Path $StateDir 'transcribe.log'
$InboxDir = Join-Path $Root '01_inbox'
$QueueDir = Join-Path $Root '02_to_process'
$ProcessedDir = Join-Path $Root '03_processed'

if (-not (Test-Path $StateDir)) {
    New-Item -ItemType Directory -Path $StateDir -Force | Out-Null
}

function Write-Log {
    param([string]$Message)
    $Line = "[$((Get-Date).ToString('s'))] $Message"
    Write-Output $Line
    Add-Content -Path $LogPath -Value $Line -Encoding UTF8
}

function Resolve-AgyExe {
    $cmd = Get-Command agy -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $defaultPath = Join-Path $env:LOCALAPPDATA 'agy\bin\agy.exe'
    if (Test-Path $defaultPath) { return $defaultPath }
    throw "Antigravity CLI (agy) not found. Install it in PowerShell with: irm https://antigravity.google/cli/install.ps1 | iex"
}

$AgyExe = Resolve-AgyExe
$AudioExtensions = @('.ogg', '.mp3', '.wav', '.m4a')

# Collect target audio files
$Targets = @()
if ($File) {
    $resolved = if ([System.IO.Path]::IsPathRooted($File)) { $File } else { Join-Path $Root $File }
    if (-not (Test-Path $resolved)) {
        throw "Audio file not found: $resolved"
    }
    $Targets += (Get-Item $resolved)
} else {
    $sourceDir = if ($Inbox) { $InboxDir } else { $QueueDir }
    if (-not (Test-Path $sourceDir)) {
        throw "Source directory not found: $sourceDir"
    }
    $Targets = Get-ChildItem -Path $sourceDir -File |
        Where-Object { $AudioExtensions -contains $_.Extension.ToLowerInvariant() } |
        Sort-Object Name
}

if ($Limit -gt 0 -and $Targets.Count -gt $Limit) {
    $Targets = $Targets | Select-Object -First $Limit
}

if ($Targets.Count -eq 0) {
    $where = if ($File) { $File } elseif ($Inbox) { '01_inbox/' } else { '02_to_process/' }
    Write-Log "No audio recordings found to transcribe in $where."
    exit 0
}

Write-Log "--- Starting Antigravity CLI transcription ($($Targets.Count) recording(s), 0% local CPU ML) ---"

if ($DryRun) {
    foreach ($item in $Targets) {
        $sizeMb = [Math]::Round($item.Length / 1MB, 2)
        Write-Output "  [DRY-RUN] $($item.Name) ($sizeMb MB)"
    }
    Write-Log "--- Dry run complete ---"
    exit 0
}

Push-Location $Root
try {
    $failed = 0
    foreach ($item in $Targets) {
        $audioPath = $item.FullName

        # If processing from 01_inbox/ and archiving is enabled, move to 02_to_process/ first
        if ($Inbox -and -not $NoArchive -and ($item.DirectoryName -ieq $InboxDir)) {
            $queuedPath = Join-Path $QueueDir $item.Name
            Move-Item -Path $audioPath -Destination $queuedPath -Force
            $audioPath = $queuedPath
        }

        $relPath = $audioPath.Substring($Root.Length + 1).Replace('\', '/')
        $stem = [System.IO.Path]::GetFileNameWithoutExtension($audioPath)
        $expectedJson = Join-Path $Root "04_transcripts\$stem.transcript.json"
        $sourceAudioField = if ($NoArchive) { $relPath } else { "03_processed/$($item.Name)" }

        $prompt = @"
Process the Soundcore Work audio recording '$relPath' (stem: '$stem') in CLOUD-ONLY mode.

IMPORTANT CONSTRAINTS:
- Do NOT run any shell or terminal commands (no PowerShell, no python, no speaker_profiles.py diarize, no file moves). The wrapper script will render the Markdown transcript and archive the audio automatically after you finish.
- Read '00_profiles/people.json' first for known names, roles, companies, and aliases.
- Also read '00_profiles/dictionary.json' (if it exists) for custom terminology, acronyms, product/company names, pronunciation hints, and canonical spellings to use in the transcript and summary.
- Read the audio file '$relPath' natively using read_file with AudioOptions (read in consecutive 25-minute / 1500000 ms windows if longer than 25 minutes).
- Transcribe verbatim in the spoken language(s) (Danish, English, or mixed — do not translate unless asked).
- Identify speaker turns directly from the audio as SPEAKER_00, SPEAKER_01, etc. Match known people from 00_profiles/people.json when clear from context; otherwise label as Speaker 1, Speaker 2, etc. (set score and preview_clip to null).
- Write '04_transcripts/$stem.transcript.json' using the exact schema in .agents/skills/process-soundcore-recordings/SKILL.md, with "source_audio": "$sourceAudioField".
- Write '05_outputs/$stem.summary.md' with recording metadata, executive summary, key discussion points, decisions, and action items.

When finished, print a brief 3-line summary (title, language, and output file paths).
"@

        $agyArgs = @('--mode', 'accept-edits')
        if ($Model) {
            $agyArgs += @('--model', $Model)
        }
        if ($Effort) {
            $agyArgs += @('--effort', $Effort)
        }
        $agyArgs += @('-p', $prompt)

        Write-Log "Transcribing via agy CLI: $relPath"
        & $AgyExe @agyArgs
        $code = $LASTEXITCODE
        if ($code -ne 0 -or -not (Test-Path $expectedJson)) {
            Write-Log "ERROR: agy failed (exit $code) or did not create $expectedJson"
            $failed++
            continue
        }

        # Apply custom dictionary & render 04_transcripts/<stem>.md (pure JSON-to-Markdown, 0% ML CPU load)
        $venvPython = Join-Path $Root '.venv\Scripts\python.exe'
        if (Test-Path $venvPython) {
            $dictPath = Join-Path $Root '00_profiles\dictionary.json'
            if (Test-Path $dictPath) {
                Write-Log "Applying custom dictionary to $stem..."
                & $venvPython (Join-Path $Root 'scripts\speaker_profiles.py') dictionary apply --recording $stem | Out-Null
            }
            Write-Log "Rendering Markdown transcript for $stem..."
            & $venvPython (Join-Path $Root 'scripts\speaker_profiles.py') rebuild-transcript $stem | Out-Null
        }

        # Archive raw audio unless -NoArchive was passed
        if (-not $NoArchive -and (Test-Path $audioPath)) {
            if (-not (Test-Path $ProcessedDir)) {
                New-Item -ItemType Directory -Path $ProcessedDir -Force | Out-Null
            }
            Move-Item -Path $audioPath -Destination (Join-Path $ProcessedDir $item.Name) -Force
            Write-Log "Archived audio to 03_processed/$($item.Name)"
        }

        Write-Log "Completed: $stem"
    }

    Write-Log "--- Transcription batch finished (failed: $failed / $($Targets.Count)) ---"
    if ($failed -gt 0) { exit 1 }
} finally {
    Pop-Location
}
