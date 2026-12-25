param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs
)

$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
$StateDir = Join-Path $Root '.state'
$LogPath = Join-Path $StateDir 'sync.log'
$ScriptPath = Join-Path $PSScriptRoot 'sync_soundcore.mjs'

if (-not (Test-Path $StateDir)) {
    New-Item -ItemType Directory -Path $StateDir -Force | Out-Null
}

$StartStamp = (Get-Date).ToString('s')
$Header = "[$StartStamp] --- Starting Soundcore Work sync ($($ScriptArgs -join ' ')) ---"
Write-Output $Header
Add-Content -Path $LogPath -Value $Header -Encoding UTF8

& node $ScriptPath @ScriptArgs 2>&1 | ForEach-Object {
    $Line = "[$((Get-Date).ToString('s'))] $($_.ToString())"
    Write-Output $Line
    Add-Content -Path $LogPath -Value $Line -Encoding UTF8
}

$ExitCode = $LASTEXITCODE
$Footer = "[$((Get-Date).ToString('s'))] --- Sync finished with exit code $ExitCode ---"
Write-Output $Footer
Add-Content -Path $LogPath -Value $Footer -Encoding UTF8

exit $ExitCode
