$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
& node (Join-Path $PSScriptRoot 'profiles_ui.mjs') --open @args
