@echo off
title Soundcore Work - Cloud Sync
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_sync.ps1" %*
echo.
if not defined SOUNDCORE_NO_PAUSE pause
