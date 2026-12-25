@echo off
title Soundcore Work - Antigravity CLI Transcription
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\transcribe_agy.ps1" %*
echo.
if not defined SOUNDCORE_NO_PAUSE pause
