@echo off
REM =========================================================================
REM setup.bat
REM
REM The one command to run in a fresh folder. Batch files are not subject
REM to PowerShell execution policy, so this always runs, and it launches
REM setup.ps1 with -ExecutionPolicy Bypass so the policy never blocks it.
REM setup.ps1 then unblocks every other script.
REM
REM Usage:
REM   .\scripts\setup.bat
REM
REM With a different GitHub repo or an explicit Azure subscription:
REM   .\scripts\setup.bat -RepoUrl "https://github.com/HER_ACCOUNT/Thesis.git"
REM   .\scripts\setup.bat -Subscription "Her Subscription Name"
REM =========================================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
