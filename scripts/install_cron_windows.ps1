# Installe une tache Windows quotidienne a 18:00 pour rafraichir les cotations Sika.
# Usage (PowerShell, dans le repo) :
#   powershell -ExecutionPolicy Bypass -File .\scripts\install_cron_windows.ps1

$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Script = Join-Path $Root "sika_refresh.py"
$TaskName = "BRVM-Sika-Refresh-18h"
$LogDir = Join-Path $Root "logs"
$LogFile = Join-Path $LogDir "sika_refresh.log"

if (-not (Test-Path $Python)) {
    throw "Python venv introuvable : $Python"
}
if (-not (Test-Path $Script)) {
    throw "Script introuvable : $Script"
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# Wrapper .cmd pour journaliser stdout/stderr
$Wrapper = Join-Path $Root "scripts\run_sika_refresh.cmd"
@"
@echo off
cd /d "$Root"
echo ===== %date% %time% =====>> "$LogFile"
"$Python" "$Script" --days 90 >> "$LogFile" 2>&1
"@ | Set-Content -Path $Wrapper -Encoding ASCII

$Action = New-ScheduledTaskAction -Execute $Wrapper
$Trigger = New-ScheduledTaskTrigger -Daily -At 18:00
$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew
$Principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Principal $Principal `
    -Description "BRVM : recupere cotation Sikafinance et met a jour le CSV/modele a 18h" `
    -Force | Out-Null

Write-Host "OK - Tache '$TaskName' installee (tous les jours a 18:00)."
Write-Host "Script : $Script"
Write-Host "Log    : $LogFile"
Write-Host "Test   : schtasks /Run /TN `"$TaskName`""
Get-ScheduledTask -TaskName $TaskName | Format-List TaskName, State
Get-ScheduledTaskInfo -TaskName $TaskName | Format-List LastRunTime, NextRunTime, LastTaskResult
