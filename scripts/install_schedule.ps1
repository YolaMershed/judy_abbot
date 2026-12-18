# Creates ONE Windows scheduled task that runs Judy_Abbot every hour:
#   collect + score -> alerts -> daily briefing (once per day, after send_after_hour).
#
# Run once from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\install_schedule.ps1
# Preview without creating anything:
#   powershell -ExecutionPolicy Bypass -File scripts\install_schedule.ps1 -DryRun
#
# Safe settings: runs only while you are logged on, with normal (non-admin)
# rights, and no stored password. No console window (pythonw.exe); output goes
# to data\logs\judy_abbot.log. Remove it any time with scripts\uninstall_schedule.ps1.

param([switch]$DryRun)

$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $PSScriptRoot
$Pythonw    = Join-Path $ProjectDir ".venv\Scripts\pythonw.exe"
$LogFile    = Join-Path $ProjectDir "data\logs\judy_abbot.log"
$TaskName   = "Judy_Abbot hourly run"
$TaskPath   = "\Judy_Abbot\"

if (-not (Test-Path $Pythonw)) {
    throw "Not found: $Pythonw - create the virtual environment first (see README)."
}
if (-not (Test-Path (Join-Path $ProjectDir ".env"))) {
    throw ".env not found in $ProjectDir - set up Telegram first (see README)."
}

$Action = New-ScheduledTaskAction `
    -Execute $Pythonw `
    -Argument "main.py --log-file `"$LogFile`" run" `
    -WorkingDirectory $ProjectDir

# A daily trigger at 00:00 that repeats every hour for 24 hours = every hour, every day.
$Trigger = New-ScheduledTaskTrigger -Daily -At "00:00"
$Repeat  = New-ScheduledTaskTrigger -Once -At "00:00" `
    -RepetitionInterval (New-TimeSpan -Hours 1) -RepetitionDuration (New-TimeSpan -Days 1)
$Trigger.Repetition = $Repeat.Repetition

$Principal = New-ScheduledTaskPrincipal `
    -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited

$Settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 15) `
    -MultipleInstances IgnoreNew

Write-Host "Task:        $TaskPath$TaskName"
Write-Host "Runs:        $Pythonw main.py --log-file `"$LogFile`" run"
Write-Host "In folder:   $ProjectDir"
Write-Host "Schedule:    every $($Trigger.Repetition.Interval) (PT1H = 1 hour), daily"
Write-Host "Runs as:     $env:USERDOMAIN\$env:USERNAME (only when logged on, no admin rights)"

if ($DryRun) {
    Write-Host "`nDry run: nothing was created."
    exit 0
}

Register-ScheduledTask -TaskName $TaskName -TaskPath $TaskPath `
    -Action $Action -Trigger $Trigger -Principal $Principal -Settings $Settings `
    -Description "Judy_Abbot: collect AI news, send Telegram alerts and the daily briefing." `
    -Force | Out-Null

Write-Host "`nCreated. Next run: $((Get-ScheduledTaskInfo -TaskName $TaskName -TaskPath $TaskPath).NextRunTime)"
Write-Host "Run it now:  Start-ScheduledTask -TaskPath '$TaskPath' -TaskName '$TaskName'"
Write-Host "Log file:    $LogFile"
