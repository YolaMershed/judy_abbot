# Removes the Judy_Abbot scheduled task. Your data, .env and code are not touched.
#   powershell -ExecutionPolicy Bypass -File scripts\uninstall_schedule.ps1

$ErrorActionPreference = "Stop"
$TaskName = "Judy_Abbot hourly run"
$TaskPath = "\Judy_Abbot\"

$task = Get-ScheduledTask -TaskName $TaskName -TaskPath $TaskPath -ErrorAction SilentlyContinue
if ($null -eq $task) {
    Write-Host "No Judy_Abbot task found - nothing to remove."
    exit 0
}
Unregister-ScheduledTask -TaskName $TaskName -TaskPath $TaskPath -Confirm:$false
Write-Host "Removed scheduled task $TaskPath$TaskName."
