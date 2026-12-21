# Run one local worker with an external wall-time / RSS watchdog.
# The worker must write {"worker_pid": <actual PID>} near its entry point.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$FilePath,
    [string[]]$ArgumentList = @(),
    [Parameter(Mandatory)][string]$ProcessReceipt,
    [Parameter(Mandatory)][string]$StdoutLog,
    [Parameter(Mandatory)][string]$StderrLog,
    [Parameter(Mandatory)][string]$SupervisorReceipt,
    [string]$WorkingDirectory = (Get-Location).Path,
    [ValidateRange(1, 86400)][int]$WallSeconds = 900,
    [ValidateRange(1048576, 1099511627776)][long]$MaxRssBytes = 1610612736,
    [ValidateRange(25, 2000)][int]$PollMilliseconds = 250,
    [ValidateRange(1, 300)][int]$PidDiscoverySeconds = 60,
    [string]$PidField = 'worker_pid',
    [switch]$WorkerCreatesReceiptDirectory
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
    throw 'This watchdog requires Windows.'
}
$boundedRepoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')).TrimEnd('\', '/')
$boundedPrefix = $boundedRepoRoot + [IO.Path]::DirectorySeparatorChar

function Resolve-BoundedPath([string]$Value, [bool]$MustExist = $false) {
    $full = [IO.Path]::GetFullPath($(if ([IO.Path]::IsPathRooted($Value)) {
        $Value
    } else { Join-Path $boundedRepoRoot $Value }))
    if (-not $full.StartsWith($boundedPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Worker outputs and working directory must stay inside this repository.'
    }
    $ancestor = $full
    while ($ancestor -and $ancestor.StartsWith($boundedPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        if (Test-Path -LiteralPath $ancestor) {
            $item = Get-Item -LiteralPath $ancestor -Force
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
                throw 'Reparse points are unsupported for bounded worker outputs.'
            }
        }
        $ancestor = [IO.Path]::GetDirectoryName($ancestor)
    }
    if ($MustExist -and -not (Test-Path -LiteralPath $full)) { throw "Missing input: $full" }
    return $full
}

# ProcessStartInfo.ArgumentList passes each argument without a shell or quoting.
$boundedWorkRoot = [IO.Path]::GetFullPath($WorkingDirectory)
if ($boundedWorkRoot -ne $boundedRepoRoot) { $boundedWorkRoot = Resolve-BoundedPath $boundedWorkRoot $true }
if (-not (Test-Path -LiteralPath $boundedWorkRoot -PathType Container)) { throw 'Working directory is missing.' }
$boundedExecutable = [IO.Path]::GetFullPath($(if ([IO.Path]::IsPathRooted($FilePath)) {
    $FilePath
} else { Join-Path $boundedWorkRoot $FilePath }))
if (-not (Test-Path -LiteralPath $boundedExecutable -PathType Leaf)) { throw 'Worker executable is missing.' }
$boundedPidReceipt = Resolve-BoundedPath $ProcessReceipt
$boundedOutPath = Resolve-BoundedPath $StdoutLog
$boundedErrPath = Resolve-BoundedPath $StderrLog
$boundedSupervisorPath = Resolve-BoundedPath $SupervisorReceipt
$boundedOutputs = @($boundedPidReceipt, $boundedOutPath, $boundedErrPath, $boundedSupervisorPath)
if (@($boundedOutputs | Select-Object -Unique).Count -ne 4) { throw 'Output paths must be distinct.' }
foreach ($output in $boundedOutputs) {
    if (Test-Path -LiteralPath $output) { throw "Refusing to overwrite worker evidence: $output" }
    if ([IO.Path]::GetExtension($output).ToLowerInvariant() -notin @('.json', '.log', '.txt')) {
        throw 'Only explicit JSON/text/log evidence may be written.'
    }
    if (-not $WorkerCreatesReceiptDirectory -or $output -ne $boundedPidReceipt) {
        [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($output)) | Out-Null
    }
}

if (-not ('AgriVisionBoundedProcessNative' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
public static class AgriVisionBoundedProcessNative {
    [StructLayout(LayoutKind.Sequential)] private struct BasicInformation {
        public IntPtr ExitStatus, PebBaseAddress, AffinityMask, BasePriority, ProcessId, ParentProcessId;
    }
    [DllImport("ntdll.dll")] private static extern int NtQueryInformationProcess(
        IntPtr handle, int kind, ref BasicInformation info, int size, out int returned);
    public static int ParentId(Process process) {
        var info = new BasicInformation();
        int returned;
        int status = NtQueryInformationProcess(process.Handle, 0, ref info, Marshal.SizeOf(info), out returned);
        if (status != 0) throw new InvalidOperationException("Cannot verify worker parent process: " + status);
        return checked((int)info.ParentProcessId.ToInt64());
    }
}
'@
}

$boundedInfo = [Diagnostics.ProcessStartInfo]::new()
$boundedInfo.FileName = $boundedExecutable
$boundedInfo.WorkingDirectory = $boundedWorkRoot
$boundedInfo.UseShellExecute = $false
$boundedInfo.CreateNoWindow = $true
$boundedInfo.WindowStyle = [Diagnostics.ProcessWindowStyle]::Hidden
$boundedInfo.RedirectStandardOutput = $true
$boundedInfo.RedirectStandardError = $true
foreach ($argument in $ArgumentList) { $boundedInfo.ArgumentList.Add($argument) }
$boundedLauncher = [Diagnostics.Process]::new()
$boundedLauncher.StartInfo = $boundedInfo
$boundedWorker = $null
$boundedWorkerId = $null
$boundedWorkerVerified = $false
$boundedObservedAlive = $false
$boundedObservedPeak = 0L
$boundedFailure = $null
$boundedExitCode = $null
$boundedLogCopiesComplete = $false
$boundedLogCopyError = $null
$boundedOwnedStopped = $false
$boundedOutputStream = $null
$boundedErrorStream = $null
$boundedOutputCopy = $null
$boundedErrorCopy = $null
$boundedLaunchedUtc = [DateTime]::UtcNow
$boundedClock = [Diagnostics.Stopwatch]::StartNew()

function Stop-BoundedOwnedTask {
    # Only processes proven to descend from this launch are stopped.
    if ($boundedWorkerVerified -and $boundedWorker -and -not $boundedWorker.HasExited) {
        $boundedWorker.Kill($true)
    }
    if (-not $boundedLauncher.HasExited) { $boundedLauncher.Kill($true) }
}

try {
    $boundedOutputStream = [IO.File]::Open($boundedOutPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
    $boundedErrorStream = [IO.File]::Open($boundedErrPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
    if (-not $boundedLauncher.Start()) { throw 'Worker process did not start.' }
    $boundedOutputCopy = $boundedLauncher.StandardOutput.BaseStream.CopyToAsync($boundedOutputStream)
    $boundedErrorCopy = $boundedLauncher.StandardError.BaseStream.CopyToAsync($boundedErrorStream)
    while ($true) {
        $boundedLauncher.Refresh()
        if (-not $boundedWorkerVerified -and (Test-Path -LiteralPath $boundedPidReceipt)) {
            $pidValue = $null
            try {
                $pidDocument = Get-Content -LiteralPath $boundedPidReceipt -Raw | ConvertFrom-Json
                $pidValue = $pidDocument.$PidField
            } catch { } # The worker may be atomically replacing / flushing its receipt.
            if ($pidValue) {
                $candidate = [Diagnostics.Process]::GetProcessById([int]$pidValue)
                if ($candidate.StartTime.ToUniversalTime() -lt $boundedLaunchedUtc.AddSeconds(-2)) {
                    throw 'Receipt points to a process predating this launch.'
                }
                $ancestorProcess = $candidate
                $owned = $false
                for ($depth = 0; $depth -lt 8; $depth++) {
                    if ($ancestorProcess.Id -eq $boundedLauncher.Id) { $owned = $true; break }
                    $parentId = [AgriVisionBoundedProcessNative]::ParentId($ancestorProcess)
                    if ($parentId -le 0 -or $parentId -eq $PID) { break }
                    $ancestorProcess = [Diagnostics.Process]::GetProcessById($parentId)
                }
                if (-not $owned) { throw 'Receipt PID is not a descendant of this launch.' }
                $boundedWorker = $candidate
                $boundedWorkerId = $candidate.Id
                $boundedWorkerVerified = $true
            }
        }
        $workerAlive = $false
        if ($boundedWorkerVerified) {
            $boundedWorker.Refresh()
            $workerAlive = -not $boundedWorker.HasExited
            if ($workerAlive) {
                $boundedObservedAlive = $true
                $boundedObservedPeak = [Math]::Max($boundedObservedPeak, $boundedWorker.PeakWorkingSet64)
                if ($boundedWorker.PeakWorkingSet64 -gt $MaxRssBytes) { $boundedFailure = 'actual_worker_rss_exceeded' }
            }
        }
        if ($boundedClock.Elapsed.TotalSeconds -gt $WallSeconds) { $boundedFailure = 'external_wall_exceeded' }
        if (-not $boundedWorkerVerified -and $boundedClock.Elapsed.TotalSeconds -gt $PidDiscoverySeconds) {
            $boundedFailure = 'actual_worker_pid_not_observed'
        }
        if ($boundedFailure) {
            Stop-BoundedOwnedTask
            $boundedOwnedStopped = $true
            break
        }
        if ($boundedLauncher.HasExited -and -not $workerAlive) { break }
        Start-Sleep -Milliseconds $PollMilliseconds
    }
    $boundedLauncher.WaitForExit(5000) | Out-Null
    if ($boundedLauncher.HasExited) { $boundedExitCode = $boundedLauncher.ExitCode }
    if (-not $boundedObservedAlive -and -not $boundedFailure) { $boundedFailure = 'actual_worker_not_observed_alive' }
    if ($boundedExitCode -ne 0 -and -not $boundedFailure) { $boundedFailure = 'worker_exit_nonzero' }
} catch {
    $boundedFailure = 'supervisor_error: ' + $_.Exception.Message
    try { Stop-BoundedOwnedTask; $boundedOwnedStopped = $true } catch { }
} finally {
    $boundedClock.Stop()
    if ($boundedOutputCopy -and $boundedErrorCopy) {
        try {
            $boundedLogCopiesComplete = [Threading.Tasks.Task]::WaitAll(
                [Threading.Tasks.Task[]]@($boundedOutputCopy, $boundedErrorCopy), 5000)
        } catch {
            $boundedLogCopiesComplete = $false
            $boundedLogCopyError = $_.Exception.Message
        }
    }
    if ($boundedOutputStream) { $boundedOutputStream.Dispose() }
    if ($boundedErrorStream) { $boundedErrorStream.Dispose() }
    if (-not $boundedLogCopiesComplete -and -not $boundedFailure) { $boundedFailure = 'worker_log_streams_incomplete' }
    $boundedReport = [ordered]@{
        status = $(if ($boundedFailure) { 'failed' } else { 'completed' })
        reason = $boundedFailure
        supervisor_sha256 = (Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()
        actual_worker_pid = $boundedWorkerId
        launcher_pid = $(try { $boundedLauncher.Id } catch { $null })
        actual_worker_parent_chain_verified = $boundedWorkerVerified
        actual_worker_observed_alive = $boundedObservedAlive
        actual_worker_observed_peak_rss_bytes = $boundedObservedPeak
        external_elapsed_seconds = $boundedClock.Elapsed.TotalSeconds
        max_wall_seconds = $WallSeconds
        max_rss_bytes = $MaxRssBytes
        poll_milliseconds = $PollMilliseconds
        watchdog_scope = 'Actual worker process; periodic external checks, not aggregate tree memory or an OS reservation.'
        stopped_only_owned_task = $boundedOwnedStopped
        worker_exit_code = $boundedExitCode
        logs_complete = $boundedLogCopiesComplete
        log_copy_error = $boundedLogCopyError
        process_receipt = $boundedPidReceipt
        stdout_log = $boundedOutPath
        stderr_log = $boundedErrPath
    }
    $boundedReport | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $boundedSupervisorPath -Encoding utf8
    $boundedReport | ConvertTo-Json -Depth 5
    if ($boundedWorker) { $boundedWorker.Dispose() }
    $boundedLauncher.Dispose()
}
if ($boundedFailure -eq 'external_wall_exceeded') { exit 124 }
if ($boundedFailure -eq 'actual_worker_rss_exceeded') { exit 137 }
if ($boundedFailure -eq 'worker_exit_nonzero' -and $boundedExitCode) { exit $boundedExitCode }
if ($boundedFailure) { exit 125 }
exit 0
