# Pull the "test campaign" scans from a DEBUG build on the phone and measure the liveness decision on them.
#
#   .\pull_campaign.ps1                       # the only connected device, plates assumed HSRP
#   .\pull_campaign.ps1 -Serial 192.168.1.3:40123 -Out ..\captures\run1 -NoHsrp
#
# Workflow (docs\LIVENESS.md section 6): install a debug APK, Settings -> "Developer: test campaign", pick Real car / Screen / Print (and
# a note: display, light), do full plate scans; every scan is saved to History with its tag. Then run this script.
# It copies <app files>\history off the phone with `run-as` (debug builds only - a release build is not readable that way), unpacks it and
# runs ml\eval\liveness_real_eval.py, which reports APCER / BPCER per display and light and writes cues.csv for tuning.
#
# The photos are personal data (plates, sometimes people): keep the output folder private and delete it when done.
param(
  [string]$Serial,
  [string]$Out = "captures",
  [switch]$NoHsrp,
  [string]$Package = "com.tieitup.vinplate_tester"
)
$ErrorActionPreference = "Stop"
$sdk = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { "$env:LOCALAPPDATA\Android\Sdk" }
$adb = Join-Path $sdk "platform-tools\adb.exe"
if (-not (Test-Path $adb)) { throw "adb not found at $adb (set ANDROID_HOME)" }
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $here "..\ml\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "ml\.venv python not found at $py" }

$target = @(); if ($Serial) { $target = @("-s", $Serial) }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$tar = Join-Path $Out "history.tar"

# `exec-out` keeps the bytes binary-safe; a PowerShell `>` would re-encode them, so the redirect is done by cmd.exe
cmd /c "`"$adb`" $($target -join ' ') exec-out run-as $Package tar cf - files/history > `"$tar`""
if ((Get-Item $tar).Length -lt 1024) { throw "Nothing was copied. Is a DEBUG build of $Package installed (run-as does not work on release builds) and is there a scan in History?" }
tar xf $tar -C $Out
$root = Join-Path $Out "files\history"
$n = (Get-ChildItem $root -Directory).Count
Write-Host "$n scans pulled into $root"

$args = @("-I", "-X", "utf8", (Join-Path $here "..\ml\eval\liveness_real_eval.py"), "--root", $root, "--out", (Join-Path $Out "report"))
if (-not $NoHsrp) { $args += "--hsrp" }
& $py @args
Write-Host "report: $(Join-Path $Out 'report\report.txt')   per-scan cues: $(Join-Path $Out 'report\cues.csv')"
