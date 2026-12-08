# AIKit feature gate: compile the ROCm-gated module that the Windows gate cannot see.
$ErrorActionPreference = "Stop"
$winRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$drive = $winRoot.Substring(0, 1).ToLowerInvariant()
$rest = $winRoot.Substring(2).Replace('\', '/')
$wslRoot = "/mnt/$drive$rest"
wsl.exe -d Ubuntu-24.04 -- bash -lc "cd '$wslRoot' && cargo check --features rocm"
exit $LASTEXITCODE
