param([switch]$NoStart)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
function Invoke-Checked {
    param([string]$Command, [string[]]$Arguments)
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Command failed (exit $LASTEXITCODE)" }
}
Push-Location $projectRoot
try {
    if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
        throw 'Windows x64 is required.'
    }
    Get-Command uv, node, npm.cmd -ErrorAction Stop | Out-Null
    Invoke-Checked node @('-e', 'const [a,b]=process.versions.node.split(".").map(Number); if(a<22||(a===22&&b<12)) process.exit(1)')
    $archive = Join-Path $projectRoot 'lakes_desktop_guizhou_five_trial_data.zip'
    $trial = Join-Path $projectRoot 'trial-data'
    if (-not (Test-Path $trial) -and (Test-Path $archive)) {
        Expand-Archive -LiteralPath $archive -DestinationPath $trial
    }
    if (-not (Test-Path (Join-Path $trial 'best.pt'))) {
        throw 'Extract the trial ZIP into trial-data first (best.pt, imagery, models, terrain).'
    }
    Invoke-Checked uv @('sync', '--locked', '--no-dev', '--no-install-project', '--python', '3.12')
    Invoke-Checked npm.cmd @('--prefix', 'desktop', 'ci')
    Invoke-Checked node @('desktop/node_modules/electron/install.js')
    if (-not $NoStart) {
        Invoke-Checked npm.cmd @('--prefix', 'desktop', 'start', '--', "--user-data-dir=$(Join-Path $projectRoot '.trial-profile')")
    }
} finally { Pop-Location }
