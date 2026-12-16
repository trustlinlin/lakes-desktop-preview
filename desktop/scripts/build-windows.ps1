$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '../..')
if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64' -or $env:OS -ne 'Windows_NT') {
    throw 'Run this script on Windows x64.'
}
foreach ($file in @('models/GC_98.62.pt', 'models/GE_97.81.pt', 'imagery/guizhou_22588/S2A_MSIL1C_20250112.img',
                    'imagery/guizhou_22588/S2A_MSIL1C_20250112.hdr',
                    'terrain/copernicus_glo30/Copernicus_DSM_COG_10_N26_00_E105_00_DEM.tif')) {
    if (-not (Test-Path -LiteralPath (Join-Path 'trial-data' $file) -PathType Leaf)) {
        throw "Missing offline sample asset: $file"
    }
}
function Invoke-Checked {
    param([string]$Command, [string[]]$Arguments)
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Command failed (exit $LASTEXITCODE)" }
}
Invoke-Checked npm.cmd @('--prefix', 'desktop', 'ci')
Invoke-Checked npm.cmd @('--prefix', 'desktop', 'test')
Invoke-Checked npm.cmd @('--prefix', 'desktop', 'run', 'prepare:win')
Invoke-Checked npm.cmd @('--prefix', 'desktop', 'run', 'dist:win')
Invoke-Checked ./desktop/runtime/python.exe @('desktop/scripts/package-offline.py')
