# Run on Windows x64 before npm run dist:win. Bundle a complete Python,
# not a venv whose base interpreter lives outside the installed application.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$runtimeTarget = Join-Path $projectRoot 'desktop/runtime'
$staging = Join-Path ([IO.Path]::GetTempPath()) ('lakes-runtime-' + [guid]::NewGuid())
function Invoke-Checked {
    param([string]$Command, [string[]]$Arguments)
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Command failed (exit $LASTEXITCODE)" }
}
Push-Location $projectRoot
try {
    if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { throw 'Build the runtime on Windows x64.' }
    if (Test-Path $runtimeTarget) { throw 'desktop/runtime already exists. Move it aside before rebuilding.' }
    Invoke-Checked uv @('python', 'install', '3.12')
    $managedPython = (& uv python find --managed-python 3.12).Trim()
    if ($LASTEXITCODE -ne 0) { throw 'Managed Python 3.12 was not found.' }
    New-Item -ItemType Directory -Path $staging | Out-Null
    $bundle = Join-Path $staging 'runtime'
    Copy-Item -LiteralPath (Split-Path $managedPython -Parent) -Destination $bundle -Recurse
    # This private copy belongs to the application; leave uv's original untouched.
    Get-ChildItem -LiteralPath $bundle -Filter 'EXTERNALLY-MANAGED' -Recurse | Remove-Item -Force
    $requirements = Join-Path $staging 'pylock.toml'
    # PEP 751 keeps the exact wheel URLs, including the explicit CUDA index.
    Invoke-Checked uv @('export', '--locked', '--no-dev', '--no-emit-project', '--format', 'pylock.toml', '--output-file', $requirements)
    $python = Join-Path $bundle 'python.exe'
    Invoke-Checked uv @('pip', 'sync', '--python', $python, '--require-hashes', '--only-binary', ':all:', $requirements)
    Invoke-Checked $python @('desktop/scripts/bundle-vc-runtime.py', '--runtime', $bundle)
    # Check the relocated interpreter, native GIS libraries and CPU inference.
    Invoke-Checked $python @('-c', 'import torch, torchvision, rasterio, pyproj, pyogrio, segmentation_models_pytorch; assert (torch.ones(2)+1).sum().item()==4; print(torch.__version__)')
    Move-Item -LiteralPath $bundle -Destination $runtimeTarget
    Write-Host 'Windows Python runtime is ready in desktop/runtime.'
} finally {
    if (Test-Path $staging) { Remove-Item -LiteralPath $staging -Recurse -Force }
    Pop-Location
}
