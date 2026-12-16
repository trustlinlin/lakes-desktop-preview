#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  echo 'Build this runtime on an Apple Silicon Mac.' >&2
  exit 1
fi
if [[ -e desktop/runtime ]]; then
  echo 'Move the existing desktop/runtime aside before rebuilding.' >&2
  exit 1
fi
staging="$(mktemp -d "$PWD/desktop/.runtime-build.XXXXXX")"
trap 'rm -rf "$staging"' EXIT
python_version=3.12.14
uv python install "$python_version"
managed_python="$(uv python find --managed-python "$python_version")"
ditto "$(dirname "$(dirname "$managed_python")")" "$staging/runtime"
find "$staging/runtime" -type f -name EXTERNALLY-MANAGED -delete
uv export --quiet --locked --no-dev --no-emit-project --format pylock.toml --output-file "$staging/pylock.toml"
uv pip sync --python "$staging/runtime/bin/python3.12" --require-hashes --only-binary :all: "$staging/pylock.toml"
ln -sf python3.12 "$staging/runtime/bin/python"
"$staging/runtime/bin/python" -I -c 'import torch, torchvision, rasterio, pyproj, pyogrio, segmentation_models_pytorch; assert (torch.ones(2)+1).sum().item()==4; print(torch.__version__)'
mv "$staging/runtime" desktop/runtime
