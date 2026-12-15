import hashlib
import json
import sys
from pathlib import Path

from lake_workbench.models.runtime import load_model_checkpoint
from run_inference import validate_model


def main():
    path = Path(sys.argv[1]).resolve()
    try:
        model = load_model_checkpoint(path, device="cpu")
        channels = validate_model(model)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    except (Exception, SystemExit) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(json.dumps({
        "name": model.config.get("display_name") or model.config.get("run_name") or f"{path.parent.name} / {path.name}",
        "model_type": model.model_type,
        "input_bands": channels,
        "sha256": digest,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
