"""Emit device availability for the desktop settings dialog."""
import json

from lake_workbench.devices import inspect_devices


if __name__ == "__main__":
    print(json.dumps(inspect_devices(), ensure_ascii=True), flush=True)
