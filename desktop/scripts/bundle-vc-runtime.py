"""Bundle app-local x64 VC runtime DLLs from Microsoft's official redistributable."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import urllib.request
import xml.etree.ElementTree as ET

SOURCE_URL = "https://aka.ms/vc14/vc_redist.x64.exe"
ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    if not (runtime / "python.exe").is_file():
        parser.error("runtime must contain Windows python.exe")
    seven = subprocess.check_output([
        "node", "-e",
        "require('./desktop/node_modules/app-builder-lib/out/toolsets/7zip.js').getPath7za().then(console.log)",
    ], cwd=ROOT, text=True).strip().splitlines()[-1]
    if not Path(seven).is_file():
        raise RuntimeError("7-Zip tool was not found")
    with tempfile.TemporaryDirectory(prefix="lakes-vc-runtime-") as temporary:
        temporary = Path(temporary)
        archive = args.archive or temporary / "vc_redist.x64.exe"
        if args.archive is None:
            urllib.request.urlretrieve(SOURCE_URL, archive)
        data = archive.read_bytes()
        cabinets = []
        start = 0
        while (offset := data.find(b"MSCF", start)) >= 0:
            start = offset + 4
            size = struct.unpack_from("<I", data, offset + 8)[0]
            if 36 < size <= len(data) - offset:
                cabinet = temporary / f"cab-{offset}.cab"
                cabinet.write_bytes(data[offset:offset + size])
                cabinets.append(cabinet)
        if len(cabinets) != 2:
            raise RuntimeError("Unexpected Microsoft redistributable container layout")

        def extract(source, destination):
            subprocess.run([seven, "x", "-y", f"-o{destination}", str(source)], check=True,
                           stdout=subprocess.DEVNULL)

        extract(cabinets[0], temporary / "ux")
        extract(cabinets[1], temporary / "payload")
        manifest = ET.parse(temporary / "ux" / "0").getroot()
        payload = next((item for item in manifest.iter()
                        if item.tag.endswith("Payload")
                        and "vcRuntimeMinimum_amd64" in item.get("FilePath", "")
                        and item.get("FilePath", "").endswith(".cab")), None)
        if payload is None:
            raise RuntimeError("No x64 runtime cabinet found")
        source = temporary / "payload" / payload.attrib["SourcePath"]
        if hashlib.sha1(source.read_bytes()).hexdigest().upper() != payload.attrib["Hash"]:
            raise RuntimeError("Microsoft cabinet manifest hash mismatch")
        extract(source, temporary / "dlls")
        copied = []
        for dll in (temporary / "dlls").glob("*.dll_amd64"):
            name = dll.name.removesuffix("_amd64")
            shutil.copy2(dll, runtime / name)
            copied.append(name)
        if "msvcp140.dll" not in copied or "vcruntime140_1.dll" not in copied:
            raise RuntimeError("Required Visual C++ runtime DLLs are missing")
        (runtime / "vc-runtime-source.json").write_text(json.dumps({
            "source": SOURCE_URL, "sha256": hashlib.sha256(data).hexdigest(), "files": sorted(copied),
            "notice": "Microsoft Visual C++ Redistributable runtime. Copyright Microsoft Corporation.",
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Bundled {len(copied)} x64 VC runtime DLLs")


if __name__ == "__main__":
    main()
