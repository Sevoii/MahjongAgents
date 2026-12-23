# SPDX-License-Identifier: MIT
"""Download Epsilon Prism v760 from its official release and convert it for the simulator (run by setup.sh).

Does nothing when weights/ already holds a good copy. The release and the parameters in it must have the known sha256.
Needs a clone of the repository: the converter is agents/epsilon_prism/scripts/convert_weights.py.
"""
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "weights"
CONVERTER = HERE.parent / "agents" / "epsilon_prism" / "scripts" / "convert_weights.py"
NAME = "epsilon-prism-v760"
URL = f"https://github.com/KoutaChan/Epsilon/releases/download/{NAME}/{NAME}.zip"
ZIP_SHA = "d1c269fbbd4153ec4840fe3950cbd62fd14874bbdd263ebd377c7ae38cc48239"
BIN_SHA = "0b8a5af40a0b0bc3e546f6303293023d82f8258df0b4cf11670e2edfd54f2310"      # m0/weights.bin
FILES = ("m0/weights.bin", "m0/model.json", "policy.json")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def good() -> bool:
    """weights/ holds a complete conversion of exactly these parameters."""
    js, st = OUT / f"{NAME}.json", OUT / f"{NAME}.safetensors"
    if not (js.is_file() and st.is_file()):
        return False
    try:
        meta = json.loads(js.read_text(encoding="utf-8"))
        return meta["source"]["sha256"] == BIN_SHA and meta["safetensors"]["sha256"] == sha(st.read_bytes())
    except (ValueError, KeyError, TypeError):
        return False


def main():
    if good():
        print("Epsilon Prism v760 weights: already here")
        return
    if not CONVERTER.is_file():
        sys.exit(f"{CONVERTER} is missing: run this from a clone of the repository, or copy the weights into {OUT}")
    print(f"Downloading Epsilon Prism v760 weights: {URL}", flush=True)
    with urllib.request.urlopen(URL, timeout=120) as r:
        data = r.read()
    if sha(data) != ZIP_SHA:
        sys.exit(f"the downloaded release has sha256 {sha(data)}, expected {ZIP_SHA}")
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(io.BytesIO(data)) as z:
        for f in FILES:      # only the three known files, wherever the archive's top folder puts them
            found = [n for n in z.namelist() if n == f or n.endswith("/" + f)]
            if len(found) != 1:
                sys.exit(f"the release has {len(found)} files {f}, expected 1")
            path = Path(tmp) / f
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(z.read(found[0]))
        if sha((Path(tmp) / FILES[0]).read_bytes()) != BIN_SHA:
            sys.exit("the release holds other weights than expected")
        subprocess.run([sys.executable, str(CONVERTER), "--model-dir", tmp, "--out-dir", str(OUT), "--force"], check=True)
    if not good():
        sys.exit("the converted weights are incomplete")


if __name__ == "__main__":
    main()
