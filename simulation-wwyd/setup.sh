#!/bin/bash
# One-time setup on the Adroit login node (a few minutes; mostly downloading torch):
#   bash setup.sh
# Creates the Python environment in venv_dir (config.json) from the bundled wheels, then runs a short self-test.
set -euo pipefail
cd "$(dirname "$0")"

cfg() { python3 -c "import json,sys; c=json.load(open('config.json')); v=c[sys.argv[1]]; print(v.format(netid=c['netid']) if isinstance(v, str) else v)" "$1"; }

NETID=$(cfg netid)
if [ "$NETID" = CHANGE_ME ]; then echo "Put your NetID in config.json (\"netid\") first."; exit 1; fi
if [ "$NETID" != "$USER" ]; then echo "config.json says netid=$NETID but you are logged in as $USER: fix config.json."; exit 1; fi
VENV=$(cfg venv_dir)
RESULTS=$(cfg results_dir)
TORCH=$(cfg torch)
TORCH_INDEX=$(cfg torch_index_url)

# Python 3.10-3.13 (the bundled wheels cover those): the system python3 is too old, so take Anaconda's
pyok() { python3 -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 13)))' 2>/dev/null; }
MODULE=""
if ! pyok; then
  for m in anaconda3/2025.6 anaconda3/2024.10 anaconda3/2024.6 anaconda3; do
    if module load "$m" >/dev/null 2>&1 && pyok; then MODULE=$m; break; fi
  done
fi
pyok || { echo "No Python 3.10-3.13 found (tried the anaconda3 modules). Run 'module avail python anaconda3' and tell the sender."; exit 1; }
echo "Python: $(command -v python3) ($(python3 --version)) ${MODULE:+from module $MODULE}"

mkdir -p "$(dirname "$VENV")" "$RESULTS"
python3 -m venv "$VENV"
echo "$MODULE" > "$VENV/.module"
source "$VENV/bin/activate"
export PIP_NO_CACHE_DIR=1     # the cache would land in /home and fill the quota
pip install -q --upgrade pip
echo "Installing $TORCH and dependencies from PyPI (large download)..."
if [ -n "$TORCH_INDEX" ]; then
  pip install -q "$TORCH" --index-url "$TORCH_INDEX"
else
  pip install -q "$TORCH"
fi
pip install -q numpy safetensors pyyaml ipython "pygments>=2.20.0"
echo "Installing the bundled simulator wheels..."
# --no-index: the bundled riichienv is a modified fork with the same name and version as the PyPI package
# --force-reinstall: rebuilt wheels keep their version numbers, so pip would otherwise keep an older install
pip install -q --force-reinstall --no-deps --no-index --find-links wheels \
  riichienv riichienv-ext epsilon-rs mjagents mjagents-epsilon-prism mjsim

python fetch_weights.py

echo "Self-test (a few seconds)..."
python worker.py selftest
echo
echo "Setup done. Next: bash submit.sh"
