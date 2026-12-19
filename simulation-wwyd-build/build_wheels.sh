# OUR END (WSL Ubuntu): build the bundle's wheels.  bash simulation-wwyd-build/build_wheels.sh, then copy ~/wwyd-build/wheels/*
# into simulation-wwyd/wheels/ and update the sha256 table in simulation-wwyd/wheels/README.md.
set -euo pipefail
. ~/.cargo/env
B=~/wwyd-build
mkdir -p $B && cd $B
[ -d venv ] || python3 -m venv venv
. venv/bin/activate
pip -q install -U pip maturin==1.9.6 ziglang uv build hatchling
# a clean clone of the committed wwyd-simulation branch (never the working tree)
rm -rf src && git clone -q -b wwyd-simulation /mnt/c/Users/a/PycharmProjects/MahjongAgents src
cd src && git log --oneline -1
mkdir -p agents/epsilon_prism/epsilon_rs/data && cp /mnt/c/Users/a/PycharmProjects/MahjongAgents/agents/epsilon_prism/epsilon_rs/data/decomposition-v4.bin agents/epsilon_prism/epsilon_rs/data/
uv python install 3.10 3.11 3.12 3.13 >/dev/null
PYS="$(for v in 3.10 3.11 3.12 3.13; do uv python find $v; done | tr '\n' ' ')"
echo "interpreters: $PYS"
rm -rf $B/wheels && mkdir -p $B/wheels
for d in riichienv riichienv_ext agents/epsilon_prism/epsilon_rs; do
  (cd $d && maturin build --release --zig --compatibility manylinux_2_28 -i $PYS -o $B/wheels 2>&1 | grep -E "Built wheel|rror" | head -20)
done
for d in mjagents agents/epsilon_prism simulation; do
  (cd $d && python -m build --wheel --no-isolation -o $B/wheels >/dev/null && echo "built $d")
done
ls -la $B/wheels
(cd $B/wheels && sha256sum *.whl)
