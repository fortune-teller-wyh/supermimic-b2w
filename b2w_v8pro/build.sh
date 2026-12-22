#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python3}"
m=$("$PY" -c 'import mujoco, pathlib; print(pathlib.Path(mujoco.__file__).parent)')
g++ -O3 -std=c++17 -fPIC -shared -I"$m/include" b2w_v8pro/roll_v8pro.cc "$m"/libmujoco.so.* -Wl,-rpath,"$m" -o b2w_v8pro/roll_v8pro.so
