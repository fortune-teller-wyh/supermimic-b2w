set -e
m=$(${PYTHON:-python} -c 'import mujoco,pathlib;print(pathlib.Path(mujoco.__file__).parent)')
d=b2w_v42
g++ -O3 -fopenmp -std=c++17 -fPIC -shared -I"$m/include" "$d/roll.cc" "$m"/libmujoco.so.* -Wl,-rpath,"$m" -o "$d/roll.so"
