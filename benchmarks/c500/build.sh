#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
M=${MACA_PATH:-/opt/maca}
g++ -std=c++17 -O3 -fPIC -shared -I"$M/include" -I"$M/include/mcsparse" mc_bridge.cpp \
    -L"$M/lib" -Wl,-rpath,"$M/lib" -Wl,-z,defs -lmcsparse -lmcruntime -o mc_bridge.so
ldd mc_bridge.so | grep -E 'mcsparse|mcruntime'
