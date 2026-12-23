#!/bin/bash
cd "$(dirname "$0")" || exit 1
BIN="${TMPDIR:-/tmp}/matrix_rain"
c++ -std=c++17 -O2 -o "$BIN" matrix_rain.cpp && "$BIN"
