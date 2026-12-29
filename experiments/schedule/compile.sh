#!/bin/sh
set -eu
trainer=$1
xcrun clang++ -O3 -std=c++20 -Wall -Wextra -I"$trainer" -isystem "$trainer/.mlx/mlx/include" \
  experiments/schedule/stream.cpp -L"$trainer/lib" -lmlx -Wl,-rpath,"$trainer/lib" -o .runs/E010/stream
