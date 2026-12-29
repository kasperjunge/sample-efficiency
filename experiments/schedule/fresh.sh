#!/bin/sh
# Compile a fresh trajectory with the original backend and one seed change.
set -eu
trainer=$1
work=.runs/E011
mkdir "$work"
for file in manifest.json tokenizer.json train.rows validation.rows; do
  ln -s "../E005/$file" "$work/$file"
done
test "$(grep -c 'random::seed(42);' "$trainer/backend.cpp")" = 1
sed 's/random::seed(42);/random::seed(43);/' "$trainer/backend.cpp" > "$work/backend.cpp"
sed -e 's/if (cursor!=2601)/if (cursor!=0)/' \
    -e 's/for(int j=1;/for(int j=-2600;/' \
    -e 's/if(policy=="cooldown") lr=/if(j<=0) lr=0.0003*std::min(1.0,step\/(15481*0.02)); else if(policy=="cooldown") lr=/' \
    experiments/schedule/stream.cpp > "$work/fresh.cpp"
grep -q 'j=-2600' "$work/fresh.cpp"
grep -q 'cursor!=0' "$work/fresh.cpp"
grep -q '15481\*0.02' "$work/fresh.cpp"
xcrun clang++ -O3 -std=c++20 -Wall -Wextra -isystem "$trainer/.mlx/mlx/include" \
  "$work/fresh.cpp" -L"$trainer/lib" -lmlx -Wl,-rpath,"$trainer/lib" -o "$work/stream"
