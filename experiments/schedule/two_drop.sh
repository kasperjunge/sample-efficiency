#!/bin/sh
# From the project root, supply absolute trainer and Python paths and a Unix cutoff.
set -eu
set -C
trainer=$1
python=$2
deadline=$3
work=.runs/E015
mkdir "$work"
for file in manifest.json tokenizer.json train.rows validation.rows; do
  ln -s "../E005/$file" "$work/$file"
done
ln -s ../E005/prefix.safetensors "$work/state.safetensors"
sed '/else if(policy=="step")/c\
        else if(policy=="two_drop") lr=j<=149 ? 0.0003 : j<=500 ? 0.000165 : 0.00003;
' experiments/schedule/stream.cpp > "$work/stream.cpp"
grep -q 'j<=149' "$work/stream.cpp"
xcrun clang++ -O3 -std=c++20 -Wall -Wextra -I"$trainer" -isystem "$trainer/.mlx/mlx/include" \
  "$work/stream.cpp" -L"$trainer/lib" -lmlx -Wl,-rpath,"$trainer/lib" -o "$work/stream"
# Preserve the archived E010 driver. Stop after the predeclared raw evaluation.
sed -e 's/choices=("E010", "E011")/choices=("E015",)/' -e '/score("raw", shape(final))/a\
    return
' experiments/schedule/blend.py > "$work/score.py"
PYTHONPATH="$PWD/experiments/schedule" "$python" "$work/score.py" "$trainer" \
  --study E015 --arms two_drop --deadline "$deadline" > results/E015.jsonl
