#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
dir=$(mktemp -d);trap 'rm -rf "$dir"' EXIT
python3 toolchain.py "$dir"
export PYTHONPATH="$dir/Namak-0.31.0"
compiler="$PYTHONPATH/namak.py"
python3 native/schedule.py "$compiler"
python3 "$compiler" --version | grep -Fx 'Namak 0.31.0'
python3 "$compiler" tensor x86 -o "$dir/namak_tensor.h"
cp "$dir/namak_tensor.h" src/namak_tensor.h
# Lower one through four rows of the joiner projection using the same NAMAK tensor emitter.
python3 -c 'from tensor.gen import quant;print("\n".join(quant(r,2) for r in (1,2,3,4)));print(quant(4,1))' > src/join.h
# Generate and link the NAMAK wave planner into the runtime.
python3 "$compiler" emit --strict src/plan.namak > "$dir/plan.c"
echo 'int namakasr_plan(int n,int original){return (int)fn_pieces(n,original);} int namakasr_cut(int n,int f,int q){return (int)fn_clamp_cut(n,f,q);}' >> "$dir/plan.c"
gcc -O3 -std=gnu11 -Dmain=planner_example -c "$dir/plan.c" -o "$dir/plan.o"
mkdir -p bin
target=bin/namakssr-engine
flags=(-march=znver4 -mprefer-vector-width=512)
case "${1:-}" in
  --compat) flags=(-march=x86-64-v3 -DNAMAK_COMPAT); target=bin/namakssr-avx2 ;;
  "") ;;
  *) echo "Usage: bash build.sh [--compat]" >&2; exit 2 ;;
esac
gcc -DNAMAK_FAST23 -O3 -ffast-math -fno-strict-aliasing -std=gnu11 "${flags[@]}" -pthread -fopenmp src/main.c src/audio.c "$dir/plan.o" -lm -Wl,-l:libdeflate.so.0 -o "$target"
