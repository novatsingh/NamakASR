"""Build the same CPU recognizer as a WebAssembly SIMD reactor."""
from pathlib import Path
import subprocess as sp, sys, os
os.chdir(Path(__file__).resolve().parents[1])
build=Path('build/web')
sp.run([sys.executable,'native/prepare.py',build],check=True)
zig=[sys.executable,'-m','ziglang']
assert sp.check_output([*zig,'version'],text=True).strip()=='0.13.0'
sp.run([*zig,'cc','-target','wasm32-wasi','-mexec-model=reactor','-msimd128',
    '-std=gnu11','-O3','-ffast-math','-fno-strict-aliasing','-Inative','-Ibuild/web',
    '-iquote','src','-Wl,-z,stack-size=4194304','-Wl,--strip-all',
    'native/engine.c','-o',build/'namakssr.wasm'],check=True)
