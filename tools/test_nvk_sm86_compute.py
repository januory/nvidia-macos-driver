#!/usr/bin/env python3
"""Check the SM86 patch and, with a log from test_nvk_sm86_compute.m, its generated code.

On an SM86 Mac run the executable with MESA_SHADER_CACHE_DISABLE=true,
NVMTL_PROCESS_ENV=1 and NAK_DEBUG=print. Pass stderr as the argument here.
The unpatched compiler gives the same pixels but emits no streaming hints
and allocates 140 bytes of scratch instead of 128.
"""
from pathlib import Path
import re
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
build = (root / 'build/build_nvk.sh').read_text()
chains = re.findall(r'^\s*(\d+\.\d+)\)\s+FIXES=.*?CHAIN="([^"]*)"', build, re.M | re.S)
patch = 'nvk-sm86-compute'
assert [rel for rel, chain in chains if patch in chain.split()] == ['3.1']
src = (root / 'nvk' / (patch + '.patch')).read_text()
assert 'sm86_compute = nak->sm == 86 && nir->info.stage == MESA_SHADER_COMPUTE' in src
assert src.index('OPT(nir, nak_sm86_lower_small_arrays)') < src.index('nak->sm == 120')
assert src.index('OPT(nir, nak_sm86_select_scratch_stores)') < src.index('nir_opt_shrink_vectors')
assert src.index('nir_divergence_analysis(nir)') < src.index('nak_sm86_stream_pixel_pair(block)')
subprocess.run(['clang', '-fobjc-arc', '-fsyntax-only', '-Werror',
                str(Path(__file__).with_suffix('.m'))], check=True)


def check_codegen(log):
    # Isolate structured NIR for each entry point, ignoring driver helper kernels
    # and the separately scheduled NAK variants.
    shaders = re.split(r'^shader: ', log, flags=re.M)
    for name in ('table_map', 'private_stack'):
        assert 'PASS ' + name + ' on ' in log, name + ' failed its CPU reference'
        bodies = [s.split('NAK IR:')[0] for s in shaders if 'impl ' + name + ' {' in s]
        assert bodies, 'missing NIR for ' + name
        for body in bodies:
            if name == 'table_map':
                loads = [line for line in body.splitlines() if '@load_global_nv' in line]
                stores = [line for line in body.splitlines() if '@store_global_nv' in line]
                assert len(loads) == 13 and len(stores) == 1
                assert 'non-temporal' in loads[0] and 'non-temporal' in stores[0]
                assert all('non-temporal' not in line for line in loads[1:])
            else:
                assert 'scratch: 128\n' in body, 'only the 32-word stack belongs in scratch'
                assert body.count('@load_scratch_nv') == 1
                assert body.count('@store_scratch_nv') == 1


if len(sys.argv) == 2:
    check_codegen(Path(sys.argv[1]).read_text())
    print('PASS SM86 generated code and Metal output')
else:
    print('PASS SM86 patch integration and Metal test build')
