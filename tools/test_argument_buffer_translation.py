#!/usr/bin/env python3
"""Check a fragment shader's argument-buffer sampler retry through the translator C ABI.

Usage: python3 tools/test_argument_buffer_translation.py /path/to/libnvmtl_translate.dylib
Requires spirv-val and spirv-dis on PATH.
"""
import argparse
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile


FIXTURE = (Path(__file__).resolve().parents[1] /
           'translator/translator/tests/fixtures/argument_buffer_sampled_color.ll')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    args = parser.parse_args()

    # Let the wrapper enter the sampler retry by itself.
    os.environ.pop('NVMTL_ARGBUF_SAMPLERS', None)
    library = ctypes.CDLL(str(args.library.resolve()))
    translate = library.nvmtl_translate
    translate.argtypes = [ctypes.c_char_p, ctypes.c_char_p,
                          ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
                          ctypes.c_void_p, ctypes.c_size_t]
    translate.restype = ctypes.c_int
    free = library.nvmtl_translate_free
    free.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    free.restype = None

    output, size = ctypes.c_void_p(), ctypes.c_size_t()
    error = ctypes.create_string_buffer(8192)
    result = translate(FIXTURE.read_bytes(), b'fragment', ctypes.byref(output),
                       ctypes.byref(size), error, len(error))
    try:
        assert result == 0, error.value.decode(errors='replace')
        data = ctypes.string_at(output, size.value)
    finally:
        if output.value:
            free(output, size.value)

    with tempfile.TemporaryDirectory(prefix='nvmtl-argument-buffer-') as directory:
        path = Path(directory) / 'shader.spv'
        path.write_bytes(data)
        subprocess.run(['spirv-val', '--target-env', 'vulkan1.2', '--scalar-block-layout',
                        str(path)], check=True)
        assembly = subprocess.check_output(['spirv-dis', str(path), '-o', '-'], text=True)

    definitions = {}
    for line in assembly.splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[1] == '=':
            definitions[fields[0]] = fields[2:]
    tint_pointers = {name for name, op in definitions.items()
                     if op == ['OpTypePointer', 'PhysicalStorageBuffer', '%v4float']}
    assert any(op[:2] == ['OpLoad', '%v4float'] and definitions[op[2]][1] in tint_pointers
               for op in definitions.values()), 'sampler retry replaced the buffer tint load'
    assert 'OpImageSampleImplicitLod' in assembly and 'OpFMul' in assembly
    print('PASS: sampler retry preserves the physical-address tint load and texture sample')


if __name__ == '__main__':
    main()
