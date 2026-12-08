#!/usr/bin/env python3
"""A client can ask for the other range of the format the decoder produces: a video-range stream delivered as
full-range buffers, or the reverse. libnvencvt scales the samples itself and hands out the asked-for format, because
VideoToolbox's own conversion creates the new buffer with the client's destination attributes, and a dictionary built
without key/value callbacks (BKWorkspace's Tencent decoder sends exactly { PixelFormatType: '444f' } with NULL
callbacks) faults CoreVideo's setDefaultAttachments there.

The pair table and the scaling functions are compiled out of the decoder source and run on values; the call sites are
checked in the text around them.

usage: test_nvencvt_range.py [repo root]"""
import pathlib, platform, shutil, subprocess, sys, tempfile

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1])
src = (root / 'vendor/nvenc/vt/nvencvt_dec.c').read_text()
fails = 0


def check(name, ok, detail=''):
    global fails
    print(('ok   ' if ok else 'FAIL ') + name + (f' ({detail})' if detail else ''))
    fails += 0 if ok else 1


def function(signature):
    i = src.find(signature)
    if i < 0:
        return None
    return src[i:src.index('\n}\n', i) + 3]


funcs = [function(sig) for sig in (
    'static bool range_pair(', 'static bool ten_bit_fmt(', 'static bool full_range_fmt(', 'static bool fmt_444(',
    'static int scale_luma(', 'static int scale_chroma(')]
funcs.insert(4, 'static int clamp_sample(int v, int hi) { return v < 0 ? 0 : v > hi ? hi : v; }\n')
check('the range helper functions are in the decoder', all(funcs))

if all(funcs) and shutil.which('clang') and platform.system() == 'Darwin':
    harness = ('#include <stdbool.h>\n#include <stdio.h>\n#include <CoreVideo/CoreVideo.h>\n'
               + '\n'.join(funcs) +
               'int main(void) {\n'
               '  const OSType p8v = kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange, p8f = kCVPixelFormatType_444YpCbCr8BiPlanarFullRange;\n'
               '  const OSType p10v = kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange, p10f = kCVPixelFormatType_444YpCbCr10BiPlanarFullRange;\n'
               '  const OSType q8v = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, q8f = kCVPixelFormatType_420YpCbCr8BiPlanarFullRange;\n'
               '  const OSType q10v = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, q10f = kCVPixelFormatType_420YpCbCr10BiPlanarFullRange;\n'
               '  printf("pairs %d %d %d %d %d %d %d %d %d\\n", range_pair(p8v, p8f), range_pair(p8f, p8v), range_pair(p10v, p10f),\n'
               '         range_pair(q8v, q8f), range_pair(q10v, q10f), range_pair(p8v, q8f), range_pair(p8v, p8v),\n'
               '         range_pair(p8v, kCVPixelFormatType_32BGRA), range_pair(p10v, p10f));\n'
               '  printf("ten %d %d %d\\n", ten_bit_fmt(p10v), ten_bit_fmt(p8v), ten_bit_fmt(q10f));\n'
               '  printf("full %d %d %d\\n", full_range_fmt(p8f), full_range_fmt(p8v), full_range_fmt(q10f));\n'
               '  printf("444 %d %d %d\\n", fmt_444(p8v), fmt_444(q8v), fmt_444(p10f));\n'
               '  printf("luma8 %d %d %d %d\\n", scale_luma(16, false, true), scale_luma(235, false, true), scale_luma(0, false, false), scale_luma(255, false, false));\n'
               '  printf("chroma8 %d %d %d\\n", scale_chroma(128, false, true), scale_chroma(16, false, true), scale_chroma(240, false, true));\n'
               '  printf("luma10 %d %d %d\\n", scale_luma(64, true, true), scale_luma(940, true, true), scale_luma(1023, true, false));\n'
               '  printf("chroma10 %d %d %d\\n", scale_chroma(512, true, true), scale_chroma(64, true, true), scale_chroma(960, true, true));\n'
               '  printf("round %d %d\\n", scale_luma(17, false, true), scale_luma(234, false, true));\n'
               '  return 0; }\n')
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        (d / 'h.c').write_text(harness)
        r = subprocess.run(['clang', '-o', str(d / 'h'), str(d / 'h.c'), '-framework', 'CoreVideo'], capture_output=True, text=True)
        check('the helpers compile on their own', r.returncode == 0, r.stderr.strip()[-300:])
        if r.returncode == 0:
            out = subprocess.run([str(d / 'h')], capture_output=True, text=True).stdout
            got = {l.split()[0]: [int(x) for x in l.split()[1:]] for l in out.strip().split('\n')}
            check('every same-layout pair is a range pair, and only those',
                  got['pairs'] == [1, 1, 1, 1, 1, 0, 0, 0, 1], got.get('pairs'))
            check('bit depth and layout are read from the format', got['ten'] == [1, 0, 1] and got['444'] == [1, 0, 1])
            check('full range is read from the format', got['full'] == [1, 0, 1])
            check('8-bit video to full maps 16..235 to 0..255 and leaves neutral chroma', got['luma8'] == [0, 255, 16, 235] and got['chroma8'] == [128, 0, 256])
            check('10-bit video to full maps 64..940 to 0..1023', got['luma10'] == [0, 1023, 940] and got['chroma10'] == [512, 0, 1024])
            check('the endpoints round to the full-range ends', got['round'] == [1, 254], got.get('round'))
else:
    print('skip: the table needs a Mac with clang')

check('set_output decides the client format through the pair table', 'range_pair(pf, want)) s->pfOut = want' in src)
check('the session attributes and the fallback buffer use the client format',
      'CFNumberCreate(NULL, kCFNumberSInt32Type, &outpf)' in src and 's->pfOut ? s->pfOut : s->pf' in src)
check('range conversion preserves destination attributes in the session and pool',
      'want == outpf' in src and 'CFDictionaryRef pool_attrs = attrs;' in src)
check('the copy path converts before the frame is emitted', 'if (s->pfOut && s->pfOut != s->pf) range_convert(' in src)
check('the copy scales through lookup tables built once', 'g_tab8' in src and 'pthread_once(&g_tab_once, build_range_tables)' in src and 'p[x] = tl[p[x]]' in src)

print(f'{fails} failed' if fails else 'all passed')
sys.exit(1 if fails else 0)
