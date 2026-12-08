#!/usr/bin/env python3
"""On GA10x the vendored library registers VP9 and AV1 alone. NVENCVT_AMPERE_HEVC=1 adds the HEVC decoder there and
nothing else, so H.264 stays on the card's own decoder (NVENCVT_AMPERE_ALL_DEC=1 still adds H.264, HEVC and MPEG together).
HEVC 4:4:4 is the reason: the card's own HEVC decoder refuses it, and a decoder that registers and then fails is worse
than none, so each codec is let in only once it was measured on the card. The gate is compiled out of the decoder source
and run on a table; the call sites are checked in the text around it.

usage: test_nvencvt_ampere_hevc.py [repo root]"""
import pathlib, platform, shutil, subprocess, sys, tempfile

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1])
src = (root / 'vendor/nvenc/vt/nvencvt_dec.c').read_text()
fails = 0


def check(name, ok, detail=''):
    global fails
    print(('ok   ' if ok else 'FAIL ') + name + (f' ({detail})' if detail else ''))
    fails += 0 if ok else 1


start = src.find('const bool ampere = gNvencvtGpu == 3;')
end = src.find('// Blackwell (4)', start)
gate = src[start:end] if start >= 0 and end > start else None
check('the decoder has a gate for GA10x', gate is not None)

if gate and shutil.which('clang') and platform.system() == 'Darwin':
    harness = ('#include <stdbool.h>\n#include <stdio.h>\n#include <string.h>\n'
               'static const char *gAll, *gHevc;\n'
               'static const char *fake_getenv(const char *n) { return !strcmp(n, "NVENCVT_AMPERE_ALL_DEC") ? gAll : !strcmp(n, "NVENCVT_AMPERE_HEVC") ? gHevc : NULL; }\n'
               '#define getenv(n) fake_getenv(n)\n'
               '#define DLOG(...) ((void)0)\n'
               'static int gNvencvtGpu;\n'
               'static void run(int gpu, const char *all, const char *hevc, int *out) {\n'
               '  gNvencvtGpu = gpu; gAll = all; gHevc = hevc;\n' + gate +
               '\n  out[0] = av1Vp9Only; out[1] = hevcIn;\n}\n'
               'int main(void) {\n'
               '  for (int gpu = 1; gpu <= 5; gpu++) for (int a = 0; a < 2; a++) for (int h = 0; h < 2; h++) {\n'
               '    int out[2]; run(gpu, a ? "1" : NULL, h ? "1" : NULL, out);\n'
               '    printf("%d %d %d %d %d\\n", gpu, a, h, out[0], out[1]);\n'
               '  }\n  return 0; }\n')
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        (d / 'h.c').write_text(harness)
        r = subprocess.run(['clang', '-o', str(d / 'h'), str(d / 'h.c')], capture_output=True, text=True)
        check('the gate compiles on its own', r.returncode == 0, r.stderr.strip()[-300:])
        if r.returncode == 0:
            out = subprocess.run([str(d / 'h')], capture_output=True, text=True).stdout.split('\n')
            # (card, ALL_DEC set, AMPERE_HEVC set) -> (H.264 / avc3 / MPEG kept out, HEVC let in)
            got = {tuple(map(int, l.split()[:3])): tuple(bool(int(x)) for x in l.split()[3:5]) for l in out if l.strip()}
            # cards: 1 Ada, 2 TU117, 3 GA10x, 4 Blackwell, 5 Turing
            check('every card was answered', len(got) == 20)
            check('unset: GA10x gets VP9 and AV1 alone', got[(3, 0, 0)] == (True, False))
            check('NVENCVT_AMPERE_HEVC=1 adds HEVC on GA10x and nothing else', got[(3, 0, 1)] == (True, True))
            check('NVENCVT_AMPERE_ALL_DEC=1 still adds H.264, HEVC and MPEG on GA10x', got[(3, 1, 0)] == (False, True) and got[(3, 1, 1)] == (False, True))
            check('neither switch changes the other cards', all(got[(g, a, h)] == (False, True) for g in (1, 2, 4, 5) for a in (0, 1) for h in (0, 1)))
else:
    print('skip: the table needs a Mac with clang')

check('the HEVC registration is the one the gate feeds',
      'if (NV_HEVC_HDR && hevcIn && !h264Only && !getenv("NVENCVT_NO_HEVCDEC"))' in src)
check('H.264, avc3 and MPEG still read the gate that keeps them out on GA10x',
      'av1Vp9Only ? kVTCouldNotFindVideoDecoderErr : reg(kCMVideoCodecType_H264' in src and src.count('!av1Vp9Only') == 2)

print(f'{fails} failed' if fails else 'all passed')
sys.exit(1 if fails else 0)
