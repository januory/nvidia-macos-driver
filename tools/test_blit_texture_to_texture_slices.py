#!/usr/bin/env python3
"""The whole-texture blit copies every slice and mip, not just slice 0 of level 0.

Metal's `copyFromTexture:toTexture:` copies the whole texture: every mip level of every array slice (and every depth
slice of a 3D texture). UE's Metal RHI relies on that: when the render target pool's allocator defragments, it relocates
a pooled texture by creating a new one at the destination heap offset and preserving the contents with this whole-texture
blit (FMetalPoolAllocator::FlushDefragCopies -> CopyFromTextureToTexture(a, b)). The shim copied only sourceSlice 0 /
sourceLevel 0, so one defrag drop of the 2-slice toon profile atlas left slice 1 zero; the materials sampling the moved
slice read black and the floor rendered black for the rest of the run (the engine does not know the contents were lost,
so it never re-bakes the atlas).

A host machine has no Metal to replay a blit on, so this checks the subresource coverage of the method: it must bound
its loops with the slice count and mip count and hand each (slice, level) to the checked per-subresource copy.

    python3 tools/test_blit_texture_to_texture_slices.py [NVMTLObjects.m]

The optional argument points at another copy of the source for the negative control: the file before this fix copies
`sourceSlice:0 sourceLevel:0` once and fails the check.
"""
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parents[1]
path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else root / 'plugin/NVMTLObjects.m'
source = path.read_text(errors='replace')

SIGNATURE = '- (void)copyFromTexture:(id<MTLTexture>)src toTexture:(id<MTLTexture>)dst'


def method_body(text):
    start = text.find(SIGNATURE)
    if start < 0:
        return ''
    brace = text.index('{', start)
    cursor = brace + 1
    depth = 1
    while depth and cursor < len(text):
        depth += (text[cursor] == '{') - (text[cursor] == '}')
        cursor += 1
    return text[brace:cursor]


body = method_body(source)
if not body:
    print(f'FAIL: the whole-texture copyFromTexture:toTexture: method is missing from {path}')
    sys.exit(2)

checks = [
    ('walks the array slices', 'nvmtl_texture_slice_count' in body),
    ('walks the mip levels', 'mipmapLevelCount' in body),
    ('copies a slice other than a constant 0', 'sourceSlice:k' in body or 'sourceSlice:0' not in body),
    ('copies a level other than a constant 0', 'sourceLevel:l' in body or 'sourceLevel:0' not in body),
    ('reaches the per-subresource copy', 'sourceSize:MTLSizeMake(w, h, dp)' in body),
]

failed = 0
for name, ok in checks:
    print(('ok   ' if ok else 'FAIL ') + name)
    failed += 0 if ok else 1

if failed:
    print('\nCopied subresources in the method body:\n' + body)
sys.exit(1 if failed else 0)
