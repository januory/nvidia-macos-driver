"""Fold absent private Mesa entry points to null in a fresh macOS NVK build.

Mesa generates dispatch tables with weak references for every possible entry
point. A first link tells us which implementations this exact build supplies.
Leaving the rest for dyld causes a flat lookup across the host app's loaded
images for every missing function on each dlopen.
"""
from pathlib import Path
import re
import sys


TABLES = {
    'nouveau/vulkan/nvk_entrypoints.c': ('nvk_',),
    'vulkan/runtime/vk_common_entrypoints.c': ('vk_common_',),
    'vulkan/runtime/vk_cmd_enqueue_entrypoints.c': ('vk_cmd_enqueue_', 'vk_cmd_enqueue_unless_primary_'),
    'vulkan/wsi/wsi_common_entrypoints.c': ('wsi_',),
}
WEAK = re.compile(r'^\s*\(undefined\) weak external _(\w+) \(dynamically looked up\)\s*$', re.M)
SLOT = re.compile(r'^([ \t]*\.(\w+) = )(\w+),$', re.M)


def resolve(build, listing):
    missing = set(WEAK.findall(listing))
    changed = set()
    for name, prefixes in TABLES.items():
        path = build / 'src' / name
        source = path.read_text()
        if '#define VK_ENTRY_USE_WEAK 1' not in source:
            raise ValueError(f'expected a generated weak entry point table in {path}')

        def replace(match):
            left, field, symbol = match.groups()
            if symbol in missing and any(symbol == prefix + field for prefix in prefixes):
                changed.add(symbol)
                return left + '0,'
            return match.group()

        result = SLOT.sub(replace, source)
        if result != source:
            path.write_text(result)
    print(f'NVK: resolved {len(changed)} absent Mesa dispatch functions to null')


if __name__ == '__main__':
    resolve(Path(sys.argv[1]), sys.stdin.read())
