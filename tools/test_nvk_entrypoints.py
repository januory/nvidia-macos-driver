"""Only private weak slots left unresolved by the current NVK link may be nulled."""
from pathlib import Path
import subprocess
import sys
import tempfile


script = Path(__file__).resolve().parents[1] / 'build/resolve_nvk_entrypoints.py'
tables = {
    'nouveau/vulkan/nvk_entrypoints.c': ['nvk_'],
    'vulkan/runtime/vk_cmd_enqueue_entrypoints.c': ['vk_cmd_enqueue_', 'vk_cmd_enqueue_unless_primary_'],
    'vulkan/runtime/vk_common_entrypoints.c': ['vk_common_'],
    'vulkan/wsi/wsi_common_entrypoints.c': ['wsi_'],
}

with tempfile.TemporaryDirectory() as out:
    listing = ''
    expected = {}
    for name, prefixes in tables.items():
        path = Path(out) / 'src' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        source = '#define VK_ENTRY_USE_WEAK 1\n'
        for prefix in prefixes:
            listing += f'    (undefined) weak external _{prefix}Missing (dynamically looked up)\n'
            listing += f'    (undefined) weak external _{prefix}Imported (from libSystem)\n'
            listing += f'    (undefined) external _{prefix}Strong (dynamically looked up)\n'
            source += f'    .Missing = {prefix}Missing,\n    .Alias = {prefix}Missing,\n'
            for field in ('Present', 'Imported', 'Strong'):
                source += f'    .{field} = {prefix}{field},\n'
        path.write_text(source)
        for prefix in prefixes:
            source = source.replace(f'.Missing = {prefix}Missing,', '.Missing = 0,')
        expected[path] = source
    for _ in range(2):
        subprocess.run([sys.executable, '-I', script, out], text=True, input=listing, check=True)
        for path, wanted in expected.items():
            assert path.read_text() == wanted, path
print('PASS absent dispatch slots, live implementations, aliases and non-Mesa imports')
