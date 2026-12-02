#!/usr/bin/env python3
"""Exercise the driver's working-set policy with a changing NVK budget."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
source = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "plugin/nvmtl_vk.c"
text = source.read_text()
policy = text[text.index("#define NVMTL_VRAM_NONIMAGE"):text.index("static int nvmtl_vk_vram_wall(")]
working_set = text[text.index("// The working set the app is told"):text.index("unsigned long long nvmtl_tex_objs_live(void);")]
fixture = r"""
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#define MiB (UINT64_C(1) << 20)
static int failed, g_sparse = 1;
static uint64_t card = 8192 * MiB, budget = 7168 * MiB, g_vram_bytes;
static unsigned queries;
static int nvmtl_vk_init(void) { return failed; }
static uint64_t nvmtl_vk_vram_bytes(void) { return card; }
static void nvlog(const char *fmt, ...) { (void)fmt; }
static int nvmtl_vk_vram_budget(uint64_t *b, uint64_t *u)
{
    queries++;
    *b = budget;
    *u = 0;
    return 1;
}
"""
checks = r"""
int main(int argc, char **argv)
{
    assert(argc == 2);
    switch (argv[1][0]) {
    case 's':
        assert(nvmtl_vk_working_set() == card && queries == 0);
        assert(nvmtl_vk_recommended_working_set() == card - 1536 * MiB);
        queries = 0;
        budget = 0;
        assert(nvmtl_vk_recommended_working_set() == card - 1536 * MiB);
        assert(nvmtl_vk_working_set() == card && queries == 0);
        card = 0;
        assert(nvmtl_vk_working_set() == 1024 * MiB && queries == 1);
        failed = 1;
        assert(nvmtl_vk_working_set() == 2048 * MiB);
        break;
    case 'f':
        assert(nvmtl_vk_working_set() == budget);
        budget = card + MiB;
        assert(nvmtl_vk_working_set() == card);
        budget = 0;
        assert(nvmtl_vk_working_set() == 0 && queries == 3);
        failed = 1;
        assert(nvmtl_vk_working_set() == 0);
        break;
    default:
        g_sparse = argv[1][0] != 'n';
        assert(nvmtl_vk_working_set() == (budget - 1280 * MiB) / 100 * 80);
        budget = 2048 * MiB;
        assert(nvmtl_vk_working_set() == 1024 * MiB && queries == 2);
    }
    return 0;
}
"""
with tempfile.TemporaryDirectory(prefix="nvmtl-working-set-") as tmp:
    probe = Path(tmp) / "policy.c"
    binary = Path(tmp) / "policy"
    probe.write_text("\n".join([fixture, policy, working_set, checks]))
    subprocess.run(["clang", "-std=c11", "-Wall", "-Werror", "-Wno-unused-function",
                    "-pthread", str(probe), "-o", str(binary)], check=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("NVMTL_")}
    env.update(NVMTL_WS_RESERVE_MB="1536", NVMTL_VRAM_WS_NONIMAGE_MB="256", NVMTL_WS_FILL_PCT="80")
    for case, options in [("sparse", {}), ("full", {"NVMTL_WS_FULL": "1"}), ("nonsparse", {}),
                          ("disabled", {"NVMTL_NO_RES2": "1"}), ("opt-out", {"NVMTL_RES2_WS": "0"})]:
        subprocess.run([str(binary), case], env={**env, **options}, check=True)
        print("ok", case)
