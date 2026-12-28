#!/usr/bin/env python3
"""Exercise the Ampere stencil recognizer, cache hints and dispatch logic without Mesa."""
from pathlib import Path
import re
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
build = (root / 'build/build_nvk.sh').read_text()
chains = re.findall(r'^\s*(\d+\.\d+)\)\s+FIXES=.*?CHAIN="([^"]*)"', build, re.M | re.S)
assert [v for v, chain in chains if 'nvk-ampere-sweep' in chain.split()] == ['3.1']
assert 'nvk-ampere-gdq nvk-ampere-sweep' in build

patch = (root / 'nvk/nvk-ampere-sweep.patch').read_text()
src = '\n'.join(line[1:] for line in patch.splitlines() if line.startswith(('+', ' ')))


def extract(start, stop):
    pos = src.index(start)
    return src[pos:src.index(stop, pos)]


bind = extract('   if (cmd->state.cs.shader != shader)', '\n}')
selector = extract('static bool\nnvk_gdq_sweep_y', '\n}') + '\n}'
dispatch = extract('   uint32_t base_workgroup[3]', '   if (result != VK_SUCCESS)')
mapping = extract('      nir_def *rev =', '      nir_def *mapped =')
recognizer = extract('static nir_def *\nnvk_find_sweep_array', '\n}') + '\n}'
cache_pair = extract('static bool\nnak_cg_cache_hint_pair', '\n}') + '\n}'
hint = extract('   case nir_intrinsic_load_deref: {', '   case nir_intrinsic_load_workgroup_id: {')

program = r"""
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

/* Minimal NIR for a straight-line shader with two inputs. */
enum {
   MESA_SHADER_COMPUTE, nir_instr_type_tex, nir_instr_type_call, nir_instr_type_intrinsic,
   nir_intrinsic_load_deref, nir_intrinsic_store_deref, nir_intrinsic_load_workgroup_id,
   nir_intrinsic_load_local_invocation_id, nir_intrinsic_load_base_workgroup_id,
   nir_intrinsic_load_num_workgroups, nir_intrinsic_load_push_constant,
   nir_intrinsic_load_vulkan_descriptor, nir_intrinsic_vulkan_resource_index,
   nir_intrinsic_barrier, nir_intrinsic_deref_atomic, nir_deref_type_array, nir_var_mem_ssbo,
};
enum { ACCESS_VOLATILE=1, ACCESS_COHERENT=2, ACCESS_CAN_REORDER=4,
       ACCESS_NON_WRITEABLE=8, ACCESS_NON_READABLE=16, ACCESS_NON_TEMPORAL=32 };
typedef struct { unsigned num_components, bit_size; } nir_def;
typedef struct {
   unsigned mode, deref_type;
   struct { nir_def *ssa; } parent;
} nir_deref_instr;
typedef struct {
   unsigned type, intrinsic, access;
   nir_def def;
   struct { nir_deref_instr *deref; nir_def *ssa; } src[2];
   unsigned base;
} nir_intrinsic_instr;
typedef struct {
   struct { unsigned stage, num_ssbos, workgroup_size[3], shared_size; } info;
   nir_intrinsic_instr ins[7];
} nir_shader;
#define nir_foreach_block(b, shader) for (nir_shader *b = (shader); b; b = NULL)
#define nir_shader_get_entrypoint(s) (s)
#define nir_foreach_instr(i, b) for (nir_intrinsic_instr *i = (b)->ins; i < (b)->ins + 7; i++)
#define nir_instr_as_intrinsic(i) (i)
#define nir_src_as_deref(s) ((s).deref)
#define nir_intrinsic_access(i) ((i)->access)
#define nir_intrinsic_set_access(i, val) ((i)->access = (val))
#define nir_deref_mode_is(d, m) ((d)->mode == (m))
""" + recognizer + r"""
static bool mark(nir_intrinsic_instr *intrin, nir_def *array) {
   struct { nir_def *sweep_array; } context = {array}, *ctx = &context;
   switch (intrin->intrinsic) {
""" + hint + r"""
   default: return false;
   }
}

static void test_nir(void) {
   nir_shader s = {.info = {MESA_SHADER_COMPUTE, 3, {64,2,1}, 0}};
   nir_def array, aux, value = {1,32};
   nir_deref_instr input = {nir_var_mem_ssbo, nir_deref_type_array, {&array}};
   nir_deref_instr other = {nir_var_mem_ssbo, nir_deref_type_array, {&aux}};
   const unsigned ro = ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE;
   nir_intrinsic_instr *in = s.ins;
   for (int i=0; i<7; i++)
      in[i] = (nir_intrinsic_instr){nir_instr_type_intrinsic, nir_intrinsic_load_deref,
                                   ro, value, {{&input, NULL}, {NULL, &value}}};
   in[0].intrinsic = nir_intrinsic_load_workgroup_id;
   in[4].src[0].deref = &other;
   in[5].intrinsic = nir_intrinsic_store_deref;
   in[5].access = ACCESS_NON_READABLE;
   in[6].intrinsic = nir_intrinsic_load_base_workgroup_id;
   nir_intrinsic_instr *stream = NULL;
   assert(nvk_find_sweep_array(&s, &stream) == &array && stream == &in[4]);
   in[4].access |= ACCESS_NON_TEMPORAL;
   assert(nvk_find_sweep_array(&s, &stream) == &array && stream == NULL);
   in[4].access = ro;
   in[4].src[0].deref = &input;
   assert(nvk_find_sweep_array(&s, &stream) == &array && stream == NULL);
   in[4].src[0].deref = &other;
   in[6] = in[4];
   assert(nvk_find_sweep_array(&s, &stream) == &array && stream == NULL);
   in[6].intrinsic = nir_intrinsic_load_base_workgroup_id;
#define REJECT(field, val) do { unsigned old = field; field = val; \
   stream = &in[4]; assert(!nvk_find_sweep_array(&s, &stream) && !stream); field = old; } while (0)
   REJECT(in[6].intrinsic, nir_intrinsic_barrier);
   REJECT(in[6].intrinsic, nir_intrinsic_deref_atomic);
   REJECT(in[6].intrinsic, nir_intrinsic_load_workgroup_id);
   REJECT(in[6].type, nir_instr_type_tex);
   REJECT(in[1].access, ro | ACCESS_COHERENT);
   REJECT(in[2].access, ro | ACCESS_VOLATILE);
   REJECT(in[1].access, ACCESS_CAN_REORDER);
   REJECT(in[1].def.num_components, 2);
   REJECT(in[5].access, 0);
   REJECT(s.info.shared_size, 4);
   REJECT(s.info.workgroup_size[2], 2);
   in[3].src[0].deref = &other;
   assert(!nvk_find_sweep_array(&s, &stream));
   in[3].src[0].deref = &input;
   assert(!mark(&in[1], NULL));
   assert(mark(&in[1], &array) && in[1].access == (ro | ACCESS_NON_TEMPORAL));
   assert(!mark(&in[4], &array) && in[4].access == ro);
   assert(!mark(&in[5], &array) && in[5].access == ACCESS_NON_READABLE);
}

/* NAK may only predicate a pair of otherwise identical scalar loads. */
typedef struct { unsigned instr_list; nir_intrinsic_instr op; } nir_block;
#define exec_list_is_singular(list) (*(list) == 1)
#define nir_block_first_instr(block) (&(block)->op)
#define nir_intrinsic_has_base(op) true
#define nir_intrinsic_base(i) ((i)->base)
static int nak_cg_predload_side(nir_block *block, unsigned *loads) {
   if (block->op.access & (ACCESS_COHERENT | ACCESS_VOLATILE))
      return -1;
   if (block->op.type == nir_instr_type_intrinsic)
      (*loads)++;
   return 1;
}
""" + cache_pair + r"""
static void test_pair(void) {
   nir_def addr, other;
   nir_block a = {.instr_list=1, .op={.type=nir_instr_type_intrinsic,
                  .def={1,32}, .src={{NULL, &addr}}, .access=ACCESS_CAN_REORDER}};
   nir_block b = a;
   b.op.access |= ACCESS_NON_TEMPORAL;
   assert(nak_cg_cache_hint_pair(&a,&b) && nak_cg_cache_hint_pair(&b,&a));
#define NO_PAIR(field, val) do { nir_block c = b; c.field = val; \
   assert(!nak_cg_cache_hint_pair(&a,&c)); } while (0)
   NO_PAIR(instr_list, 0);
   NO_PAIR(instr_list, 2);
   NO_PAIR(op.type, nir_instr_type_tex);
   NO_PAIR(op.src[0].ssa, &other);
   NO_PAIR(op.base, 4);
   NO_PAIR(op.def.num_components, 2);
   NO_PAIR(op.def.bit_size, 16);
   NO_PAIR(op.access, a.op.access);
   NO_PAIR(op.access, b.op.access | ACCESS_NON_WRITEABLE);
   a.op.access |= ACCESS_VOLATILE;
   b.op.access |= ACCESS_VOLATILE;
   assert(!nak_cg_cache_hint_pair(&a,&b));
}

enum { NVK_SWEEP_NONE, NVK_SWEEP_Y, NVK_SWEEP_Y_AUX };
struct nvk_root_descriptor_table {
   struct { uint32_t base_group[3], group_count[3], reverse_y_count, stream_y_count; } cs;
};
struct nvk_descriptor_state { struct nvk_root_descriptor_table root[1]; };
struct shader { struct { struct { uint8_t sweep_y; } cbufs[1]; } cbuf_map; };
struct nvk_compute_state {
   struct nvk_descriptor_state descriptors;
   struct shader *shader;
   bool gdq_sweep_forward, gdq_ampere_order, gdq_prev_qmd;
   unsigned gdq_push_after_bar, gdq_push_start;
};
struct nvk_cmd_buffer {
   struct { struct nvk_compute_state cs; } state;
   struct { unsigned start, end; } push;
   bool eligible;
};
static void bind(struct nvk_cmd_buffer *cmd, struct shader *shader) {
""" + bind + r"""
}
#define nvk_compute_local_size(cmd) 128
#define nvk_gdq_ampere_direct(cmd, cfg) ((cmd)->eligible)
#define nvk_descriptor_state_set_root(cmd, desc, field, val) ((desc)->root->field = (val))
#define nvk_flush_compute_state(cmd, base, grid) \
   memcpy((cmd)->state.cs.descriptors.root->cs.group_count, grid, sizeof(grid))
typedef int VkResult;
static int failure;
static uint32_t uploaded, streamed;
#define nvk_cmd_flush_cs_qmd(cmd, state, grid, addr, out) \
   (*(addr) = 0, uploaded = (state)->cs.descriptors.root->cs.reverse_y_count, \
    streamed = (state)->cs.descriptors.root->cs.stream_y_count, failure)
""" + selector + r"""
static uint32_t launch(struct nvk_cmd_buffer *cmd, uint32_t baseGroupX,
                       uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) {
   uint32_t baseGroupY = 0, baseGroupZ = 0;
""" + dispatch + r"""
   assert(result == failure && qmd_addr == 0);
   assert(!cmd->state.cs.descriptors.root->cs.reverse_y_count);
   assert(!cmd->state.cs.descriptors.root->cs.stream_y_count);
   return uploaded;
}

/* Evaluate the scalar NIR builders with 32-bit unsigned arithmetic. */
#define nir_def uint32_t
#define nir_isub(b, a, c) (&(uint32_t){*(a) - *(c)})
#define nir_iadd_imm(b, a, c) (&(uint32_t){*(a) + (c)})
#define nir_ine_imm(b, a, c) (*(a) != (c))
#define nir_bcsel(b, pred, a, c) ((pred) ? (a) : (c))
static uint32_t mapped(uint32_t height, uint32_t row) {
   uint32_t *count = &height, *y = &row;
""" + mapping + r"""
   return *y;
}

int main(void) {
   test_nir();
   test_pair();
   struct nvk_cmd_buffer cmd = {.eligible = true, .push = {1, 2}};
   struct nvk_compute_state *cs = &cmd.state.cs;
   struct shader a = {0}, b = {0}, other = {0};
   a.cbuf_map.cbufs[0].sweep_y = NVK_SWEEP_Y;
   b.cbuf_map.cbufs[0].sweep_y = NVK_SWEEP_Y_AUX;
   cs->gdq_prev_qmd = true;
   cs->gdq_push_start = 1;
   cs->gdq_push_after_bar = 2;
   bind(&cmd, &a);
#define STEP() launch(&cmd, 0, 11, 531, 1)
   for (unsigned i = 0; i < 131; i++) {
      bind(&cmd, &a);
      assert(STEP() == (i % 2 ? 531 : 0));
      assert(!streamed);
   }
   bind(&cmd, &b);
   assert(!STEP() && streamed == 398);
   failure = -1;
   assert(STEP() == 531 && streamed == 398);
   failure = 0;
   assert(!STEP());
#define BLOCK(field, value) do { unsigned old = field; field = value; \
   assert(!STEP()); field = old; assert(cs->gdq_sweep_forward); \
   assert(STEP() == 531); assert(!STEP()); } while (0)
   BLOCK(cs->gdq_push_start, 3);
   BLOCK(cs->gdq_push_after_bar, 0);
   BLOCK(cs->gdq_push_after_bar, 3);
   BLOCK(cs->gdq_prev_qmd, false);
   BLOCK(cs->gdq_ampere_order, true);
   cmd.eligible = false;
   assert(!STEP() && !cs->gdq_sweep_forward && !streamed);
   cmd.eligible = true;
   assert(!STEP());
#define SKIP(base, x, y, z) do { \
   assert(!launch(&cmd, base, x, y, z) && !streamed); \
   assert(!launch(&cmd, base, x, y, z) && !streamed); \
   assert(!STEP()); } while (0)
   SKIP(1, 11, 531, 1);
   SKIP(0, 11, 531, 2);
   SKIP(0, 0, 531, 1);
   SKIP(0, 256, 31, 1);
   SKIP(0, 8, 511, 1);
   assert(!launch(&cmd, 0, 8, 512, 1) && streamed == 384);
   assert(launch(&cmd, 0, 8, 512, 1) == 512 && streamed == 384);
   bind(&cmd, &other);
   assert(!STEP() && !STEP());
   const uint32_t heights[] = {1, 32, 531, 896, 65535};
   for (unsigned i = 0; i < sizeof(heights)/sizeof(*heights); i++)
      for (uint32_t y = 0; y < heights[i]; y++) {
         assert(mapped(0, y) == y);
         assert(mapped(heights[i], y) == heights[i] - 1 - y);
      }
}
"""

with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / 'sweep'
    subprocess.run(['cc', '-x', 'c', '-std=c11', '-Wall', '-Werror', '-O2',
                    '-o', exe, '-'], input=program, text=True, check=True)
    subprocess.run([exe], check=True)
print('PASS Ampere stencil eligibility, eviction hints, alternating grids, upload cleanup and row mapping')
