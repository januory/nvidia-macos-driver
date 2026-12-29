#!/usr/bin/env python3
"""Exercise production graphics binding elision, including every cache input."""
import pathlib
import subprocess
import tempfile

root = pathlib.Path(__file__).resolve().parents[1]
source = (root/'plugin/nvmtl_vk.c').read_text()
def section(start, end):
    i = source.index(start)
    return source[i:source.index(end, i)]

sets = section('static void nvmtl_bind_graphics_sets(', '\nvoid nvmtl_vk_cmd_bind_set(')
pipeline = section('static void *nvmtl_vertex_pipeline(', '\nint nvmtl_vk_cmd_set_topology(')
profile = section('#define NVMTL_VERTEX_SSBO16 ', '\nstatic NSData *nvmtl_address_shader(')
align = section('#define NVMTL_SSBO_ALIGN ', '\n')
inputs = section('int nvmtl_vk_cmd_vertex_inputs(', '\nvoid nvmtl_vk_cmd_set_cull(')
uniform_pick = section('static nvk_pipeline *nvmtl_uniform_cbuf_pick(', '\nstatic VkDescriptorType binding_type(')
assert 'memset(out, 0, sizeof *out);' in section('int nvmtl_vk_cmd_begin_idle(', '\nvoid nvmtl_vk_cmd_track_resources(')
assert source.count('pvkCmdBindPipeline(c->cb, VK_PIPELINE_BIND_POINT_GRAPHICS,') == 1
assert 'if (p->pipe) nvmtl_vk_cmd_bind_pipeline(c, p);' in source

fixture = r'''
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <mach/mach.h>
#include <vulkan/vulkan.h>
#include "nvmtl_vk.h"
static unsigned descriptor_calls, pipeline_calls;
enum { NVMTL_SLOT_BUF = 1 };
typedef struct { unsigned char kind; void *h; size_t off, size; uint64_t address; } nvmtl_slot;
typedef struct { nvmtl_slot s[2][321]; VkBuffer vertex_buffers[NVMTL_NVIN];
                 VkDeviceSize vertex_offsets[NVMTL_NVIN]; } nvmtl_bindtable;
static VkPhysicalDeviceLimits g_lim={.maxVertexInputBindingStride=2048};
static unsigned fixed_calls, dynamic_calls;
#define nvlog(...) ((void)0)
static void pvkCmdBindVertexBuffers(VkCommandBuffer cb,unsigned index,unsigned count,const VkBuffer *buf,const VkDeviceSize *off) {
    assert(count==1 && (index==0 || index==30)); fixed_calls++;
}
static void pvkCmdBindVertexBuffers2(VkCommandBuffer cb,unsigned index,unsigned count,const VkBuffer *buf,
                                   const VkDeviceSize *off,const VkDeviceSize *size,const VkDeviceSize *stride) {
    assert(count==1 && index==30 && *stride==16); dynamic_calls++;
}
static VkDeviceSize g_cbuf_alignment = 256;
#define syslog(...) ((void)0)
static void pvkCmdBindDescriptorSets(VkCommandBuffer cb,VkPipelineBindPoint point,VkPipelineLayout layout,
        unsigned first,unsigned count,const VkDescriptorSet *sets,unsigned ndyn,const unsigned *offsets) {
    assert(point==VK_PIPELINE_BIND_POINT_GRAPHICS && first==0 && count<=3 && ndyn<=4);
    descriptor_calls++;
}
static void pvkCmdBindPipeline(VkCommandBuffer cb,VkPipelineBindPoint point,VkPipeline pipeline) {
    assert(point==VK_PIPELINE_BIND_POINT_GRAPHICS); pipeline_calls++;
}
/* depth bounds (2.7.2) are re-sent after a bind only for a pipeline with db_dyn set; these pipelines have it off */
static void pvkCmdSetDepthBoundsTestEnable(VkCommandBuffer cb,VkBool32 on) { (void)cb; (void)on; }
static void pvkCmdSetDepthBounds(VkCommandBuffer cb,float lo,float hi) { (void)cb; (void)lo; (void)hi; }
''' + profile + '\n' + align + '\n' + sets + '\n' + uniform_pick + '\n' + pipeline + '\n' + inputs + r'''
static void test_ssbo_profile(void) {
    // Two direct StorageBuffers, including the highest slot.
    uint32_t m[] = {
        0x07230203,0,0,8,0, 5<<16|15,0,1,0x6e69616d,0,
        4<<16|71,4,34,0, 4<<16|71,4,33,0,
        4<<16|71,5,34,0, 4<<16|71,5,33,31,
        3<<16|30,2,6, 4<<16|32,3,12,2,
        4<<16|59,3,4,12, 4<<16|59,3,5,12
    };
    size_t count=sizeof(m)/sizeof(*m);
    assert(!nvmtl_vertex_ssbo16(m,count-1));
    m[21]=1; assert(!nvmtl_vertex_ssbo16(m,count)); m[21]=0; // foreign set
    m[25]=32; assert(!nvmtl_vertex_ssbo16(m,count)); m[25]=31;
    m[26]=3<<16|29; assert(!nvmtl_vertex_ssbo16(m,count)); m[26]=3<<16|30; // descriptor array
    assert(!memcmp(m+8,"main",5));
    assert(nvmtl_vertex_ssbo16(m,count)==0x80000001u);
    assert(!memcmp(m+8,"nvmtl16",8));
    assert(!nvmtl_vertex_ssbo16(m,count));
}
int main(void) {
    test_ssbo_profile();
    nvk_cmdbuf c={0};
    VkDescriptorSet sets[3]={(VkDescriptorSet)10,(VkDescriptorSet)20,(VkDescriptorSet)30};
    unsigned offsets[2]={0,256}; VkPipelineLayout layout=(VkPipelineLayout)40;
    nvmtl_bind_graphics_sets(&c,layout,2,sets,2,offsets); assert(descriptor_calls==1);
    for(unsigned i=0;i<10000;i++) nvmtl_bind_graphics_sets(&c,layout,2,sets,2,offsets);
    assert(descriptor_calls==1);
    offsets[0]=256; nvmtl_bind_graphics_sets(&c,layout,2,sets,2,offsets); assert(descriptor_calls==2);
    offsets[1]=512; nvmtl_bind_graphics_sets(&c,layout,2,sets,2,offsets); assert(descriptor_calls==3);
    sets[1]=(VkDescriptorSet)21; nvmtl_bind_graphics_sets(&c,layout,2,sets,2,offsets); assert(descriptor_calls==4);
    layout=(VkPipelineLayout)41; nvmtl_bind_graphics_sets(&c,layout,2,sets,2,offsets); assert(descriptor_calls==5);
    nvmtl_bind_graphics_sets(&c,layout,3,sets,2,offsets); assert(descriptor_calls==6);
    sets[2]=(VkDescriptorSet)31; nvmtl_bind_graphics_sets(&c,layout,3,sets,2,offsets); assert(descriptor_calls==7);
    nvmtl_bind_graphics_sets(&c,layout,3,sets,0,NULL); assert(descriptor_calls==8);
    offsets[0]=768; nvmtl_bind_graphics_sets(&c,layout,3,sets,0,offsets); assert(descriptor_calls==8);
    nvmtl_bind_graphics_sets(&c,layout,3,sets,2,offsets); assert(descriptor_calls==9);
    nvmtl_bind_graphics_sets(&c,layout,2,sets,2,offsets); assert(descriptor_calls==10);
    nvk_pipeline a={.pipe=(void *)50},alias={.pipe=(void *)50},b={.pipe=(void *)51};
    nvmtl_vk_cmd_bind_pipeline(&c,&a); assert(pipeline_calls==1);
    for(unsigned i=0;i<10000;i++) nvmtl_vk_cmd_bind_pipeline(&c,&a);
    nvmtl_vk_cmd_bind_pipeline(&c,&alias); assert(pipeline_calls==1);
    nvmtl_vk_cmd_bind_pipeline(&c,&b); assert(pipeline_calls==2);
    nvmtl_vk_cmd_bind_pipeline(&c,&a); assert(pipeline_calls==3);
    // Fresh command recording cannot reuse state from a recycled pool or an earlier event segment.
    memset(&c,0,sizeof c);
    nvmtl_vk_cmd_bind_pipeline(&c,&a); assert(pipeline_calls==4);
    nvmtl_bind_graphics_sets(&c,layout,2,sets,2,offsets); assert(descriptor_calls==11);
    nvk_cmdbuf independent={0};
    nvmtl_bind_graphics_sets(&independent,layout,2,sets,2,offsets); assert(descriptor_calls==12);
    unsigned uniform_offsets[4]={0,256,512,768};
    nvmtl_bind_graphics_sets(&independent,layout,2,sets,4,uniform_offsets); assert(descriptor_calls==13);
    nvmtl_bind_graphics_sets(&independent,layout,2,sets,4,uniform_offsets); assert(descriptor_calls==13);
    for(unsigned i=0;i<4;i++) {
        uniform_offsets[i]+=256;
        nvmtl_bind_graphics_sets(&independent,layout,2,sets,4,uniform_offsets);
        assert(descriptor_calls==14+i);
    }
    nvmtl_bindtable table={0}; c.table=&table;
    nvk_pipeline optimized={.pipe=(void *)60,.gl_uniform_slot={8,0},.gl_uniform_range={80,0}};
    a.gl_uniform_alt=&optimized;
    nvmtl_slot *slot=&table.s[0][7];
    *slot=(nvmtl_slot){.kind=NVMTL_SLOT_BUF,.h=(void *)1,.off=256,.size=4096};
    assert(nvmtl_uniform_cbuf_pick(&c,&a)==&optimized);
    slot->off=4; assert(nvmtl_uniform_cbuf_pick(&c,&a)==&a);
    slot->off=4096; assert(nvmtl_uniform_cbuf_pick(&c,&a)==&a);
    slot->off=0; slot->size=79; assert(nvmtl_uniform_cbuf_pick(&c,&a)==&a);
    slot->size=4096; slot->h=NULL; assert(nvmtl_uniform_cbuf_pick(&c,&a)==&a);
    slot->h=(void *)1; slot->off=(size_t)UINT32_MAX+1;
    slot->size=slot->off+4096; assert(nvmtl_uniform_cbuf_pick(&c,&a)==&a);
    slot->off=0; assert(nvmtl_uniform_cbuf_pick(&c,&a)==&optimized);
    nvmtl_vk_cmd_bind_pipeline(&c,&a); assert(c.graphics_pipeline==optimized.pipe);
    slot->off=4; nvmtl_vk_cmd_bind_pipeline(&c,&a); assert(c.graphics_pipeline==a.pipe);
    slot->off=0; nvmtl_vk_cmd_bind_pipeline(&c,&a); assert(c.graphics_pipeline==optimized.pipe);
    b.vertex_wide=(void *)60; b.vertex_wide_mask=(1u<<31)|1u;
    nvmtl_bindtable vertex={0}; c.table=&vertex;
    nvmtl_slot *v=&vertex.s[0][31];
    *v=(nvmtl_slot){.kind=NVMTL_SLOT_BUF,.h=(void *)1,.size=512,.address=0x1000};
    nvmtl_vk_cmd_bind_pipeline(&c,&b); assert(c.graphics_pipeline==b.pipe);
    vertex.s[0][0]=*v;
    nvmtl_vk_cmd_bind_pipeline(&c,&b); assert(c.graphics_pipeline==b.vertex_wide);
    unsigned n=pipeline_calls;
    v->off=16; nvmtl_vk_cmd_bind_pipeline(&c,&b); assert(n==pipeline_calls);
    v->off=4; nvmtl_vk_cmd_bind_pipeline(&c,&b); assert(c.graphics_pipeline==b.pipe);
    v->address+=12; nvmtl_vk_cmd_bind_pipeline(&c,&b); assert(c.graphics_pipeline==b.pipe);
    v->size+=4; nvmtl_vk_cmd_bind_pipeline(&c,&b); assert(c.graphics_pipeline==b.vertex_wide);
    b.vertex_ssbo_mask=1u<<31;
    // An aligned physical address alone cannot make a valid SSBO offset.
    assert(nvmtl_vertex_pipeline(&c,&b)==b.pipe);
    *v=vertex.s[0][0]; v->off=16;
    assert(nvmtl_vertex_pipeline(&c,&b)==b.vertex_wide);
    for(size_t tail=4;tail<16;tail+=4) {
        v->size=512+tail; assert(nvmtl_vertex_pipeline(&c,&b)==b.pipe);
    }
    v->size=(1ull<<32)+16; assert(nvmtl_vertex_pipeline(&c,&b)==b.pipe);
    v->size=512; assert(nvmtl_vertex_pipeline(&c,&b)==b.vertex_wide);
    c.icb_slot=1; nvmtl_vk_cmd_bind_pipeline(&c,&b); assert(c.graphics_pipeline==b.pipe);
    c.icb_slot=0; v->address=0; assert(nvmtl_vertex_pipeline(&c,&b)==b.pipe);
    v->address=0x1000; v->off=v->size; assert(nvmtl_vertex_pipeline(&c,&b)==b.pipe);
    c.table=NULL; assert(nvmtl_vertex_pipeline(&c,&b)==b.pipe);
    c.table=&vertex; v=&vertex.s[0][30]; *v=vertex.s[0][0];
    b.vin_mask=1u|(1u<<30);
    for(unsigned i=0;i<10000;i++) assert(!nvmtl_vk_cmd_vertex_inputs(&c,&b,NULL,0));
    assert(fixed_calls==2);
    v->off=32; assert(!nvmtl_vk_cmd_vertex_inputs(&c,&b,NULL,0)); assert(fixed_calls==3);
    v->h=(void *)2; assert(!nvmtl_vk_cmd_vertex_inputs(&c,&b,NULL,0)); assert(fixed_calls==4);
    b.vin_mask=b.vin_dyn=1u<<30;
    uint32_t strides[NVMTL_NVIN]={[30]=16};
    assert(nvmtl_vk_cmd_vertex_inputs(&c,&b,NULL,0)<0);
    for(unsigned i=0;i<2;i++) assert(!nvmtl_vk_cmd_vertex_inputs(&c,&b,strides,b.vin_dyn));
    assert(dynamic_calls==2);
    b.vin_dyn=0; assert(!nvmtl_vk_cmd_vertex_inputs(&c,&b,NULL,0)); assert(fixed_calls==5);
    v->h=NULL; assert(nvmtl_vk_cmd_vertex_inputs(&c,&b,NULL,0)<0);
    c.table=&table; table.s[0][30]=vertex.s[0][0];
    assert(!nvmtl_vk_cmd_vertex_inputs(&c,&b,NULL,0)); assert(fixed_calls==6);
    puts("PASS: identical bindings skipped; resource sets, heap, layout, both offsets/counts, pipeline changes, new recordings and independent buffers rebind");
}
'''
with tempfile.TemporaryDirectory(prefix='nvmtl-graphics-bindings-') as tmp:
    path=pathlib.Path(tmp)
    (path/'test.c').write_text(fixture)
    subprocess.run(['xcrun','clang','-O2',str(path/'test.c'),'-I'+str(root/'plugin'),
                    '-I'+str(pathlib.Path.home()/'Vulkan-Headers/include'),'-o',str(path/'test')],check=True)
    subprocess.run([str(path/'test')],check=True)
