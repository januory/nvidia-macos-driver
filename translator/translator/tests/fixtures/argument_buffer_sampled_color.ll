target datalayout = "e-p:64:64-p1:64:64-p2:64:64-i64:64-v128:128"
target triple = "air64-apple-macosx15.0.0"

%Uniforms = type { <4 x float>, <4 x float> }
%BufferArgs = type { i64, ptr addrspace(2) }
%TextureArgs = type { %Image, %Sampler }
%Image = type { ptr addrspace(1) }
%Sampler = type { ptr addrspace(2) }

define <{ <4 x float> }> @shade(ptr addrspace(2) %buffers, ptr addrspace(2) %textures) {
entry:
  %uniform_slot = getelementptr inbounds %BufferArgs, ptr addrspace(2) %buffers, i64 0, i32 1
  %uniforms = load ptr addrspace(2), ptr addrspace(2) %uniform_slot, align 8
  %tint_slot = getelementptr inbounds %Uniforms, ptr addrspace(2) %uniforms, i64 0, i32 1
  %tint = load <4 x float>, ptr addrspace(2) %tint_slot, align 16
  %image_slot = getelementptr inbounds %TextureArgs, ptr addrspace(2) %textures, i64 0, i32 0, i32 0
  %image = load ptr addrspace(1), ptr addrspace(2) %image_slot, align 8
  %sampler_slot = getelementptr inbounds %TextureArgs, ptr addrspace(2) %textures, i64 0, i32 1, i32 0
  %sampler = load ptr addrspace(2), ptr addrspace(2) %sampler_slot, align 8
  %sample = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %image, ptr addrspace(2) %sampler, <2 x float> zeroinitializer, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %color = extractvalue { <4 x float>, i8 } %sample, 0
  %result = fmul <4 x float> %color, %tint
  %output = insertvalue <{ <4 x float> }> undef, <4 x float> %result, 0
  ret <{ <4 x float> }> %output
}
declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)

!air.fragment = !{!0}
!0 = !{ptr @shade, !1, !2}
!1 = !{!3}
!2 = !{!4, !5}
!3 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!4 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !6, !"air.arg_type_name", !"BufferArgs", !"air.arg_name", !"buffers"}
!5 = !{i32 1, !"air.indirect_buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !7, !"air.arg_type_name", !"TextureArgs", !"air.arg_name", !"textures"}
!6 = !{i32 0, i32 8, i32 0, !"ulong", !"unused", i32 8, i32 8, i32 0, !"Uniforms", !"uniforms", !"air.indirect_argument", !8}
!7 = !{i32 0, i32 8, i32 0, !"texture2d<float, sample>", !"image", !"air.indirect_argument", !9, i32 8, i32 8, i32 0, !"sampler", !"sampler", !"air.indirect_argument", !10}
!8 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !11, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"Uniforms", !"air.arg_name", !"uniforms"}
!9 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"image"}
!10 = !{i32 1, !"air.sampler", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"sampler"}
!11 = !{i32 0, i32 16, i32 0, !"float4", !"unused", i32 16, i32 16, i32 0, !"float4", !"tint"}
