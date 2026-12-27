; ANGLE, one shadow map. The array of environments starts at the object address.
target triple = "spirv-unknown-vulkan1.2"
%Envs = type { %Maps }
%Maps = type { [1 x %Env] }
%Env = type { ptr, ptr }
%Texture = type { ptr addrspace(1) }
%Sampler = type { ptr addrspace(2) }

define <4 x float> @main0(ptr byval([1 x ptr addrspace(1)]) %textures, ptr byval([1 x ptr addrspace(2)]) %samplers) {
entry:
  %envs = alloca %Envs, align 8
  %life = bitcast ptr %envs to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %life)
  %base = bitcast ptr %envs to ptr
  store ptr %textures, ptr %base, align 8
  %slot = getelementptr inbounds %Envs, ptr %envs, i64 0, i32 0, i32 0, i64 0, i32 1
  %cast = bitcast ptr %slot to ptr
  store ptr %samplers, ptr %cast, align 8
  %color = call fastcc <4 x float> @shadow(ptr %envs)
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %life)
  ret <4 x float> %color
}

define internal fastcc <4 x float> @shadow(ptr %obj) {
entry:
  %tf = getelementptr inbounds %Envs, ptr %obj, i64 0, i32 0, i32 0, i64 0, i32 0
  %sf = getelementptr inbounds %Envs, ptr %obj, i64 0, i32 0, i32 0, i64 0, i32 1
  %tp = load ptr, ptr %tf, align 8
  %sp = load ptr, ptr %sf, align 8
  %ta = getelementptr inbounds %Texture, ptr %tp, i64 0, i32 0
  %sa = getelementptr inbounds %Sampler, ptr %sp, i64 0, i32 0
  %t = load ptr addrspace(1), ptr %ta, align 8
  %s = load ptr addrspace(2), ptr %sa, align 8
  %sample = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x float> zeroinitializer, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.000000e+00, float 0.000000e+00, i32 0)
  %result = extractvalue { <4 x float>, i8 } %sample, 0
  ret <4 x float> %result
}

declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
declare void @llvm.lifetime.start.p0(i64, ptr)
declare void @llvm.lifetime.end.p0(i64, ptr)
!air.fragment = !{!0}
!0 = !{ptr @main0, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!3 = !{!4, !5}
!4 = !{i32 0, !"air.texture", !"air.location_index", i32 3, i32 1, !"air.sample", !"air.arg_type_name", !"array<texture2d<float, sample>, 1>", !"air.arg_name", !"textures"}
!5 = !{i32 1, !"air.sampler", !"air.location_index", i32 5, i32 1, !"air.arg_type_name", !"array<sampler, 1>", !"air.arg_name", !"samplers"}
