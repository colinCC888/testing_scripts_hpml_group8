enable f16;
@id(0) override WORKGROUP_SIZE_X: i32;
@id(1) override WORKGROUP_SIZE_Y: i32;
@id(2) override WORKGROUP_SIZE_Z: i32;

fn Pack4x16float(v : vec4<f32>) -> vec2<u32> {
  return vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
}

fn Unpack4x16float(v : vec2<u32>) -> vec4<f32> {
  return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
}
@group(0) @binding(0) var src_tensor_image2d : texture_2d<f32>;
struct dst_tensor_buffer_vector {
  data: array<vec4<f16>>,
};
@group(0) @binding(1) var<storage, read_write> dst_tensor_buffer : dst_tensor_buffer_vector;
struct weights_buffer_vector {
  data: array<u32>,
};
@group(0) @binding(2) var<storage, read> weights_buffer : weights_buffer_vector;
struct weights_scale_buffer_vector {
  data: array<vec4<f16>>,
};
@group(0) @binding(3) var<storage, read> weights_scale_buffer : weights_scale_buffer_vector;
struct weights_zero_point_buffer_vector {
  data: array<vec4<f16>>,
};
@group(0) @binding(4) var<storage, read> weights_zero_point_buffer : weights_zero_point_buffer_vector;
struct Scalars {
  f0 : vec4<f32>,
  i1 : vec4<i32>,
};
@group(0) @binding(5) var<uniform> U: Scalars;
@compute @workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)
fn main(@builtin(global_invocation_id) reserved_gid : vec3<u32>) {
  var dst_s : i32= i32(reserved_gid.x);
  var dst_end_slice : i32= U.i1.y;
  if (dst_s >= dst_end_slice) {return;}
  var r_sp0 : vec4<f16>= vec4<f16>(0.0, 0.0, 0.0, 0.0);
  var r_sp1 : vec4<f16>= vec4<f16>(0.0, 0.0, 0.0, 0.0);
  var r_sp2 : vec4<f16>= vec4<f16>(0.0, 0.0, 0.0, 0.0);
  var r_sp3 : vec4<f16>= vec4<f16>(0.0, 0.0, 0.0, 0.0);
  var w_scale : vec4<f16>= weights_scale_buffer.data[(dst_s)];
  var w_zp : vec4<f16>= weights_zero_point_buffer.data[(dst_s)];
  var w_bias : vec4<f16>= -w_scale * (vec4<f16>(2, 2, 2, 2) + w_zp);
  for (var src_s : i32= 0; src_s < U.i1.w; src_s += 1) {
    var v0 : vec4<f16>= vec4<f16>(textureLoad(src_tensor_image2d, vec2<i32>((0), ((0) * U.i1.w + (src_s))), 0));
    var v1 : vec4<f16>= vec4<f16>(textureLoad(src_tensor_image2d, vec2<i32>((1), ((0) * U.i1.w + (src_s))), 0));
    var v2 : vec4<f16>= vec4<f16>(textureLoad(src_tensor_image2d, vec2<i32>((2), ((0) * U.i1.w + (src_s))), 0));
    var v3 : vec4<f16>= vec4<f16>(textureLoad(src_tensor_image2d, vec2<i32>((3), ((0) * U.i1.w + (src_s))), 0));
    var w0 : vec4<f16>;var w1 : vec4<f16>;var w2 : vec4<f16>;var w3 : vec4<f16>;
    var linear_i4o4 : i32= src_s * U.i1.y + dst_s;
    var w : u32= weights_buffer.data[linear_i4o4];
    
  w0.x = f16((w) & 3u);
  w0.y = f16((w >>  2u) & 3u);
  w0.z = f16((w >>  4u) & 3u);
  w0.w = f16((w >>  6u) & 3u);
  w1.x = f16((w >>  8u) & 3u);
  w1.y = f16((w >> 10u) & 3u);
  w1.z = f16((w >> 12u) & 3u);
  w1.w = f16((w >> 14u) & 3u);
  w2.x = f16((w >> 16u) & 3u);
  w2.y = f16((w >> 18u) & 3u);
  w2.z = f16((w >> 20u) & 3u);
  w2.w = f16((w >> 22u) & 3u);
  w3.x = f16((w >> 24u) & 3u);
  w3.y = f16((w >> 26u) & 3u);
  w3.z = f16((w >> 28u) & 3u);
  w3.w = f16((w >> 30u) & 3u);
;
    w0 = fma(w0, w_scale, w_bias);
    w1 = fma(w1, w_scale, w_bias);
    w2 = fma(w2, w_scale, w_bias);
    w3 = fma(w3, w_scale, w_bias);
    r_sp0 = fma(vec4<f16>(v0.x, v0.x, v0.x, v0.x), w0, r_sp0);
    r_sp0 = fma(vec4<f16>(v0.y, v0.y, v0.y, v0.y), w1, r_sp0);
    r_sp0 = fma(vec4<f16>(v0.z, v0.z, v0.z, v0.z), w2, r_sp0);
    r_sp0 = fma(vec4<f16>(v0.w, v0.w, v0.w, v0.w), w3, r_sp0);
    r_sp1 = fma(vec4<f16>(v1.x, v1.x, v1.x, v1.x), w0, r_sp1);
    r_sp1 = fma(vec4<f16>(v1.y, v1.y, v1.y, v1.y), w1, r_sp1);
    r_sp1 = fma(vec4<f16>(v1.z, v1.z, v1.z, v1.z), w2, r_sp1);
    r_sp1 = fma(vec4<f16>(v1.w, v1.w, v1.w, v1.w), w3, r_sp1);
    r_sp2 = fma(vec4<f16>(v2.x, v2.x, v2.x, v2.x), w0, r_sp2);
    r_sp2 = fma(vec4<f16>(v2.y, v2.y, v2.y, v2.y), w1, r_sp2);
    r_sp2 = fma(vec4<f16>(v2.z, v2.z, v2.z, v2.z), w2, r_sp2);
    r_sp2 = fma(vec4<f16>(v2.w, v2.w, v2.w, v2.w), w3, r_sp2);
    r_sp3 = fma(vec4<f16>(v3.x, v3.x, v3.x, v3.x), w0, r_sp3);
    r_sp3 = fma(vec4<f16>(v3.y, v3.y, v3.y, v3.y), w1, r_sp3);
    r_sp3 = fma(vec4<f16>(v3.z, v3.z, v3.z, v3.z), w2, r_sp3);
    r_sp3 = fma(vec4<f16>(v3.w, v3.w, v3.w, v3.w), w3, r_sp3);
  } 
  {
  if (0 < U.i1.z) {
  var res_value : vec4<f16>= vec4<f16>(r_sp0);
  {

   var res_value_final : vec4<f16>;
  {  
  
   var interm_value_link3_link1 : vec4<f16>;
  {var second_val : vec4<f16>= vec4<f16>(f16(U.f0.y), f16(U.f0.y), f16(U.f0.y), f16(U.f0.y));
  interm_value_link3_link1 = res_value * second_val;}
  
   var interm_value_link3_link2 : vec4<f16>;
  {var tanh_out : vec4<f32>;
  var tanh_in : vec4<f32>= vec4<f32>(interm_value_link3_link1);
  var in_fp32 : vec4<f32>= clamp(tanh_in, vec4<f32>(-10.0, -10.0, -10.0, -10.0), vec4<f32>(10.0, 10.0, 10.0, 10.0));
  tanh_out = tanh(in_fp32);
  interm_value_link3_link2 = vec4<f16>(tanh_out);
  }
  {var second_val : vec4<f16>= vec4<f16>(f16(U.f0.x), f16(U.f0.x), f16(U.f0.x), f16(U.f0.x));
  res_value_final = interm_value_link3_link2 * second_val;}
  }
  dst_tensor_buffer.data[(((dst_s) * U.i1.x + (0)) * U.i1.z + (0))] = res_value_final;
};
  }
  if (-1 < U.i1.z) {
  var res_value : vec4<f16>= vec4<f16>(r_sp1);
  {

   var res_value_final : vec4<f16>;
  {  
  
   var interm_value_link3_link1 : vec4<f16>;
  {var second_val : vec4<f16>= vec4<f16>(f16(U.f0.y), f16(U.f0.y), f16(U.f0.y), f16(U.f0.y));
  interm_value_link3_link1 = res_value * second_val;}
  
   var interm_value_link3_link2 : vec4<f16>;
  {var tanh_out : vec4<f32>;
  var tanh_in : vec4<f32>= vec4<f32>(interm_value_link3_link1);
  var in_fp32 : vec4<f32>= clamp(tanh_in, vec4<f32>(-10.0, -10.0, -10.0, -10.0), vec4<f32>(10.0, 10.0, 10.0, 10.0));
  tanh_out = tanh(in_fp32);
  interm_value_link3_link2 = vec4<f16>(tanh_out);
  }
  {var second_val : vec4<f16>= vec4<f16>(f16(U.f0.x), f16(U.f0.x), f16(U.f0.x), f16(U.f0.x));
  res_value_final = interm_value_link3_link2 * second_val;}
  }
  dst_tensor_buffer.data[(((dst_s) * U.i1.x + (0)) * U.i1.z + (1))] = res_value_final;
};
  }
  if (-2 < U.i1.z) {
  var res_value : vec4<f16>= vec4<f16>(r_sp2);
  {

   var res_value_final : vec4<f16>;
  {  
  
   var interm_value_link3_link1 : vec4<f16>;
  {var second_val : vec4<f16>= vec4<f16>(f16(U.f0.y), f16(U.f0.y), f16(U.f0.y), f16(U.f0.y));
  interm_value_link3_link1 = res_value * second_val;}
  
   var interm_value_link3_link2 : vec4<f16>;
  {var tanh_out : vec4<f32>;
  var tanh_in : vec4<f32>= vec4<f32>(interm_value_link3_link1);
  var in_fp32 : vec4<f32>= clamp(tanh_in, vec4<f32>(-10.0, -10.0, -10.0, -10.0), vec4<f32>(10.0, 10.0, 10.0, 10.0));
  tanh_out = tanh(in_fp32);
  interm_value_link3_link2 = vec4<f16>(tanh_out);
  }
  {var second_val : vec4<f16>= vec4<f16>(f16(U.f0.x), f16(U.f0.x), f16(U.f0.x), f16(U.f0.x));
  res_value_final = interm_value_link3_link2 * second_val;}
  }
  dst_tensor_buffer.data[(((dst_s) * U.i1.x + (0)) * U.i1.z + (2))] = res_value_final;
};
  }
  if (-3 < U.i1.z) {
  var res_value : vec4<f16>= vec4<f16>(r_sp3);
  {

   var res_value_final : vec4<f16>;
  {  
  
   var interm_value_link3_link1 : vec4<f16>;
  {var second_val : vec4<f16>= vec4<f16>(f16(U.f0.y), f16(U.f0.y), f16(U.f0.y), f16(U.f0.y));
  interm_value_link3_link1 = res_value * second_val;}
  
   var interm_value_link3_link2 : vec4<f16>;
  {var tanh_out : vec4<f32>;
  var tanh_in : vec4<f32>= vec4<f32>(interm_value_link3_link1);
  var in_fp32 : vec4<f32>= clamp(tanh_in, vec4<f32>(-10.0, -10.0, -10.0, -10.0), vec4<f32>(10.0, 10.0, 10.0, 10.0));
  tanh_out = tanh(in_fp32);
  interm_value_link3_link2 = vec4<f16>(tanh_out);
  }
  {var second_val : vec4<f16>= vec4<f16>(f16(U.f0.x), f16(U.f0.x), f16(U.f0.x), f16(U.f0.x));
  res_value_final = interm_value_link3_link2 * second_val;}
  }
  dst_tensor_buffer.data[(((dst_s) * U.i1.x + (0)) * U.i1.z + (3))] = res_value_final;
};
  }
  }
}
