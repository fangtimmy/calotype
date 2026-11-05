struct ColorMatrixParams {
    row_0: vec4<f32>,
    row_1: vec4<f32>,
    row_2: vec4<f32>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: ColorMatrixParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let pixel = textureLoad(source, vec2<i32>(id.xy), 0);
    let transformed = vec3<f32>(
        dot(params.row_0.xyz, pixel.rgb),
        dot(params.row_1.xyz, pixel.rgb),
        dot(params.row_2.xyz, pixel.rgb),
    );
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(transformed, pixel.a));
}
