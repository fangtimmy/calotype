struct OpacityParams {
    opacity: f32,
    _padding0: f32,
    _padding1: f32,
    _padding2: f32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: OpacityParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let coordinate = vec2<i32>(id.xy);
    let pixel = textureLoad(source, coordinate, 0);
    textureStore(
        destination,
        coordinate,
        vec4<f32>(pixel.rgb, clamp(pixel.a, 0.0, 1.0) * params.opacity),
    );
}
