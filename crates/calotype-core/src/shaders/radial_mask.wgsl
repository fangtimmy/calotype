struct RadialMaskParams {
    center: vec2<f32>,
    radii: vec2<f32>,
    feather: f32,
    _alignment_0: f32,
    origin: vec2<u32>,
    canvas_size: vec2<u32>,
    _padding_0: f32,
    _padding_1: f32,
}

@group(0) @binding(0) var destination: texture_storage_2d<r32float, write>;
@group(0) @binding(1) var<uniform> params: RadialMaskParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let pixel_dimensions = vec2<f32>(params.canvas_size);
    let unit = min(pixel_dimensions.x, pixel_dimensions.y);
    let point = (vec2<f32>(id.xy + params.origin) + vec2<f32>(0.5)) / unit;
    let center = params.center * pixel_dimensions / unit;
    let normalized_distance = length((point - center) / params.radii);

    var weight: f32;
    if (params.feather > 0.0) {
        weight = 1.0 - smoothstep(1.0 - params.feather, 1.0 + params.feather, normalized_distance);
    } else {
        weight = select(0.0, 1.0, normalized_distance <= 1.0);
    }

    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(weight, 0.0, 0.0, 0.0));
}
