struct LinearGradientMaskParams {
    start: vec2<f32>,
    end: vec2<f32>,
    origin: vec2<u32>,
    canvas_size: vec2<u32>,
}

@group(0) @binding(0) var destination: texture_storage_2d<r32float, write>;
@group(0) @binding(1) var<uniform> params: LinearGradientMaskParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let pixel_dimensions = vec2<f32>(params.canvas_size);
    let unit = min(pixel_dimensions.x, pixel_dimensions.y);
    let point = (vec2<f32>(id.xy + params.origin) + vec2<f32>(0.5)) / unit;
    let start = params.start * pixel_dimensions / unit;
    let end = params.end * pixel_dimensions / unit;
    let axis = end - start;
    let position = clamp(dot(point - start, axis) / dot(axis, axis), 0.0, 1.0);
    let weight = smoothstep(0.0, 1.0, position);

    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(weight, 0.0, 0.0, 0.0));
}
