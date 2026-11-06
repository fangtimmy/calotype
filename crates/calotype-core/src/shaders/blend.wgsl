@group(0) @binding(0) var base: texture_2d<f32>;
@group(0) @binding(1) var adjusted: texture_2d<f32>;
@group(0) @binding(2) var mask: texture_2d<f32>;
@group(0) @binding(3) var destination: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let coordinate = vec2<i32>(id.xy);
    let base_pixel = textureLoad(base, coordinate, 0);
    let adjusted_pixel = textureLoad(adjusted, coordinate, 0);
    let weight = clamp(textureLoad(mask, coordinate, 0).r, 0.0, 1.0);
    textureStore(destination, coordinate, mix(base_pixel, adjusted_pixel, weight));
}
