@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let coordinate = vec2<i32>(id.xy);
    let weight = clamp(textureLoad(source, coordinate, 0).r, 0.0, 1.0);
    textureStore(destination, coordinate, vec4<f32>(1.0 - weight, 0.0, 0.0, 1.0));
}
