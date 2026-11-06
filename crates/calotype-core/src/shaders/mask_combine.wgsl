struct MaskCombineParams {
    operation: u32,
    invert_left: u32,
    invert_right: u32,
    _padding_0: u32,
}

@group(0) @binding(0) var left: texture_2d<f32>;
@group(0) @binding(1) var right: texture_2d<f32>;
@group(0) @binding(2) var destination: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var<uniform> params: MaskCombineParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let coordinate = vec2<i32>(id.xy);
    var left_weight = clamp(textureLoad(left, coordinate, 0).r, 0.0, 1.0);
    var right_weight = clamp(textureLoad(right, coordinate, 0).r, 0.0, 1.0);
    if (params.invert_left != 0u) {
        left_weight = 1.0 - left_weight;
    }
    if (params.invert_right != 0u) {
        right_weight = 1.0 - right_weight;
    }

    var weight: f32;
    switch params.operation {
        case 0u: {
            weight = left_weight + right_weight;
        }
        case 1u: {
            weight = left_weight * right_weight;
        }
        case 2u: {
            weight = left_weight - right_weight;
        }
        default: {
            weight = 0.0;
        }
    }

    textureStore(destination, coordinate, vec4<f32>(clamp(weight, 0.0, 1.0), 0.0, 0.0, 0.0));
}
