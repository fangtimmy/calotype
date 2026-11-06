struct MaskCombineParams {
    operation: u32,
    _padding_0: u32,
    _padding_1: u32,
    _padding_2: u32,
}

@group(0) @binding(0) var left: texture_2d<f32>;
@group(0) @binding(1) var right: texture_2d<f32>;
@group(0) @binding(2) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var<uniform> params: MaskCombineParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let coordinate = vec2<i32>(id.xy);
    let left_weight = textureLoad(left, coordinate, 0).r;
    let right_weight = textureLoad(right, coordinate, 0).r;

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

    textureStore(
        destination,
        coordinate,
        vec4<f32>(clamp(weight, 0.0, 1.0), 0.0, 0.0, 1.0),
    );
}
