struct LutParams {
    dimension: u32,
    size: u32,
    _padding0: u32,
    _padding1: u32,
    domain_min: vec4<f32>,
    domain_max: vec4<f32>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<storage, read> entries: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: LutParams;

fn normalized(value: f32, minimum: f32, maximum: f32) -> f32 {
    return clamp((value - minimum) / (maximum - minimum), 0.0, 1.0);
}

fn lookup_1d(value: f32, channel: u32, size: u32) -> f32 {
    let position = clamp(value, 0.0, 1.0) * f32(size - 1u);
    let lower = u32(floor(position));
    let upper = min(lower + 1u, size - 1u);
    let fraction = position - f32(lower);
    let a = entries[lower][channel];
    let b = entries[upper][channel];
    return mix(a, b, fraction);
}

fn lookup_3d(coordinate: vec3<f32>, size: u32) -> vec3<f32> {
    let position = clamp(coordinate, vec3<f32>(0.0), vec3<f32>(1.0)) * f32(size - 1u);
    let lower = vec3<u32>(floor(position));
    let upper = min(lower + vec3<u32>(1u), vec3<u32>(size - 1u));
    let fraction = position - floor(position);
    let stride = size * size;

    let c000 = entries[lower.z * stride + lower.y * size + lower.x];
    let c100 = entries[lower.z * stride + lower.y * size + upper.x];
    let c010 = entries[lower.z * stride + upper.y * size + lower.x];
    let c110 = entries[lower.z * stride + upper.y * size + upper.x];
    let c001 = entries[upper.z * stride + lower.y * size + lower.x];
    let c101 = entries[upper.z * stride + lower.y * size + upper.x];
    let c011 = entries[upper.z * stride + upper.y * size + lower.x];
    let c111 = entries[upper.z * stride + upper.y * size + upper.x];

    let c00 = mix(c000, c100, fraction.x);
    let c10 = mix(c010, c110, fraction.x);
    let c01 = mix(c001, c101, fraction.x);
    let c11 = mix(c011, c111, fraction.x);
    return mix(mix(c00, c10, fraction.y), mix(c01, c11, fraction.y), fraction.z).rgb;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let coordinate = vec2<i32>(id.xy);
    let pixel = textureLoad(source, coordinate, 0);
    let domain_size = max(params.domain_max.xyz - params.domain_min.xyz, vec3<f32>(1e-20));
    let normalized_rgb = clamp(
        (pixel.rgb - params.domain_min.xyz) / domain_size,
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );

    var mapped: vec3<f32>;
    if (params.dimension == 0u) {
        mapped = vec3<f32>(
            lookup_1d(normalized_rgb.r, 0u, params.size),
            lookup_1d(normalized_rgb.g, 1u, params.size),
            lookup_1d(normalized_rgb.b, 2u, params.size),
        );
    } else {
        mapped = lookup_3d(normalized_rgb, params.size);
    }
    textureStore(destination, coordinate, vec4<f32>(mapped, pixel.a));
}
