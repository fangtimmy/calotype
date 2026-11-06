struct EdgeAwareDenoiseParams {
    radius: u32,
    amount: f32,
    spatial_sigma: f32,
    range_sigma: f32,
    source_origin: vec2<u32>,
    destination_origin: vec2<u32>,
    destination_size: vec2<u32>,
    canvas_size: vec2<u32>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: EdgeAwareDenoiseParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.destination_size.x || id.y >= params.destination_size.y) {
        return;
    }

    let coordinate = id.xy + params.destination_origin;
    let center = textureLoad(
        source,
        vec2<i32>(coordinate) - vec2<i32>(params.source_origin),
        0,
    );
    let center_luminance = dot(REC2020_LUMA, center.rgb);
    if (!all_finite(center.rgb) || !is_finite_scalar(center_luminance)) {
        textureStore(destination, vec2<i32>(id.xy), center);
        return;
    }
    if (params.radius == 0u || params.amount == 0.0) {
        textureStore(destination, vec2<i32>(id.xy), center);
        return;
    }

    let maximum = params.canvas_size - vec2<u32>(1u);
    let spatial_denominator = 2.0 * params.spatial_sigma * params.spatial_sigma;
    let range_denominator = 2.0 * params.range_sigma * params.range_sigma;
    var weighted_rgb = vec3<f32>(0.0);
    var total_weight = 0.0;
    let radius = i32(params.radius);
    for (var y = -radius; y <= radius; y += 1) {
        for (var x = -radius; x <= radius; x += 1) {
            let sample_coordinate = clamp(
                vec2<i32>(coordinate) + vec2<i32>(x, y),
                vec2<i32>(0),
                vec2<i32>(maximum),
            );
            let sample = textureLoad(
                source,
                sample_coordinate - vec2<i32>(params.source_origin),
                0,
            );
            let sample_luminance = dot(REC2020_LUMA, sample.rgb);
            if (!all_finite(sample.rgb) || !is_finite_scalar(sample_luminance)) {
                continue;
            }
            let distance_squared = f32(x * x + y * y);
            let difference = sample_luminance - center_luminance;
            let spatial_weight = exp(-distance_squared / spatial_denominator);
            let range_weight = exp(
                -(difference * difference) / range_denominator,
            );
            let weight = spatial_weight * range_weight;
            weighted_rgb += sample.rgb * weight;
            total_weight += weight;
        }
    }

    if (total_weight <= 0.0 || !all_finite(weighted_rgb)) {
        textureStore(destination, vec2<i32>(id.xy), center);
        return;
    }
    let filtered = weighted_rgb / total_weight;
    let rgb = mix(center.rgb, filtered, params.amount);
    if (!all_finite(rgb)) {
        textureStore(destination, vec2<i32>(id.xy), center);
        return;
    }
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(rgb, center.a));
}
