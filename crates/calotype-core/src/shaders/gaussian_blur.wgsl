struct GaussianBlurParams {
    radius: u32,
    _padding: u32,
    step: vec2<i32>,
    source_origin: vec2<u32>,
    destination_origin: vec2<u32>,
    destination_size: vec2<u32>,
    canvas_size: vec2<u32>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<uniform> params: GaussianBlurParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.destination_size.x || id.y >= params.destination_size.y) {
        return;
    }

    let coordinate = id.xy + params.destination_origin;
    let maximum = params.canvas_size - vec2<u32>(1u);
    let center = textureLoad(
        source,
        vec2<i32>(coordinate) - vec2<i32>(params.source_origin),
        0,
    );
    if (!all_finite(center.rgb)) {
        textureStore(destination, vec2<i32>(id.xy), center);
        return;
    }

    var rgb = center.rgb * weights[0];
    var valid = true;
    for (var offset = 1u; offset <= params.radius; offset += 1u) {
        let delta = params.step * i32(offset);
        let before = clamp(
            vec2<i32>(coordinate) - delta,
            vec2<i32>(0),
            vec2<i32>(maximum),
        );
        let after = clamp(
            vec2<i32>(coordinate) + delta,
            vec2<i32>(0),
            vec2<i32>(maximum),
        );
        let before_pixel = textureLoad(
            source,
            before - vec2<i32>(params.source_origin),
            0,
        );
        let after_pixel = textureLoad(
            source,
            after - vec2<i32>(params.source_origin),
            0,
        );
        valid = valid && all_finite(before_pixel.rgb) && all_finite(after_pixel.rgb);
        rgb += (before_pixel.rgb + after_pixel.rgb) * weights[offset];
    }

    if (!valid || !all_finite(rgb)) {
        textureStore(destination, vec2<i32>(id.xy), center);
        return;
    }
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(rgb, center.a));
}
