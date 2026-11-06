struct RgbCurveParams {
    counts: vec4<u32>,
    anchors: array<vec4<f32>, 96>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: RgbCurveParams;

const ANCHORS_PER_CHANNEL: u32 = 32u;

fn channel_count(channel: u32) -> u32 {
    switch channel {
        case 0u: { return params.counts.x; }
        case 1u: { return params.counts.y; }
        default: { return params.counts.z; }
    }
}

fn sample_curve(value: f32, channel: u32) -> f32 {
    let count = channel_count(channel);
    let base = channel * ANCHORS_PER_CHANNEL;
    let first = params.anchors[base];
    let second = params.anchors[base + 1u];
    if (value <= first.x) {
        return first.y + (value - first.x) * (second.y - first.y) / (second.x - first.x);
    }

    let last = params.anchors[base + count - 1u];
    let previous = params.anchors[base + count - 2u];
    if (value >= last.x) {
        return last.y + (value - last.x) * (last.y - previous.y) / (last.x - previous.x);
    }

    for (var index = 1u; index < count; index += 1u) {
        let right = params.anchors[base + index];
        if (value <= right.x) {
            let left = params.anchors[base + index - 1u];
            return left.y + (value - left.x) * (right.y - left.y) / (right.x - left.x);
        }
    }
    return last.y;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let pixel = textureLoad(source, vec2<i32>(id.xy), 0);
    let input_finite = all_finite(pixel.rgb);
    var rgb = vec3<f32>(
        select(pixel.r, sample_curve(pixel.r, 0u), is_finite_scalar(pixel.r)),
        select(pixel.g, sample_curve(pixel.g, 1u), is_finite_scalar(pixel.g)),
        select(pixel.b, sample_curve(pixel.b, 2u), is_finite_scalar(pixel.b)),
    );
    if (input_finite && !all_finite(rgb)) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(rgb, pixel.a));
}
