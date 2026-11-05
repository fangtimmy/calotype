struct ToneCurveParams {
    points: array<vec4<f32>, 16>,
    count: u32,
    _padding0: u32,
    _padding1: u32,
    _padding2: u32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: ToneCurveParams;

const MIDDLE_GRAY: f32 = 0.18;
const REC2020_LUMA: vec3<f32> = vec3<f32>(0.2627, 0.677998, 0.059302);

fn evaluate_curve(value: f32) -> f32 {
    if (value <= params.points[0].x) {
        return params.points[0].y;
    }
    for (var index = 0u; index < 15u; index++) {
        if (index + 1u >= params.count) {
            break;
        }
        let start = params.points[index].xy;
        let end = params.points[index + 1u].xy;
        if (value < end.x) {
            let fraction = (value - start.x) / (end.x - start.x);
            return mix(start.y, end.y, fraction);
        }
    }
    return params.points[params.count - 1u].y;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let pixel = textureLoad(source, vec2<i32>(id.xy), 0);
    let luminance = dot(REC2020_LUMA, pixel.rgb);
    if (luminance <= 0.0) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }

    let input_ev = log2(luminance / MIDDLE_GRAY);
    let output_ev = evaluate_curve(input_ev);
    let adjusted = MIDDLE_GRAY * exp2(output_ev);
    let rgb = pixel.rgb * (adjusted / luminance);
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(rgb, pixel.a));
}
