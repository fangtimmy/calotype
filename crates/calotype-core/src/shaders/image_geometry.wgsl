struct ImageGeometryParams {
    inverse_row_0: vec4<f32>,
    inverse_row_1: vec4<f32>,
    source_origin: vec2<u32>,
    destination_origin: vec2<u32>,
    source_definition_size: vec2<u32>,
    destination_definition_size: vec2<u32>,
    source_execution_size: vec2<u32>,
    destination_execution_size: vec2<u32>,
    border_mode: u32,
    _padding_0: u32,
    _padding_1: u32,
    _padding_2: u32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: ImageGeometryParams;

fn load_source(coordinate: vec2<i32>) -> vec4<f32> {
    let maximum = vec2<i32>(params.source_execution_size) - vec2<i32>(1);
    let clamped = clamp(coordinate, vec2<i32>(0), maximum);
    return textureLoad(
        source,
        clamped - vec2<i32>(params.source_origin),
        0,
    );
}

fn all_finite_rgba(value: vec4<f32>) -> bool {
    return value.x == value.x && abs(value.x) <= 3.402823466e+38
        && value.y == value.y && abs(value.y) <= 3.402823466e+38
        && value.z == value.z && abs(value.z) <= 3.402823466e+38
        && value.w == value.w && abs(value.w) <= 3.402823466e+38;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let destination_pixel = vec2<f32>(id.xy + params.destination_origin) + vec2<f32>(0.5);
    let destination_boundary =
        destination_pixel * vec2<f32>(params.destination_definition_size)
        / vec2<f32>(params.destination_execution_size);
    let source_boundary = vec2<f32>(
        dot(params.inverse_row_0.xy, destination_boundary) + params.inverse_row_0.z,
        dot(params.inverse_row_1.xy, destination_boundary) + params.inverse_row_1.z,
    );

    if (
        params.border_mode == 1u
        && (
            source_boundary.x < 0.0
            || source_boundary.y < 0.0
            || source_boundary.x >= f32(params.source_definition_size.x)
            || source_boundary.y >= f32(params.source_definition_size.y)
        )
    ) {
        textureStore(destination, vec2<i32>(id.xy), vec4<f32>(0.0));
        return;
    }

    let sample_coordinate =
        source_boundary * vec2<f32>(params.source_execution_size)
        / vec2<f32>(params.source_definition_size)
        - vec2<f32>(0.5);
    let maximum = vec2<f32>(params.source_execution_size) - vec2<f32>(1.0);
    let clamped = clamp(sample_coordinate, vec2<f32>(0.0), maximum);
    let lower = vec2<i32>(floor(clamped));
    let upper = min(lower + vec2<i32>(1), vec2<i32>(maximum));
    let fraction = clamped - vec2<f32>(lower);

    let lower_left = load_source(lower);
    let upper_left = load_source(vec2<i32>(lower.x, upper.y));
    let lower_right = load_source(vec2<i32>(upper.x, lower.y));
    let upper_right = load_source(upper);
    let finite = all_finite_rgba(lower_left)
        && all_finite_rgba(upper_left)
        && all_finite_rgba(lower_right)
        && all_finite_rgba(upper_right);
    if (!finite) {
        let nearest = load_source(vec2<i32>(round(clamped)));
        textureStore(destination, vec2<i32>(id.xy), nearest);
        return;
    }

    let top = mix(lower_left, lower_right, fraction.x);
    let bottom = mix(upper_left, upper_right, fraction.x);
    textureStore(destination, vec2<i32>(id.xy), mix(top, bottom, fraction.y));
}
