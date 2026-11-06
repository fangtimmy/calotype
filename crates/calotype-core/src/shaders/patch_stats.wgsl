struct AnalysisParams {
    bins: u32,
    waveform_width: u32,
    waveform_levels: u32,
    vectorscope_size: u32,
    width: u32,
    height: u32,
    encoded: u32,
    patch_index: u32,
    luma: vec4<f32>,
    chroma_scale: vec4<f32>,
    rect_min: vec2<u32>,
    rect_max: vec2<u32>,
    rect_groups_x: u32,
    _padding_0: u32,
    _padding_1: u32,
    _padding_2: u32,
    tile_origin: vec2<u32>,
    _padding_3: u32,
    _padding_4: u32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: AnalysisParams;
@group(0) @binding(2) var<storage, read_write> partials: array<u32>;

const STRIDE: u32 = 13u;
const TILE_SIZE: u32 = 64u;

var<workgroup> thread_counts: array<u32, 64>;
var<workgroup> thread_sums: array<vec4<f32>, 64>;
var<workgroup> thread_mins: array<vec4<f32>, 64>;
var<workgroup> thread_maxs: array<vec4<f32>, 64>;

@compute @workgroup_size(8, 8)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    var count = 0u;
    var sum = vec4<f32>(0.0);
    var minimum = vec4<f32>(0.0);
    var maximum = vec4<f32>(0.0);
    let tile_origin =
        params.rect_min
        + workgroup_id.xy * TILE_SIZE
        + local_id.xy * 8u;
    for (var offset_y = 0u; offset_y < 8u; offset_y += 1u) {
        for (var offset_x = 0u; offset_x < 8u; offset_x += 1u) {
            let coordinate = tile_origin + vec2<u32>(offset_x, offset_y);
            if (coordinate.x >= params.rect_max.x || coordinate.y >= params.rect_max.y) {
                continue;
            }
            let local = coordinate - params.tile_origin;
            if (
                local.x >= textureDimensions(source).x
                || local.y >= textureDimensions(source).y
            ) {
                continue;
            }
            let color = textureLoad(source, vec2<i32>(local), 0).rgb;
            let value = vec4<f32>(color, dot(color, params.luma.xyz));
            if (count == 0u) {
                minimum = value;
                maximum = value;
            } else {
                minimum = min(minimum, value);
                maximum = max(maximum, value);
            }
            count += 1u;
            sum += value;
        }
    }
    thread_counts[local_index] = count;
    thread_sums[local_index] = sum;
    thread_mins[local_index] = minimum;
    thread_maxs[local_index] = maximum;
    workgroupBarrier();

    if (local_index != 0u) {
        return;
    }
    var workgroup_count = 0u;
    var workgroup_sum = vec4<f32>(0.0);
    var workgroup_min = vec4<f32>(0.0);
    var workgroup_max = vec4<f32>(0.0);
    for (var index = 0u; index < 64u; index += 1u) {
        if (thread_counts[index] == 0u) {
            continue;
        }
        if (workgroup_count == 0u) {
            workgroup_min = thread_mins[index];
            workgroup_max = thread_maxs[index];
        } else {
            workgroup_min = min(workgroup_min, thread_mins[index]);
            workgroup_max = max(workgroup_max, thread_maxs[index]);
        }
        workgroup_count += thread_counts[index];
        workgroup_sum += thread_sums[index];
    }
    let base =
        (workgroup_id.y * params.rect_groups_x + workgroup_id.x) * STRIDE;
    partials[base] = workgroup_count;
    partials[base + 1u] = bitcast<u32>(workgroup_sum.r);
    partials[base + 2u] = bitcast<u32>(workgroup_sum.g);
    partials[base + 3u] = bitcast<u32>(workgroup_sum.b);
    partials[base + 4u] = bitcast<u32>(workgroup_sum.a);
    partials[base + 5u] = bitcast<u32>(workgroup_min.r);
    partials[base + 6u] = bitcast<u32>(workgroup_min.g);
    partials[base + 7u] = bitcast<u32>(workgroup_min.b);
    partials[base + 8u] = bitcast<u32>(workgroup_min.a);
    partials[base + 9u] = bitcast<u32>(workgroup_max.r);
    partials[base + 10u] = bitcast<u32>(workgroup_max.g);
    partials[base + 11u] = bitcast<u32>(workgroup_max.b);
    partials[base + 12u] = bitcast<u32>(workgroup_max.a);
}
