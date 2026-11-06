struct MaskAnalysisParams {
    bins: u32,
    invert: u32,
    groups_x: u32,
    padding: u32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: MaskAnalysisParams;
@group(0) @binding(2) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> partials: array<u32>;

const TILE_SIZE: u32 = 64u;
const STRIDE: u32 = 4u;

var<workgroup> thread_counts: array<u32, 64>;
var<workgroup> thread_sums: array<f32, 64>;
var<workgroup> thread_mins: array<f32, 64>;
var<workgroup> thread_maxs: array<f32, 64>;

@compute @workgroup_size(8, 8)
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let dimensions = textureDimensions(source);
    var count = 0u;
    var sum = 0.0;
    var minimum = 0.0;
    var maximum = 0.0;
    let tile_origin =
        workgroup_id.xy * TILE_SIZE
        + local_id.xy * 8u;
    for (var offset_y = 0u; offset_y < 8u; offset_y += 1u) {
        for (var offset_x = 0u; offset_x < 8u; offset_x += 1u) {
            let coordinate = tile_origin + vec2<u32>(offset_x, offset_y);
            if (coordinate.x >= dimensions.x || coordinate.y >= dimensions.y) {
                continue;
            }
            var value = clamp(
                finite(textureLoad(source, vec2<i32>(coordinate), 0).r),
                0.0,
                1.0,
            );
            if (params.invert != 0u) {
                value = 1.0 - value;
            }
            if (count == 0u) {
                minimum = value;
                maximum = value;
            } else {
                minimum = min(minimum, value);
                maximum = max(maximum, value);
            }
            count += 1u;
            sum += value;
            let bins = params.bins;
            atomicAdd(
                &counters[min(u32(floor(value * f32(bins))), bins - 1u)],
                1u,
            );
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
    var workgroup_sum = 0.0;
    var workgroup_min = 0.0;
    var workgroup_max = 0.0;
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
        (workgroup_id.y * params.groups_x + workgroup_id.x) * STRIDE;
    partials[base] = workgroup_count;
    partials[base + 1u] = bitcast<u32>(workgroup_sum);
    partials[base + 2u] = bitcast<u32>(workgroup_min);
    partials[base + 3u] = bitcast<u32>(workgroup_max);
}
