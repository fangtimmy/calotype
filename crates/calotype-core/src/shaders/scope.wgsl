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
@group(0) @binding(2) var<storage, read_write> counters: array<atomic<u32>>;

fn histogram_bin(value: f32, bins: u32) -> u32 {
    return min(u32(floor(clamp(value, 0.0, 1.0) * f32(bins))), bins - 1u);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let tile_size = textureDimensions(source);
    if (id.x >= tile_size.x || id.y >= tile_size.y) {
        return;
    }

    let source_pixel = textureLoad(source, vec2<i32>(id.xy), 0);
    if (
        params.encoded == 0u
        && (
            non_finite(source_pixel.r)
            || non_finite(source_pixel.g)
            || non_finite(source_pixel.b)
        )
    ) {
        atomicAdd(&counters[4u * params.bins + params.waveform_width * params.waveform_levels + params.vectorscope_size * params.vectorscope_size + 6u], 1u);
        return;
    }
    let color = source_pixel.rgb;
    let bins = params.bins;
    atomicAdd(&counters[histogram_bin(color.r, bins)], 1u);
    atomicAdd(&counters[bins + histogram_bin(color.g, bins)], 1u);
    atomicAdd(&counters[2u * bins + histogram_bin(color.b, bins)], 1u);

    let luminance = dot(color, params.luma.xyz);
    let luminance_bin = histogram_bin(luminance, bins);
    atomicAdd(&counters[3u * bins + luminance_bin], 1u);

    let global_x = id.x + params.tile_origin.x;
    let waveform_bin_x = min(
        global_x * params.waveform_width / params.width,
        params.waveform_width - 1u,
    );
    let waveform_bin_y = histogram_bin(luminance, params.waveform_levels);
    let waveform_base = 4u * bins;
    atomicAdd(
        &counters[
            waveform_base
                + waveform_bin_y * params.waveform_width
                + waveform_bin_x
        ],
        1u,
    );

    let cb = (color.b - luminance) * params.chroma_scale.x;
    let cr = (color.r - luminance) * params.chroma_scale.y;
    let vectorscope_size = params.vectorscope_size;
    let cb_bin = min(
        u32(floor(clamp(cb + 0.5, 0.0, 1.0) * f32(vectorscope_size))),
        vectorscope_size - 1u,
    );
    let cr_bin = min(
        u32(floor(clamp(cr + 0.5, 0.0, 1.0) * f32(vectorscope_size))),
        vectorscope_size - 1u,
    );
    let vectorscope_base =
        waveform_base + params.waveform_width * params.waveform_levels;
    atomicAdd(
        &counters[
            vectorscope_base + cr_bin * vectorscope_size + cb_bin
        ],
        1u,
    );

    let clipping_base =
        vectorscope_base + vectorscope_size * vectorscope_size;
    if (color.r <= 0.0) {
        atomicAdd(&counters[clipping_base], 1u);
    }
    if (color.g <= 0.0) {
        atomicAdd(&counters[clipping_base + 1u], 1u);
    }
    if (color.b <= 0.0) {
        atomicAdd(&counters[clipping_base + 2u], 1u);
    }
    if (color.r >= 1.0) {
        atomicAdd(&counters[clipping_base + 3u], 1u);
    }
    if (color.g >= 1.0) {
        atomicAdd(&counters[clipping_base + 4u], 1u);
    }
    if (color.b >= 1.0) {
        atomicAdd(&counters[clipping_base + 5u], 1u);
    }
}
