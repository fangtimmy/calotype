struct OklchAdjustParams {
    hue_shift: f32,
    chroma_scale: f32,
    lightness_offset: f32,
    _padding: f32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: OklchAdjustParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let pixel = textureLoad(source, vec2<i32>(id.xy), 0);
    if (
        !all_finite(pixel.rgb)
        || (
            params.hue_shift == 0.0
            && params.chroma_scale == 1.0
            && params.lightness_offset == 0.0
        )
    ) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }

    let lch = oklab_to_oklch(rec2020_to_oklab(pixel.rgb));
    let adjusted = vec3<f32>(
        lch.x + params.lightness_offset,
        lch.y * params.chroma_scale,
        wrap_hue_degrees(lch.z + params.hue_shift),
    );
    let rgb = oklab_to_rec2020(oklch_to_oklab(adjusted));
    if (!all_finite(rgb)) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(rgb, pixel.a));
}
