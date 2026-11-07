from pathlib import Path

import calotype as ct

output = Path(__file__).parent.parent / "artifacts" / "synthetic-preview.png"
monochrome_output = Path(__file__).parent.parent / "artifacts" / "synthetic-monochrome.png"
geometry_output = Path(__file__).parent.parent / "artifacts" / "synthetic-geometry.png"
output.parent.mkdir(parents=True, exist_ok=True)

with ct.Engine() as engine:
    print(engine.adapter_info)
    print("max texture dimension:", engine.capabilities.max_texture_dimension_2d)

    graph = ct.Graph()
    source = graph.synthetic_pattern(width=1600, height=1000)
    exposed = graph.exposure(source, ev=0.35)
    curved = graph.rgb_curve(
        exposed,
        red=[(0.0, 0.0), (0.5, 0.53), (1.0, 1.04)],
        green=[(0.0, 0.0), (1.0, 1.0)],
        blue=[(0.0, 0.0), (0.4, 0.36), (1.0, 0.98)],
    )
    shaded = graph.shadows(curved, amount=0.15)
    graded = graph.highlights(shaded, amount=-0.1)
    graded = graph.oklch_adjust(
        graded,
        hue_shift=4.0,
        chroma_scale=1.05,
        lightness_offset=-0.005,
    )
    bands = [(0.0, 1.0, 0.0)] * 8
    bands[0] = (5.0, 1.08, 0.01)
    bands[4] = (-4.0, 0.95, -0.01)
    graded = graph.hue_bands(graded, bands=bands)
    result = graph.output(graded, color_space="display-p3")
    monochrome = graph.black_white_mix(graded, weights=[0.2, 0.7, 0.1])
    monochrome_result = graph.output(monochrome, color_space="display-p3")
    cropped = graph.crop(source, x=0.08, y=0.10, width=0.84, height=0.80)
    rotated = graph.rotate(cropped, degrees=-2.0)
    geometrically_graded = graph.scale(rotated, width=1280, height=800)
    geometry_result = graph.output(geometrically_graded, color_space="display-p3")

    analysis = engine.analyze(
        result,
        long_edge=1200,
        patches=[(0.10, 0.10, 0.25, 0.25)],
    )
    print(analysis.diagnostics.analysis_space)
    print(analysis.rgb_histogram.shape, analysis.waveform.shape)
    print(analysis.rgb_percentiles, analysis.patches[0].rgb_mean)

    preview = engine.render(result, long_edge=1200)
    print(preview.diagnostics)
    preview.save(output)
    engine.render(monochrome_result, long_edge=1200).save(monochrome_output)
    engine.render(geometry_result, long_edge=1200).save(geometry_output)

print(output)
print(monochrome_output)
print(geometry_output)
