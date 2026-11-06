from pathlib import Path

import calotype as ct

output = Path(__file__).parent.parent / "artifacts" / "synthetic-preview.png"
output.parent.mkdir(parents=True, exist_ok=True)

with ct.Engine() as engine:
    print(engine.adapter_info)
    print("max texture dimension:", engine.capabilities.max_texture_dimension_2d)

    graph = ct.Graph()
    source = graph.synthetic_pattern(width=1600, height=1000)
    exposed = graph.exposure(source, ev=0.35)
    shaded = graph.shadows(exposed, amount=0.15)
    graded = graph.highlights(shaded, amount=-0.1)
    result = graph.output(graded, color_space="display-p3")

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

print(output)
