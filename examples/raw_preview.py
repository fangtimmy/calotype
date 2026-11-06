import sys
from pathlib import Path

import calotype as ct

if len(sys.argv) != 2:
    raise SystemExit("usage: python examples/raw_preview.py INPUT.RAW")

source_path = Path(sys.argv[1])
output = Path(__file__).parent.parent / "artifacts" / "raw-preview.png"
output.parent.mkdir(parents=True, exist_ok=True)

with ct.Engine() as engine:
    print(engine.adapter_info)
    print("max texture dimension:", engine.capabilities.max_texture_dimension_2d)

    photo = engine.open(source_path)
    print(photo)

    graph = ct.Graph()
    source = graph.source(photo)
    exposed = graph.exposure(source, ev=0.7)
    result = graph.output(exposed, color_space="display-p3")

    before = engine.analyze(source, long_edge=1200)
    after = engine.analyze(
        exposed,
        long_edge=1200,
        patches=[(0.35, 0.25, 0.30, 0.30)],
    )
    print(before.diagnostics.analysis_space, before.rgb_percentiles)
    print(after.diagnostics.analysis_space, after.rgb_percentiles)
    print(after.patches[0].rgb_mean, after.patches[0].luminance_mean)

    preview = engine.render(result, long_edge=1200)
    print(preview.diagnostics)
    preview.save(output)

print(output)
