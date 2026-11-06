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
    result = graph.output(exposed, color_space="display-p3")

    preview = engine.render(result, long_edge=1200)
    print(preview.diagnostics)
    preview.save(output)

print(output)
