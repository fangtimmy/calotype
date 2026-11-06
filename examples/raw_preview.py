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

    preview = engine.render(result, long_edge=1200)
    print(preview.diagnostics)
    preview.save(output)

print(output)
