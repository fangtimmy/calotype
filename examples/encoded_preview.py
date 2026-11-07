import sys
from pathlib import Path

import calotype as ct

if len(sys.argv) != 2:
    raise SystemExit("usage: python examples/encoded_preview.py INPUT.{jpg,png,tif}")

source_path = Path(sys.argv[1])
output = Path(__file__).parent.parent / "artifacts" / "encoded-preview.png"
output.parent.mkdir(parents=True, exist_ok=True)

with ct.Engine() as engine:
    print(engine.adapter_info)
    print("calotype", ct.__version__)

    photo = engine.open(source_path)
    print(photo)

    graph = ct.Graph()
    source = graph.source(photo)
    graded = graph.exposure(source, ev=0.25)
    graded = graph.contrast(graded, amount=0.08)
    result = graph.output(graded, color_space="srgb")

    preview = engine.render(result, long_edge=1200)
    print(preview.diagnostics)
    preview.save(output)

print(output)
