"""One-off: shrink the district boundary file for the web.

Usage: python pipeline/boundaries.py districts.geojson
Source: github.com/chingchai/OpenGISData-Thailand (CC BY 4.0).
Needs shapely and topojson, which the scheduled job does not.
"""
import json
import sys
from pathlib import Path

import topojson
from shapely import set_precision
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

OUT = Path(__file__).resolve().parent.parent / "site" / "data"


def write(name, features):
    text = json.dumps({"type": "FeatureCollection", "features": features},
                      ensure_ascii=False, separators=(",", ":"))
    (OUT / name).write_text(text, encoding="utf-8")
    print(name, len(features), "features", round(len(text.encode()) / 1e3), "KB")


src = json.load(open(sys.argv[1], encoding="utf-8"))
feats = []
for f in src["features"]:
    p = f["properties"]
    geom = shape(f["geometry"]).buffer(0)
    pt = geom.representative_point()  # always inside, unlike a centroid
    feats.append({"type": "Feature", "geometry": mapping(geom), "properties": {
        "id": p["amp_code"], "th": p["amp_th"], "en": p["amp_en"], "pid": p["pro_code"],
        "pth": p["pro_th"], "pen": p["pro_en"], "lat": round(pt.y, 3), "lon": round(pt.x, 3)}})

# Simplifying shared borders once keeps neighbours from pulling apart
topo = topojson.Topology({"type": "FeatureCollection", "features": feats},
                         prequantize=False, toposimplify=0.004, prevent_oversimplify=True)
simple = json.loads(topo.to_geojson())["features"]

out, by_province = [], {}
for f in simple:
    g = set_precision(shape(f["geometry"]).buffer(0), 0.001)
    if g.is_empty:
        raise SystemExit(f"district vanished: {f['properties']}")
    by_province.setdefault(f["properties"]["pid"], []).append(g)
    out.append({"type": "Feature", "properties": f["properties"], "geometry": mapping(g)})
write("districts.json", out)
write("provinces.json", [
    {"type": "Feature", "properties": {"id": k}, "geometry": mapping(set_precision(unary_union(v).simplify(0.006), 0.001))}
    for k, v in sorted(by_province.items())])
