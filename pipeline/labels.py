"""One-off: write place-name positions for the map.

Usage: python pipeline/labels.py districts.geojson subdistricts.geojson
Same source and licence as boundaries.py. Rows are [th, en, lon, lat] (districts add their id), biggest first
within each file, because the page keeps the earlier name when two would overlap.
"""
import json
import sys
from pathlib import Path

from shapely import maximum_inscribed_circle
from shapely.geometry import shape
from shapely.ops import unary_union

OUT = Path(__file__).resolve().parent.parent / "site" / "data"
# Shown first when zoomed out: the cities people orient themselves by
MAJOR = ["Bangkok", "Chiang Mai", "Nakhon Ratchasima", "Khon Kaen", "Songkhla", "Phuket", "Surat Thani",
         "Ubon Ratchathani", "Udon Thani", "Phitsanulok", "Chiang Rai", "Nakhon Sawan", "Kanchanaburi", "Chonburi"]


def rows(items):
    out = []
    for th, en, geom, *extra in items:
        big = max(getattr(geom, "geoms", [geom]), key=lambda g: g.area)
        x, y = maximum_inscribed_circle(big, tolerance=0.002).coords[0]  # visual middle
        out.append((geom.area, [th, en, round(x, 3), round(y, 3), *extra]))
    return [r for _, r in sorted(out, key=lambda r: -r[0])]


def read(path, level):
    feats = json.load(open(path, encoding="utf-8"))["features"]
    return [(f["properties"], f["properties"][level + "_th"], f["properties"][level + "_en"],
             shape(f["geometry"]).buffer(0)) for f in feats]


districts, subs = read(sys.argv[1], "amp"), read(sys.argv[2], "tam")
groups = {}
for p, _, _, g in districts:
    groups.setdefault((p["pro_th"], p["pro_en"]), []).append(g)
prov = rows([(th, en, unary_union(g)) for (th, en), g in groups.items()])
unknown = set(MAJOR) - {r[1] for r in prov}
assert not unknown, unknown
prov.sort(key=lambda r: MAJOR.index(r[1]) if r[1] in MAJOR else len(MAJOR))
files = {"labels.json": {"province": prov, "district": rows([(*x[1:], x[0]["amp_code"]) for x in districts])},
         "labels-sub.json": rows([x[1:] for x in subs])}
for name, data in files.items():
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    (OUT / name).write_text(text, encoding="utf-8")
    print(name, round(len(text.encode()) / 1e3), "KB")
