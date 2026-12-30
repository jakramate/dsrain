// The map: district colours, with OpenStreetMap roads and water over them and place names on top.
import * as maplibregl from "./vendor/maplibre-gl.mjs";

const TILES = "https://tiles.openfreemap.org/planet";
const dark = matchMedia("(prefers-color-scheme: dark)").matches;
const LAND = dark ? "#262626" : "#f0eeea", WATER = dark ? "#151719" : "#dde1e4";
// Water inside Thailand lies on the bright level colours, so it is pale in dark mode too
const INLAND = "#e9f0f4";
const FONT = 'system-ui, -apple-system, "Segoe UI", "Noto Sans Thai", "Leelawadee UI", Thonburi, sans-serif';
// Which names show from which zoom: [kind, from, to], most important first
const TIERS = [["province", 0, 9.3], ["district", 7.4, 24], ["sub", 10, 24]];
const SIZE = { province: 14, district: 13, sub: 11.5 };

const grow = (...stops) => ["interpolate", ["exponential", 1.5], ["zoom"], ...stops];
const road = (id, classes, minzoom, width) => {
  const base = { type: "line", source: "osm", "source-layer": "transportation", minzoom,
    filter: ["in", ["get", "class"], ["literal", classes]], layout: { "line-join": "round", "line-cap": "round" } };
  return [
    { ...base, id: id + "-edge", paint: { "line-color": "#2b2b2b", "line-opacity": 0.34, "line-width": 1, "line-gap-width": width } },
    { ...base, id, paint: { "line-color": "#fff", "line-opacity": 0.85, "line-width": width } },
  ];
};

function style(districts, provinces, names, colors, none) {
  const shade = ["coalesce", ["feature-state", "level"], -1];
  const pick = ["match", shade, ...colors.flatMap((c, i) => [i, c]), none];
  return { version: 8, sources: {
    osm: { type: "vector", url: TILES },
    districts: { type: "geojson", data: districts, promoteId: "id", tolerance: 0.1 },
    // one point per district, beside its name: never where the sensor is
    points: { type: "geojson", promoteId: "id", data: { type: "FeatureCollection", features: names.district.map(([, , lon, lat, id]) =>
      ({ type: "Feature", properties: { id }, geometry: { type: "Point", coordinates: [lon, lat] } })) } },
    provinces: { type: "geojson", data: provinces, tolerance: 0.1 },
  }, layers: [
    { id: "land", type: "background", paint: { "background-color": LAND } },
    { id: "sea", type: "fill", source: "osm", "source-layer": "water", paint: { "fill-color": WATER } },
    { id: "borders", type: "line", source: "osm", "source-layer": "boundary", filter: ["all", ["==", ["get", "admin_level"], 2], ["!=", ["get", "maritime"], 1]],
      paint: { "line-color": "#8a8a8a", "line-opacity": 0.5, "line-width": 1 } },
    { id: "districts", type: "fill", source: "districts", paint: { "fill-color": pick, "fill-antialias": false } },
    { id: "lakes", type: "fill", source: "osm", "source-layer": "water", minzoom: 7, filter: ["in", ["get", "class"], ["literal", ["lake", "river"]]],
      paint: { "fill-color": INLAND, "fill-opacity": 0.95 } },
    { id: "rivers", type: "line", source: "osm", "source-layer": "waterway", minzoom: 8, filter: ["==", ["get", "class"], "river"],
      paint: { "line-color": INLAND, "line-opacity": 0.95, "line-width": grow(8, 1, 13, 4) } },
    { id: "district-lines", type: "line", source: "districts",
      paint: { "line-color": "#282828", "line-opacity": ["interpolate", ["linear"], ["zoom"], 5, 0.12, 9, 0.4], "line-width": 0.7 } },
    ...road("small", ["tertiary"], 10.8, grow(10.8, 0.4, 13, 1.8)),
    ...road("medium", ["secondary"], 9, grow(9, 0.6, 14, 4)),
    ...road("large", ["primary"], 7.5, grow(7.5, 0.6, 14, 5)),
    ...road("main", ["motorway", "trunk"], 5.5, grow(5.5, 0.6, 8, 1.4, 14, 6)),
    { id: "province-lines", type: "line", source: "provinces",
      paint: { "line-color": "#191919", "line-opacity": 0.65, "line-width": ["interpolate", ["linear"], ["zoom"], 5, 0.7, 10, 2] } },
    { id: "sensors", type: "circle", source: "points", filter: ["in", ["get", "id"], ["literal", []]],
      paint: { "circle-radius": ["interpolate", ["linear"], ["zoom"], 5, 2.5, 9, 4.5], "circle-stroke-width": 1.6,
        "circle-color": ["case", ["boolean", ["feature-state", "sure"], false], "#191919", "#fff"],
        "circle-stroke-color": ["case", ["boolean", ["feature-state", "sure"], false], "#fff", "#191919"],
        "circle-translate": ["interpolate", ["linear"], ["zoom"], 7.3, ["literal", [0, 0]], 7.5, ["literal", [0, 15]]] } },
    { id: "chosen", type: "line", source: "districts", filter: ["==", ["get", "id"], ""], layout: { "line-join": "round" },
      paint: { "line-color": "#000", "line-width": 3.5 } },
  ] };
}

/** Real page text, because the browser places Thai vowels and tone marks correctly. */
function placeNames(map, names, getLang, loadSub) {
  const shown = new Map(), ctx = document.createElement("canvas").getContext("2d");
  let asked = false;
  function update() {
    const zoom = map.getZoom(), lang = getLang() === "th" ? 0 : 1, { width, height } = map.getContainer().getBoundingClientRect();
    if (zoom >= 10 && !asked) {
      asked = true;
      loadSub().then(d => { names.sub = d; update(); }).catch(() => { asked = false; });
    }
    const boxes = [], keep = new Set();
    for (const [kind, from, to] of TIERS) {
      if (zoom < from || zoom >= to) continue;
      ctx.font = `600 ${SIZE[kind]}px ${FONT}`;
      for (const [i, row] of (names[kind] ?? []).entries()) {
        const p = map.project([row[2], row[3]]);
        if (p.x < 0 || p.y < 0 || p.x > width || p.y > height) continue;
        const w = ctx.measureText(row[lang]).width / 2 + 5, h = SIZE[kind] * 0.8 + 2;
        const box = [p.x - w, p.y - h, p.x + w, p.y + h];
        if (boxes.some(b => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1])) continue;
        boxes.push(box);
        const key = `${kind}/${i}/${lang}`;
        keep.add(key);
        if (shown.has(key)) continue;
        const e = document.createElement("div");
        e.className = `name ${kind}`;
        e.textContent = row[lang];
        e.setAttribute("aria-hidden", "true");
        shown.set(key, new maplibregl.Marker({ element: e }).setLngLat([row[2], row[3]]).addTo(map));
      }
    }
    for (const [key, marker] of shown) if (!keep.has(key)) { marker.remove(); shown.delete(key); }
  }
  map.on("moveend", update);
  map.on("resize", update);
  update();
  return update;
}

export function createMap({ container, districts, provinces, names, colors, none, bounds, getLang, loadSub, onPick, tip }) {
  const map = new maplibregl.Map({ container, style: style(districts, provinces, names, colors, none), bounds,
    fitBoundsOptions: { padding: 12 }, minZoom: 4, maxZoom: 12.5, dragRotate: false, pitchWithRotate: false, touchPitch: false,
    attributionControl: { compact: false } });
  map.touchZoomRotate.disableRotation();
  map.keyboard.disableRotation();
  map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-left");
  map.on("error", e => console.warn("map:", e.error?.message)); // roads can fail; the colours do not need them

  const box = document.createElement("div");
  box.className = "tip";
  box.hidden = true;
  map.getContainer().append(box);
  map.on("click", "districts", e => onPick(e.features[0].id));
  // Touch screens get the card instead; a hover label would stay stuck after a tap
  if (matchMedia("(hover: hover)").matches) map.on("mousemove", "districts", e => {
    map.getCanvas().style.cursor = "pointer";
    box.replaceChildren(...tip(e.features[0].id));
    box.hidden = false;
    const flip = e.point.x > map.getContainer().clientWidth - 240;
    box.style.transform = `translate(${e.point.x + (flip ? -14 : 14)}px, ${e.point.y + 14}px) translateX(${flip ? "-100%" : "0"})`;
  });
  const hide = () => { map.getCanvas().style.cursor = ""; box.hidden = true; };
  map.on("mouseleave", "districts", hide);
  map.on("movestart", hide);

  const updateNames = placeNames(map, names, getLang, loadSub);
  let latest = null;
  const apply = () => {
    if (!latest || !map.getSource("districts")) return;
    for (const [id, level] of latest.levels) map.setFeatureState({ source: "districts", id }, { level });
    map.setFilter("chosen", ["==", ["get", "id"], latest.chosen ?? ""]);
    for (const [id, sure] of latest.sensors) map.setFeatureState({ source: "points", id }, { sure });
    map.setFilter("sensors", ["in", ["get", "id"], ["literal", latest.sensors.map(s => s[0])]]);
  };
  map.on("style.load", apply);
  return {
    map,
    draw(levels, chosen, sensors) { latest = { levels, chosen, sensors }; apply(); updateNames(); },
    zoomTo(b) { map.fitBounds(b, { padding: 60, maxZoom: 11, duration: matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 900 }); },
  };
}
