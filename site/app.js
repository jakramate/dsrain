import { createMap } from "./map.js";

// Upper limits of the first four levels, µg/m³ over 24 h (Thai AQI standard).
const LIMITS = [15, 25, 37.5, 75];
const RANGES = ["0–15", "15.1–25", "25.1–37.5", "37.6–75", "> 75"];
const STALE_HOURS = 12;
const T = {
  th: {
    preview: "ทดลองใช้", previewText: "สีบนแผนที่ยังไม่ได้ตรวจสอบกับสถานีวัดจริง โปรดอย่าใช้ตัดสินใจเรื่องสุขภาพเพียงแหล่งเดียว",
    title: "วันนี้อากาศแถวบ้านคุณเป็นอย่างไร? (PM2.5 รายอำเภอ)", other: "English",
    now: "ขณะนี้", tomorrow: "พรุ่งนี้", search: "ค้นหาอำเภอ/เขต", locate: "ตำแหน่งของฉัน",
    legend: "ความหมายของสี", count: n => `${n} อำเภอ`, table: "ดูเป็นตาราง (เรียงจากฝุ่นมากไปน้อย)",
    estimated: "สีทั้งหมดเป็นค่าประมาณจากแบบจำลอง ไม่ใช่ค่าจากเครื่องวัด แบบจำลองมีความละเอียดประมาณ 45 กม. อำเภอใกล้กันจึงมักมีสีเดียวกัน",
    credit: "ข้อมูล: Open-Meteo / CAMS (Copernicus) · ขอบเขตอำเภอ: OpenGISData-Thailand (CC BY 4.0) · ถนนและแหล่งน้ำ: OpenStreetMap · เกณฑ์สี: ดัชนีคุณภาพอากาศของประเทศไทย",
    updated: d => `อัปเดตล่าสุด ${d}`, stale: d => `ข้อมูลนี้ไม่เป็นปัจจุบัน อัปเดตล่าสุดเมื่อ ${d}`,
    pick: "แตะอำเภอบนแผนที่ หรือค้นหาชื่ออำเภอ", nodata: "ไม่มีข้อมูล", failed: "โหลดข้อมูลไม่สำเร็จ กรุณาลองใหม่อีกครั้ง",
    avgNow: "ค่าประมาณเฉลี่ย 24 ชั่วโมงล่าสุด", avgDay: "ค่าคาดการณ์เฉลี่ยทั้งวัน",
    up: "▲ แย่ลงจากเมื่อวาน", down: "▼ ดีขึ้นจากเมื่อวาน", same: "● ใกล้เคียงกับเมื่อวาน",
    nomap: "เบราว์เซอร์นี้แสดงแผนที่ไม่ได้ กรุณาค้นหาอำเภอหรือดูจากตารางด้านล่าง",
    notfound: "ไม่พบอำเภอที่ค้นหา",
    noloc: "ไม่สามารถระบุตำแหน่งได้", outside: "ตำแหน่งของคุณอยู่นอกประเทศไทย",
    cols: ["อำเภอ/เขต", "จังหวัด", "ระดับ", "µg/m³"],
    levels: ["ดีมาก", "ดี", "ปานกลาง", "เริ่มมีผลกระทบต่อสุขภาพ", "มีผลกระทบต่อสุขภาพ"],
    advice: ["ทำกิจกรรมกลางแจ้งได้ตามปกติ", "ทำกิจกรรมกลางแจ้งได้ตามปกติ",
      "คนทั่วไปทำกิจกรรมได้ตามปกติ กลุ่มเสี่ยงที่มีอาการควรลดเวลาอยู่กลางแจ้ง",
      "ลดเวลาอยู่กลางแจ้งหากมีอาการ กลุ่มเสี่ยงควรลดกิจกรรมกลางแจ้งและใช้หน้ากากป้องกันฝุ่น",
      "ทุกคนควรหลีกเลี่ยงกิจกรรมกลางแจ้ง หากจำเป็นให้ใช้หน้ากากป้องกันฝุ่น"],
  },
  en: {
    preview: "Preview", previewText: "These colours have not been checked against real stations. Please do not rely on them alone for health decisions.",
    title: "How is the air near you? (PM2.5 by district)", other: "ไทย",
    now: "Now", tomorrow: "Tomorrow", search: "Find a district", locate: "My location",
    legend: "What the colours mean", count: n => `${n} districts`, table: "View as a table (most dust first)",
    estimated: "All colours are model estimates, not sensor readings. The model's detail is about 45 km, so neighbouring districts often share a colour.",
    credit: "Data: Open-Meteo / CAMS (Copernicus) · District boundaries: OpenGISData-Thailand (CC BY 4.0) · Roads and water: OpenStreetMap · Colours: Thai Air Quality Index",
    updated: d => `Last updated ${d}`, stale: d => `This data is out of date. It was last updated ${d}`,
    pick: "Tap a district on the map, or search for one", nodata: "No data", failed: "The data could not be loaded. Please try again.",
    avgNow: "estimated average, last 24 hours", avgDay: "forecast average for the day",
    up: "▲ Worse than yesterday", down: "▼ Better than yesterday", same: "● About the same as yesterday",
    nomap: "This browser cannot show the map. Please search for a district or use the table below.",
    notfound: "No district with that name was found",
    noloc: "Your location could not be found", outside: "You appear to be outside Thailand",
    cols: ["District", "Province", "Level", "µg/m³"],
    levels: ["Very good", "Good", "Moderate", "Starting to affect health", "Affects health"],
    advice: ["Fine for outdoor activities", "Fine for outdoor activities",
      "Fine for most people. If you are at risk and have symptoms, spend less time outside",
      "Spend less time outside if you have symptoms. At-risk groups should cut back and wear a dust mask",
      "Everyone should avoid outdoor activity. Wear a dust mask if you must go out"],
  },
};

const $ = id => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};
const css = getComputedStyle(document.documentElement);
const COLORS = [0, 1, 2, 3, 4].map(i => css.getPropertyValue(`--l${i}`).trim());
const NONE = css.getPropertyValue("--none").trim();

let lang = "th", day = 0, chosen = null, data, view, message = null;
const byId = new Map();
try { if (localStorage.getItem("lang") === "en") lang = "en"; } catch {}

const t = () => T[lang];
const value = (id, k = day) => data.values[id]?.[k] ?? null;
const level = v => { if (v == null) return -1; const i = LIMITS.findIndex(x => v <= x); return i < 0 ? 4 : i; };
const swatch = i => { const s = el("span", "sw"); s.style.background = COLORS[i] ?? NONE; return s; };
const levelName = i => t().levels[i] ?? t().nodata;
const name = p => p[lang], province = p => p["p" + lang];
const label = p => `${name(p)}, ${province(p)}`;
const when = iso => new Date(iso).toLocaleString(lang === "th" ? "th-TH" : "en-GB",
  { dateStyle: "medium", timeStyle: "short", timeZone: "Asia/Bangkok" });

function drawCard() {
  const card = $("card");
  card.replaceChildren();
  if (!chosen) { card.append(el("p", "", t().pick)); return; }
  const p = byId.get(chosen).properties, v = value(chosen), i = level(v);
  card.append(el("div", "place", name(p)), el("div", "prov", province(p)));
  const row = el("div", "level");
  row.append(swatch(i), el("span", "", levelName(i)));
  card.append(row);
  if (v == null) return;
  card.append(el("p", "", t().advice[i]));
  const before = value(chosen, 3);
  if (day === 0 && before != null) {
    const d = v - before, big = Math.max(2, before * 0.1);
    card.append(el("p", "", d > big ? t().up : d < -big ? t().down : t().same));
  }
  card.append(el("small", "", `${v.toFixed(1)} µg/m³ · ${day ? t().avgDay : t().avgNow}`));
}

function drawTable() {
  const head = el("tr");
  t().cols.forEach((c, i) => head.append(el("th", i === 3 ? "num" : "", c)));
  document.querySelector("#table thead").replaceChildren(head);
  const rows = [...byId.values()].map(f => f.properties)
    .sort((a, b) => (value(b.id) ?? -1) - (value(a.id) ?? -1)).map(p => {
      const v = value(p.id), i = level(v), tr = el("tr"), td = el("td");
      td.append(swatch(i), levelName(i));
      tr.append(el("td", "", name(p)), el("td", "", province(p)), td, el("td", "num", v?.toFixed(1) ?? "–"));
      return tr;
    });
  document.querySelector("#table tbody").replaceChildren(...rows);
}

function draw() {
  document.documentElement.lang = lang;
  document.querySelectorAll("[data-t]").forEach(e => { e.textContent = t()[e.dataset.t]; });
  $("lang").textContent = t().other;
  $("search").placeholder = t().search;
  $("search").setAttribute("aria-label", t().search);
  if (!data) return;

  const names = [t().now, ...data.days.map((d, i) => {
    const s = new Date(d + "T12:00+07:00").toLocaleDateString(lang === "th" ? "th-TH" : "en-GB",
      { weekday: "short", day: "numeric", month: "short", timeZone: "Asia/Bangkok" });
    return i === 0 && !stale() ? `${t().tomorrow} (${s})` : s;
  })];
  $("days").replaceChildren(...names.map((n, i) => {
    const b = el("button", "", n);
    b.type = "button";
    b.setAttribute("aria-pressed", i === day);
    b.onclick = () => { day = i; draw(); $("days").children[i].focus(); };
    return b;
  }));

  const counts = [0, 0, 0, 0, 0];
  for (const id of byId.keys()) counts[level(value(id))]++;
  $("legend").replaceChildren(...t().levels.map((n, i) => {
    const li = el("li");
    li.append(swatch(i), el("span", "", n), el("span", "n", t().count(counts[i])));
    li.title = `${RANGES[i]} µg/m³`;
    return li;
  }));
  $("names").replaceChildren(...[...byId.values()].map(l => { const o = el("option"); o.value = label(l.properties); return o; }));
  $("updated").textContent = t().updated(when(data.generated));
  const warn = message ? t()[message] : stale() ? t().stale(when(data.generated)) : "";
  $("notice").textContent = warn;
  $("notice").hidden = !warn;
  view?.draw([...byId.keys()].map(id => [id, level(value(id))]), chosen);
  drawCard();
  if ($("table").open) drawTable();
}
const stale = () => Date.now() - new Date(data.generated) > STALE_HOURS * 36e5;

function choose(id, zoom) {
  chosen = id;
  message = null;
  if (zoom) view?.zoomTo(boundsOf([byId.get(id)]));
  draw();
}

// Ray casting, so finding the visitor's district never sends their location anywhere
function contains(geometry, x, y) {
  const inRing = r => {
    let hit = false;
    for (let i = 0, j = r.length - 1; i < r.length; j = i++)
      if ((r[i][1] > y) !== (r[j][1] > y) && x < (r[j][0] - r[i][0]) * (y - r[i][1]) / (r[j][1] - r[i][1]) + r[i][0]) hit = !hit;
    return hit;
  };
  const polys = geometry.type === "Polygon" ? [geometry.coordinates] : geometry.coordinates;
  return polys.some(p => inRing(p[0]) && !p.slice(1).some(inRing));
}

function boundsOf(features) {
  const b = [180, 90, -180, -90];
  const visit = c => {
    if (typeof c[0] !== "number") return c.forEach(visit);
    b[0] = Math.min(b[0], c[0]); b[1] = Math.min(b[1], c[1]); b[2] = Math.max(b[2], c[0]); b[3] = Math.max(b[3], c[1]);
  };
  features.forEach(f => visit(f.geometry.coordinates));
  return b;
}

function setup(districts, provinces, names) {
  districts.features.forEach(f => byId.set(f.properties.id, f));
  try {
    view = createMap({ container: "map", districts, provinces, names, colors: COLORS, none: NONE,
      bounds: boundsOf(districts.features), getLang: () => lang, loadSub: () => load("labels-sub.json"), onPick: id => choose(id),
      tip: id => [el("strong", "", levelName(level(value(id)))), el("div", "", label(byId.get(id).properties))] });
  } catch (e) { // no WebGL: search and the table still work
    console.error(e);
    message = "nomap";
    $("table").open = true;
  }
}

$("lang").onclick = () => { lang = lang === "th" ? "en" : "th"; try { localStorage.setItem("lang", lang); } catch {} $("search").value = ""; draw(); };
const found = (text, test) => data && text && [...byId.values()].find(f => test(f.properties, text));
const pickFound = f => { if (!f) return false; choose(f.properties.id, true); return true; };
// Choosing from the list gives "district, province"; Enter also accepts just the start of a name
$("search").oninput = e => pickFound(found(e.target.value.trim().toLowerCase(), (p, q) => label(p).toLowerCase() === q));
$("search").onkeydown = e => {
  if (e.key !== "Enter") return;
  const q = e.target.value.trim().toLowerCase(), is = f => p => f(name(p).toLowerCase());
  if (pickFound(found(q, (p, x) => label(p).toLowerCase() === x) || found(q, is(n => n === q)) || found(q, is(n => n.startsWith(q))) || found(q, is(n => n.includes(q))))) e.target.blur();
  else if (q) { message = "notfound"; draw(); }
};
$("locate").onclick = () => {
  const fail = m => { message = m; draw(); };
  if (!navigator.geolocation) return fail("noloc");
  navigator.geolocation.getCurrentPosition(({ coords: c }) => {
    const hit = [...byId.values()].find(l => contains(l.geometry, c.longitude, c.latitude));
    hit ? choose(hit.properties.id, true) : fail("outside");
  }, () => fail("noloc"), { timeout: 10000 });
};
$("table").ontoggle = () => { if (data && $("table").open) drawTable(); };

draw();
const load = (f, o) => fetch("data/" + f, o).then(r => { if (!r.ok) throw new Error(`${f}: ${r.status}`); return r.json(); });
Promise.all([load("districts.json"), load("provinces.json"), load("labels.json"), load("pm25.json", { cache: "no-cache" })])
  .then(([d, p, n, v]) => { data = v; setup(d, p, n); draw(); })
  .catch(e => { console.error(e); $("notice").textContent = t().failed; $("notice").hidden = false; });
