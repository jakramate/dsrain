import { createMap } from "./map.js";

// Upper limits of the first four levels, µg/m³ over 24 h (Thai AQI standard).
const LIMITS = [15, 25, 37.5, 75];
const RANGES = ["0–15", "15.1–25", "25.1–37.5", "37.6–75", "> 75"];
// Rain is the average amount to expect, so big storms are smoothed out (mm a day)
const RAIN_LIMITS = [1, 5, 10, 20];
const RAIN_RANGES = ["0–1", "1.1–5", "5.1–10", "10.1–20", "> 20"];
const STALE_HOURS = 12;
const T = {
  th: {
    join: "ช่วยกันวัดฝุ่น", joinCard: "สีนี้เป็นค่าประมาณ ช่วยทำให้เป็นค่าจริง",
    preview: "ทดลองใช้", previewText: "สีบนแผนที่ยังไม่ได้ตรวจสอบกับสถานีวัดจริง โปรดอย่าใช้ตัดสินใจเรื่องสุขภาพเพียงแหล่งเดียว",
    title: "วันนี้อากาศแถวบ้านคุณเป็นอย่างไร (PM2.5)", other: "English",
    now: "ขณะนี้", tomorrow: "พรุ่งนี้", search: "ค้นหาอำเภอ/เขต", locate: "ตำแหน่งของฉัน",
    legend: "ความหมายของสี", count: n => `${n} อำเภอ`, table: "ดูเป็นตาราง (เรียงจากฝุ่นมากไปน้อย)",
    estimated: "สีทั้งหมดเป็นค่าประมาณจากแบบจำลอง ไม่ใช่ค่าจากเครื่องวัด แบบจำลองมีความละเอียดประมาณ 45 กม. อำเภอใกล้กันจึงมักมีสีเดียวกัน",
    credit: "ข้อมูล: Open-Meteo / CAMS (Copernicus) · เครื่องวัด: Sensor.Community · ขอบเขตอำเภอ: OpenGISData-Thailand (CC BY 4.0) · ถนนและแหล่งน้ำ: OpenStreetMap · เกณฑ์สี: ดัชนีคุณภาพอากาศของประเทศไทย",
    updated: d => `อัปเดตล่าสุด ${d}`, stale: d => `ข้อมูลนี้ไม่เป็นปัจจุบัน อัปเดตล่าสุดเมื่อ ${d}`,
    pick: "แตะอำเภอบนแผนที่ หรือค้นหาชื่ออำเภอ", nodata: "ไม่มีข้อมูล", failed: "โหลดข้อมูลไม่สำเร็จ กรุณาลองใหม่อีกครั้ง",
    sure: n => `ยืนยันแล้ว: เครื่องวัด ${n} แห่งให้ค่าตรงกัน`, avgSensor: "ค่าเฉลี่ย 24 ชั่วโมงจากเครื่องวัด",
    unsure: v => v.length > 1 ? `รอยืนยัน: เครื่องวัดยังอ่านได้ไม่ตรงกัน (${v.join(", ")} µg/m³)` : `รอยืนยัน: เครื่องวัด 1 แห่งอ่านได้ ${v[0]} µg/m³`,
    modelSays: v => `แบบจำลองประเมินไว้ ${v} µg/m³`, sureKey: "สีจากเครื่องวัดจริง", unsureKey: "มีเครื่องวัด รอยืนยัน", joinMore: "ช่วยเพิ่มเครื่องวัดในอำเภอนี้",
    sensorNote: "สีจะมาจากเครื่องวัดของอาสาสมัครเมื่อมีอย่างน้อย 2 แห่งในอำเภอให้ค่าตรงกัน ที่เหลือเป็นค่าประมาณจากแบบจำลองที่ละเอียดประมาณ 45 กม. เครื่องวัดราคาย่อมเยาอาจอ่านสูงเมื่ออากาศชื้น",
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
    join: "Help measure", joinCard: "This colour is an estimate. Help make it real",
    preview: "Preview", previewText: "These colours have not been checked against real stations. Please do not rely on them alone for health decisions.",
    title: "How is the air near you? (PM2.5)", other: "ไทย",
    now: "Now", tomorrow: "Tomorrow", search: "Find a district", locate: "My location",
    legend: "What the colours mean", count: n => `${n} districts`, table: "View as a table (most dust first)",
    estimated: "All colours are model estimates, not sensor readings. The model's detail is about 45 km, so neighbouring districts often share a colour.",
    credit: "Data: Open-Meteo / CAMS (Copernicus) · Sensors: Sensor.Community · District boundaries: OpenGISData-Thailand (CC BY 4.0) · Roads and water: OpenStreetMap · Colours: Thai Air Quality Index",
    updated: d => `Last updated ${d}`, stale: d => `This data is out of date. It was last updated ${d}`,
    pick: "Tap a district on the map, or search for one", nodata: "No data", failed: "The data could not be loaded. Please try again.",
    sure: n => `Confirmed: sensors at ${n} places agree`, avgSensor: "24-hour average from sensors",
    unsure: v => v.length > 1 ? `Unconfirmed: sensors do not agree yet (${v.join(", ")} µg/m³)` : `Unconfirmed: a sensor at 1 place reads ${v[0]} µg/m³`,
    modelSays: v => `The model estimated ${v} µg/m³`, sureKey: "Colour from real sensors", unsureKey: "Has a sensor, unconfirmed", joinMore: "Help add sensors in this district",
    sensorNote: "A colour comes from volunteers' sensors once at least 2 places in the district agree. The rest are estimates from a model with about 45 km detail. Low-cost sensors can read high in damp air.",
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

// The rain view replaces these texts and keeps the rest
const RAIN = {
  th: {
    title: "พรุ่งนี้ฝนจะตกไหม", now: "วันนี้", count: n => `${n} จังหวัด`,
    previewText: "การคาดการณ์จากแบบจำลองวิจัย ไม่ใช่คำเตือนพายุหรือน้ำท่วม โปรดติดตามประกาศของกรมอุตุนิยมวิทยา",
    table: "ดูเป็นตาราง (เรียงจากฝนมากไปน้อย)", cols: ["จังหวัด", "", "ระดับ", "มม."],
    estimated: "คาดการณ์ด้วยแบบจำลอง boosting ของ dsRain จากดัชนี BoB และ Sumatra ร่วมกับฝนในสัปดาห์ที่ผ่านมา ทดสอบกับข้อมูล 4 ปีแล้วแม่นกว่าค่าเฉลี่ยตามฤดูกาลเล็กน้อย ทุกอำเภอในจังหวัดเดียวกันมีสีเดียวกัน",
    credit: "ข้อมูลฝน: Open-Meteo · ระดับน้ำทะเล: NOAA CoastWatch · ขอบเขตอำเภอ: OpenGISData-Thailand (CC BY 4.0) · ถนนและแหล่งน้ำ: OpenStreetMap",
    avgDay: "ปริมาณฝนที่คาดไว้ทั้งวัน (ทั้งจังหวัด)",
    levels: ["แทบไม่มีฝน", "ฝนเล็กน้อย", "ฝนปานกลาง", "ฝนค่อนข้างมาก", "ฝนมาก"],
    advice: ["ไม่น่าต้องใช้ร่ม", "อาจมีฝนบางช่วง พกร่มไว้ก็ดี", "น่าจะมีฝน ควรพกร่ม", "น่าจะมีฝนมาก เผื่อเวลาเดินทาง", "น่าจะมีฝนหนัก ติดตามประกาศของกรมอุตุนิยมวิทยา"],
  },
  en: {
    title: "Will it rain tomorrow?", now: "Today", count: n => `${n} provinces`,
    previewText: "A forecast from a research model, not a storm or flood warning. Please follow the Thai Meteorological Department.",
    table: "View as a table (most rain first)", cols: ["Province", "", "Level", "mm"],
    estimated: "Forecast by dsRain's boosting model from the BoB and Sumatra indexes and the past week's rain. Tested on 4 years, it was slightly better than the seasonal average. All districts in a province share one colour.",
    credit: "Rain data: Open-Meteo · Sea level: NOAA CoastWatch · District boundaries: OpenGISData-Thailand (CC BY 4.0) · Roads and water: OpenStreetMap",
    avgDay: "expected rain for the day (whole province)",
    levels: ["Hardly any rain", "Light rain", "Moderate rain", "Fairly heavy rain", "Heavy rain"],
    advice: ["You probably won't need an umbrella", "Some rain is possible, so an umbrella may help", "Rain is likely, so take an umbrella", "A lot of rain is likely, so allow extra travel time", "Heavy rain is likely. Follow the Meteorological Department"],
  },
};
const MODES = { pm: { th: "ฝุ่น PM2.5", en: "PM2.5 dust" }, rain: { th: "ฝน", en: "Rain" } };

const $ = id => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};
const css = getComputedStyle(document.documentElement);
// Levels 0-4 are dust and 5-9 are rain, so one map layer can paint both
const COLORS = ["l", "r"].flatMap(k => [0, 1, 2, 3, 4].map(i => css.getPropertyValue(`--${k}${i}`).trim()));
const NONE = css.getPropertyValue("--none").trim();

let lang = "th", day = 0, chosen = null, data, view, message = null, mode = "pm";
const sets = {};
const byId = new Map();
try { if (localStorage.getItem("lang") === "en") lang = "en"; } catch {}

const raining = () => mode === "rain";
const t = () => raining() ? { ...T[lang], ...RAIN[lang] } : T[lang];
const unit = () => raining() ? (lang === "th" ? "มม." : "mm") : "µg/m³";
// [confirmed value or null, places that agree, all readings]; sensors only speak for "now"
const sensor = id => (!raining() && day === 0 && sets.sensors?.values[id]) || null;
const modelled = (id, k = day) => data.values[raining() ? byId.get(id).properties.pid : id]?.[k] ?? null;
const value = id => sensor(id)?.[0] ?? modelled(id);
const level = v => { if (v == null) return -1; const i = (raining() ? RAIN_LIMITS : LIMITS).findIndex(x => v <= x); return i < 0 ? 4 : i; };
const paint = i => i < 0 ? -1 : i + (raining() ? 5 : 0);
const swatch = i => { const s = el("span", "sw"); s.style.background = COLORS[paint(i)] ?? NONE; return s; };
// Rain is by province, so lists and counts use one district to stand for each
const areas = () => { const seen = new Set(); return [...byId.values()].map(f => f.properties).filter(p => !raining() || (!seen.has(p.pid) && seen.add(p.pid))); };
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
  const near = sensor(chosen), sure = near && near[0] != null, before = raining() || sure ? null : modelled(chosen, 3);
  if (near) card.append(el("p", "real", sure ? `● ${t().sure(near[1])}` : `○ ${t().unsure(near[2])}`));
  if (day === 0 && before != null) {
    const d = v - before, big = Math.max(2, before * 0.1);
    card.append(el("p", "", d > big ? t().up : d < -big ? t().down : t().same));
  }
  card.append(el("small", "", `${v.toFixed(1)} ${unit()} · ${sure ? t().avgSensor : day || raining() ? t().avgDay : t().avgNow}`));
  if (sure && modelled(chosen) != null) card.append(el("br"), el("small", "", t().modelSays(modelled(chosen).toFixed(1))));
  if (!raining()) { const a = el("a", "more", (near ? t().joinMore : t().joinCard) + " →"); a.href = "join.html"; card.append(a); }
}

function drawTable() {
  const head = el("tr");
  t().cols.forEach((c, i) => head.append(el("th", i === 3 ? "num" : "", c)));
  document.querySelector("#table thead").replaceChildren(head);
  const rows = areas()
    .sort((a, b) => (value(b.id) ?? -1) - (value(a.id) ?? -1)).map(p => {
      const v = value(p.id), i = level(v), tr = el("tr"), td = el("td");
      td.append(swatch(i), levelName(i));
      tr.append(el("td", "", raining() ? province(p) : name(p)), el("td", "", raining() ? "" : province(p)), td, el("td", "num", v?.toFixed(1) ?? "–"));
      return tr;
    });
  document.querySelector("#table tbody").replaceChildren(...rows);
}

function draw() {
  document.documentElement.lang = lang;
  document.querySelectorAll("[data-t]").forEach(e => { e.textContent = t()[e.dataset.t]; });
  $("lang").textContent = t().other;
  $("join").hidden = raining(); // the sensors measure dust only
  $("search").placeholder = t().search;
  $("search").setAttribute("aria-label", t().search);
  if (!data) return;
  buttons("modes", Object.keys(MODES).filter(m => sets[m]).map(m => [m, MODES[m][lang]]), mode, setMode);

  // Dust starts with "now" and then its two dates; rain has only dates, the first being today
  const names = [...(raining() ? [] : [t().now]), ...data.days.map((d, i) => {
    if (raining()) i -= 1;
    const s = new Date(d + "T12:00+07:00").toLocaleDateString(lang === "th" ? "th-TH" : "en-GB",
      { weekday: "short", day: "numeric", month: "short", timeZone: "Asia/Bangkok" });
    if (new Date(data.generated).toLocaleDateString("en-CA", { timeZone: "Asia/Bangkok" }) !== new Date().toLocaleDateString("en-CA", { timeZone: "Asia/Bangkok" })) return s;
    return i === 0 ? `${t().tomorrow} (${s})` : i < 0 ? t().now : s;
  })];
  buttons("days", names.map((n, i) => [i, n]), day, i => { day = i; draw(); });

  const counts = [0, 0, 0, 0, 0];
  for (const p of areas()) counts[level(value(p.id))]++;
  $("legend").replaceChildren(...t().levels.map((n, i) => {
    const li = el("li");
    li.append(swatch(i), el("span", "", n), el("span", "n", t().count(counts[i])));
    li.title = `${(raining() ? RAIN_RANGES : RANGES)[i]} ${unit()}`;
    return li;
  }));
  const sensors = sets.sensors && !raining() && day === 0 ? Object.entries(sets.sensors.values).map(([id, s]) => [id, s[0] != null]) : [];
  if (sensors.length) {
    for (const sure of [true, false]) {
      const li = el("li");
      li.append(el("span", sure ? "dot" : "dot open"), el("span", "", sure ? t().sureKey : t().unsureKey), el("span", "n", t().count(sensors.filter(s => s[1] === sure).length)));
      $("legend").append(li);
    }
    document.querySelector("[data-t=estimated]").textContent = t().sensorNote;
  }
  $("names").replaceChildren(...[...byId.values()].map(l => { const o = el("option"); o.value = label(l.properties); return o; }));
  $("updated").textContent = t().updated(when(data.generated));
  const warn = message ? t()[message] : stale() ? t().stale(when(data.generated)) : "";
  $("notice").textContent = warn;
  $("notice").hidden = !warn;
  view?.draw([...byId.keys()].map(id => [id, paint(level(value(id)))]), chosen, sensors);
  drawCard();
  if ($("table").open) drawTable();
}
const stale = () => Date.now() - new Date(data.generated) > STALE_HOURS * 36e5;

function buttons(id, items, current, pick) {
  $(id).replaceChildren(...items.map(([key, text], i) => {
    const b = el("button", "", text);
    b.type = "button";
    b.setAttribute("aria-pressed", key === current);
    b.onclick = () => { pick(key); $(id).children[i].focus(); };
    return b;
  }));
}

function setMode(m) {
  mode = m;
  data = sets[m];
  day = m === "rain" ? data.days.length - 1 : 0; // rain opens on tomorrow
  message = null;
  history.replaceState(null, "", m === "rain" ? "#rain" : location.pathname + location.search);
  draw();
}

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
Promise.all([load("districts.json"), load("provinces.json"), load("labels.json"), load("pm25.json", { cache: "no-cache" }),
  load("rain.json", { cache: "no-cache" }).catch(e => { console.warn(e); return null; }),
  load("sensors.json", { cache: "no-cache" }).catch(() => null)]) // dust still works without either
  .then(([d, p, n, v, r, s]) => {
    sets.pm = data = v;
    if (r) sets.rain = r;
    if (s && Date.now() - new Date(s.generated) < STALE_HOURS * 36e5) sets.sensors = s;
    setup(d, p, n);
    r && location.hash === "#rain" ? setMode("rain") : draw();
  })
  .catch(e => { console.error(e); $("notice").textContent = t().failed; $("notice").hidden = false; });
