"use strict";
// Shares the language choice with the map page
let lang = "th";
try { if (localStorage.getItem("lang") === "en") lang = "en"; } catch {}
function show() {
  document.documentElement.lang = lang;
  document.getElementById("lang").textContent = lang === "th" ? "English" : "ไทย";
  document.title = lang === "th" ? "ช่วยกันวัดฝุ่น | dsRain" : "Measure dust together | dsRain";
}
document.getElementById("lang").onclick = () => {
  lang = lang === "th" ? "en" : "th";
  try { localStorage.setItem("lang", lang); } catch {}
  show();
};
show();

// Fill in one square for each district that has sensors
fetch("data/sensors.json", { cache: "no-cache" }).then(r => r.ok ? r.json() : Promise.reject(r.status)).then(d => {
  const all = Object.values(d.values), sure = all.filter(v => v[0] != null).length, unsure = all.length - sure;
  document.querySelector("[lang=th] > .tally").textContent = `${sure} จาก 928 อำเภอมีค่าจากเครื่องวัดที่ยืนยันแล้ว อีก ${unsure} อำเภอรอยืนยัน`;
  document.querySelector("[lang=en] > .tally").textContent = `${sure} of 928 districts ${sure === 1 ? "has" : "have"} confirmed sensor readings, and ${unsure} more await confirmation.`;
  for (let i = 0; i < all.length; i++) {
    const r = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    for (const [k, v] of Object.entries({ x: (i % 58) * 10 + 1.5, y: Math.floor(i / 58) * 10 + 1.5, width: 7, height: 7, rx: 1.5, class: i < sure ? "sure" : "unsure" })) r.setAttribute(k, v);
    document.getElementById("filled").append(r);
  }
}).catch(() => {}); // the general sentence stays
