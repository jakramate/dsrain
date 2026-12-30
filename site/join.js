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
