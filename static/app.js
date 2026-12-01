const $ = s => document.querySelector(s);
const body = () => { const b = {}; new FormData($("#f")).forEach((v, k) => b[k] = v); return b; };
const post = async (u, b) => (await fetch(u, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(b)})).json();

function showImpact(i) {
  $("#impact").innerHTML = `<div class="stat"><b>${i.meals}</b><span>meals redirected</span></div>
   <div class="stat"><b>${i.donations}</b><span>donations made</span></div>
   <div class="stat"><b>${i.kg} kg</b><span>food saved</span></div>
   <div class="stat"><b>${i.co2e} kg</b><span>CO&#8322;e avoided (approx.)</span></div>`;
}

function drawMap(r) {
  const pts = [r.origin, ...r.allocation], W = 440, H = 300, p = 36;
  const la = pts.map(a => a.lat), lo = pts.map(a => a.lon);
  const minLa = Math.min(...la) - .006, maxLa = Math.max(...la) + .006, minLo = Math.min(...lo) - .008, maxLo = Math.max(...lo) + .008;
  const X = v => p + (v - minLo) / (maxLo - minLo) * (W - 2 * p), Y = v => H - p - (v - minLa) / (maxLa - minLa) * (H - 2 * p);
  let s = `<rect width="${W}" height="${H}" rx="10" fill="#fdf8f1" stroke="#ecdfd0"/>`;
  for (let i = 1; i < 6; i++) s += `<line x1="${i * W / 6}" x2="${i * W / 6}" y1="0" y2="${H}" stroke="#f1e6d8"/><line y1="${i * H / 6}" y2="${i * H / 6}" x1="0" x2="${W}" stroke="#f1e6d8"/>`;
  r.allocation.forEach((a, i) => {
    s += `<line x1="${X(r.origin.lon)}" y1="${Y(r.origin.lat)}" x2="${X(a.lon)}" y2="${Y(a.lat)}" stroke="#2f8f5b" stroke-width="2.5" stroke-dasharray="6 4"/>
      <circle cx="${X(a.lon)}" cy="${Y(a.lat)}" r="13" fill="#2f8f5b"/><text x="${X(a.lon)}" y="${Y(a.lat) + 4.5}" text-anchor="middle" fill="#fff" font-size="12" font-weight="700">${i + 1}</text>
      <text x="${X(a.lon)}" y="${Y(a.lat) + 28}" text-anchor="middle" font-size="10.5" fill="#33241a">${a.meals} meals</text>`;
  });
  s += `<circle cx="${X(r.origin.lon)}" cy="${Y(r.origin.lat)}" r="15" fill="#e0731a"/><text x="${X(r.origin.lon)}" y="${Y(r.origin.lat) + 5}" text-anchor="middle" font-size="14" fill="#fff">&#127858;</text>
    <text x="${X(r.origin.lon)}" y="${Y(r.origin.lat) - 21}" text-anchor="middle" font-size="11" font-weight="700" fill="#b9540a">${r.origin.name} (you)</text>`;
  $("#map").innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%">${s}</svg><div class="muted" style="font-size:12px;margin-top:6px">Schematic view. Orange = donor, green = matched NGOs (numbered as in the list).</div>`;
}

function drawWeek(w) {
  const W = 560, H = 210, p = 30, mx = Math.max(...w.map(d => d.surplus), 10) * 1.15, bw = (W - 2 * p) / w.length;
  let s = `<line x1="${p}" x2="${W - p}" y1="${H - 30}" y2="${H - 30}" stroke="#ecdfd0"/>`;
  w.forEach((d, i) => {
    const h = d.surplus / mx * (H - 70), x = p + i * bw + 10;
    s += `<rect x="${x}" y="${H - 30 - h}" width="${bw - 20}" height="${h}" rx="5" fill="${i == 0 ? '#b9540a' : '#e0731a'}"/>
     <text x="${x + (bw - 20) / 2}" y="${H - 34 - h}" text-anchor="middle" font-size="11" fill="#33241a">${d.surplus}</text>
     <text x="${x + (bw - 20) / 2}" y="${H - 12}" text-anchor="middle" font-size="12" fill="#85705f">${d.day}</text>`;
  });
  $("#week").innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%">${s}</svg>`;
}

let LAST = null;
async function run() {
  $("#go").textContent = "Analysing...";
  const r = await post("/api/analyse", body());
  LAST = r; $("#go").textContent = "Recalculate"; $("#results").classList.remove("hidden"); $("#donmsg").textContent = "";
  $("#k1").textContent = r.demand; $("#k2").textContent = r.prepared; $("#k3").textContent = r.surplus; $("#k3s").textContent = `meals (${r.surplus_pct}% of prepared)`;
  $("#level").textContent = r.level + " waste risk"; $("#level").className = "level " + r.level;
  $("#advice").innerHTML = r.surplus > 0
    ? `<b>${r.weekday}:</b> about <b>${r.surplus}</b> meals will be left over. Cooking <b>${r.recommended_prep}</b> instead of ${r.prepared} would avoid ${r.saving_prep} wasted meals. Any extra can be donated: <b>${r.placed}</b> meals matched to NGOs${r.unplaced ? `, ${r.unplaced} unplaced (no NGO in range)` : ""}.`
    : (r.demand > r.prepared
      ? `<b>${r.weekday}:</b> no surplus expected. Demand (${r.demand}) is higher than the ${r.prepared} meals prepared, so you may run short by about ${r.demand - r.prepared}. Consider preparing <b>${r.recommended_prep}</b> meals.`
      : `<b>${r.weekday}:</b> preparation matches predicted demand. No surplus expected.`);
  $("#alloc").innerHTML = r.allocation.length ? r.allocation.map((a, i) => `<div class="alloc"><div class="n">${i + 1}</div>
    <div class="t">${a.ngo}<span>${a.km} km &middot; ~${a.eta_min} min &middot; need level ${a.need}/3</span></div>
    <div class="m">${a.meals}<span>meals</span></div></div>`).join("") : `<p class="muted">No donation needed.</p>`;
  $("#don").style.display = r.placed > 0 ? "block" : "none";
  drawMap(r); drawWeek(r.week);
}
$("#go").addEventListener("click", run);
$("#don").addEventListener("click", async () => {
  const i = await post("/api/donate", body()); if (i.error) { $("#donmsg").textContent = i.error; return; }
  showImpact(i); $("#donmsg").textContent = "Donation confirmed! Impact updated.";
});
showImpact(window.IMPACT);

let STATE = null;
function add(cls, t) { const d = document.createElement("div"); d.className = cls; d.textContent = t; $("#log").appendChild(d); $("#log").scrollTop = 1e6; return d; }
function chips(list) {
  if (!list || !list.length) return;
  $("#chips").innerHTML = list.slice(0, 4).map(t => `<button class="chip">${t}</button>`).join("");
  document.querySelectorAll("#chips .chip").forEach(c => c.addEventListener("click", () => ask(c.textContent)));
}
function applyAction(a) {
  if (!a) return;
  if (a.set) for (const [k, v] of Object.entries(a.set)) { const el = document.querySelector(`[name=${k}]`); if (el) el.value = String(v); }
  if (a.set && a.run) run();
  if (a.donate) { setTimeout(() => { const b = $("#don"); if (b && b.style.display !== "none") b.click(); }, 700); }
}
async function ask(t) {
  t = (t || $("#q").value).trim(); if (!t) return;
  add("me", t); $("#q").value = "";
  const typing = add("bot typing", "FoodBot is typing...");
  let r;
  try { r = await post("/api/chat", {message: t, form: body(), state: STATE}); }
  catch (e) { typing.remove(); add("bot", "Sorry, I couldn't reach the server. Please try again."); return; }
  typing.remove(); STATE = r.state || STATE;
  add("bot", r.reply); chips(r.suggestions); applyAction(r.action);
}
$("#s").addEventListener("click", () => ask());
$("#q").addEventListener("keydown", e => { if (e.key === "Enter") ask(); });
$("#clear").addEventListener("click", () => { STATE = null; $("#log").innerHTML = ""; add("bot", "Chat cleared. How can I help?"); chips(DEFAULT_CHIPS); });
const DEFAULT_CHIPS = ["How much surplus today?", "What if I cook 300 meals on Saturday?", "Which NGO gets the food?", "Best day to cook less?"];
chips(DEFAULT_CHIPS);
