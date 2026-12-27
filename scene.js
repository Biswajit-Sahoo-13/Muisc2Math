/* What answers to scrolling and to the hand: headings that hop, the crate of
   records, the level meters, the strings, and a pointer that writes music. */
{
  const { $, all, calm, fine, mix, clip, ease, seen, canvas, spring, meter, roll, tape, wind, reach } = Kit;
  document.documentElement.classList.toggle("calm", calm);

  /* ---- the crate: sleeves tip forward one by one, the front record slides out ---- */
  const RECORDS = [
    ["Hear a song appear", "Set the big knob to 1 wave, press Play and turn it up slowly.", "Start with 1 wave", "y = a cos(2\u03c0ft + \u03c6)", "repeating-radial-gradient(circle at 50% 38%,#bf4a28 0 6%,#de8a35 6% 12%,#e2a840 12% 18%,#f4ebda 18% 24%)"],
    ["Change the beat", "House, hip-hop or a broken beat: press one key and the drums follow.", "Go to the band", "noise(t)\u200ae<sup>\u221220u</sup>", "conic-gradient(from 45deg,#2a6b67 0 25%,#e2a840 0 50%,#2a6b67 0 75%,#bf4a28 0) 0 0/25% 19%"],
    ["Listen to noise", "Tune to Rain or White noise. Each is a single line of maths.", "Tune to Rain", "2 mod(43758.5 sin 12.99n, 1) \u2212 1", "repeating-linear-gradient(115deg,#4e2a1c 0 9px,#f4ebda 9px 17px,#de8a35 17px 26px,#f4ebda 26px 40px)"],
    ["Play your own formula", "Type any equation and it becomes a sound.", "Write one", "sin(2\u03c0\u00b7220t)\u200ae<sup>\u22124u</sup>", "radial-gradient(circle at 0 100%,#bf4a28 0 26%,#f4ebda 26% 32%,#de8a35 32% 52%,#f4ebda 52% 58%,#2a6b67 58% 78%,transparent 78%)"],
    ["Put in your song", "It stays on your computer: the page works it out by itself. Files ending in .m2m play too.", "Choose a song", "y = \u03a3 a cos(2\u03c0ft + \u03c6)", "repeating-conic-gradient(from 0deg at 50% 76%,#e2a840 0 9deg,#bf4a28 9deg 18deg)"],
  ];
  $("liners").innerHTML = RECORDS.map(([h, t, b], i) => `<article class="liner"><h3>${h}</h3><p class="lead">${t}</p><button class="key" type="button" data-try="${i}">${b}</button></article>`).join("");
  $("sleeves").innerHTML = RECORDS.map(([, , , q, art]) => `<div class="sleeve" style="--art:${art}"><i></i><b><span>${q}</span></b></div>`).join("");
  const crate = $("crate"), sleeves = all(".sleeve"), discs = all(".sleeve i"), liners = all(".liner"), LAST = RECORDS.length - 0.35; let turned = 0;
  function flip(h) {
    const c = crate.getBoundingClientRect(); if (c.top > h || c.bottom < 0) return; const n = RECORDS.length, w = clip(-c.top / (c.height - h)) * LAST, q = Math.min(n - 1, Math.floor(w) + ease(clip((w % 1 - 0.55) / 0.45)));
    sleeves.forEach((e, j) => { const t = q - j, f = ease(clip(t)), back = Math.max(0, -t), out = ease(clip(1 - Math.abs(t) * 3)), o = clip(1 - Math.abs(t) * 2.1); e.style.transform = `translate3d(0,${back * -26}px,${back * -70}px) rotateX(${-112 * f}deg)`; e.style.opacity = f > 0.96 ? 0 : 1; e.style.zIndex = 20 - j; discs[j].style.transform = `translateX(${out * 51}%)`; if (out) discs[j].style.setProperty("--r", `${turned}deg`); liners[j].style.opacity = o; liners[j].style.pointerEvents = o > 0.5 ? "auto" : "none"; });
  }
  /* reaching a record with the Tab key turns the crate to it, after the browser's own scroll */
  liners.forEach((e, j) => e.addEventListener("focusin", (v) => { if (!calm && v.target.matches(":focus-visible")) requestAnimationFrame(() => scrollTo({ top: crate.offsetTop + (crate.offsetHeight - innerHeight) * (j + 0.25) / LAST })); }));

  /* ---- headings hop like notes when they come into view, or under the pointer ---- */
  for (const h of all("h2,.liner h3")) { const t = h.textContent; let i = 0; h.setAttribute("aria-label", t); h.innerHTML = t.split(" ").map((w) => `<span aria-hidden="true">${[...w].map((c) => `<i style="--i:${i++}">${c}</i>`).join("")}</span>`).join(" "); h.addEventListener("pointerenter", () => sing(h)); }
  const sing = (h) => { if (calm || h.classList.contains("sing")) return; h.classList.add("sing"); setTimeout(() => h.classList.remove("sing"), 900 + 32 * h.querySelectorAll("i").length); }, watch = new IntersectionObserver((l) => l.forEach((e) => { if (e.isIntersecting) sing(e.target); }), { threshold: 0.7 }); for (const h of all("h2,.liner h3")) watch.observe(h);

  /* ---- levels: what each quality makes of the song in the radio. Nothing here is written in advance: the page writes the file, reads it back and compares ---- */
  const app = Kit.app, LV = [{ name: "Original" }, ...Object.entries(Kit.levels).map(([id, l]) => ({ id, name: l.name }))], ABOUT = { studio: (db) => db < -4 ? "Nothing you could hear is missing, up to the highest notes." : "Very hard to tell from the original.", clear: () => "Close to the original. Save uses this one.", small: () => "For sending. Cymbals and breath sound a little rougher.", tiny: () => "The smallest that keeps the voice. You can hear that it is squeezed." };
  const sizeAt = spring(46, 8.5), keepAt = spring(46, 8.5), aim = { mb: 0, keep: 100, top: 4 }; let level = 0, ask = 0, about = null, first = true, G1 = null, own = null; const G2 = { marks: [[0, "0"], [0.25, "25"], [0.5, "50"], [0.75, "75"], [1, "100"]], title: "Percent the same" };
  /* the song in the radio, or else the band as it plays now */
  const subject = () => { const st = app.now(); if (st) return st; const b = app.source(); let h = 0; for (let i = 0; i < b.l.length; i += 997) h = (h * 31 + Math.round(b.l[i] * 9999)) | 0; if (own?.h !== h) own = { h, data: { P: [b.l, b.r] }, title: "The band", size: 0 }; return own; }, sec = (st) => (st.full?.length || st.data.P[0].length) / Deck.SR, long = (t) => t < 60 ? `${Math.round(t)} seconds` : `${Math.floor(t / 60)} min ${Math.round(t % 60)} s`;
  const amount = (b) => b < 1e6 ? `${Math.round(b / 1000)} KB` : `${(b / 1e6).toFixed(1)} MB`, words = (t) => { $("lvtext").textContent = t; }, press = () => { const can = about && app.fits(about); all("#lvkeys .key").forEach((k, j) => { k.setAttribute("aria-pressed", j === level); k.hidden = j > 0 && !!can && !can.includes(LV[j].id); }); };
  const numbers = (bytes, keep) => { aim.mb = bytes / 1e6; aim.keep = keep ?? aim.keep; roll($("r1"), amount(bytes)); roll($("r2"), keep === undefined ? "\u2026" : keep >= 100 ? "100%" : `${app.same(keep)}%`); };
  function original(st) { const plain = !st.size || st.data.film, bytes = plain ? sec(st) * 176400 : st.size, k = Math.round(8 * bytes / sec(st) / 1000), steps = [0.4, 1, 2, 4, 8, 16, 24, 40, 80, 160, 400, 1000]; aim.top = steps.find((v) => v >= bytes / 1e6 * 0.98) || 2000; const q = (v) => `${+(aim.top * v).toFixed(2)}`; G1 = { marks: [[0, "0"], [0.25, q(0.25)], [0.5, q(0.5)], [0.75, q(0.75)], [1, q(1)]], title: "Megabytes" }; $("lvname").textContent = `${st.title}, ${long(sec(st))}`; numbers(bytes, 100); return `${plain ? "The sound as it would be on a CD" : st.data.from ? `The sound as ${st.data.from} sent it` : "The file you put in"}: ${k.toLocaleString("en")} kbit/s.${st.data.holds && !plain ? ` It holds ${st.data.holds.toLocaleString("en")} waves, and each takes ${(8 * bytes / st.data.holds).toFixed(1)} bits.` : ""}`; }
  async function choose(i) {
    const my = ++ask, st = about = subject(), l = LV[i]; level = i; first = false; press(); $("lvsave").hidden = !l.id; const said = original(st); if (!l.id) return words(said); Kit.level = l.id;
    const done = (f) => { numbers(f.bytes.length, f.match); if (f.match !== undefined) words(`${app.kbps(f).toLocaleString("en")} kbit/s${app.less(st, f) && `, ${app.less(st, f)}`}. ${ABOUT[l.id](app.dbOf(st, l.id))}`); };
    try { if (!st.data.files?.[l.id]) roll($("r2"), "\u2026"); const f = await app.make(st, l.id, (t) => { if (my === ask) words(t); }); if (my !== ask) return; done(f); if (f.match === undefined) { words("Reading it back and comparing\u2026"); await app.test(st, l.id); if (my === ask) done(f); } } catch (e) { if (my === ask) words(e.message); }
  }
  $("lvkeys").innerHTML = LV.map((l, i) => `<button class="key" type="button" data-l="${i}">${l.name}</button>`).join(""); $("lvkeys").onclick = (e) => { if (e.target.dataset.l) choose(+e.target.dataset.l); };
  $("lvsave").onclick = async () => { const st = about, id = LV[level].id; if (!st || !id) return; const f = await app.make(st, id, words); app.keep(`${app.clean(st.title) || "song"}.m2m`, f.bytes, words); };
  /* a new song starts again at its original */
  Deck.on("base", () => { ask++; level = 0; first = true; }); press();
  function levels(now, dt) { if (!seen($("g1"))) return; if (first) { first = false; level = 0; const said = original(about = subject()); press(); $("lvsave").hidden = true; words(`${said} Press a quality: the page writes the file, reads it back and compares.`); } const shake = Deck.alive && Deck.note ? (Deck.note.zone[0] ** 3) * 0.006 : 0; meter($("g1"), sizeAt.to(aim.mb / aim.top, dt) + shake, G1); meter($("g2"), keepAt.to(aim.keep / 100, dt) + shake, G2); }

  /* ---- call and response: each line is a string, drawn from the equation of a plucked string ---- */
  const calls = $("calls"), rows = all("#qa article"), NOTES = [392, 329.63, 293.66, 261.63, 220, 196, 164.81], strings = rows.map((r, i) => ({ r, f: NOTES[i], plucks: [] })), WAY = 5; let beat = -1;
  const pluck = (s, at, a, sound = true) => { if (calm) return; s.plucks.push({ p: Math.max(0.06, Math.min(0.94, at)), a, t: performance.now() }); if (s.plucks.length > 4) s.plucks.shift(); if (sound) Deck.pluck(s.f, 0.06 + 0.16 * Math.min(1, Math.abs(a) / 45)); };
  /* cross a string to pluck it, or take hold of it, pull and let go */
  let lastY = null, held = null; const lineOf = (s) => s.r.getBoundingClientRect().top, hold = (e) => { held.p = Math.max(0.04, Math.min(0.96, e.clientX / innerWidth)); held.d = Math.max(-95, Math.min(95, e.clientY - lineOf(held.s))); };
  for (const e of ["pointerdown", "pointerup", "keydown"]) addEventListener(e, () => Deck.wake().catch(() => {}));
  all(".cord").forEach((c, i) => { c.addEventListener("pointerdown", (e) => { held = { s: strings[i] }; hold(e); c.setPointerCapture(e.pointerId); }); c.addEventListener("pointermove", (e) => { if (held) hold(e); }); for (const k of ["pointerup", "pointercancel"]) c.addEventListener(k, () => { if (!held) return; const { s, p, d } = held; held = null; const a = Math.abs(d) < 5 ? 12 : d; Deck.wake().then(() => pluck(s, p, a)).catch(() => {}); }); });
  addEventListener("pointermove", (e) => { if (held || !seen(calls)) { lastY = null; return; } const y = e.clientY; if (lastY !== null) for (const s of strings) { const t = lineOf(s); if ((lastY - t) * (y - t) < 0) pluck(s, e.clientX / innerWidth, Math.max(-15, Math.min(15, (y - lastY) * 1.3))); } lastY = y; });
  function strum(ms) {
    if (!seen(calls)) return; const [g, w] = canvas($("strings")), top = calls.getBoundingClientRect().top; if (Deck.alive && !calm) { const b = Deck.step >> 1; if (b !== beat) { beat = b; const z = Deck.note?.zone[1] || 0; pluck(strings[b % 5], 0.12 + 0.76 * ((b * 0.37) % 1), 3.5 * z, false); } }
    strings.forEach((s, i) => {
      s.plucks = s.plucks.filter((p) => ms - p.t < 2600); const y = s.r.getBoundingClientRect().top - top, N = 150; g.strokeStyle = "#d9cbb2"; g.lineWidth = 1.1 + i * 0.45; g.beginPath(); if (held?.s === s) { g.moveTo(0, y); g.lineTo(held.p * w, y + held.d); g.lineTo(w, y); g.stroke(); return; } if (!s.plucks.length) { g.moveTo(0, y); g.lineTo(w, y); g.stroke(); return; }
      const parts = s.plucks.map((p) => { const t = (ms - p.t) / 1000, k = 2 * p.a / (Math.PI ** 2 * p.p * (1 - p.p)); return Array.from({ length: WAY }, (_, m) => { const n = m + 1; return k / n ** 2 * Math.sin(n * Math.PI * p.p) * Math.cos(2 * Math.PI * (4.4 + i * 0.5) * n * t) * Math.exp(-(1.5 + 0.7 * m) * t); }); });
      for (let j = 0; j <= N; j++) { let d = 0; for (const q of parts) for (let m = 0; m < WAY; m++) d += q[m] * Math.sin((m + 1) * Math.PI * j / N); j ? g.lineTo(w * j / N, y + d) : g.moveTo(0, y + d); } g.stroke();
    });
  }
  for (const p of all(".answer p")) p.innerHTML = p.textContent.split(" ").map((w, i) => `<span style="--i:${i}">${w}</span>`).join(" ");
  rows.forEach((r, i) => { const b = r.querySelector("button"); b.onclick = () => { const open = !r.classList.contains("open"); rows.forEach((o) => { const v = o === r && open; o.classList.toggle("open", v); o.querySelector("button").setAttribute("aria-expanded", v); }); strings.slice(i, i + 2).forEach((s, j) => setTimeout(() => pluck(s, 0.3, 13), j * 90)); }; });
  new IntersectionObserver((l) => { if (l[0].isIntersecting) strings.forEach((s, i) => setTimeout(() => pluck(s, 0.2 + i * 0.12, 11, false), 120 + i * 110)); }, { threshold: 0.35 }).observe(calls);

  /* ---- the last tape ---- */
  $("last").innerHTML = tape("The full engine"); const last = $("last").firstElementChild;

  /* ---- the pointer writes music: a staff that follows the hand, notes on it ---- */
  const ink = $("ink"), path = [], notes = [], DARK = "#1a0d06", LIGHT = "#fff3e4", HOOK = [4, 2, 0, 2, 4, 6, 3, 1, 3, 6, 4, 3, 1, 3, 4, 6, 4, 3]; let far = 0, seat = 0, tone = DARK, clean = true;
  /* the first ground under the pointer that is not see-through: is it light or dark? The radio's glass and door are drawn in 3D and have no colour here; the big cassette is a drawing and has its fill; the rack is light only at its lower edge, and a link's underline is no ground */
  const lit = (v) => (v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4, shade = (c) => { const q = c.match(/rgba?\([^)]+\)/g)?.map((t) => t.match(/[\d.]+/g).map(Number)).filter((t) => (t[3] ?? 1) > 0.5); return q?.length ? q.reduce((sum, [r, g, b]) => sum + 0.2126 * lit(r) + 0.7152 * lit(g) + 0.0722 * lit(b), 0) / q.length : null; };
  const under = (x, y) => {
    for (let el = document.elementFromPoint(x, y); el; el = el.parentElement) { if (el.matches(".glass,.door")) return LIGHT; const s = getComputedStyle(el); if (/^(text|tspan)$/.test(el.tagName) && el.closest("#last")) return shade(s.fill) < 0.18 ? DARK : LIGHT; const edge = /([\d.]+)px$/.exec(s.backgroundSize), bare = edge && (edge[1] < 8 || y < el.getBoundingClientRect().bottom - edge[1]), v = el.ownerSVGElement ? (el.closest("#last") ? shade(s.fill) : null) : shade((bare ? "" : s.backgroundImage) + s.backgroundColor); if (v !== null) return v < 0.18 ? LIGHT : DARK; } return DARK;
  };
  let mouse = null, fresh = false; const look = () => { if (!fresh || !mouse) return; fresh = false; tone = under(...mouse); document.documentElement.classList.toggle("lit", tone === LIGHT); }; addEventListener("scroll", () => { fresh = true; }, { passive: true });
  const drop = (x, y, more) => { notes.push({ x, y, t: performance.now(), c: tone, r: Math.random() - 0.5, kind: 0, seat: 0, ...more }); if (notes.length > 60) notes.shift(); };
  /* never over the thing you are working: none at all around the knobs and on the tuner, and a small button throws them out from its edges */
  const busy = (e) => !!e.target.closest?.(".turn,.vol,.dial,.cord") || (Kit.now.near && !$("front").classList.contains("away") && [$("kw"), $("kvol")].some((k) => reach(k, e)[2] < 2.1)); let lifted = false;
  const burst = (e) => {
    if (calm) return; if (busy(e)) { path.length = 0; for (const n of notes) n.t -= 1250; return; } const b = e.target.closest?.("button,a,summary")?.getBoundingClientRect(), small = b && b.width < 220 && b.height < 170, ink = small ? under(Math.max(1, b.left - 9), b.top + b.height / 2) : under(e.clientX, e.clientY);
    for (let i = 0; i < 7; i++) { const way = i / 7 * 2 * Math.PI + 0.4, c = Math.cos(way), s = Math.sin(way), edge = small ? Math.min(b.width / 2 / Math.max(1e-3, Math.abs(c)), b.height / 2 / Math.max(1e-3, Math.abs(s))) + 8 : 0; drop((small ? b.left + b.width / 2 : e.clientX) + c * edge, (small ? b.top + b.height / 2 : e.clientY) + s * edge, { kind: i % 3, way, c: ink }); }
  };
  addEventListener("pointermove", (e) => {
    if (!fine || e.pointerType === "touch") return; mouse = [e.clientX, e.clientY]; fresh = true; if (calm) return; if (busy(e)) { lifted = true; return; }
    const x = e.clientX, y = e.clientY, p = path.at(-1), d = p ? Math.hypot(x - p.x, y - p.y) : 99; if (d < 5) return; const jump = !p || d > 200 || lifted; lifted = false; far += jump ? 0 : d;
    path.push({ x, y, t: performance.now(), c: tone, jump }); if (path.length > 90) path.shift(); if (far > 44) { far = 0; const n = seat++; drop(x, y, { seat: HOOK[n % HOOK.length] - 3, kind: n % 4 === 3 ? 2 : n % 3 ? 0 : 1 }); }
  });
  addEventListener("pointerdown", (e) => { if (e.pointerType === "mouse") burst(e); }); addEventListener("click", (e) => { if (e.pointerType === "touch") burst(e); });
  /* kinds: 0 quarter note, 1 with a flag, 2 a pair under one beam */
  function note(g, kind, s) {
    const head = (x, y) => { g.beginPath(); g.ellipse(x, y, 6.4, 4.7, -0.35, 0, 7); g.fill(); }, stem = (x, a, b) => { g.beginPath(); g.moveTo(x, a); g.lineTo(x, b); g.stroke(); }; g.scale(s, s); g.lineWidth = 1.7; head(0, 0); stem(5.6, -1.5, -26);
    if (kind === 1) { g.beginPath(); g.moveTo(5.6, -26); g.bezierCurveTo(7, -17, 16, -17, 12, -7); g.bezierCurveTo(14, -14, 8, -15, 5.6, -17); g.fill(); }
    if (kind === 2) { head(19, -3); stem(24.6, -4.5, -29); g.beginPath(); g.moveTo(4.8, -26); g.lineTo(25.4, -29); g.lineTo(25.4, -23.5); g.lineTo(4.8, -20.5); g.fill(); }
  }
  function write(ms) {
    while (path.length && ms - path[0].t > 1100) path.shift(); while (notes.length && ms - notes[0].t > 1700) notes.shift(); const g = ink.getContext("2d"); if (!path.length && !notes.length) { if (!clean) g.clearRect(0, 0, ink.width, ink.height); clean = true; return; } clean = false;
    const k = Math.min(2, devicePixelRatio || 1), w = ink.clientWidth, h = ink.clientHeight; if (ink.width !== Math.round(w * k) || ink.height !== Math.round(h * k)) { ink.width = Math.round(w * k); ink.height = Math.round(h * k); } g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, w, h); g.lineCap = "round";
    const side = path.map((p, i) => { const a = path[Math.max(0, i - 2)], b = path[Math.min(path.length - 1, i + 2)], d = Math.hypot(b.x - a.x, b.y - a.y) || 1, s = b.x < a.x ? -1 : 1; return [-(b.y - a.y) / d * s, (b.x - a.x) / d * s]; });
    for (let i = 1; i < path.length; i++) { const p = path[i - 1], q = path[i]; if (q.jump) continue; const age = (ms - q.t) / 1100, open = Math.min(1, (path.length - i) / 5) * (1 + age * 0.35 * Math.sin(i * 0.3 + ms / 300)); g.globalAlpha = Math.max(0, 1 - age) ** 1.5 * 0.62; g.strokeStyle = q.c; g.lineWidth = 1.1; g.beginPath(); for (let l = -13; l <= 13; l += 6.5) { g.moveTo(p.x + side[i - 1][0] * l * open, p.y + side[i - 1][1] * l * open); g.lineTo(q.x + side[i][0] * l * open, q.y + side[i][1] * l * open); } g.stroke(); }
    for (const n of notes) { const t = (ms - n.t) / 1700, out = n.way === undefined ? 0 : (1 - (1 - t) ** 3) * 74; g.save(); g.globalAlpha = Math.min(1, t * 12) * Math.max(0, 1 - t) ** 1.2; g.translate(n.x + out * Math.cos(n.way || 0) + n.r * 26 * t, n.y - n.seat * 3.2 + (out ? out * Math.sin(n.way) : -t * t * 70)); g.rotate(n.r * t * 1.6); g.fillStyle = g.strokeStyle = n.c; note(g, n.kind, 0.62 + Math.min(0.32, t * 3)); g.restore(); }
  }
  let old = 0; const go = (ms) => { requestAnimationFrame(go); if (document.hidden) return; look(); const now = ms / 1000, dt = Math.min(0.05, now - old); old = now; if (Deck.alive) turned += dt * 200; if (!calm) flip(innerHeight); levels(now, dt); strum(performance.now()); if (seen(last)) wind(last, Deck.alive ? Deck.pos / Deck.LEN : 0.3, Deck.alive ? dt * 62 : 0); write(performance.now()); }; requestAnimationFrame(go);
}
