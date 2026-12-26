/* Small helpers, and the parts drawn by hand: the cassette, the needle meter and
   the tuner's scale. Everything here only draws; the sound is in deck.js. `now` is
   what the radio is doing at this moment, for whoever draws it. */
const Kit = (() => {
  const $ = (i) => document.getElementById(i), all = (s, e = document) => [...e.querySelectorAll(s)], TAU = 2 * Math.PI;
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches, fine = matchMedia("(pointer: fine)").matches;
  const mix = (a, b, t) => a + (b - a) * t, clip = (v) => Math.max(0, Math.min(1, v)), ease = (t) => t * t * (3 - 2 * t);
  const seen = (e, more = 0) => { const r = e.getBoundingClientRect(); return r.width > 0 && r.bottom > -more && r.top < innerHeight + more; };
  const canvas = (c) => { const k = Math.min(2, devicePixelRatio || 1), w = c.clientWidth, h = c.clientHeight; if (c.width !== Math.round(w * k) || c.height !== Math.round(h * k)) { c.width = Math.round(w * k); c.height = Math.round(h * k); } const g = c.getContext("2d"); g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, w, h); return [g, w, h]; };
  /* A weight on a spring: needles and cones overshoot a little, as real ones do. */
  const spring = (k = 120, d = 14) => ({ x: 0, v: 0, to(t, dt) { const n = Math.ceil(dt / 0.006) || 1, h = dt / n; for (let i = 0; i < n; i++) { this.v += (k * (t - this.x) - d * this.v) * h; this.x += this.v * h; } return this.x; } });

  /* ---- the cassette: two open reels behind a window ---- */
  let tapes = 0; const on = (r, t) => `${(r * Math.cos(t)).toFixed(2)} ${(r * Math.sin(t)).toFixed(2)}`;
  const HOLES = [0, 1, 2].map((i) => `M${on(31, i * TAU / 3 - 0.64)}A31 31 0 0 1 ${on(31, i * TAU / 3 + 0.64)}`).join(""), TEETH = [0, 1, 2, 3, 4, 5].map((i) => `M${on(12, i * TAU / 6)}L${on(6.5, i * TAU / 6)}`).join("");
  function tape(title) {
    const n = ++tapes, reel = (x, s) => `<g transform="translate(${x} 124)"><circle class="pack" r="34" fill="url(#pack${n})"/><mask id="holes${n}${s}"><circle r="50" fill="#fff"/><path class="spin" d="${HOLES}" fill="none" stroke="#000" stroke-width="19" stroke-linecap="round"/></mask><circle r="49" fill="url(#metal${n})" mask="url(#holes${n}${s})"/><circle r="48.500" fill="none" stroke="#fff" stroke-opacity=".55"/><circle r="15.500" fill="#f8f0e0"/><circle r="11" fill="#1a120e"/><path class="spin" d="${TEETH}" stroke="#f8f0e0" stroke-width="3.600"/></g>`;
    return `<svg class="tape" viewBox="0 0 400 256" aria-hidden="true"><defs><linearGradient id="shell${n}" x2="0" y2="1"><stop stop-color="#f6eedc"/><stop offset="1" stop-color="#dcd0b7"/></linearGradient><linearGradient id="metal${n}" x2="1" y2="1"><stop stop-color="#f3f1ec"/><stop offset=".5" stop-color="#bdb8ae"/><stop offset="1" stop-color="#e2dfd8"/></linearGradient><radialGradient id="pack${n}"><stop offset=".3" stop-color="#2e1a11"/><stop offset=".9" stop-color="#5a3320"/><stop offset="1" stop-color="#3a2115"/></radialGradient></defs>
<rect width="400" height="256" rx="17" fill="url(#shell${n})"/><rect x="1" y="1" width="398" height="254" rx="16" fill="none" stroke="#fffaf0" stroke-width="2"/><path d="M92 256 105 205Q107 199 113 199H287Q293 199 295 205L308 256Z" fill="#e6dac2" stroke="#b7a98c"/>
<g fill="#2a1d15"><circle cx="129" cy="232" r="7"/><circle cx="271" cy="232" r="7"/><rect x="160" y="230" width="12" height="12" rx="2"/><rect x="228" y="230" width="12" height="12" rx="2"/></g><g fill="#a99b80" stroke="#7f7259"><circle cx="13" cy="13" r="4"/><circle cx="387" cy="13" r="4"/><circle cx="13" cy="243" r="4"/><circle cx="387" cy="243" r="4"/></g>
<rect x="24" y="12" width="352" height="180" rx="8" fill="#fffaf0" stroke="#cbbd9f"/><path d="M24 51H376" stroke="#bf4a28" stroke-width="5"/><path d="M24 57H376" stroke="#e2a840" stroke-width="5"/><path d="M24 63H376" stroke="#2a6b67" stroke-width="5"/>
<text class="title" x="36" y="39">${title}</text><text class="title" x="364" y="39" text-anchor="end">A</text><rect x="34" y="70" width="332" height="112" rx="13" fill="#1a120e"/>${reel(112, "l")}${reel(288, "r")}<path d="M176 128V120M188 128V116M200 128V120M212 128V116M224 128V120" stroke="#f8f0e0" stroke-opacity=".5" stroke-width="1.500"/><rect x="34" y="70" width="332" height="112" rx="13" fill="none" stroke="#8f8268" stroke-width="1.500"/></svg>`;
  }
  /* `share` of the song that has played, and how far the tape moved since the last picture */
  function wind(el, share, way) {
    const s = el.reels ||= { pack: all(".pack", el), spin: all(".spin", el), turn: [0, 0] }; const r = [Math.sqrt(mix(2100, 480, share)), Math.sqrt(mix(480, 2100, share))];
    r.forEach((v, i) => { s.pack[i].setAttribute("r", v.toFixed(1)); s.turn[i] = (s.turn[i] + way / v * 57.3) % 360; for (const e of [s.spin[2 * i], s.spin[2 * i + 1]]) e.setAttribute("transform", `rotate(${s.turn[i].toFixed(1)})`); });
  }

  /* ---- a needle meter: where its needle turns, the printed face, and both together ---- */
  const gauge = (w, h) => { const r = h * 0.93; return { cx: w / 2, cy: h * 1.2, r, half: Math.min(0.95, Math.asin(Math.min(0.98, w * 0.375 / r))) }; }, BLACK = "#2a1c12", RED = "#c23a16";
  function dialFace(g, w, h, { marks, red = 2, title = "", ticks = 40 }) {
    const { cx, cy, r, half } = gauge(w, h), at = (p) => -Math.PI / 2 + (p * 2 - 1) * half, to = (p, q) => [cx + Math.cos(at(p)) * r * q, cy + Math.sin(at(p)) * r * q], u = h / 100, arc = (a, b, q, lw, col) => { g.strokeStyle = col; g.lineWidth = lw; g.beginPath(); g.arc(cx, cy, r * q, at(a), at(b)); g.stroke(); };
    arc(0, Math.min(1, red), 1, 1.1 * u, BLACK); if (red < 1) arc(red, 1, 1.015, 3.6 * u, RED);
    for (let i = 0; i <= ticks; i++) { const p = i / ticks; g.strokeStyle = p >= red ? RED : BLACK; g.lineWidth = (i % 5 ? 0.6 : 1) * u; g.beginPath(); g.moveTo(...to(p, 1)); g.lineTo(...to(p, i % 5 ? 0.965 : 0.93)); g.stroke(); }
    g.font = `500 ${Math.max(10, 8.6 * u)}px "Zalando Sans", sans-serif`; g.textAlign = "center"; g.textBaseline = "middle"; for (const [p, t] of marks) { g.fillStyle = p >= red ? RED : BLACK; g.fillText(t, ...to(p, 1.095)); }
    g.fillStyle = BLACK; g.font = `400 ${Math.max(12, 11 * u)}px "Zalando Sans SemiExpanded", sans-serif`; g.fillText(title, cx, h * 0.66);
  }
  function meter(c, v, face) {
    const [g, w, h] = canvas(c), { cx, cy, r, half } = gauge(w, h), u = h / 100, a = -Math.PI / 2 + (v * 2 - 1) * half; dialFace(g, w, h, face); g.lineCap = "round";
    for (const [x, y, lw, col] of [[2.4 * u, 3 * u, 1.6 * u, "rgba(70,35,5,.2)"], [0, 0, 1.25 * u, "#1a0f08"]]) { g.strokeStyle = col; g.lineWidth = lw; g.beginPath(); g.moveTo(cx + Math.cos(a) * r * 0.25 + x, cy + Math.sin(a) * r * 0.25 + y); g.lineTo(cx + Math.cos(a) * r * 1.01 + x, cy + Math.sin(a) * r * 1.01 + y); g.stroke(); }
    g.fillStyle = "#1d1612"; g.beginPath(); g.ellipse(cx, h * 1.06, w * 0.17, h * 0.2, 0, 0, TAU); g.fill();
  }
  /* the tuner's printed scale */
  function scaleFace(g, w, h) { g.fillStyle = BLACK; for (let i = 0; i <= 100; i++) { const t = i % 10 ? i % 5 ? 0.09 : 0.14 : 0.2; g.fillRect(26 + i / 100 * (w - 52) - 0.6, h * 0.94 - h * t, 1.2, h * t); } }

  /* ---- numbers that roll like the counter on a tape deck ---- */
  function roll(el, text) {
    if (el.dataset.now === text) return; el.dataset.now = text; el.setAttribute("aria-label", text); while (el.children.length > text.length) el.lastChild.remove(); while (el.children.length < text.length) { const s = document.createElement("span"); s.setAttribute("aria-hidden", "true"); el.append(s); }
    [...text].forEach((ch, i) => { const s = el.children[i]; if (/\d/.test(ch)) { if (s.className !== "digit") { s.className = "digit"; s.innerHTML = `<i>${[...Array(10).keys()].map((d) => `<b>${d}</b>`).join("")}</i>`; } s.firstChild.style.transform = `translateY(${-ch * 10}%)`; } else { s.className = ""; s.textContent = ch; } });
  }
  const now = { bass: 0, treble: 0, needle: 9, wind: 0, turned: {}, deep: false, near: true, hub: {} };
  /* A knob stands up from the radio, so its top is seen a little beside its place in the layout.
     This is where it is seen: how far the hand is from its middle, 1 being its edge. */
  const seenAt = (el) => { const h = now.deep && now.hub[el.id]; if (h) return h; const r = el.getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2, r: el.offsetWidth / 2 }; }, reach = (el, e) => { const h = seenAt(el), x = e.clientX - h.x, y = e.clientY - h.y; return [x, y, Math.hypot(x, y) / h.r]; };
  return { $, all, TAU, calm, fine, mix, clip, ease, seen, canvas, spring, tape, wind, gauge, dialFace, scaleFace, meter, roll, reach, now };
})();
