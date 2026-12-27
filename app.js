/* The radio and the band: every control, and everything on them that moves. */
{
  const { $, all, clip, mix, calm, fine, canvas, seen, spring, tape, wind, meter, scaleFace, reach } = Kit, State = Kit.now, INK = "#17110d", ON = "#ffc496", OFF = "#7a3a1c";

  /* ---- point at anything and the glass says what it does ---- */
  const TIPS = {
    waves: "How many waves may play at once. Turn it down to 1, then slowly up, and hear the song appear.", volume: "Louder or softer. Press the knob where the marker should point, or turn it.", tune: "Move the needle to change the station. In between there is only noise.", meters: "The needles show how strong the bass and the treble are right now.",
    deck: "Put in a song, a video, an .m2m file or a text of equations: press here, or drop it. It stays on your computer.", glass: "The strongest waves right now. Press to write them with e and i instead of cos.", play: "Starts the tape.", stop: "Stops the tape.", rew: "Winds the tape back to the start.",
  };
  let tip = "", wrote = -1; const explain = (t) => { if (t !== tip) { tip = t; wrote = -1; } }, about = (e) => TIPS[e.target.closest?.("[data-tip]")?.dataset.tip] || "";
  let hush = false; addEventListener("pointerover", (e) => { const glass = !!e.target.closest?.("#eq"); if (!glass) hush = false; explain(glass && hush ? "" : about(e)); }); addEventListener("focusin", (e) => { if (e.target.matches(":focus-visible")) explain(about(e)); });

  /* ---- knobs: press or drag, also just beside them, and the marker turns to your hand; wheel and arrow keys work too ---- */
  function knob(el, o) {
    let v = o.value, aim = v, met = false, run = 0; const grab = (on) => el.classList.toggle("held", on); el.setAttribute("role", "slider"); el.setAttribute("aria-label", o.label); el.setAttribute("aria-valuemin", o.text(0)); el.setAttribute("aria-valuemax", o.text(1));
    const show = (quiet) => { State.turned[el.id] = -140 + 280 * v; el.style.transform = `rotate(${-140 + 280 * v}deg)`; el.setAttribute("aria-valuenow", o.text(v)); if (!quiet) o.turn(v); }, set = (x) => { v = aim = clip(x); show(); };
    const glide = () => { const d = aim - v; v = Math.abs(d) < 0.002 ? aim : v + d * 0.34; show(); run = v === aim ? 0 : requestAnimationFrame(glide); };
    /* where the hand is, seen from the middle of the knob; too close to the middle says nothing */
    const follow = (e) => { const [x, y, far] = reach(el, e); if (far < 0.2) return; const to = clip((Math.atan2(x, -y) * 180 / Math.PI + 140) / 280); if (met && Math.abs(to - aim) > 0.5) return; const near = o.marks && Math.round(to * o.marks); aim = !met && o.marks && Math.abs(to * o.marks - near) < 0.32 ? near / o.marks : to; met = true; if (!run) run = requestAnimationFrame(glide); };
    $("panel").addEventListener("pointerdown", (e) => { if (e.button || reach(el, e)[2] > (e.pointerType === "touch" ? 1.15 : 1.6) || e.target.closest(".key,.door,.dial")) return; met = false; grab(true); el.setPointerCapture(e.pointerId); follow(e); }); el.addEventListener("pointermove", (e) => { if (el.classList.contains("held")) follow(e); }); for (const k of ["pointerup", "pointercancel", "lostpointercapture"]) el.addEventListener(k, () => grab(false));
    el.addEventListener("wheel", (e) => { e.preventDefault(); set(aim - Math.sign(e.deltaY) * 0.025); }, { passive: false }); el.addEventListener("keydown", (e) => { const d = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, PageUp: 4, PageDown: -4, Home: -99, End: 99 }[e.key]; if (d) { e.preventDefault(); set(aim + d * 0.04); } });
    show(true); return set;
  }
  const many = (v) => Math.round(2 ** (11 * v)), waves = knob($("kw"), { value: 1, marks: 11, label: "Waves that play at a time", text: many, turn: (v) => { $("kv").textContent = many(v); $("cap").firstChild.textContent = many(v) === 1 ? "wave" : "waves"; Deck.setWaves(many(v)); wrote = -1; } });
  knob($("kvol"), { value: 0.8, label: "Volume", text: (v) => Math.round(100 * v), turn: (v) => { $("vv").textContent = Math.round(100 * v); Deck.setVolume(v ** 1.6 * 1.14); } });
  $("ring").innerHTML = Array.from({ length: 12 }, (_, i) => { const a = (-140 + 280 * i / 11 - 90) * Math.PI / 180, p = (r) => `${(r * Math.cos(a)).toFixed(1)} ${(r * Math.sin(a)).toFixed(1)}`, [x, y] = p(94).split(" "); return `<path d="M${p(79)}L${p(i % 11 ? 84 : 86)}" stroke="#3a3029" stroke-width="${i % 11 ? 1.2 : 2}"/><text x="${x}" y="${y}" font-size="9.500" text-anchor="middle" dominant-baseline="central" fill="#3a3029">${2 ** i}</text>`; }).join("");

  const few = () => $("ring").classList.toggle("few", $("ring").clientWidth < 175); few(); addEventListener("resize", few);

  /* ---- the band: seven cartridges ---- */
  const CARTS = [
    { id: "kick", name: "Kick", c: "#bf4a28", t: "#fff", eq: "sin(2\u03c0(48u + 5(1\u2212e<sup>\u221228u</sup>)))\u200ae<sup>\u22127u</sup>", on: 1, zoom: 12, say: "The thump you feel in your chest. One low wave that drops in pitch and is gone in a moment." },
    { id: "clap", name: "Clap", c: "#e3683a", t: "#17110d", eq: "noise(t)\u200ae<sup>\u221220u</sup>", on: 1, zoom: 20, gain: 2.6, say: "The snap on beats two and four. A short burst of noise that fades fast." },
    { id: "hats", name: "Hats", c: "#e2a840", t: "#17110d", eq: "noise(t)\u200ae<sup>\u221260u</sup>", on: 1, zoom: 20, gain: 3, say: "The tick that keeps time. Noise again, cut off three times faster." },
    { id: "bass", name: "Bass", c: "#4e2a1c", t: "#fff", eq: "\u03a3 sin(2\u03c0nfu)\u200ae<sup>\u22124u</sup>", on: 1, zoom: 9, say: "The low notes everything stands on. Three waves for each note, fading together." },
    { id: "chords", name: "Chords", c: "#2a6b67", t: "#fff", eq: "\u03a3 sin(2\u03c0nfu) \u2215 n<sup>1.7</sup>", on: 1, zoom: 5, gain: 3, say: "The warm sound in the middle. Each note is one wave with softer, higher copies on top." },
    { id: "melody", name: "Melody", c: "#7d2f47", t: "#fff", eq: "sin(2\u03c0fu + 2e<sup>\u22129u</sup> sin 4\u03c0fu)", on: 0, zoom: 4, gain: 2.4, say: "The tune you hum. One wave shakes another, and it rings like a bell." },
    { id: "own", name: "Yours", c: "#d8cbb0", t: "#17110d", eq: "", on: 0, zoom: 6, say: "An empty cartridge. Write any equation and it becomes a sound." },
  ], cart = (id) => CARTS.find((c) => c.id === id), DRUMS = ["kick", "clap", "hats"], BEATS = { House: ["1000100010001000", "0000100000001000", "1010101010101010"], "Hip-hop": ["1001000010100000", "0000100000001001", "1010101010101110"], Break: ["1000001000100000", "0000100101001001", "1011101110111011"], None: ["0".repeat(16), "0".repeat(16), "0".repeat(16)] };
  $("rack").innerHTML = CARTS.map((c) => `<div class="slot"><div class="well"><div class="hop"><button class="cart" type="button" data-id="${c.id}" style="--c:${c.c};--t:${c.t}"><span class="lab"><b>${c.name}</b><canvas></canvas><small>${c.eq || "empty"}</small></span></button></div></div><span class="lamp" aria-hidden="true"></span></div>`).join("");
  for (const c of CARTS) { Deck.addCart(c.id, c.on); c.el = document.querySelector(`[data-id=${c.id}]`); c.hop = c.el.parentElement; c.small = c.el.querySelector("small"); c.lamp = c.el.closest(".slot").lastChild; c.view = c.el.querySelector("canvas"); c.jump = spring(500, 20); }
  /* with a song on the tape, the six players are its parts: pull one out and that part falls silent. The band's own drums, and a sound of yours, keep the song's time */
  const SIX = CARTS.slice(0, 6).map((c) => c.id), PART = { kick: "The low thump of your song.", clap: "Its snare and claps, the snap on the beat.", hats: "Its hi-hats and cymbals, the shimmer on top.", bass: "Its low notes, the ones you feel.", chords: "What fills the sides: chords, pads and echoes.", melody: "What stands in the middle: the voice or the lead.", own: "Your own sound, in the time of your song." };
  const song = () => station?.song && station.data?.parts ? station.data : null; let kit = null, mine = null;
  const push = () => { const s = song(); if (!s) return; const m = s.mix, band = m.kit !== "Song"; Deck.setMix({ on: SIX.map((id) => band && DRUMS.includes(id) ? 0 : m.on[id]), kit: band && m.kit !== "None" && m.hits ? { hits: m.hits, shots: kit.P, gain: m.loud, on: DRUMS.map((d) => m.on[d]) } : null, own: m.own && mine ? mine : null }); };
  /* sixteen steps to a bar, laid on the beats that were found */
  const steps = (g, pat, n) => { const out = [[], [], [], []]; for (let i = 0; i < g.beats.length - 1; i++) for (let q = 0; q < 4; q++) { const at = Math.round((g.beats[i] + q / 4 * (g.beats[i + 1] - g.beats[i])) * Deck.SR), s = ((i - g.one + 4) % 4) * 4 + q; if (at >= 0 && at < n) DRUMS.forEach((_, d) => { if (pat[d][s] === "1") out[d === 2 && q === 2 ? 3 : d].push(at); }); } return out.map((v) => Int32Array.from(v)); };
  async function drums(b) { const s = song(), m = s.mix; if (b !== "Song" && b !== "None") { if (!s.grid) { $("tell").innerHTML = "I found no steady beat in this song, so the band's drums cannot follow it."; return; } kit ||= await Deck.calc("shots"); if (song() !== s) return; const [l] = s.P; let e = 0; for (let i = 0; i < l.length; i += 41) e += l[i] * l[i]; m.loud = Math.max(0.5, Math.min(1.5, Math.sqrt(e / (l.length / 41)) / 0.15)); m.hits = steps(s.grid, BEATS[b], l.length); } m.kit = b; press(b); push(); Deck.play(); }
  const press = (b) => { for (const k of all(".key", $("beats"))) k.setAttribute("aria-pressed", k.dataset.b === b); };
  /* a new station: seat the players for it */
  function seat() { const s = song(); $("beats").classList.toggle("song", !!s); $("rack").classList.toggle("song", !!s); if (s) { s.mix ||= { on: Object.fromEntries(SIX.map((id) => [id, 1])), own: 0, kit: "Song" }; for (const c of CARTS) c.on = c.id === "own" ? s.mix.own : s.mix.on[c.id]; push(); press(s.mix.kit); } else { press(tuneBeat); for (const c of CARTS) c.small.innerHTML = c.eq || "empty"; } tell(); }
  let tuneBeat = "House";
  const show = () => { lit(); for (const c of CARTS) { c.el.setAttribute("aria-pressed", !!c.on); c.lamp.classList.toggle("on", !!c.on); } };
  const tell = (c) => { const s = song(); if (station?.data?.live) { $("tell").innerHTML = "The radio is still listening. The band joins in when the tape is finished."; return; } if (s) { $("tell").innerHTML = c ? `<b>${c.name}.</b> ${c.id === "own" && !c.eq ? "Write a sound, and it plays along." : PART[c.id]} ${c.id === "own" && !c.eq ? "Press it to start." : c.on ? "Press to take it out." : "Press to bring it back."}` : `<b>${esc(short(title))}</b>${s.grid ? `, ${Math.round(s.grid.bpm)} beats a minute` : ""}. The players now play the parts of your song: take one out and it falls silent. Or pick a rhythm, and the band's own drums follow your song.`; return; } $("tell").innerHTML = c ? `<b>${c.name}.</b> ${c.say} ${c.id === "own" && !c.eq ? "Press it to start." : c.on ? "Press to take it out." : "Press to add it."}${c.eq ? `<span class="math">${c.eq}</span>` : ""}` : `Six players and one empty place. Each player is a single equation. ${fine ? "Point at a cartridge to see what it does, press it to push it in or pop it out." : "Press a cartridge to push it in or pop it out, and read what it does."}`; };
  const plug = (id, v, play = true) => { const c = cart(id), s = song(); if (station?.data?.live) return; c.on = v ? 1 : 0; if (s) { if (id === "own") s.mix.own = c.on; else s.mix.on[id] = c.on; push(); } else Deck.plug(id, v); show(); if (v && play) Deck.play(); }, writer = (v) => { $("write").hidden = !v; $("tell").hidden = v; };
  $("rack").onclick = (e) => { const c = cart(e.target.closest(".cart")?.dataset.id); if (!c) return; if (c.id === "own") { writer(true); if (!c.eq) return $("own").focus(); } else writer(false); plug(c.id, !c.on); tell(c); };
  $("rack").addEventListener("pointerover", (e) => { const c = cart(e.target.closest(".cart")?.dataset.id); if (c) tell(c); }); $("rack").addEventListener("pointerleave", () => tell()); $("rack").addEventListener("focusin", (e) => { if (e.target.matches(":focus-visible")) tell(cart(e.target.dataset.id)); });
  let pattern = BEATS.House; const turn = {}, drum = (r, i) => { const my = turn[r] = (turn[r] || 0) + 1; return Deck.calc("stem", r, [...pattern[i]].map(Number)).then((s) => { if (turn[r] === my) Deck.fill(r, s); }); };
  const rhythm = (b) => { pattern = BEATS[b]; tuneBeat = b; press(b); return Promise.all(DRUMS.map(drum)); };
  $("beats").insertAdjacentHTML("beforeend", ["Song", ...Object.keys(BEATS)].map((b) => `<button class="key" type="button" data-b="${b}">${b === "Song" ? "The song's own" : b}</button>`).join("")); $("beats").onclick = (e) => { const b = e.target.closest(".key")?.dataset.b; if (!b || station?.data?.live) return; if (song()) return drums(b); rhythm(b); if (b !== "None") for (const d of DRUMS) if (!cart(d).on) plug(d, true, false); Deck.play(); };

  /* ---- a sound of your own ---- */
  const say = (t) => { $("err").textContent = t; }, esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])), IDEAS = { Bell: "sin(2*pi*660*t + 3*exp(-6*u)*sin(2*pi*1840*t))*exp(-5*u)", Siren: "sin(2*pi*600*t + 60*sin(2*pi*0.5*t))", Laser: "sin(300*exp(-9*u))*exp(-3*u)", Wobble: "tanh(3*sin(2*pi*55*t))*(0.5+0.5*sin(2*pi*4*t))", Arcade: "sign(sin(2*pi*220*2**(mod(5*s,12)/12)*t))*exp(-5*u)", Wind: "rnd*(0.3+0.7*sin(2*pi*t/8)**2)" };
  $("ideas").innerHTML = "Or try " + Object.keys(IDEAS).map((n) => `<button type="button">${n}</button>`).join(""); $("ideas").onclick = (e) => { const s = IDEAS[e.target.textContent]; if (s) { $("own").value = s; burn(e.target.textContent); } };
  async function burn(name = "Yours") { const src = $("own").value.trim().slice(0, 400), c = cart("own"); say("Working it out\u2026"); $("burn").disabled = true; try { const s = await Deck.calc("equation", src, 0.3); Deck.fill("own", s); mine = { f: CORE.compile(src), mean: s.mean, gain: s.gain }; c.name = name; c.eq = esc(src.length > 70 ? src.slice(0, 68) + "\u2026" : src); c.say = "Your own sound."; c.el.querySelector("b").textContent = name; c.el.querySelector("small").innerHTML = c.eq; say(""); plug("own", true); } catch (e) { say(e.message); } $("burn").disabled = false; }
  $("write").onsubmit = (e) => { e.preventDefault(); burn(); };

  /* ---- stations and the tape ---- */
  const NOISE = "2*mod(43758.5453*sin(12.9898*floor(44100*t)),1)-1", STATIONS = [{ at: 9, name: "The band" }, { at: 27, name: "Fifths", src: "(sin(2*pi*220*2**(mod(7*s,12)/12)*t)+0.5*sin(2*pi*440*2**(mod(7*s,12)/12)*t)+0.35*sin(2*pi*606*2**(mod(7*s,12)/12)*t)*exp(-6*u))*min(1,40*u)*exp(-3*u)" }, { at: 44, name: "Rain", src: `(0.12+1.6*mod(43758.5453*sin(78.233*floor(70*t)),1)**6*exp(-6*mod(70*t,1)))*(${NOISE})` }, { at: 60, name: "Ocean", src: `(0.08+0.92*maximum(0,sin(2*pi*t/8))**2)*(${NOISE.replace("44100", "6000")})` }, { at: 76, name: "White noise", src: NOISE }, { at: 92, name: "Your song", song: true }];
  const names = STATIONS.map((s) => { const e = document.createElement("span"); e.textContent = s.name; e.dataset.at = s.at / 100; e.style.left = `calc(26px + (100% - 52px) * ${s.at / 100})`; $("names").append(e); return e; }), lit = () => names.forEach((e, i) => e.classList.toggle("on", STATIONS[i] === station));
  $("tape").innerHTML = tape("The band"); const reel = $("tape").firstElementChild, label = (t) => { const e = reel.querySelector(".title"); if (e.textContent !== t) e.textContent = t; }, short = (t) => t.length > 25 ? t.slice(0, 24) + "\u2026" : t;
  let station = STATIONS[0], tuned = 9, parked = null, ask = 0, title = "The band"; const call = (t, tapeToo) => { title = t; if (tapeToo) label(short(t)); };
  const park = () => { parked = CARTS.filter((c) => c.on).map((c) => c.id); for (const id of parked) { cart(id).on = 0; Deck.plug(id, false); } };
  async function go(st) {
    if (st === station) return; const my = ++ask, was = station; if (song()) for (const c of CARTS) c.on = 0; station = st;
    if (st.song && !st.data) { call("No song yet. Put one in."); Deck.setBase(null); if (was === STATIONS[0]) park(); return show(); }
    if (st.src && !st.data) { call(`Finding ${st.name}\u2026`); try { st.data = await Deck.calc("equation", st.src, st.name === "White noise" ? 0.28 : 0.55); } catch (e) { return call(e.message); } }
    if (my !== ask) return; if (st === STATIONS[0]) { Deck.setBase(null); if (parked) for (const id of parked) { cart(id).on = 1; Deck.plug(id, true); } parked = null; } else { if (was === STATIONS[0] || !parked) park(); Deck.setBase(st.data); }
    call(st.title || st.name, true); $("save").hidden = !st.song || !st.data; seat(); show(); wrote = -1;
  }
  const near = (v) => STATIONS.reduce((a, b) => Math.abs(b.at - v) < Math.abs(a.at - v) ? b : a), named = (s) => { if (s === station && !(s.song && !s.data)) call(s.title || s.name, true); };
  $("tune").oninput = () => { tuned = +$("tune").value; const s = near(tuned), d = Math.abs(s.at - tuned); Deck.detune(clip((d - 2.5) / 4)); $("tune").setAttribute("aria-valuetext", d < 3 ? s.name : "between stations"); if (d < 5) go(s); else call("Between stations"); if (d < 3) named(s); };
  $("tune").onchange = () => { const s = near(tuned); $("tune").value = tuned = s.at; Deck.detune(0); go(s); named(s); }; const tuneTo = (v) => { tuned = v; $("tune").onchange(); };
  /* the tape in the radio is a recording or a text; `kept` remembers the last recording */
  let tapeSong = null; const clean = (t) => (t || "").replace(/[^\w\- ]+/g, "").trim().slice(0, 60);
  async function put(s, start = true, from = 0) { const st = STATIONS[5]; Object.assign(st, { data: s, title: s.name, full: s.full || null, size: s.size, text: s.text || "" }); if (!s.text && !s.live) { if (tapeSong?.film && tapeSong.film !== s.film) URL.revokeObjectURL(tapeSong.film); tapeSong = s; } screen(s.film); if (song()) for (const c of CARTS) c.on = 0; station = null; $("tune").value = tuned = st.at; Deck.detune(0); offer(st); await go(st); Kit.app.onTape?.(st); if (from) Deck.seek(from); if (start) await Deck.play(); }
  /* a video plays along in the glass, without its own sound */
  function screen(url) { if (State.film?.src === url) return; State.film?.remove(); State.film = null; if (!url) return; const v = document.createElement("video"); v.src = url; v.muted = v.playsInline = true; v.preload = "auto"; v.setAttribute("aria-hidden", "true"); $("glass").prepend(v); State.film = v; }
  /* a small drift is caught up by running a little faster or slower; only a big one jumps, aimed ahead by the time a jump takes */
  let lead = 0.1; const follow = () => {
    const v = State.film; if (!v) return; const mine = station === STATIONS[5], on = Deck.playing && mine; v.hidden = !mine; if (on && v.paused) v.play().catch(() => {}); if (!on && !v.paused) v.pause(); if (v.seeking) return;
    if (v.jumped) { lead = Math.max(0, Math.min(1.5, lead + (Deck.time - v.currentTime) * 0.7)); v.jumped = false; } const late = Deck.time - v.currentTime; if (Math.abs(late) > (on ? 0.4 : 0.05)) { v.currentTime = Math.max(0, Math.min(Deck.time + (on ? lead : 0), (v.duration || 1e9) - 0.05)); v.jumped = on; } else if (on) v.playbackRate = Math.abs(late) < 0.03 ? 1 : 1 + Math.max(-0.12, Math.min(0.12, late));
  };
  async function load(file) {
    $("door").classList.add("out"); call(`Reading ${file.name}`); await new Promise((r) => setTimeout(r, calm ? 0 : 420)); label(short(file.name.replace(/\.[^.]+$/, ""))); $("door").classList.remove("out"); winding = 1;
    try { const s = await Deck.read(file); s.from = file.from; await put(s); if (s.text) Kit.app.onText?.(s.text, s.name, s.waves); $("note").textContent = s.cut ? `The first ${Math.round(s.P[0].length / Deck.SR / 60 * 10) / 10} minutes. Put in another` : "Put in another song"; } catch (e) { call(e.message); } winding = 0;
  }
  /* what is playing, as plain sound: the song, or the band with the players that are in */
  function source() { const st = station, on = st?.data?.live && st.data; if (on) return { l: on.P[0].slice(0, on.got * Deck.N), r: on.P[1].slice(0, on.got * Deck.N), name: st.title }; if (st?.data && !st.text) return { l: st.data.P[0], r: st.data.P[1], name: st.title || st.name }; if (st?.text && tapeSong) return { l: tapeSong.P[0], r: tapeSong.P[1], name: tapeSong.name }; const l = new Float32Array(Deck.LEN), r = new Float32Array(Deck.LEN); for (const c of CARTS) { const P = (c.on || parked?.includes(c.id)) && Deck.carts.get(c.id).P; if (P) for (let i = 0; i < l.length; i++) { l[i] += P[0][i]; r[i] += P[1][i]; } } return { l, r, name: "The band" }; }
  /* files go straight to the disk; inside claude.ai the viewer is asked, and .m2m travels in a .zip */
  const shelf = window !== window.top ? Promise.resolve(window.claude?.use?.("downloads")).catch(() => null) : null;
  async function keep(name, data, say) {
    if (!shelf) { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([data])); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 9000); return say(`Saved ${name}.`); }
    const d = await Promise.race([shelf, new Promise((r) => setTimeout(r, 4000))]); if (!d) return say("Files cannot be saved from this view. Open the page on its own and try again."); const packed = /\.m2m$/.test(name); try { await d.save({ filename: packed ? name.replace(/m2m$/, "zip") : name, data: packed ? PEN.zip(name, data) : new Blob([data]) }); say(packed ? `Saved. The .zip holds ${name}; the radio opens it as it is.` : `Saved ${name}.`); } catch (e) { say(e.code === "declined" ? "Not saved." : "This file could not be saved here."); }
  }
  Kit.app = { put, load, source, keep, clean, pack: (st, say) => pack(st, say), tips: TIPS, explain, make: (...a) => make(...a), test: (...a) => test(...a), same: (v) => same(v), kbps: (f) => kbps(f), fits: (st) => fits(st), less: (st, f) => less(st, f), dbOf: (st, id) => dbOf(st, id), now: () => station?.song && station.data && !station.data.live && !station.text ? station : tapeSong && station?.text ? { data: tapeSong, full: tapeSong.full, title: tapeSong.name, size: tapeSong.size } : null, home() { tapeSong ? put(tapeSong, false) : tuneTo(9); }, /* what you hear: the song on the tape, a text, or neither */ hears: () => !Deck.playing ? "" : station?.text ? "text" : station?.song && station.data ? "tape" : "", sound: () => station?.data?.P, data: () => station?.data, back(from) { if (tapeSong) { put(tapeSong, true, from); return true; } if (station !== STATIONS[0]) { tuneTo(9); Deck.play(); return true; } return false; } };
  $("file").onchange = () => { if ($("file").files[0]) load($("file").files[0]); $("file").value = ""; }; $("open").onclick = () => $("file").click();
  let over = 0; const lift = (v) => document.body.classList.toggle("over", v); addEventListener("dragenter", () => { over++; lift(true); }); addEventListener("dragleave", () => { if (--over <= 0) lift(false); }); addEventListener("dragover", (e) => e.preventDefault()); addEventListener("drop", (e) => { e.preventDefault(); over = 0; lift(false); if (e.dataTransfer.files[0]) load(e.dataTransfer.files[0]); });

  /* ---- keep the song as .m2m. Every file is read back and compared with the song before the page says how good it is ---- */
  const LEVELS = Kit.levels = { studio: { name: "Studio" }, clear: { name: "Clear", db: -1 }, small: { name: "Small", db: 4 }, tiny: { name: "Tiny", db: 9 } }; Kit.level = "clear"; const kbps = (f) => Math.round(8 * f.bytes.length / f.secs / 1000);
  /* the best quality depends on what came in, and a file that would be bigger than the original is not offered: `most` is the kbit/s that a loud, busy song needs */
  const long = (st) => (st.full?.length || st.data.P[0].length) / Deck.SR, raw = (st) => !st.size || !!st.data.film, whole = (st) => raw(st) ? long(st) * 176400 : st.size, rate = (st) => 8 * whole(st) / long(st) / 1000;
  const dbOf = (st, id) => LEVELS[id].db ?? (st.data.film ? -4 : rate(st) > 500 ? -20 : rate(st) > 230 ? -12 : -4), most = { [-20]: 330, [-12]: 220, [-4]: 120, [-1]: 80, 4: 42, 9: 0 }, fits = (st) => Object.keys(LEVELS).filter((id) => most[dbOf(st, id)] < rate(st)), less = (st, f) => { const v = whole(st) / f.bytes.length; return v < 1.15 ? "" : `${v.toFixed(v < 10 ? 1 : 0)} times smaller than ${raw(st) ? "a CD" : "the original"}`; };
  const sides = (st) => { const d = st.full; return d ? [d.getChannelData(0), d.getChannelData(d.numberOfChannels > 1 ? 1 : 0)] : st.data.P; };
  /* one quality of one song, written once and kept */
  async function make(st, id, say) { const box = (st.data.files ||= {}); if (box[id]) return box[id]; const [l, r] = sides(st); writing = (v) => say(`Writing the waves\u2026 ${Math.round(100 * v)}%`); try { const { bytes } = await Deck.calc("write", l.slice(), r.slice(), { name: st.title }, dbOf(st, id)); return box[id] = { bytes, secs: l.length / Deck.SR }; } finally { writing = null; } }
  async function test(st, id) { const f = st.data.files[id]; if (f.match === undefined) { const [l, r] = sides(st); f.match = (await Deck.calc("check", f.bytes.slice(), l.slice(), r.slice())).match; } return f; }
  const same = (v) => v > 99.995 ? "99.99" : v > 99.9 ? v.toFixed(2) : v.toFixed(1);
  const size = (v) => v < 1e6 ? `${Math.round(v / 1000)} KB` : `${(v / 1e6).toFixed(1)} MB`; let writing = null; Deck.on("part", (v) => writing?.(v));
  function offer(st) {
    const box = $("save"); box.replaceChildren(); box.hidden = false; const b = document.createElement("button"), p = document.createElement("span"); b.className = "key"; b.type = "button"; b.textContent = "Save as .m2m"; p.style.marginLeft = "14px"; box.append(b, p); const say = (t) => { p.textContent = t; }; if (st.data.live) { b.disabled = true; return say("ready when you press Stop"); }
    b.onclick = async () => { b.disabled = true; try { await pack(st, say); } catch (e) { say(e.message); } finally { b.disabled = false; } };
  }
  /* a short text is kept as it is; a song, or a text as long as one, as packed waves */
  async function pack(st, say) {
    const name = `${clean(st.title) || "song"}.m2m`; if (st.text && st.text.length < 2e5) return keep(name, (await Deck.calc("seal", st.text)).bytes, say);
    const can = fits(st), id = can.includes(Kit.level) ? Kit.level : can[0], f = await make(st, id, say), n = f.bytes.length; await keep(name, f.bytes, (t) => say(t.startsWith("Saved") ? `${t} ${size(n)}. Checking it\u2026` : t));
    await test(st, id); say(`Saved. ${size(n)}${less(st, f) && `, ${less(st, f)}`}, and ${same(f.match)}% the same, checked.`);
  }

  /* ---- the crate's records set the radio up and take you there ---- */
  const see = (e) => e.scrollIntoView({ behavior: calm ? "auto" : "smooth", block: "start" }), TRY = [() => { tuneTo(9); waves(0); Deck.play(); see($("radio")); }, () => { tuneTo(9); Deck.play(); see($("band")); }, () => { tuneTo(44); Deck.play(); see($("radio")); }, () => { tuneTo(9); writer(true); see($("band")); $("own").focus({ preventScroll: true }); }, () => { see($("radio")); $("file").click(); }];
  $("crate").onclick = (e) => TRY[e.target.dataset.try]?.();

  /* the name at the top starts the page afresh, from the top */
  document.querySelector(".logo").onclick = (e) => { if (e.ctrlKey || e.metaKey || e.shiftKey) return; e.preventDefault(); history.scrollRestoration = "manual"; history.replaceState(null, "", location.pathname + location.search); scrollTo({ top: 0, behavior: "instant" }); location.reload(); };

  /* ---- keys ---- */
  let winding = 0; $("play").onclick = () => Deck.play(); $("stop").onclick = () => { Deck.stop(); document.body.classList.remove("wait"); }; $("rew").onclick = () => { Deck.seek(0); winding = -1; setTimeout(() => { winding = 0; }, 700); };
  Deck.on("play", (p) => { $("play").setAttribute("aria-pressed", p); if (p) document.body.classList.remove("wait"); });
  addEventListener("keydown", (e) => { if (/^(INPUT|BUTTON|A)$/.test(document.activeElement.tagName)) return; if (e.code === "Space") { e.preventDefault(); Deck.toggle(); } });
  $("copy").onclick = async () => { try { await navigator.clipboard.writeText($("cmd").textContent); $("copy").textContent = "Copied"; } catch { $("copy").textContent = "Select and copy them"; } };

  /* ---- everything that moves ---- */
  const line = (g, w, h, f, col, lw, mid = 0.5) => { g.strokeStyle = col; g.lineWidth = lw; g.lineJoin = "round"; g.beginPath(); for (let x = 0; x <= w; x += 2) { const y = h * mid - Math.max(-1, Math.min(1, f(x))) * h * 0.4; x ? g.lineTo(x, y) : g.moveTo(x, y); } g.stroke(); };
  const bars = (g, w, h, note, n) => { const v = new Float32Array(n), on = new Float32Array(n); for (let k = 2; k < 1500; k++) { const i = Math.min(n - 1, Math.floor(n * Math.log2(k / 2) / Math.log2(750))), e = note.spec[k] * (1 + k / 180); if (e > v[i]) v[i] = e; if (note.spec[k] >= note.limit && e > on[i]) on[i] = e; } const bw = w / n, y = (e) => clip((20 * Math.log10(e + 1e-6) + 46) / 66) * h; for (let i = 0; i < n; i++) { g.fillStyle = OFF; g.fillRect(i * bw + bw * 0.3, h - y(v[i]), bw * 0.4, y(v[i])); if (on[i]) { g.fillStyle = ON; g.fillRect(i * bw + bw * 0.3, h - y(on[i]), bw * 0.4, y(on[i])); } } };
  let euler = false; $("eq").onclick = () => { euler = !euler; hush = true; explain(""); wrote = -1; };
  const num = (f) => f >= 100 ? f.toFixed(0) : f.toFixed(1), term = (q, i) => euler ? `${q.a < 0 ? "\u2212" : i ? "+" : ""}${i || q.a < 0 ? " " : ""}${Math.abs(q.a).toFixed(2)}e^(2\u03c0i\u00b7${num(q.f)}t)` : `${q.a < 0 ? "\u2212" : i ? "+" : ""}${i || q.a < 0 ? " " : ""}${Math.abs(q.a).toFixed(2)} cos(2\u03c0\u00b7${num(q.f)}<i>t</i>)`;
  const VU = Kit.VU = { marks: [[0, "20"], [0.2, "10"], [0.4, "5"], [0.55, "3"], [0.7, "0"], [0.85, "2"], [1, "3"]], red: 0.7 }, left = spring(150, 17), right = spring(150, 17); let old = 0, shownAt = 0, needle = 0, kept = 1, lastNote = null;
  /* the same radio without 3D, for the first moment and for computers that cannot draw it */
  function flat(note, slim) {
    const [g, w, h] = canvas($("scope")); g.globalAlpha = 0.34; if (note) bars(g, w, h * (slim ? 0.62 : 0.74), note, slim ? 36 : 72); g.globalAlpha = 1; line(g, w, h, (x) => Deck.wave((x - w / 2) * 1.7), "#ffe6cf", 2.2, slim ? 0.4 : 0.47); if (Deck.base) { g.fillStyle = "#e3683a"; g.fillRect(0, h - 3, w * Deck.time / Deck.length, 3); }
    meter($("vb"), State.bass, { ...VU, title: "Bass" }); meter($("vt"), State.treble, { ...VU, title: "Treble" }); wind(reel, State.share, State.wind); const [d, W, H] = canvas($("scale")), x = 26 + needle / 100 * (W - 52); scaleFace(d, W, H); d.fillStyle = "rgba(90,35,5,.22)"; d.fillRect(x + 2, 0, 3, H); d.fillStyle = "#d1481b"; d.fillRect(x - 1.5, 0, 3, H);
  }
  /* how each part looks while it plays */
  const grain = (x, q) => { const v = Math.sin(Math.floor(x / q) * 78.233) * 43758.5453; return 2 * (v - Math.floor(v)) - 1; }, LOOK = { kick: (x, t) => Math.sin(x * 0.045 - t * 9), clap: (x, t) => grain(x + Math.floor(t * 22) * 37, 5), hats: (x, t) => 0.8 * grain(x + Math.floor(t * 30) * 53, 2), bass: (x, t) => 0.8 * Math.sin(x * 0.07 - t * 11) + 0.25 * Math.sin(x * 0.14 - t * 7), chords: (x, t) => (Math.sin(x * 0.1 - t * 8) + Math.sin(x * 0.126 + t * 5) + Math.sin(x * 0.15 - t * 6)) / 2.6, melody: (x, t) => Math.sin(x * 0.15 - t * 10 + 1.1 * Math.sin(x * 0.04 + t * 3)), own: (x, t) => Math.sin(x * 0.12 - t * 9) * Math.cos(x * 0.03) }; let partsAt = 0;
  function frame(ms) {
    requestAnimationFrame(frame); if (document.hidden) return; Deck.tick(); follow(); const now = ms / 1000, dt = Math.min(0.05, now - old); old = now; const note = Deck.note, live = Deck.alive && note, zone = live ? note.zone : [0, 0, 0];
    needle += (tuned - needle) * Math.min(1, dt * 11); State.needle = needle; State.bass = left.to(zone[0] * 0.94, dt); State.treble = right.to(Math.max(zone[1], zone[2]) * 0.94, dt); State.wind = winding ? winding * dt * 900 : live ? dt * 62 : 0; State.share = Deck.base ? clip(Deck.time / Deck.length) : live ? Deck.pos / Deck.LEN : 0.2;
    if (State.near) {
      const slim = $("scope").clientWidth < 560; if (tip ? wrote < 0 : note && (wrote < 0 || (live && now - shownAt > 0.5))) { shownAt = now; wrote = 1; $("eq").className = tip ? "tip" : ""; if (tip) $("eq").textContent = tip; else { const n = Math.min(slim ? 1 : 3, Deck.waves), t = note.top.slice(0, n); $("eq").innerHTML = "<i>y</i> = " + (euler ? "Re[" : "") + (t.map(term).join(" ") || "0") + (euler ? "]" : "") + (t.length && Deck.waves > n ? ` <span style="opacity:.6">+ ${Deck.waves - n} more</span>` : ""); } }
      if (note && note !== lastNote) { lastNote = note; kept += (note.kept - kept) * 0.3; } const v = 100 * kept; if ($("name").textContent !== title) $("name").textContent = title; const k = Deck.alive && !Deck.playing ? "Sound off, press Play" : `${v > 99.95 ? 100 : v.toFixed(1)}% of the sound`; if ($("kept").textContent !== k) $("kept").textContent = k;
      if (!State.deep) flat(note, slim);
    }
    const played = song(); if (played && seen($("band"))) { const seats = live && note.seats, write = now - partsAt > 0.4; if (write) partsAt = now;
      CARTS.forEach((c, i) => { const v = !seats || !c.on ? 0 : Math.sqrt((i < 6 ? seats.level[i] : seats.own) / Deck.N / 2); c.top = Math.max(v, (c.top || 0.02) * 0.997, 0.004); const y = c.jump.to(Math.min(1, (v / c.top) ** 2), dt); if (!calm) c.hop.style.transform = `translateY(${(-y * 20).toFixed(1)}px)`; const [g, w, h] = canvas(c.view), a = v / c.top; line(g, w, h * 0.72, (x) => a * LOOK[c.id](x, now), c.on ? INK : "#b3a68c", 2.6, 0.62);
        if (write && i < 6) c.small.innerHTML = c.on && seats && seats.lead[i].a > 5e-4 ? `${seats.lead[i].a.toFixed(3)} cos(2\u03c0\u00b7${num(seats.lead[i].f)}<i>t</i>)` : c.on ? "quiet now" : "out"; }); }
    else if (seen($("band"))) for (const c of CARTS) {
      const s = Deck.carts.get(c.id), P = s.P?.[0], n = P?.length, from = Math.floor(Deck.pos); let e = 0; if (P && c.on && live) { for (let i = 0; i < 700; i += 7) e += P[(from + i) % n] ** 2; e = Math.sqrt(e / 100) * (c.gain || 1.4); }
      const y = c.jump.to(Math.min(1, e * 2.6), dt); if (!calm) c.hop.style.transform = `translateY(${(-y * 20).toFixed(1)}px)`; const [g, w, h] = canvas(c.view); if (P) line(g, w, h * 0.72, (x) => c.on ? P[((from + Math.round((x - w * 0.3) * c.zoom)) % n + n) % n] * (c.gain || 1.5) * 1.3 : 0, c.on ? INK : "#b3a68c", 2.6, 0.62);
    }
  }

  /* ---- switch on ---- */
  $("play").disabled = true; tell(); show(); Promise.all([rhythm("House"), ...["bass", "chords", "melody"].map((id) => Deck.calc("stem", id, []).then((s) => Deck.fill(id, s)))]).then(() => { $("play").disabled = false; document.body.classList.add("wait"); wrote = -1; if (!calm) Deck.idle(true); });
  requestAnimationFrame(frame);
}
