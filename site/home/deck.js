/* The receiver's sound, worked out live. Every 46 ms the next block is added
   up from its cosine waves with the knobs as they stand, so a turn is heard at
   once and nothing is recorded in advance. */
const Deck = (() => {
  const { SR, N, BEAT, LEN } = DSP, RING = 1 << 17, MASK = RING - 1, TUNE = LEN / N, hear = {}, tell = (k, v) => (hear[k] || []).forEach((f) => f(v));
  let ctx, master, limiter, hiss, playing = false, base = null, at = 0, beatAt = 0, done = 0, t0 = 0, live = [], timer = 0, waves = 2048, volume = 0.8, bypass = 0, bypassNow = 0, held = null, shift = 0, quiet = 0, mix = null, clean;
  const carts = new Map(), tone = new Float32Array(N).fill(1), ring = [new Float32Array(RING), new Float32Array(RING)], notes = new Array(64).fill(null), X = [new Float64Array(N), new Float64Array(N)], D = [new Float64Array(N), new Float64Array(N)], mag = new Float32Array(N);

  /* ---- the worker, or the page itself where workers are not allowed ---- */
  let worker = null, job = 0; const jobs = new Map();
  try { worker = new Worker("dsp.js"); worker.onmessage = ({ data: { id, out, error, part } }) => { if (part !== undefined) return tell("part", part); const j = jobs.get(id); jobs.delete(id); if (j) error ? j.no(new Error(error)) : j.ok(out); }; worker.onerror = () => { worker = null; for (const [, j] of jobs) j.here(); jobs.clear(); }; } catch { worker = null; }
  /* long work that nobody waits for: a second worker, so the first stays free. A new song stops it */
  let slow = null; const bg = (op, args, part) => new Promise((ok, no) => { slow?.terminate(); slow = null; let w; try { w = slow = new Worker("dsp.js"); } catch { return no(new Error("This browser cannot work in the background.")); } w.onmessage = ({ data: { out, error, part: v } }) => { if (v !== undefined) return part(v); w.terminate(); if (slow === w) slow = null; error ? no(new Error(error)) : ok(out); }; w.onerror = () => no(new Error("The background work stopped.")); w.postMessage({ id: 1, op, args }); }), rest = () => { slow?.terminate(); slow = null; };
  const calc = (op, ...args) => new Promise((ok, no) => { const here = () => setTimeout(async () => { try { ok(await DSP[op](...args)); } catch (e) { no(e); } }, 20); if (!worker) return here(); jobs.set(++job, { ok, no, here }); worker.postMessage({ id: job, op, args }); });

  /* ---- a song has six players: kick, clap, hats, bass, chords, melody. Each holds a share of every wave; the band's own drums and a sound of yours can join, in the song's time ---- */
  const { EDGES, B } = BAND, Z = ["kick", "clap", "hats", "bass", "lead"].map((k) => Float32Array.from(BAND.ZONES, (z) => z[k])), share = new Float32Array(6), turn = new Float32Array(6).fill(1), Y = new Float32Array(2 * N), W = new Float64Array(N);
  function beatOf(t) { const g = base.grid.beats; let a = 0, z = g.length - 1; while (z - a > 1) { const m = (a + z) >> 1; g[m] <= t ? a = m : z = m; } return [a, (t - g[a]) / (g[a + 1] - g[a])]; }
  function players(b) {
    const { hit, mid } = base.parts, o = b * B, on = mix?.on, level = new Float32Array(6), best = new Float32Array(6), at = new Int16Array(6), [L, R] = X; let all = true; for (let p = 0; p < 6; p++) { turn[p] += ((on ? on[p] : 1) - turn[p]) * 0.6; if (turn[p] < 0.999) all = false; }
    for (let j = 0; j < B; j++) {
      const h = hit[o + j] / 255, s = 1 - h, m = mid[o + j] / 255 * Z[4][j], t = s * (1 - Z[3][j]); share[0] = h * Z[0][j]; share[1] = h * Z[1][j]; share[2] = h * Z[2][j]; share[3] = s * Z[3][j]; share[4] = t * (1 - m); share[5] = t * m; let e = 0, top = 0, k0 = EDGES[j]; for (let k = EDGES[j]; k < EDGES[j + 1]; k++) { const v = L[k] * L[k] + R[k] * R[k]; e += v; if (v > top) { top = v; k0 = k; } }
      let g = 0; for (let p = 0; p < 6; p++) { g += share[p] * turn[p]; level[p] += e * share[p]; if (top * share[p] > best[p]) { best[p] = top * share[p]; at[p] = k0; } } if (!all) for (let k = EDGES[j]; k < EDGES[j + 1]; k++) { L[k] *= g; R[k] *= g; }
    }
    const kit = mix?.kit, own = mix?.own, from = b * N - N / 2; if (kit || own) {
      Y.fill(0); if (kit) for (let d = 0; d < 4; d++) { const w = Math.min(d, 2), list = kit.hits[d], y = kit.shots[d]; if (!kit.on[w]) continue; let a = 0, z = list.length; while (a < z) { const m = (a + z) >> 1; list[m] < from - y.length ? a = m + 1 : z = m; } let e = 0; for (; a < list.length && list[a] < from + 2 * N; a++) for (let i = Math.max(0, from - list[a]), q = list[a] - from; i < y.length && q + i < 2 * N; i++) { const v = y[i] * kit.gain; Y[q + i] += v; e += v * v; } level[w] = d === 3 ? Math.max(level[w], e) : e; }
      if (own && base.grid) { let [a, u] = beatOf(Math.max(0, from) / SR); const g = base.grid.beats; let e = 0; for (let i = 0; i < 2 * N; i++) { const t = (from + i) / SR; if (t < 0) continue; while (a < g.length - 2 && t >= g[a + 1]) a++; const T = g[a + 1] - g[a]; u = (t - g[a]) / T; const v = own.f(t, u, a, 440, 1, 2 * Math.PI * 440 * t, DSP.noise(from + i), T, a + u); if (Number.isFinite(v)) { const y = (v - own.mean) * own.gain; Y[i] += y; e += y * y; } } level.own = e; }
      DSP.strengthsAt(Y, W); for (let k = 0; k < N; k++) { L[k] += W[k]; R[k] += W[k]; }
    }
    return { level, lead: Array.from(at, (k, p) => ({ f: (k + 0.5) * SR / (2 * N), a: Math.sqrt(best[p] / 2) * Math.sqrt(2 / N) })), own: level.own || 0 };
  }

  /* ---- one block: add up, shape, keep the strongest, back to sound ---- */
  function block() {
    const tb = beatAt % TUNE, bb = base ? at % (base.P[0].length / N) : tb; let all = 0, kept = 0, seats = null;
    for (let c = 0; c < 2; c++) {
      const x = X[c], d = D[c]; if (base) { const o = bb * N, C = base.C[c], P = base.P[c]; for (let k = 0; k < N; k++) { x[k] = C[o + k]; d[k] = P[o + k]; } } else { x.fill(0); d.fill(0); } if (c && base?.parts) seats = players(bb);
      for (const s of carts.values()) { const g0 = s.g, g1 = c ? (s.g += (s.on - s.g) * 0.55, s.g) : g0 + (s.on - g0) * 0.55; if (!s.C || (g0 < 0.002 && !s.on)) continue; const o = tb * N, C = s.C[c], P = s.P[c]; for (let k = 0; k < N; k++) { x[k] += g1 * C[o + k]; d[k] += g1 * P[o + k]; } }
    }
    for (const x of X) for (let k = 0; k < N; k++) { all += x[k] * x[k]; x[k] *= tone[k]; }
    const spec = new Float32Array(N); let limit = 0; for (let k = 0; k < N; k++) spec[k] = mag[k] = Math.max(Math.abs(X[0][k]), Math.abs(X[1][k]));
    if (waves < N) { mag.sort(); limit = Math.max(mag[N - waves], 1e-9); }
    let total = 0; const zone = [0, 0, 0], top = [];
    for (let k = 0; k < N; k++) { const e = X[0][k] ** 2 + X[1][k] ** 2; total += e; if (spec[k] < limit) { X[0][k] = X[1][k] = 0; continue; } kept += e; zone[k < 14 ? 0 : k < 280 ? 1 : 2] += e; if (spec[k] > 1e-4 && (top.length < 6 || spec[k] > top[5].m)) { top.push({ m: spec[k], a: (X[0][k] + X[1][k]) / 2 * Math.sqrt(2 / N), f: (k + 0.5) * SR / (2 * N) }); top.sort((a, b) => b.m - a.m); top.length = Math.min(top.length, 6); } }
    const u = X.map((x) => { const y = Float64Array.from(x); DSP.cosines(y, 0); return y; }), dry = D.map((d) => Float64Array.from(d)), note = { b: bb, q: tb, seats, spec, limit, top, kept: total ? kept / total : 1, zone: zone.map((e) => Math.max(0, Math.min(1, (10 * Math.log10(e / N + 1e-9) + 44) / 36))) };
    at++; beatAt++;
    if (!held) { held = { u, dry, note }; return block(); }
    for (let c = 0; c < 2; c++) DSP.join(held.u[c], 0, u[c], 0);
    const from = bypassNow, to = bypassNow = bypass, p = (done * N) & MASK;
    for (let c = 0; c < 2; c++) for (let i = 0; i < N; i++) { const w = from + (to - from) * i / N; ring[c][p + i] = held.u[c][i] * (1 - w) + held.dry[c][i] * w; }
    notes[done & 63] = held.note; held = { u, dry, note }; done++;
  }
  const now = () => quiet ? Math.max(0, Math.floor((performance.now() - quiet) / 1000 * SR)) : playing ? Math.max(0, Math.floor((ctx.currentTime - t0 - (ctx.outputLatency || 0)) * SR)) : Math.max(0, done * N - 6 * N);
  function preview() { if (playing || quiet) return; const a = at, b = beatAt; held = null; for (let i = 0; i < 9; i++) block(); at = a; beatAt = b; held = null; }
  function feed() {
    /* a tape that is still recording cannot be read ahead: it plays a little behind, also in a hidden tab */
    const on = base?.live ? base : null, ahead = on ? 0.09 : document.hidden ? 2.4 : 0.16, many = on ? 1 : 2; if (on && t0 + done * N / SR < ctx.currentTime) t0 = ctx.currentTime + 0.02 - done * N / SR;
    while (t0 + done * N / SR < ctx.currentTime + ahead) {
      if (on && at + (held ? 1 : 2) > on.ready) break;
      const start = done, b = ctx.createBuffer(2, many * N, SR), s = ctx.createBufferSource();
      for (let i = 0; i < many; i++) { block(); const p = ((start + i) * N) & MASK; for (let c = 0; c < 2; c++) b.copyToChannel(ring[c].subarray(p, p + N), c, i * N); }
      s.buffer = b; s.connect(master); s.connect(clean); s.start(t0 + start * N / SR); live.push(s); s.onended = () => live.shift();
    }
  }
  function power() {
    if (ctx) return; ctx = new AudioContext({ sampleRate: SR }); if (navigator.audioSession) try { navigator.audioSession.type = "playback"; } catch { /* not everywhere */ }
    master = ctx.createGain(); limiter = ctx.createDynamicsCompressor(); limiter.threshold.value = -2; limiter.knee.value = 0; limiter.ratio.value = 20; limiter.attack.value = 0.002; limiter.release.value = 0.12; master.gain.value = 0; master.connect(limiter).connect(ctx.destination); clean = ctx.createGain(); clean.gain.value = 0; clean.connect(ctx.destination);
    const b = ctx.createBuffer(1, SR * 2, SR), x = b.getChannelData(0); for (let i = 0; i < x.length; i++) { const v = Math.sin(12.9898 * i) * 43758.5453; x[i] = 0.16 * (2 * (v - Math.floor(v)) - 1); }
    const s = ctx.createBufferSource(); s.buffer = b; s.loop = true; hiss = ctx.createGain(); hiss.gain.value = 0; s.connect(hiss).connect(ctx.destination); s.start();
  }
  /* a recording goes to the speakers untouched; only when something is added to it, or the band plays, a limiter guards the peaks */
  const level = () => { if (!master) return; const v = playing && !base?.mute ? volume * (1 - shift) : 0, pure = !!base?.parts && !mix?.kit && !mix?.own; master.gain.setTargetAtTime(pure ? 0 : v, ctx.currentTime, 0.02); clean.gain.setTargetAtTime(pure ? Math.min(1, v) : 0, ctx.currentTime, 0.02); };
  /* the ear: collects the sound of another tab in blocks, on the sound thread */
  const EAR = `registerProcessor("ear", class extends AudioWorkletProcessor { constructor() { super(); this.n = 0; this.fresh(); this.port.onmessage = () => { this.off = true; }; } fresh() { this.b = [new Float32Array(${N}), new Float32Array(${N})]; } process([[l, r = l]]) { if (l) { this.b[0].set(l, this.n); this.b[1].set(r, this.n); } if ((this.n += 128) >= ${N}) { this.port.postMessage(this.b, this.b.map((x) => x.buffer)); this.fresh(); this.n = 0; } return !this.off; } })`; let ears = null;
  const api = {
    SR, N, LEN, calc, bg, rest, carts, on: (k, f) => ((hear[k] = hear[k] || []).push(f), api), get playing() { return playing; }, get alive() { return playing || !!quiet; }, get pos() { const n = api.note; return n ? n.q * N + now() % N : 0; }, get waves() { return waves; }, get base() { return base; },
    get note() { return notes[Math.floor(now() / N) & 63]; }, get step() { const n = api.note; if (n && base?.grid) { const [i, u] = beatOf(api.time); return ((i - base.grid.one + 64) % 4) * 4 + Math.floor(Math.max(0, Math.min(0.999, u)) * 4); } return n ? Math.floor((n.q * N + now() % N) / BEAT * 4) % 16 : 0; },
    /* who plays: {on: six gains, kit: the band's drums or null, own: an equation or null} */
    setMix(m) { mix = m; level(); preview(); },
    get time() { const n = api.note; return n && base ? (n.b * N + now() % N) / SR : 0; }, get length() { return base ? base.P[0].length / SR : LEN / SR; }, wave: (i, c = 0) => ring[c][(now() + Math.round(i)) & MASK],
    /* before the first Play the radio runs without sound, so that you can see it work */
    idle(v) { if (playing || !!quiet === !!v) return; const n = api.note; if (n) { at = n.b; beatAt = n.q; } held = null; if (v) { done = 0; quiet = performance.now(); api.tick(); } else { quiet = 0; preview(); } },
    tick() { if (!quiet) return; const t = (performance.now() - quiet) / 1000, late = t - done * N / SR; if (late > 0.4) quiet += late * 1000; while (done * N / SR < (performance.now() - quiet) / 1000 + 0.1) block(); },
    /* browsers keep sound off until the first press on the page; after it, strings sound also without music */
    async wake() { power(); if (ctx.state !== "running") await ctx.resume(); },
    /* one plucked string */
    pluck(f, loud = 0.16) { if (!ctx || ctx.state !== "running") return; const t = ctx.currentTime, e = ctx.createGain(); e.gain.setValueAtTime(0, t); e.gain.linearRampToValueAtTime(loud * volume, t + 0.004); e.gain.exponentialRampToValueAtTime(1e-4, t + 1.5); e.connect(limiter); [1, 0.45, 0.22, 0.1].forEach((a, i) => { const o = ctx.createOscillator(), v = ctx.createGain(); o.frequency.value = f * (i + 1); v.gain.value = a; o.connect(v).connect(e); o.start(t); o.stop(t + 1.6); }); },
    async play() { power(); await ctx.resume(); if (playing) return; if (quiet) { const n = api.note; if (n) { at = n.b; beatAt = n.q; } quiet = 0; } done = 0; held = null; t0 = Math.ceil((ctx.currentTime + 0.06) * SR) / SR; playing = true; feed(); timer = setInterval(feed, 40); level(); tell("play", true); },
    stop() { if (quiet) return api.idle(false); if (!playing) return; const n = api.note; if (n) { at = n.b; beatAt = n.q; } playing = false; clearInterval(timer); const g = live; live = []; for (const v of [master, clean]) v.gain.setTargetAtTime(0, ctx.currentTime, 0.015); setTimeout(() => { for (const s of g) { s.onended = null; try { s.stop(); } catch { /* over */ } } if (!playing) preview(); }, 90); tell("play", false); },
    toggle: () => playing ? api.stop() : api.play(), seek(s) { const b = Math.floor(Math.max(0, Math.min(s, api.length - 0.2)) * SR / N); if (base) at = b; else at = beatAt = b; preview(); },
    setWaves(k) { waves = Math.max(1, Math.min(N, Math.round(k))); preview(); tell("waves", waves); }, setVolume(v) { volume = v; level(); }, setBypass(v) { bypass = v ? 1 : 0; preview(); },
    setTone(f) { for (let k = 0; k < N; k++) tone[k] = 10 ** (f((k + 0.5) * SR / (2 * N)) / 20); preview(); },
    setBase(s) { const was = quiet; if (was) api.idle(false); base = s; mix = null; turn.fill(1); at = 0; preview(); if (was) api.idle(true); level(); tell("base", s); },
    /* a new tape that fills with the sound of `track`; "heard" is told for each block, and `end` lets go of the other tab */
    async record(track, seconds) {
      await api.wake(); ears ||= ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([EAR], { type: "text/javascript" }))); await ears;
      const t = DSP.blank(seconds), src = ctx.createMediaStreamSource(new MediaStream([track])), ear = new AudioWorkletNode(ctx, "ear", { channelCount: 2, channelCountMode: "explicit" }); src.connect(ear).connect(ctx.destination);
      ear.port.onmessage = ({ data }) => { if (DSP.grow(t, ...data)) { if (playing && base === t) feed(); tell("heard", t); } }; t.end = () => { ear.port.onmessage = null; ear.port.postMessage(0); src.disconnect(); ear.disconnect(); track.stop(); }; return t;
    }, addCart(id, on) { carts.set(id, { on: on ? 1 : 0, g: on ? 1 : 0, C: null, P: null }); }, plug(id, v) { carts.get(id).on = v ? 1 : 0; preview(); }, fill(id, s) { Object.assign(carts.get(id), { C: s.C, P: s.P }); preview(); },
    /* between two stations: more hiss, less music */
    detune(v) { shift = v; power(); level(); hiss.gain.setTargetAtTime(playing ? v * volume : 0, ctx.currentTime, 0.03); },
    /* a song, a video, an .m2m file or a text of equations, also inside a .zip */
    async read(file) {
      power(); const small = matchMedia("(pointer: coarse)").matches, limit = SR * (small ? 90 : 240), size = file.size; if (small && size > 160e6) throw new Error("That file is too big for a phone. Up to 160 MB works."); let name = file.name, bytes = new Uint8Array(await file.arrayBuffer());
      if (bytes[0] === 80 && bytes[1] === 75 && bytes[2] === 3) ({ name, bytes } = await PEN.unzip(bytes)); const ext = (/\.(\w+)$/.exec(name) || [])[1]?.toLowerCase(), plain = name.replace(/\.[^.]+$/, "").slice(0, 60);
      if (bytes[0] === 77 && bytes[1] === 50 && bytes[2] === 77) { const s = await calc("m2m", bytes, limit); return { ...s, name: s.name || plain, size }; }
      if (ext === "txt" || file.type === "text/plain") { const s = await calc("sheet", new TextDecoder().decode(bytes), limit); return { ...s, name: s.name || plain, size }; }
      const film = /^video\//.test(file.type) || (!/^audio\//.test(file.type) && /^(mp4|m4v|mov|webm|mkv)$/.test(ext || "")); let d; try { d = await ctx.decodeAudioData(bytes.buffer); } catch { throw new Error(film ? "No sound could be read from this video. MP4 and WebM videos with sound work." : "This browser cannot read that file. Try MP3, WAV, FLAC, M4A or MP4."); }
      const n = Math.min(d.length, limit), c = [0, 1].map((i) => d.getChannelData(Math.min(i, d.numberOfChannels - 1)));
      return { ...(await calc("sound", c[0].slice(0, n), c[1].slice(0, n))), name: plain, full: d, cut: d.length > limit, size, film: film ? URL.createObjectURL(file) : null };
    },
  };
  document.addEventListener("visibilitychange", () => playing && feed());
  return api;
})();
