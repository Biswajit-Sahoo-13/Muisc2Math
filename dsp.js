/* The heavy maths, off the main thread where possible: making sounds from
   equations, and turning any sound into cosine strengths. Loaded both as a
   script and as a worker. */
if (typeof document === "undefined" && typeof importScripts === "function") importScripts("core.js", "pen.js", "band.js");
const DSP = (() => {
  const SR = 44100, N = 2048, H = N / 2, BEAT = 22080, BEATS = 32, LEN = BEAT * BEATS, SIX = BEAT / 4, TAU = 2 * Math.PI;
  const hz = (m) => 440 * 2 ** ((m - 69) / 12), noise = (i) => { const v = Math.sin(12.9898 * i) * 43758.5453; return 2 * (v - Math.floor(v)) - 1; };

  /* ---- a block of 2048 samples <-> 2048 cosine strengths (DCT-IV) ---- */
  const tc = new Float64Array(H), ts = new Float64Array(H), fc = new Float64Array(H / 2), fs = new Float64Array(H / 2), rev = new Uint16Array(H), re = new Float64Array(H), im = new Float64Array(H), wc = new Float64Array(H), ws = new Float64Array(H);
  for (let i = 0; i < H; i++) { const a = -Math.PI * (4 * i + 0.5) / (4 * N), w = (j) => Math.sin(Math.PI / 2 * Math.sin(Math.PI / 2 * (j + 0.5) / N) ** 2); tc[i] = Math.cos(a); ts[i] = Math.sin(a); wc[i] = w(H + i); ws[i] = w(H - 1 - i); let r = 0; for (let b = 0; b < 10; b++) r |= ((i >> b) & 1) << (9 - b); rev[i] = r; }
  for (let i = 0; i < H / 2; i++) { fc[i] = Math.cos(-TAU * i / H); fs[i] = Math.sin(-TAU * i / H); }
  const G = Math.sqrt(2 / N);
  function cosines(x, o) {
    for (let i = 0; i < H; i++) { const a = x[o + 2 * i], b = x[o + N - 1 - 2 * i], j = rev[i]; re[j] = a * tc[i] - b * ts[i]; im[j] = a * ts[i] + b * tc[i]; }
    for (let s = 2; s <= H; s <<= 1) { const m = s >> 1, st = H / s; for (let i = 0; i < H; i += s) for (let j = 0, w = 0; j < m; j++, w += st) { const p = i + j, q = p + m, a = re[q] * fc[w] - im[q] * fs[w], b = re[q] * fs[w] + im[q] * fc[w]; re[q] = re[p] - a; im[q] = im[p] - b; re[p] += a; im[p] += b; } }
    for (let i = 0; i < H; i++) { x[o + 2 * i] = G * (re[i] * tc[i] - im[i] * ts[i]); x[o + N - 1 - 2 * i] = -G * (re[i] * ts[i] + im[i] * tc[i]); }
  }
  /* The border between two neighbouring blocks, a before b. */
  function join(a, ao, b, bo) { for (let m = 0; m < H; m++) { const p = ao + N - 1 - m, x = a[p], y = b[bo + m]; a[p] = wc[m] * x + ws[m] * y; b[bo + m] = wc[m] * y - ws[m] * x; } }
  const fold = (x, e, b) => { for (let m = 0; m < H; m++) { const p = e + N - 1 - m, a = x[p], d = x[b + m]; x[p] = wc[m] * a - ws[m] * d; x[b + m] = ws[m] * a + wc[m] * d; } };
  function strengths(pcm) {
    const x = Float32Array.from(pcm), n = x.length;
    for (let b = 0; b < n; b += N) fold(x, (b - N + n) % n, b);
    for (let b = 0; b < n; b += N) cosines(x, b);
    return x;
  }
  /* a tape that is still being recorded, one block of 2048 samples at a time. A block's waves are known when the next one is in: `ready` counts those */
  const blank = (seconds) => { const n = Math.ceil(seconds * SR / N) * N, two = () => [new Float32Array(n), new Float32Array(n)]; return { P: two(), C: two(), got: 0, ready: 0, live: true }; };
  function grow(t, ...sides) {
    const o = t.got * N; if (o >= t.P[0].length) return false;
    sides.forEach((v, c) => { const x = t.C[c]; t.P[c].set(v, o); x.set(v, o); if (o) { fold(x, o - N, o); cosines(x, o - N); } else for (let m = 0; m < H; m++) x[m] *= wc[m]; }); t.ready = t.got++; return true;
  }
  const pack = (l, r) => ({ P: [l, r], C: [strengths(l), strengths(r)] }), song = (l, r) => { const s = pack(l, r); return { ...s, parts: BAND.parts(s.C), grid: BAND.beats(l, r) }; };
  /* one block out of a sound that is made while it plays: `y` holds the block with half a block on either side */
  function strengthsAt(y, x) { for (let m = 0; m < H; m++) { x[m] = ws[m] * y[H - 1 - m] + wc[m] * y[H + m]; x[N - 1 - m] = wc[m] * y[H + N - 1 - m] - ws[m] * y[H + N + m]; } cosines(x, 0); return x; }

  /* ---- the tune, one sound at a time; `pat` is sixteen steps ---- */
  const CHORDS = [[53, 57, 60, 64, 67], [55, 59, 62, 64, 69], [52, 59, 62, 67, 71], [57, 60, 64, 67, 71], [53, 57, 60, 64, 67], [55, 59, 62, 67, 69], [48, 55, 59, 64, 67], [48, 55, 62, 64, 67]];
  const HOOK = [[76, 72, 69, 72, 76, 79], [74, 71, 74, 79, 76, 74], [71, 74, 76, 79, 76, 74], [72, 76, 81, 79, 76, 72], [76, 72, 69, 72, 76, 81], [79, 74, 71, 74, 79, 83], [84, 79, 76, 79, 84, 88], [86, 84, 79, 76, 74, 71]], AT = [0, 3, 6, 8, 11, 14], LOUD = 0.66;
  function stem(id, pat) {
    const o = [new Float32Array(LEN), new Float32Array(LEN)];
    const put = (at, sec, f, l = 1, r = 1) => { for (let i = 0, n = Math.floor(sec * SR), a = Math.floor(at); i < n; i++) { const v = LOUD * f(i / SR, i) * Math.min(1, (n - i) / 200), p = (a + i) % LEN; o[0][p] += v * l; o[1][p] += v * r; } };
    const steps = (f) => { for (let s = 0; s < BEATS * 4; s++) if (pat[s % 16]) f(s * SIX, s % 16); };
    if (id === "kick") steps((at) => put(at, 0.42, (u) => 0.72 * Math.sin(TAU * (48 * u + 5.2 * (1 - Math.exp(-28 * u)))) * Math.exp(-7 * u)));
    if (id === "clap") steps((at) => put(at, 0.22, (u, i) => 0.42 * noise(i + 7) * Math.exp(-20 * u) * (u < 0.024 ? 0.45 + 0.55 * Math.abs(Math.cos(TAU * 42 * u)) : 1), 0.95, 1));
    if (id === "hats") steps((at, s) => { const open = s % 4 === 2; put(at, open ? 0.14 : 0.08, (u, i) => (open ? 0.3 : 0.17) * (noise(i + 31 * s) - noise(i + 31 * s - 1)) * Math.exp((open ? -28 : -60) * u), s % 2 ? 0.7 : 1, s % 2 ? 1 : 0.7); });
    CHORDS.forEach((c, bar) => {
      if (id === "bass") { const root = hz(c[0] - (c[0] > 55 ? 24 : 12)); for (const [s, d] of [[2, 1], [3, 0.7], [6, 1], [10, 1], [11, 0.7], [14, 1]]) { const f = root * (s === 11 ? 2 : 1); put((bar * 16 + s) * SIX, 0.24, (u) => 0.4 * d * Math.min(1, u * 500) * (Math.sin(TAU * f * u) + 0.5 * Math.sin(2 * TAU * f * u) + 0.25 * Math.sin(3 * TAU * f * u)) * Math.exp(-4 * u)); } }
      if (id === "melody") HOOK[bar].forEach((m, j) => { const f = hz(m), at = (bar * 16 + AT[j]) * SIX; for (const [d, g, l, r] of [[0, 1, 1, 0.75], [3, 0.38, 0.2, 1], [6, 0.18, 1, 0.2]]) put(at + d * SIX, 0.6, (u) => 0.28 * g * Math.min(1, u * 400) * Math.sin(TAU * f * u + 2.2 * Math.exp(-9 * u) * Math.sin(2 * TAU * f * u)) * Math.exp(-5 * u), l, r); });
      if (id === "chords") {
        const n = Math.floor(4 * BEAT + 0.02 * SR), a = Math.floor(bar * 16 * SIX);
        const duck = Float32Array.from({ length: n }, (_, i) => LOUD * 0.065 * Math.min(1, i / SR * 60, (n - i) / 400) * Math.min(1, 0.12 + (1.5 * ((i / BEAT) % 1)) ** 1.6));
        c.forEach((m, j) => { for (const [l, r, d] of [[1, 0.2, 1.0025], [0.2, 1, 0.9975]]) for (let h = 1; h < 7; h++) { const w = TAU * h * hz(m + 12) * d / SR, q = 2 * Math.cos(w), g = 1 / h ** 1.7; let y1 = Math.sin(j), y2 = Math.sin(j - w); for (let i = 0; i < n; i++) { const p = (a + i) % LEN, v = g * y1 * duck[i]; o[0][p] += l * v; o[1][p] += r * v; const y = q * y1 - y2; y2 = y1; y1 = y; } } });
      }
    });
    return pack(...o);
  }
  /* single hits, for drums that follow a song */
  const shots = () => { const one = (id, step) => { const pat = Array(16).fill(0); pat[step] = 1; return stem(id, pat).P[0].slice(step * SIX, step * SIX + Math.floor(0.42 * SR)); }; return { P: [one("kick", 0), one("clap", 0), one("hats", 0), one("hats", 2)], C: [] }; };
  /* ---- any equation: t seconds, u 0 to 1 in every beat, s the beat's number ---- */
  function equation(src, peak = 0.5) {
    const f = CORE.compile(src), x = new Float32Array(LEN), beat = BEAT / SR; let top = 0;
    for (let i = 0; i < LEN; i++) { const s = Math.floor(i / BEAT), v = f(i / SR, i / BEAT - s, s, 440, 1, TAU * 440 * i / SR, noise(i), beat, i / BEAT); if (!Number.isFinite(v)) throw new Error("This equation has no value at some moment (a division by zero, or too large a number)."); x[i] = v; }
    let mean = 0; for (const v of x) mean += v; mean /= LEN; for (let i = 0; i < LEN; i++) top = Math.max(top, Math.abs(x[i] -= mean));
    if (top < 1e-6) throw new Error("This equation is silent: it never moves.");
    for (let i = 0; i < LEN; i++) x[i] *= peak / top * Math.min(1, i / 300, (LEN - i) / 300);
    return { ...pack(x, Float32Array.from(x)), mean, gain: peak / top };
  }
  /* ---- a recording, or a file of equations ---- */
  function sound(l, r) {
    const n = Math.max(N * 2, Math.ceil(l.length / N) * N), out = [l, r].map((c) => { const x = new Float32Array(n); x.set(c); for (let i = 0; i < 1500 && i < l.length; i++) { x[i] *= i / 1500; x[l.length - 1 - i] *= i / 1500; } return x; });
    return song(...out);
  }
  /* ---- the pen: see pen.js ---- */
  let say = null; const whole = (s) => s.L.length % N ? sound(s.L, s.R) : song(s.L, s.R);
  const sheet = (text, limit) => { const s = PEN.sheet(text, limit, say); return { ...whole(s), text: PEN.inside(text), name: s.name, count: s.count, waves: s.waves }; }, strike = (l, r, name, per) => { const s = PEN.strike(l, r, name, per, say); return { ...whole(s), text: s.text, name, count: s.lines }; }, lines = (l, r, name, per) => PEN.lines(l, r, name, per, null, say), moments = (l, r, name) => PEN.moments(l, r, name, undefined, say);
  /* reads a finished file back and compares it with the song, sample by sample */
  async function check(bytes, l, r) { const a = CORE.work(await CORE.unpack(bytes)); let xy = 0, xx = 1e-20, yy = 1e-20; for (let i = 0; i < l.length; i++) { const p = a.L[i] || 0, q = a.R[i] || 0; xy += l[i] * p + r[i] * q; xx += l[i] * l[i] + r[i] * r[i]; yy += p * p + q * q; } return { match: 100 * xy * xy / (xx * yy) }; }
  const write = (l, r, meta, gdb) => ({ bytes: PEN.waves(l, r, meta, gdb, say) }), seal = async (text) => ({ bytes: await PEN.seal(PEN.inside(text)) });
  /* the text as a program for Dollchan. A link takes about eight seconds of a full song: a longer one opens slowly, and over a million characters not in every browser. `code` is all of it */
  const program = (text) => PEN.program(text); async function dollchan(text, from) { const all = PEN.program(text); for (let room = 1.2e6; ;) { const p = all.code.length < room ? all : PEN.program(text, from, room), url = await PEN.link(p.code); if (url.length < 1.04e6) return { url, start: p.start, secs: p.secs, all: p.all, code: all.code }; room = Math.min(room, p.code.length) * 0.97e6 / url.length; } }
  async function m2m(bytes, limit) { if (bytes[3] === 84) return sheet(await PEN.unseal(bytes), limit); const s = await CORE.unpack(bytes), a = CORE.work(s), n = Math.min(a.L.length, limit); return { ...sound(a.L.slice(0, n), a.R.slice(0, n)), name: s.name || "Equation file", holds: a.info?.waves || 0 }; }
  return { SR, N, LEN, BEAT, cosines, join, blank, grow, strengthsAt, noise, stem, shots, equation, sound, m2m, sheet, strike, lines, moments, write, check, seal, program, dollchan, tell: (f) => { say = f; } };
})();
if (typeof document === "undefined" && typeof postMessage === "function") onmessage = async ({ data: { id, op, args } }) => { DSP.tell((part) => postMessage({ id, part })); try { const out = await DSP[op](...args); postMessage({ id, out }, out.bytes ? [out.bytes.buffer] : !out.P ? [] : [...new Set([...out.P, ...out.C, ...(out.parts ? [out.parts.hit, out.parts.mid] : [])].map((x) => x.buffer))]); } catch (e) { postMessage({ id, error: e.message }); } };
