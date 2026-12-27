/* Generated from site/beat.html by tools/build_site.py. Do not edit. */
const CORE = (() => {
/* CORE: the receiver. Reads .m2m bytes and evaluates the equations.
   Mirrors src/m2m_codec.py, src/m2m_file.py, src/beat_equation.py and
   src/math_track_engine.py; tests/test_beat_player_parity.py compares them
   sample by sample. */
"use strict";
const EDGES = [170, 240, 340, 480, 680, 960, 1360, 1920, 2720, 3840, 5430, 7680, 10860, 15360];
const LEVEL_DB = 3, SHARE_DB = 3, REF_DB = -90, RAMP_S = 0.0015, BASS_SUB = 3, BASS_PHASE = 16;
const BASS_DIV = 96, CEILING = 0.995, WIDTH_UNIT = 0.125, NOISE_LEN = 1 << 17, FAR = 99;

/* ---- bit coder ---- */
const SQUASH = [1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047, 2549, 2994, 3348, 3607, 3785, 3901, 3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094];
function squash(d) {
  if (d > 2047) return 4095;
  if (d < -2047) return 0;
  const w = d & 127, i = (d >> 7) + 16;
  return (SQUASH[i] * (128 - w) + SQUASH[i + 1] * w + 64) >> 7;
}
const STRETCH = (() => {
  const t = new Int32Array(4096); let pi = 0;
  for (let x = -2047; x < 2048; x++) { const v = squash(x); for (let i = pi; i <= v; i++) t[i] = x; pi = v + 1; }
  for (let i = pi; i < 4096; i++) t[i] = 2047;
  return t;
})();
const LIMIT = 60, LEARN = 10;
const RATE = Array.from({ length: LIMIT + 1 }, (_, n) => Math.floor(131072 / (2 * n + 3)));

class Decoder {
  constructor(data) {
    this.slots = new Map(); this.weights = new Map();
    this.data = data; this.pos = 0; this.lo = 0; this.hi = 0xFFFFFFFF; this.x = 0;
    for (let i = 0; i < 4; i++) this.x = this.x * 256 + this.byte();
  }
  byte() { const b = this.pos < this.data.length ? this.data[this.pos] : 0; this.pos++; return b; }
  bit(kind, contexts) {
    const cells = [], inputs = [];
    for (const c of contexts) {
      let cell = this.slots.get(c);
      if (!cell) this.slots.set(c, cell = [32768, 0]);
      cells.push(cell);
      const st = STRETCH[cell[0] >> 4];
      inputs.push(st, Math.floor(st * Math.min(cell[1], 12) / 12));
    }
    const key = kind + "/" + inputs.length;
    let w = this.weights.get(key);
    if (!w) this.weights.set(key, w = new Array(inputs.length).fill(Math.floor(393216 / (10 * contexts.length))));
    let dot = 0;
    for (let i = 0; i < w.length; i++) dot += w[i] * inputs[i];
    const p0 = squash(Math.floor(dot / 65536)), p = Math.min(Math.max(p0, 1), 4094);
    const mid = this.lo + Math.floor((this.hi - this.lo) / 4096) * p;
    const bit = this.x <= mid ? 1 : 0;
    if (bit) this.hi = mid; else this.lo = mid + 1;
    const err = ((bit << 12) - p0) * LEARN;
    for (let i = 0; i < w.length; i++) w[i] += (inputs[i] * err + 0x2000) >> 14;
    for (const cell of cells) {
      cell[0] += Math.floor(((bit ? 65535 : 0) - cell[0]) * RATE[cell[1]] / 65536);
      if (cell[1] < LIMIT) cell[1]++;
    }
    while (((this.lo ^ this.hi) & 0xFF000000) === 0) {
      this.lo = (this.lo << 8) >>> 0;
      this.hi = ((this.hi << 8) | 255) >>> 0;
      this.x = ((this.x << 8) | this.byte()) >>> 0;
    }
    return bit;
  }
}
function codeInt(coder, kind, contexts) {
  const tails = contexts.map((c) => c.length ? "," + c.join(",") : "");
  const ask = (node) => coder.bit(kind, tails.map((c, i) => kind + "," + i + "," + node + c));
  if (ask(0)) return 0;
  const neg = ask(1);
  for (let k = 1; k < 7; k++) if (ask(1 + 2 * k + neg)) return neg ? -k : k;
  let width = 0;
  while (!ask(20 + width)) if (++width > 20) throw new Error("This file is damaged.");
  let got = 0;
  for (let k = width - 1; k >= 0; k--) got = got * 2 + coder.bit(kind, [kind + ",99," + width + "," + k]);
  const mag = 7 + (2 ** width - 1) + got;
  return neg ? -mag : mag;
}
const clip = (v, m = 14) => Math.max(-m, Math.min(m, v));

function decodeBass(coder, kind, spb, count) {
  const rows = [], pBeat = BASS_SUB * spb, pBar = pBeat * 4;
  let ref = -28;
  for (let j = 0; j < count; j++) {
    const prev = j ? rows[j - 1] : [0, 0, 0, -28, -28];
    const [b1, b4, b8] = [pBeat, pBar, 2 * pBar].map((p) => j >= p ? rows[j - p] : null);
    const [r1, r4, r8] = [b1, b4, b8].map((q) => q ? clip(q[0] - prev[1], 20) : FAR);
    const quiet = prev[1] === 0 ? "True" : "False";
    const level = prev[1] + codeInt(coder, kind, [[quiet], [r4], [r1, r4], [r4, r8], [j % pBeat, r1, quiet], [clip(prev[0] - prev[1]), j % BASS_SUB, quiet]]);
    const row = [level, 0, 0, ref, ref];
    if (level > 0) {
      const [q1, q4] = [b1, b4].map((q) => q ? clip(q[1] - q[0], 20) : FAR), jump = clip(level - prev[1], 6);
      row[1] = level + codeInt(coder, kind + 1, [[], [q4], [q1, q4], [jump], [j % pBeat, q1], [clip(prev[1] - prev[0]), jump]]);
      const [g1, g4] = [b1, b4].map((q) => q ? clip(q[3] - ref, 90) : FAR);
      row[3] = ref + codeInt(coder, kind + 2, [[], [g4], [g1, g4], [jump], [j % pBeat, g1]]);
      const [h1, h4] = [b1, b4].map((q) => q ? clip(q[4] - q[3], 90) : FAR), dk = clip(row[3] - ref, 9);
      row[4] = row[3] + codeInt(coder, kind + 3, [[], [h4], [h1, h4], [dk, jump], [clip(prev[4] - prev[3], 9), dk]]);
      const [d1, d4] = [b1, b4].map((q) => q ? q[2] : FAR);
      row[2] = codeInt(coder, kind + 4, [[], [jump], [d4, jump], [d1, d4], [dk]]);
      ref = row[4];
    }
    rows.push(row);
  }
  return rows;
}

function decodeTables(coder, r, nSteps, nBands) {
  const spb = r.spb, fine = r.div / 12, bar = 4 * spb;
  const bass = decodeBass(coder, 1, spb, nSteps * BASS_SUB), kick = decodeBass(coder, 11, spb, nSteps * BASS_SUB);
  const lev = [], end = [], zeros = new Array(nBands).fill(0);
  for (let s = 0; s < nSteps; s++) {
    const before = s ? end[s - 1] : zeros, L = [], E = [];
    lev.push(L); end.push(E);
    let up = 0;
    for (let b = 0; b < nBands; b++) {
      const ref = before[b];
      const [v1, v4, v8] = [spb, bar, 2 * bar].map((k) => s >= k ? clip(lev[s - k][b] - ref, 18) : FAR);
      const level = ref + codeInt(coder, 6, [[b], [v4], [v4, v8], [v1, v4], [up, v4], [up, b], [s % bar, v1]]);
      L.push(level);
      up = clip(level - ref, 8);
      let fall = 0;
      if (level > 0) {
        const [e1, e4] = [spb, bar].map((k) => s >= k ? clip(end[s - k][b] - lev[s - k][b], 18) : FAR);
        const near = b ? clip(E[b - 1] - L[b - 1], 9) : FAR;
        fall = codeInt(coder, 7, [[b], [e4], [e1, e4], [near, up], [near, e4], [up, b]]);
      }
      E.push(level + fall);
    }
  }
  const lo = Math.ceil(12 * Math.log2(r.edges[0] / 440)) - 1, hi = Math.floor(12 * Math.log2(r.edges[nBands] / 440)) + 1;
  const tones = [], maps = [], nothing = new Map();
  for (let s = 0; s < nSteps; s++) {
    const p1 = s ? maps[s - 1] : nothing, p4 = s >= bar ? maps[s - bar] : nothing, p2 = s >= spb ? maps[s - spb] : nothing;
    const now = new Map();
    for (let k = lo; k <= hi; k++) {
      const was = p1.has(k) ? 1 : 0, barAgo = p4.has(k) ? 1 : 0, beatAgo = p2.has(k) ? 1 : 0;
      const side = (now.has(k - 1) ? 2 : 0) + (p1.has(k + 1) ? 1 : 0), chord = (now.has(k - 12) ? 2 : 0) + (now.has(k - 19) ? 1 : 0);
      const state = was * 4 + barAgo * 2 + beatAgo;
      if (!coder.bit(8, ["80," + k, "81," + state + "," + side, "82," + state + "," + Math.min(now.size, 9), "83," + was + "," + k, "84," + barAgo + "," + was + "," + chord, "85," + state + "," + (was ? p1.get(k)[1] : 15)])) continue;
      let f = 0;
      if (fine > 1) {
        const hint = was ? p1.get(k)[0] : barAgo ? p4.get(k)[0] : 9;
        const top = coder.bit(9, ["90," + hint, "91," + k + "," + hint]);
        f = top * 2 + coder.bit(9, ["92," + hint + "," + top, "93," + k + "," + hint + "," + top]);
      }
      const qRef = was ? p1.get(k)[1] : barAgo ? p4.get(k)[1] : 4;
      const q = qRef + codeInt(coder, 10, [[state], [qRef, was], [Math.floor(k / 6), state], [barAgo ? p4.get(k)[1] - qRef : FAR]]);
      now.set(k, [f, q]);
    }
    maps.push(now);
    tones.push([...now].map(([k, [f, q]]) => [k * fine + f, q]));
  }
  return { bass, kick, lev, end, tones };
}

/* ---- container ---- */
const CRC = Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? (n >>> 1) ^ 0xEDB88320 : n >>> 1; return n >>> 0; });
function crc32(d) { let c = 0xFFFFFFFF; for (const b of d) c = CRC[(c ^ b) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; }
async function unpack(bytes) {
  if (bytes.length < 9 || String.fromCharCode(bytes[0], bytes[1], bytes[2]) !== "M2M") throw new Error("That is not an .m2m file.");
  const kind = String.fromCharCode(bytes[3]), v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), p = bytes.subarray(8);
  if (crc32(p) !== v.getUint32(4, true)) throw new Error("This .m2m file is damaged.");
  if (kind === "P") {
    const s = new Blob([p]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
    return JSON.parse(await new Response(s).text());
  }
  if (kind === "W") return unpackWave(p);
  if (kind === "T") throw new Error("This .m2m file is a song as text. Open it on the website, or turn it into sound with: python main.py unpack");
  if (kind !== "B") throw new Error("This .m2m file holds a studio model. Turn it into sound with: python main.py unpack");
  const d = new DataView(p.buffer, p.byteOffset, p.byteLength);
  if (d.getUint8(0) !== 1) throw new Error("This file was made by a newer version.");
  const bands = d.getUint8(19), steps = d.getUint16(17, true);
  const r = { format: "m2m-beat", sr: d.getInt32(1, true), n: d.getInt32(5, true), bpm: d.getInt32(9, true) / 1e4, spb: d.getUint8(13), div: d.getUint8(14), tune: d.getInt16(15, true) / 10, edges: EDGES.slice(0, bands + 1), wide: [] };
  let k = 20;
  for (let i = 0; i < bands; i++) r.wide.push(i % 2 ? p[k + (i >> 1)] >> 4 : p[k + (i >> 1)] & 15);
  k += (bands + 1) >> 1;
  r.t0 = d.getInt32(k, true) / 1e5;
  const moves = d.getUint16(k + 4, true); k += 6; r.shift = [];
  for (let i = 0; i < moves; i++, k += 3) r.shift.push([d.getUint16(k, true), d.getInt8(k + 2)]);
  const len = p[k++];
  r.name = new TextDecoder().decode(p.subarray(k, k + len));
  return Object.assign(r, decodeTables(new Decoder(p.subarray(k + len)), r, steps, bands));
}

/* ---- beat equations ---- */
/* Start of every step; "shift" moves the grid where the beat itself moves. */
function stepLines(r, count) {
  const t = Array.from({ length: count + 1 }, (_, s) => r.t0 + s * (60 / (r.bpm * r.spb)));
  for (const [step, ms] of r.shift) for (let s = step; s <= count; s++) t[s] += ms / 1000;
  return t;
}
function partLines(t, parts) {
  const out = [];
  for (let s = 0; s + 1 < t.length; s++) for (let k = 0; k < parts; k++) out.push(t[s] + (t[s + 1] - t[s]) * (k / parts));
  out.push(t[t.length - 1]);
  return out;
}
const levelAmp = (i) => i <= 0 ? 0 : 10 ** ((REF_DB + LEVEL_DB * (i - 1)) / 20);
const bassHz = (k) => 55 * 2 ** (k / BASS_DIV);
const toneHz = (i, r) => 440 * 2 ** (i / r.div + r.tune / 1200);
const frac = (v) => v - Math.floor(v);
const tonePhase = (i) => 2 * Math.PI * frac(i * 0.6180339887498949);
function bandOf(f, edges) { let b = 0; while (b + 1 < edges.length && edges[b + 1] <= f) b++; return Math.min(b, edges.length - 2); }

function bandNoise(band, lo, hi, sr) {
  const white = new Float64Array(NOISE_LEN), out = new Float64Array(NOISE_LEN);
  let a = 1000 + band;
  for (let i = 0; i < NOISE_LEN; i++) {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t = (t + Math.imul(t ^ (t >>> 7), t | 61)) ^ t;
    white[i] = 2 * (((t ^ (t >>> 14)) >>> 0) / 4294967296) - 1;
  }
  const secs = [];                                     // b0 b1 b2 a1 a2, then two states
  for (const [fc, high] of [[lo, true], [hi, false]]) {
    const k = Math.tan(Math.PI * Math.min(fc, 0.49 * sr) / sr);
    for (const q of [0.541196100146197, 1.3065629648763766]) {
      const d = 1 + k / q + k * k, b = high ? [1 / d, -2 / d, 1 / d] : [k * k / d, 2 * k * k / d, k * k / d];
      secs.push([...b, 2 * (k * k - 1) / d, (1 - k / q + k * k) / d, 0, 0]);
    }
  }
  /* Twice over the same loop: the second pass starts in the state the loop
     ends in, so the join is silent. */
  for (let pass = 0; pass < 2; pass++) for (let i = 0; i < NOISE_LEN; i++) {
    let v = white[i];
    for (const s of secs) { const y = s[0] * v + s[5]; s[5] = s[1] * v - s[3] * y + s[6]; s[6] = s[2] * v - s[4] * y; v = y; }
    out[i] = v;
  }
  let sum = 0;
  for (const v of out) sum += v * v;
  const g = 1 / Math.sqrt(sum / NOISE_LEN);
  return out.map((v) => v * g);
}

function bassSegments(r, voice) {
  let phase = 0;
  const at = partLines(stepLines(r, r[voice].length / BASS_SUB), BASS_SUB);
  return r[voice].map(([lev, end, dph, k0, k1], j) => {
    const a = at[j], b = at[j + 1], f0 = bassHz(k0), f1 = bassHz(k1);
    phase = frac(phase + dph / BASS_PHASE);
    const g = { a, b, amp: levelAmp(lev) * Math.SQRT2, drop: (lev - end) * LEVEL_DB, phase, f0, f1 };
    phase = frac(phase + 0.5 * (f0 + f1) * (b - a));
    return g;
  });
}
const span = (a, b, sr, n) => [Math.max(0, Math.ceil((a - RAMP_S) * sr)), Math.min(n, Math.floor((b + RAMP_S) * sr) + 1)];
const ramp = (t, a, b) => Math.min(Math.min(Math.max((t - a) / (2 * RAMP_S) + 0.5, 0), 1), Math.min(Math.max((b - t) / (2 * RAMP_S) + 0.5, 0), 1));

function renderBass(r, out) {
  for (const voice of ["bass", "kick"]) for (const g of bassSegments(r, voice)) {
    if (g.amp <= 0) continue;
    const [i0, i1] = span(g.a, g.b, r.sr, r.n), len = g.b - g.a, bend = 0.5 * (g.f1 - g.f0) / len, k = -g.drop / 20;
    for (let i = i0; i < i1; i++) {
      const t = i / r.sr, d = t - g.a;
      out[i] += ramp(t, g.a, g.b) * g.amp * 10 ** (k * d / len) * Math.sin(2 * Math.PI * (g.phase + g.f0 * d + bend * d * d));
    }
  }
}
function renderBeat(r, layers = ["bass", "tones", "hiss"], progress) {
  const { sr, n } = r, mid = new Float64Array(n), nb = r.edges.length - 1, wide = r.wide.map((w) => WIDTH_UNIT * w);
  const side = wide.some((w) => w > 0) ? new Float64Array(n) : null;
  if (layers.includes("bass")) renderBass(r, mid);
  const hiss = layers.includes("hiss"), noise = [];
  if (hiss) for (let b = 0; b < nb; b++) noise.push(bandNoise(b, r.edges[b], r.edges[b + 1], sr));
  const T = stepLines(r, r.lev.length), longest = Math.max(...r.lev.map((_, s) => T[s + 1] - T[s]));
  const most = Math.ceil((longest + 2 * RAMP_S) * sr) + 4, M = new Float64Array(most), Q = new Float64Array(most);
  for (let s = 0; s < r.lev.length; s++) {
    if (progress && s % 64 === 0) progress(s / r.lev.length);
    const a = T[s], z = T[s + 1], [i0, i1] = span(a, z, sr, n), len = i1 - i0;
    if (len <= 0) continue;
    const left = new Array(nb).fill(1), by = Array.from({ length: nb }, () => []);
    for (const [idx, share] of r.tones[s]) {
      const f = toneHz(idx, r), b = bandOf(f, r.edges), p = 10 ** (-SHARE_DB * share / 10);
      left[b] -= p;
      by[b].push([Math.sqrt(2 * p), 2 * Math.PI * f, tonePhase(idx)]);
    }
    for (let b = 0; b < nb; b++) {
      const amp = levelAmp(r.lev[s][b]);
      if (amp <= 0) continue;
      M.fill(0, 0, len); Q.fill(0, 0, len);
      let any = false;
      if (layers.includes("tones")) for (const [g, om, ph] of by[b]) {
        any = true;
        let c = g * Math.cos(om * (i0 / sr) + ph), q = g * Math.sin(om * (i0 / sr) + ph);
        const rc = Math.cos(om / sr), rs = Math.sin(om / sr);
        for (let i = 0; i < len; i++) { M[i] += c; Q[i] += q; const u = c * rc - q * rs; q = q * rc + c * rs; c = u; }
      }
      if (hiss && left[b] > 0.02) {
        any = true;
        const g = Math.sqrt(left[b]), w = noise[b];
        for (let i = 0; i < len; i++) { M[i] += g * w[(i0 + i) % NOISE_LEN]; Q[i] += g * w[(i0 + i + NOISE_LEN / 2) % NOISE_LEN]; }
      }
      if (!any) continue;
      const k = -(r.lev[s][b] - r.end[s][b]) * LEVEL_DB / 20, wd = wide[b];
      let e = amp * 10 ** (k * (i0 / sr - a) / (z - a));
      const step = 10 ** (k / (z - a) / sr);
      for (let i = 0; i < len; i++) {
        const v = ramp((i0 + i) / sr, a, z) * e;
        mid[i0 + i] += v * M[i];
        if (side) side[i0 + i] += v * wd * Q[i];
        e *= step;
      }
    }
  }
  let peak = 0;                                        // a mix that is too loud is turned down as a whole, never bent
  for (let i = 0; i < n; i++) { const m = mid[i], s = side ? side[i] : 0; peak = Math.max(peak, Math.abs(mid[i] = m + s)); if (side) peak = Math.max(peak, Math.abs(side[i] = m - s)); }
  if (peak > CEILING) for (let i = 0, g = CEILING / peak; i < n; i++) { mid[i] *= g; if (side) side[i] *= g; }
  return { sr, left: mid, right: side || mid };
}
function findDrops(r) {
  const spb = r.spb, steps = Math.floor(r.bass.length / BASS_SUB), c = [0], sq = (i) => levelAmp(i) ** 2;
  if (steps <= 16 * spb) return [];
  for (let k = 0; k < steps; k++) {
    let v = 0;
    for (let j = k * BASS_SUB; j < (k + 1) * BASS_SUB; j++) v += sq(r.bass[j][0]) + sq(r.bass[j][1]) + sq(r.kick[j][0]) + sq(r.kick[j][1]);
    c.push(c[k] + v / BASS_SUB);
  }
  const level = (a, b) => 10 * Math.log10((c[b] - c[a]) / (b - a) + 1e-12), first = 8 * spb, last = steps - 8 * spb;
  let max = -Infinity;
  for (let k = first; k < last; k++) max = Math.max(max, level(k, k + 8 * spb));
  const jump = [];
  for (let k = first; k < last; k++) {
    const after = level(k, k + 8 * spb);
    jump.push(after >= max - 3 ? 0.5 * (after + level(k, k + spb)) - Math.max(level(k - 2 * spb, k), max - 20) : 0);
  }
  const lines = stepLines(r, steps), least = Math.max(4, jump.reduce((m, v) => Math.max(m, v), 0) - 3), found = [];
  for (;;) {
    let i = 0;
    jump.forEach((v, k) => { if (v > jump[i]) i = k; });
    if (!(jump[i] >= least)) return found.sort((x, y) => x - y);
    found.push(lines[first + i]);
    jump.fill(0, Math.max(0, i - 8 * spb + 1), i + 8 * spb);
  }
}

/* ---- Math-DAW projects: equations written by hand ---- */
const HELP = {
  /* fmod with a sign fix, as NumPy does it: exact at whole multiples */
  mod: (a, b) => { const r = a % b; return r !== 0 && (r < 0) !== (b < 0) ? r + b : r; },
  fdiv: (a, b) => { const v = (a - HELP.mod(a, b)) / b, f = Math.floor(v); return v - f > 0.5 ? f + 1 : f; },
  sinc: (v) => { const y = Math.PI * (v === 0 ? 1e-20 : v); return Math.sin(y) / y; },
  cot: (v) => Math.cos(v) / (Math.sin(v) + 1e-12),
  clip: (v, a, b) => Math.min(Math.max(v, a), b),
  gate: (v) => 1 / (1 + Math.exp(-8 * v)), sigmoid: (v) => 1 / (1 + Math.exp(-v)),
  round: (v) => { const f = Math.floor(v), d = v - f; return d < 0.5 ? f : d > 0.5 ? f + 1 : f % 2 ? f + 1 : f; },
};
const FUNCS = {
  sin: Math.sin, cos: Math.cos, tan: Math.tan, asin: Math.asin, acos: Math.acos, atan: Math.atan, arctan: Math.atan, atan2: Math.atan2,
  sinh: Math.sinh, cosh: Math.cosh, tanh: Math.tanh, exp: Math.exp, log: Math.log, log2: Math.log2, log10: Math.log10, sqrt: Math.sqrt,
  abs: Math.abs, sign: Math.sign, floor: Math.floor, ceil: Math.ceil, minimum: Math.min, maximum: Math.max, min: Math.min, max: Math.max, pow: Math.pow,
  mod: HELP.mod, sinc: HELP.sinc, cot: HELP.cot, clip: HELP.clip, gate: HELP.gate, sigmoid: HELP.sigmoid, round: HELP.round,
};
const VARS = ["t", "u", "s", "n", "g", "ph", "rnd", "beat", "x"];
const CONSTS = { pi: Math.PI, e: Math.E, tau: 2 * Math.PI };

/* Python-style maths to a tree. Only the names above exist in it, so the
   text of a shared file is never run as code. */
function parse(src) {
  const toks = src.match(/\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|[A-Za-z_]\w*|\*\*|\/\/|<=|>=|==|!=|[-+*\/%(),<>]|\S/g) || [];
  let i = 0;
  const fail = () => { throw new Error("This equation cannot be read: " + src); };
  const eat = (t) => toks[i] === t ? (i++, true) : false, need = (t) => eat(t) || fail();
  const ternary = () => { const a = or(); if (!eat("if")) return a; const c = or(); need("else"); return ["if", a, c, ternary()]; };
  const or = () => { let a = and(); while (eat("or")) a = ["or", a, and()]; return a; };
  const and = () => { let a = not(); while (eat("and")) a = ["and", a, not()]; return a; };
  const not = () => eat("not") ? ["not", not()] : compare();
  const compare = () => {
    const a = sum(), rest = [];
    while (["<", "<=", ">", ">=", "==", "!="].includes(toks[i])) rest.push([toks[i++], sum()]);
    return rest.length ? ["cmp", a, rest] : a;
  };
  const sum = () => { let a = term(); while (toks[i] === "+" || toks[i] === "-") a = [toks[i++], a, term()]; return a; };
  const term = () => { let a = unary(); while (["*", "/", "//", "%"].includes(toks[i])) a = [toks[i++], a, unary()]; return a; };
  const unary = () => eat("-") ? ["neg", unary()] : eat("+") ? unary() : power();
  const power = () => { const a = atom(); return eat("**") ? ["**", a, unary()] : a; };
  const atom = () => {
    const t = toks[i++];
    if (t === undefined) fail();
    if (t === "(") { const a = ternary(); need(")"); return a; }
    if (/^[\d.]/.test(t)) return ["num", parseFloat(t)];
    if (Object.hasOwn(FUNCS, t)) { need("("); const args = []; if (!eat(")")) { do args.push(ternary()); while (eat(",")); need(")"); } return ["call", t, args]; }
    if (VARS.includes(t)) return ["var", t];
    if (Object.hasOwn(CONSTS, t)) return ["const", t];
    return fail();
  };
  const tree = ternary();
  if (i !== toks.length) fail();
  return tree;
}
/* The tree as nested functions that read the variables from V. Nothing here
   makes code out of text, so it also runs on sites that forbid that. */
const V = new Float64Array(VARS.length);
const OPS = {
  "+": (a, b) => () => a() + b(), "-": (a, b) => () => a() - b(), "*": (a, b) => () => a() * b(), "/": (a, b) => () => a() / b(),
  "**": (a, b) => () => Math.pow(a(), b()), "//": (a, b) => () => HELP.fdiv(a(), b()), "%": (a, b) => () => HELP.mod(a(), b()),
  "<": (a, b) => () => a() < b(), "<=": (a, b) => () => a() <= b(), ">": (a, b) => () => a() > b(), ">=": (a, b) => () => a() >= b(),
  "==": (a, b) => () => a() === b(), "!=": (a, b) => () => a() !== b(),
  or: (a, b) => () => +(a() !== 0 || b() !== 0), and: (a, b) => () => +(a() !== 0 && b() !== 0),
};
function build(q) {
  const [k, a, b, c] = q;
  switch (k) {
    case "num": return () => a;
    case "const": { const v = CONSTS[a]; return () => v; }
    case "var": { const i = VARS.indexOf(a); return () => V[i]; }
    case "neg": { const f = build(a); return () => -f(); }
    case "not": { const f = build(a); return () => +(f() === 0); }
    case "if": { const yes = build(a), when = build(b), no = build(c); return () => when() ? yes() : no(); }
    case "call": {
      const f = FUNCS[a], g = b.map(build), [x, y] = g;
      return g.length === 1 ? () => f(x()) : g.length === 2 ? () => f(x(), y()) : () => f(...g.map((h) => h()));
    }
    case "cmp": {                                      // a < b < c means a < b and b < c
      let l = build(a);
      const all = b.map(([op, r]) => { const e = build(r), t = OPS[op](l, e); l = e; return t; });
      return () => +all.every((t) => t());
    }
    default: return OPS[k](build(a), build(b));
  }
}
function compile(src) {
  const f = build(parse(src));
  return (t, u, s, n, g, ph, rnd, beat, x) => { V[0] = t; V[1] = u; V[2] = s; V[3] = n; V[4] = g; V[5] = ph; V[6] = rnd; V[7] = beat; V[8] = x; return +f(); };
}
const midiHz = (m) => 440 * 2 ** ((m - 69) / 12);

function renderProject(p, only) {
  const sr = p.sr || 44100, n = Math.floor(sr * p.duration), beat = 60 / p.bpm, mix = new Float64Array(n), parts = [];
  /* Python draws its noise from NumPy's generator. This is another draw of
     the same white noise: same sound, different grains. */
  let a = p.seed || 7;
  const rnd = new Float64Array(n);
  const uni = () => { a = (a + 0x6D2B79F5) >>> 0; let t = Math.imul(a ^ (a >>> 15), a | 1); t = (t + Math.imul(t ^ (t >>> 7), t | 61)) ^ t; return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296; };
  if (p.tracks.some((k) => /\brnd\b/.test(k.equation))) for (let i = 0; i < n; i++) rnd[i] = Math.sqrt(-2 * Math.log(uni())) * Math.cos(2 * Math.PI * uni());
  for (const k of p.tracks) {
    const f = compile(k.equation), pat = k.pattern && k.pattern.length ? k.pattern : null, spb = Math.max(1, k.steps_per_beat || 1), y = new Float64Array(n);
    let ph = 0, hit = -1, seen = -1, hz = 440, gate = 1;
    for (let i = 0; i < n; i++) {
      const t = i / sr; let u, s;
      if (spb === 1 || !pat) {
        s = Math.floor(t / beat); u = t / beat - s;
        if (pat) { const m = pat[s % pat.length]; gate = m === null ? 0 : 1; hz = m === null ? 0 : midiHz(m); }
      } else {
        s = Math.floor(t / beat * spb + 1e-9);
        for (; seen < s;) { seen++; const m = pat[seen % pat.length]; if (m !== null) { hit = seen; hz = midiHz(m); } }
        gate = hit >= 0 ? 1 : 0; if (!gate) hz = 0;
        u = Math.max(t / beat - Math.max(hit, 0) / spb, 0) * gate;
      }
      ph += 2 * Math.PI * hz / sr;
      y[i] = f(t, u, s, hz, gate, ph, rnd[i], beat, k.rate ? k.rate * (pat ? u * beat : t) : t / beat) * (k.gain ?? 1);
    }
    parts.push(y);
    if (!only || only.includes(k.name)) for (let i = 0; i < n; i++) mix[i] += y[i];
  }
  let mean = 0, peak = 0;
  for (let i = 0; i < n; i++) mean += mix[i];
  mean /= n;
  for (let i = 0; i < n; i++) { mix[i] = Math.tanh(1.4 * (mix[i] - mean)) * (p.master_gain ?? 1); peak = Math.max(peak, Math.abs(mix[i])); }
  if (peak > 0) for (let i = 0; i < n; i++) mix[i] *= 0.9 / peak;
  return { sr, left: mix, right: mix, parts };
}

/* ---- Waves: a song as a sum of short cosines, src/wave_equation.py ---- */
const W_SIZES = [4096, 2048, 1024, 512, 256, 128], W_GRID = 256, W_SLOTS = 48, W_FILL = [0, 0.14, 0.26, 0.4], W_LAND = [-0.03, -0.01, -0.02], W_LIFT = 0.8, W_RIDE = 64, W_REACH = 8;
/* Band edges and their places in the frequency memory, written out: they come
   from atan, and a browser that rounds one digit differently would hear noise. */
const W_EDGE = [[0,14,28,42,56,70,84,98,114,130,146,164,184,204,226,250,276,306,338,374,416,462,516,578,648,728,816,914,1022,1142,1276,1430,1610,1834,2128,2554,2972],[0,8,16,24,32,40,48,56,64,72,82,92,102,114,126,140,156,174,194,216,242,270,302,340,382,428,480,538,602,674,758,858,986,1162,1434,1486],[0,6,12,18,24,30,36,42,50,58,68,78,90,104,122,142,166,196,230,270,316,370,440,540,710,743],[0,4,8,12,16,20,26,32,40,50,62,78,98,122,152,190,246,350,372],[0,4,8,12,16,22,30,42,58,80,112,186],[0,4,8,12,18,28,44,74,93]], W_SLOT = [[0,2,3,5,6,7,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38,40,41,42,44,45,46,47],[0,2,4,5,7,9,10,11,13,14,16,17,18,20,21,23,24,26,27,28,30,31,32,34,35,36,38,39,40,42,43,44,46,47,47],[1,3,6,8,10,12,14,16,18,21,23,24,26,28,30,32,34,36,37,39,41,43,45,47,47],[1,5,8,11,13,16,19,22,25,28,31,33,36,39,41,44,46,47],[3,9,15,19,23,27,31,35,39,42,46],[6,17,24,29,34,39,44,47]], W_SLOT0 = [[0,1,2,4,5,7,8,9,11,12,14,15,16,18,19,20,22,23,24,26,27,28,30,31,32,34,35,36,38,39,40,42,43,44,46,47],[0,1,3,5,6,8,9,11,12,13,15,16,18,19,21,22,23,25,26,28,29,30,32,33,34,36,37,38,40,41,42,44,45,46,47],[0,2,5,7,9,11,13,15,17,19,22,23,25,27,29,31,33,35,36,38,40,42,44,46,47],[0,3,6,9,12,15,18,21,24,27,29,32,35,37,40,42,45,47],[0,6,12,17,21,25,29,33,37,40,44],[0,12,21,26,31,36,41,46]], W_SLOT1 = [[1,2,4,5,7,8,9,11,12,14,15,16,18,19,20,22,23,24,26,27,28,30,31,32,34,35,36,38,39,40,42,43,44,46,47,47],[1,3,5,6,8,9,11,12,13,15,16,18,19,21,22,23,25,26,28,29,30,32,33,34,36,37,38,40,41,42,44,45,46,47,47],[2,5,7,9,11,13,15,17,19,22,23,25,27,29,31,33,35,36,38,40,42,44,46,47,47],[3,6,9,12,15,18,21,24,27,29,32,35,37,40,42,45,47,47],[6,12,17,21,25,29,33,37,40,44,47],[12,21,26,31,36,41,46,47]];
const W_TABLES = () => {
  const clip = (v, a, b) => Math.min(Math.max(v, a), b), seq = (n, f) => Int32Array.from({ length: n }, (_, i) => f(i));
  return {
    SQUASH: seq(4096, (i) => clip(Math.round(65536 / (1 + Math.exp(-(i - 2048) / 256))), 24, 65512)), STRETCH: seq(4096, (i) => clip(Math.round(256 * Math.log((i + 0.5) / (4095.5 - i))), -2047, 2047)),
    RATE: seq(251, (n) => Math.floor(65536 / (2 * n + 3))), LOG16: seq(1024, (m) => m ? Math.round(16 * Math.log2(m)) : -28), LIN: seq(257, (r) => Math.max(1, Math.round(16 * 2 ** ((r - 128) / 16)))),
    SIZE: seq(32768, (i) => { if (!i) return 0; const b = 31 - Math.clz32(i); return Math.min(2 * b + (i > 1 ? (i >> (b - 1)) & 1 : 0), 27); }),
  };
};
function unpackWave(p) {
  const d = new DataView(p.buffer, p.byteOffset, p.byteLength), channels = d.getUint8(1), len = d.getUint16(8, true);
  const version = d.getUint8(0); if (version < 1 || version > 2 || channels < 1 || channels > 2) throw new Error("This file was made by a newer version.");
  /* version 2 is two streams: the waves up to 16 kHz, and what lies above, mirrored */
  const at = 10 + len, cut = version === 2 ? at + 4 + d.getUint32(at, true) : p.length;
  const n = d.getUint32(2, true), meta = JSON.parse(new TextDecoder().decode(p.subarray(10, 10 + len)));
  if (n > 44100 * 3600 * 2) throw new Error("This song is too long for the page.");
  const bpm = +meta.bpm, drops = (Array.isArray(meta.drops) ? meta.drops : []).map(Number).filter((t) => t >= 0 && t * 44100 < n).slice(0, 50);
  return { format: "m2m-wave", name: String(meta.name || "").slice(0, 200), sr: 44100, n, channels, gain: d.getUint16(6, true) / 65535, bpm: bpm > 20 && bpm < 400 ? bpm : null, drops, payload: p.slice(version === 2 ? at + 4 : at, cut), high: version === 2 ? p.slice(cut) : null };
}
/* Orthonormal DCT-IV through a complex FFT of half the size. */
function cosineSum(N) {
  const h = N >> 1, re = new Float64Array(h), im = new Float64Array(h), tc = new Float64Array(h), ts = new Float64Array(h), fc = new Float64Array(h >> 1), fs = new Float64Array(h >> 1), rev = new Uint16Array(h), bits = Math.log2(h), g = Math.sqrt(2 / N);
  for (let i = 0; i < h; i++) { const a = -Math.PI * (4 * i + 0.5) / (4 * N); tc[i] = Math.cos(a); ts[i] = Math.sin(a); let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b); rev[i] = r; }
  for (let i = 0; i < h >> 1; i++) { fc[i] = Math.cos(-2 * Math.PI * i / h); fs[i] = Math.sin(-2 * Math.PI * i / h); }
  return (x) => {
    for (let i = 0; i < h; i++) { const a = x[2 * i], b = x[N - 1 - 2 * i], j = rev[i]; re[j] = a * tc[i] - b * ts[i]; im[j] = a * ts[i] + b * tc[i]; }
    for (let s = 2; s <= h; s <<= 1) {
      const m = s >> 1, step = h / s;
      for (let i = 0; i < h; i += s) for (let j = 0, w = 0; j < m; j++, w += step) {
        const p = i + j, q = p + m, a = re[q] * fc[w] - im[q] * fs[w], b = re[q] * fs[w] + im[q] * fc[w];
        re[q] = re[p] - a; im[q] = im[p] - b; re[p] += a; im[p] += b;
      }
    }
    for (let i = 0; i < h; i++) { x[2 * i] = g * (re[i] * tc[i] - im[i] * ts[i]); x[N - 1 - 2 * i] = -g * (re[i] * ts[i] + im[i] * tc[i]); }
  };
}
function renderWave(song, onProgress) {
  const { SQUASH, STRETCH, RATE, LOG16, LIN, SIZE } = W_TABLES(), chans = song.channels, n = song.n, total = Math.max(1, Math.ceil(n / 4096)) * 4096, data = song.payload, half = Math.sqrt(0.5);
  const COUNT = W_EDGE.map((e) => e.length - 1), OFF = [0, 448, 12992, 21184, 28352, 35520], HASH = 46272;
  // ---- the bit reader: predict, read, learn; integers only
  const cells = new Int32Array(HASH + 262144).fill(2097152), seen = new Uint8Array(cells.length), weights = new Int32Array((448 + 80) * 6).fill(15728), cx = new Int32Array(6), inp = new Int32Array(6), ct = new Int32Array(6);
  let lo = 0, hi = 4294967295, code = 0, pos = 0;
  const byte = () => pos < data.length ? data[pos++] : (pos++, 0);
  for (let i = 0; i < 4; i++) code = ((code << 8) | byte()) >>> 0;
  const range = (p) => {
    const d = hi - lo, mid = lo + (d >>> 16) * p + (((d & 65535) * p) >>> 16), bit = code <= mid ? 1 : 0;
    if (bit) hi = mid; else lo = mid + 1;
    while (((lo ^ hi) & 0xFF000000) === 0) { code = ((code << 8) | byte()) >>> 0; lo = (lo << 8) >>> 0; hi = ((hi << 8) | 255) >>> 0; }
    return bit;
  };
  const read = (row, learn) => {
    const w0 = row * 6; let dot = 0;
    for (let i = 0; i < 6; i++) { const s = STRETCH[cells[cx[i]] >> 10]; inp[i] = s; dot += weights[w0 + i] * s; }
    let d = Math.floor(dot / 65536); d = d > 2047 ? 2047 : d < -2047 ? -2047 : d;
    const p = SQUASH[d + 2048], bit = range(p), err = ((bit << 16) - p) * learn;
    for (let i = 0; i < 6; i++) {
      weights[w0 + i] += (inp[i] * err + 131072) >> 18;
      const c = cx[i], k = seen[c], v = cells[c] + ((((bit << 22) - cells[c]) >> 6) * RATE[k] >> 9);
      cells[c] = v < 64 ? 64 : v > 4194240 ? 4194240 : v;
      if (k < 250) seen[c] = k + 1;
    }
    return bit;
  };
  const side = (kind, node) => { for (let i = 0; i < 6; i++) cx[i] = HASH + (Math.imul(ct[i] + 2048 + 4096 * (node + 64 * (i + 8 * kind)), 0x9E3779B9) >>> 14); return read(448 + kind * 8 + Math.min(node, 7), 14); };
  const num = (kind) => { if (side(kind, 0)) return 0; const neg = side(kind, 1); let k = 1; while (k < 127 && !side(kind, Math.min(2 + 2 * k, 60) + neg)) k++; return neg ? -k : k; };
  const ask = (a, b, c, d, e, f) => { ct[0] = a; ct[1] = b; ct[2] = c; ct[3] = d; ct[4] = e; ct[5] = f; };
  const clip = (v, m) => v > m ? m : v < -m ? -m : v, lin = (r) => LIN[(r > 128 ? 128 : r < -128 ? -128 : r) + 128], small = (v) => { const s = SIZE[v] - 5; return s < 0 ? 0 : s > 7 ? 7 : s; };
  // ---- all strengths of one block
  const readWaves = (N, si, on, own, last, older, mid, ch, q, level) => {
    const E = W_EDGE[si], sz = Math.min(si, 5);
    for (let b = 0; b < COUNT[si]; b++) {
      if (!on[b]) continue;
      const sb = own[b], z = W_SLOT[si][b] >> 1;
      for (let k = E[b]; k < E[b + 1]; k++) {
        const c1 = k > 0 ? lin(level[k - 1] - sb) : 8, c2 = k > 1 ? lin(level[k - 2] - sb) : 8, c3 = k > 2 ? lin(level[k - 3] - sb) : 8, p0 = lin(last[k] - sb);
        const pa = k > 0 ? lin(last[k - 1] - sb) : p0, pb = k + 1 < N ? lin(last[k + 1] - sb) : p0, pc = k + 2 < N ? lin(last[k + 2] - sb) : pb, pd = k > 1 ? lin(last[k - 2] - sb) : pa, r0 = lin(older[k] - sb);
        const cur = 2 * c1 + c2, prv = pa + 2 * p0 + pb, t = SIZE[Math.floor((cur + prv) * 2 / 3)], far = SIZE[c3 + c2 + pc + pd + 2 * r0];
        const other = ch ? 8 + Math.min(2 * mid[k] + (k ? mid[k - 1] : 0) + (k + 1 < N ? mid[k + 1] : 0), 7) : Math.min(SIZE[r0] >> 1, 7);
        const f1 = OFF[1] + SIZE[cur] * 28 + SIZE[prv], f2 = OFF[2] + (small(c1) * 8 + small(c2)) * 8 + small(p0), f3 = OFF[3] + z * 14 + (t >> 1), f4 = OFF[4] + other * 28 + t, f5 = OFF[5] + (sz * 28 + far) * 4 + Math.min(t >> 3, 3);
        cx[0] = t; cx[1] = f1; cx[2] = f2; cx[3] = f3; cx[4] = f4; cx[5] = f5;
        let best = 0, neg = 0;
        if (read(t, 6)) {
          neg = range(32768); let m = 1;
          for (; m < 15; m++) { cx[0] = m * 28 + t; cx[1] = m * 784 + f1; cx[2] = m * 512 + f2; cx[3] = m * 448 + f3; cx[4] = m * 448 + f4; cx[5] = m * 672 + f5; if (!read(m * 28 + t, 6)) break; }
          if (m === 15) { let w = 0, v = 1; while (w < 12 && range(32768)) w++; for (let i = 0; i < w; i++) v = (v << 1) | range(32768); m = 14 + v; }
          best = m;
        }
        q[k] = neg ? -best : best; level[k] = sb + LOG16[best > 1023 ? 1023 : best];
      }
    }
  };
  const resize = (level, n0, N, out) => {
    if (n0 >= N) { const r = n0 / N; for (let k = 0; k < N; k++) { let m = level[k * r]; for (let j = 1; j < r; j++) if (level[k * r + j] > m) m = level[k * r + j]; out[k] = m; } }
    else { const r = N / n0; for (let k = 0; k < N; k++) out[k] = level[Math.floor(k / r)]; }
  };
  let seed = 12345; const r3 = Math.sqrt(3);
  const strengths = (q, on, v, gap, si, x, z, first) => {
    const N = W_SIZES[si], E = W_EDGE[si];
    for (let b = 0; b < COUNT[si]; b++) {
      const a = E[b], e = E[b + 1], out = a >= first && !on[b] ? z : x; let amp = v[b] > 0 || on[b] ? 2 ** (v[b] / 4 - 17) : 0, power = 1e-20, lift = 1;
      if (on[b]) {
        let used = 0, held = 1e-20;
        for (let k = a; k < e; k++) { const m = Math.abs(q[k]); if (m) { used++; held += (m - W_LAND[Math.min(m, 3) - 1]) ** 2; } }
        lift = Math.min(1.41, Math.sqrt(1 + W_LIFT * Math.max((e - a - used) * (Math.min(0.17, 0.045 + 0.55 * used / (e - a)) - W_FILL[gap] ** 2), 0) / held));
      }
      for (let k = a; k < e; k++) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        const u = (seed / 2147483648 - 1) * r3;
        if (on[b]) { const m = Math.abs(q[k]); if (m) { const w = (m - W_LAND[Math.min(m, 3) - 1]) * amp * lift; out[k] = q[k] > 0 ? w : -w; } else out[k] = u * amp * W_FILL[gap] * ((k === 0 || q[k - 1] === 0) && (k + 1 >= N || q[k + 1] === 0) ? 1 : 0.5); }
        else { out[k] = u; power += u * u; }
      }
      if (!on[b]) { amp /= Math.sqrt(power / (e - a)); for (let k = a; k < e; k++) out[k] *= amp; }
    }
  };
  // ---- blocks back to sound, each joined to the one before
  const L = new Float32Array(n), R = chans === 2 ? new Float32Array(n) : L, sums = {}, slopes = {}, vol = new Float32Array(total / W_GRID + 2).fill(1);
  const slope = (h) => slopes[h] || (slopes[h] = Float64Array.from({ length: 2 * h }, (_, i) => Math.sin(Math.PI / 2 * Math.sin(Math.PI / 2 * (i + 0.5) / (2 * h)) ** 2)));
  let held = null;
  const emit = (blk) => {
    const { a, N, w, z } = blk;
    for (let i = 0, end = Math.min(N, n - a); i < end; i++) {
      const t = a + i, c = t >> 8, p = t & 255, g = p < 32 && c ? vol[c - 1] + (vol[c] - vol[c - 1]) * (p + 32.5) / 64 : p >= 224 ? vol[c] + (vol[c + 1] - vol[c]) * (p - 223.5) / 64 : vol[c], m = w[0][i] + z[0][i] * g;
      if (chans === 2) { const s = w[1][i] + z[1][i] * g; L[t] = (m + s) * half; R[t] = (m - s) * half; } else L[t] = m;
    }
  };
  const push = (blk) => {
    const dct = sums[blk.N] || (sums[blk.N] = cosineSum(blk.N));
    for (const x of [...blk.w, ...blk.z]) dct(x);
    if (held) {
      const h = Math.min(held.N, blk.N) >> 1, s = slope(h);
      for (const key of ["w", "z"]) for (let c = 0; c < chans; c++) { const p = held[key][c], u = blk[key][c]; for (let m = 0; m < h; m++) { const x = p[held.N - 1 - m], y = u[m]; p[held.N - 1 - m] = s[h + m] * x + s[h - 1 - m] * y; u[m] = s[h + m] * y - s[h - 1 - m] * x; } }
      emit(held);
    }
    held = blk;
  };
  // ---- what the page draws: the strongest waves of each block and a picture of the spectrum
  const info = { at: [], size: [], freq: [], amp: [], count: [], map: [], waves: 0 }, loud = song.gain * (chans === 2 ? half : 1);
  const note = (a, si, w, z, used) => {
    const N = W_SIZES[si], x = w[0], top = [0, 0, 0, 0], at = [-1, -1, -1, -1], row = new Float64Array(24), last = W_EDGE[si][COUNT[si]];
    for (let k = 0; k < last; k++) { const v = Math.abs(x[k]); if (v > top[3]) { let i = 3; while (i > 0 && v > top[i - 1]) { top[i] = top[i - 1]; at[i] = at[i - 1]; i--; } top[i] = v; at[i] = k; } }
    for (let b = 0; b < COUNT[si]; b++) { let p = 0; for (let c = 0; c < chans; c++) for (let k = W_EDGE[si][b]; k < W_EDGE[si][b + 1]; k++) p += w[c][k] ** 2 + z[c][k] ** 2; p /= W_EDGE[si][b + 1] - W_EDGE[si][b]; for (let i = W_SLOT0[si][b] >> 1; i <= W_SLOT1[si][b] >> 1; i++) row[i] = Math.max(row[i], p); }
    info.at.push(a); info.size.push(N); info.count.push(used); info.waves += used;
    for (let i = 0; i < 4; i++) { info.freq.push(at[i] < 0 ? 0 : (at[i] + 0.5) * 22050 / N); info.amp.push(at[i] < 0 ? 0 : x[at[i]] * Math.sqrt(2 / N) * loud); }
    for (const p of row) info.map.push(Math.max(0, Math.min(255, Math.round((10 * Math.log10(p + 1e-12) + 90) * 3))));
  };
  // ---- the walk through the song
  const memory = [], length = [], kept = [], wasOn = [], wasGap = [1, 1], wasApart = new Int32Array(W_SLOTS);
  for (let c = 0; c < chans; c++) { memory.push([new Int32Array(4096).fill(-999), new Int32Array(4096).fill(-999)]); length.push([4096, 4096]); kept.push([new Int32Array(W_SLOTS).fill(40), new Int32Array(W_SLOTS).fill(40), new Int32Array(W_SLOTS)]); wasOn.push(new Int32Array(W_SLOTS)); }
  let before = 1, wasShaped = 0, told = 0;
  for (let a = 0; a < total;) {
    const todo = [0], plan = [];
    while (todo.length) {
      const si = todo.pop(); let split = 0;
      if (si < 5) { ask(0, si, si * 8 + before, before, 0, 0); split = side(8, 0); }
      if (split) todo.push(si + 1, si + 1); else { plan.push(si); before = si; }
    }
    for (const si of plan) {
      const N = W_SIZES[si], bands = COUNT[si], E = W_EDGE[si], first = Math.floor(2000 * 2 * N / 44100), parts = N >> 8, S0 = W_SLOT0[si], S1 = W_SLOT1[si], SL = W_SLOT[si];
      if (parts >= 2) {
        ask(0, wasShaped, si, 0, 0, 0); wasShaped = side(6, 0);
        if (wasShaped) { let p1 = 0, p2 = 0, sum = 0; const e = []; for (let i = 0; i < parts; i++) { ask(0, p1, i, p1 * 32 + p2, 0, 1); const w = Math.max(-8, Math.min(5, p1 + num(7))); e.push(2 ** w); sum += 2 ** w; p2 = p1; p1 = w; } e.forEach((v, i) => { vol[(a >> 8) + i] = Math.sqrt(v * parts / sum); }); }
      }
      const apart = new Int32Array(bands), moved = new Int32Array(bands), W = [], Z = []; let midOn = new Int32Array(bands), mid = new Int32Array(N), used = 0;
      if (chans === 2) for (let b = 0, o1 = 0; b < bands; b++) {
        const w0 = wasApart[SL[b]]; ask(w0 * 2 + o1, SL[b] * 4 + w0 * 2 + o1, si * 4 + w0 * 2 + o1, wasApart[S1[b]] * 4 + w0 * 2 + o1, w0, wasOn[0][SL[b]] * 2 + w0);
        o1 = apart[b] = side(9, 0); for (let i = S0[b]; i <= S1[b]; i++) wasApart[i] = o1;
      }
      for (let ch = 0; ch < chans; ch++) {
        const on = new Int32Array(bands), v = new Int32Array(bands), own = new Int32Array(bands), lean = new Int32Array(bands), q = new Int32Array(N), level = new Int32Array(N).fill(-999), last = new Int32Array(N), older = new Int32Array(N), K = kept[ch];
        resize(memory[ch][0], length[ch][0], N, last); resize(memory[ch][1], length[ch][1], N, older);
        let gap = 1;
        if (si <= 3) { const g0 = wasGap[ch]; ask(0, g0, g0 * 8 + si, ch, ch * 4 + g0, 0); const h = side(4, 0); ct[5] = h; gap = wasGap[ch] = h * 2 + side(4, 1 + h); }
        for (let b = 0, on1 = 0, d1 = 0, d2 = 0; b < bands; b++) {
          const sl = SL[b], t0 = wasOn[ch][sl], t1 = wasOn[ch][S1[b]];
          ask(t0 * 4 + on1 * 2 + t1, sl * 4 + t0 * 2 + on1, si * 4 + t0 * 2 + on1, (ch ? midOn[b] : 2) * 4 + t0 * 2 + on1, sl * 8 + si, ch * 2 + t0);
          const o = on[b] = side(ch, 0);
          if (ch && apart[b]) lean[b] = 0;
          else if (ch && si > 3) lean[b] = K[2][sl];
          else if (ch) { const w0 = K[2][sl]; ask(w0, o * 32 + w0, sl, si * 2 + o, (b ? lean[b - 1] : 0) * 32 + w0, 0); lean[b] = clip(w0 + num(5), 8); }
          const s0 = K[o ? 0 : 1][sl], da = clip(d1, 9), db = clip(d2, 9), lo_ = clip(b && on[b - 1] === o ? v[b - 1] - s0 : 99, 12);
          ask(da * 2 + o, (da * 32 + lo_) * 2 + o, sl * 2 + o, (moved[b] * 32 + da) * 2 + o, (db * 32 + da) * 2 + o, (si * 32 + da) * 2 + o);
          const d = num(3 - o); v[b] = Math.max(0, Math.min(120, s0 + d)); d2 = d1; d1 = d; moved[b] = clip(d, 9); on1 = o; own[b] = 4 * v[b];
          for (let i = S0[b]; i <= S1[b]; i++) { K[o ? 0 : 1][i] = v[b]; wasOn[ch][i] = o; if (!apart[b]) K[2][i] = lean[b]; }
          if (!o) level.fill(v[b] ? 4 * v[b] - 5 : -999, E[b], E[b + 1]);
        }
        readWaves(N, si, on, own, last, older, mid, ch, q, level);
        const x = new Float64Array(N), z = new Float64Array(N); strengths(q, on, v, gap, si, x, z, first);
        if (ch) for (let b = 0; b < bands; b++) if (lean[b]) for (let k = E[b]; k < E[b + 1]; k++) { x[k] += lean[b] / 8 * W[0][k]; z[k] += lean[b] / 8 * Z[0][k]; }
        W.push(x); Z.push(z); for (let k = 0; k < N; k++) if (q[k]) used++;
        memory[ch].reverse(); length[ch][1] = length[ch][0]; length[ch][0] = N; memory[ch][0].set(level);
        if (!ch) { midOn = on; mid = q.map(Math.abs); }
      }
      for (let b = 0; b < bands; b++) if (apart[b]) for (const [p, r] of [[W[0], W[1]], [Z[0], Z[1]]]) for (let k = E[b]; k < E[b + 1]; k++) { const l = p[k], s = r[k]; p[k] = (l + s) * half; r[k] = (l - s) * half; }
      note(a, si, W, Z, used); push({ a, N, w: W, z: Z }); a += N;
    }
    if (onProgress && a / total > told + 0.02) { told = a / total; onProgress(told); }
  }
  emit(held);
  if (song.bare) return { left: L, right: R };
  if (song.high) { const h = renderWave({ ...song, payload: song.high, high: null, bare: true }); for (let i = 0; i < n; i++) { const s = i & 1 ? -1 : 1; L[i] += s * h.left[i]; if (R !== L) R[i] += s * h.right[i]; } }
  // ---- the volume: one steady setting, and a smooth dip where a peak would still go over
  const peak = song.high ? 1 : CEILING, count = Math.ceil(n / W_RIDE), pad = 2 * W_REACH + 1, need = new Float64Array(count + 2 * pad).fill(1); let over = false;
  for (let c = 0; c < count; c++) { let p = 0; for (let i = c * W_RIDE, e = Math.min(n, i + W_RIDE); i < e; i++) p = Math.max(p, Math.abs(L[i] *= song.gain), R === L ? 0 : Math.abs(R[i] *= song.gain)); if (p > peak) { over = true; need[c + pad] = peak / p; } }
  if (over) {
    const w = Array.from({ length: pad }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * (i + 1) / (pad + 1))), all = w.reduce((s, v) => s + v, 0), low = new Float64Array(count + 2 * W_REACH), dip = new Float64Array(count);
    for (let i = 0; i < low.length; i++) { let m = 1; for (let j = 0; j < pad + 2; j++) m = Math.min(m, need[i + j]); low[i] = m; }
    for (let i = 0; i < count; i++) { let s = 0; for (let j = 0; j < pad; j++) s += low[i + j] * w[j]; dip[i] = s / all; }
    for (let i = 0; i < n; i++) { const t = Math.min(Math.max((i - 31.5) / W_RIDE, 0), count - 1), c = Math.min(Math.floor(t), Math.max(count - 2, 0)), g = count > 1 ? dip[c] + (dip[c + 1] - dip[c]) * (t - c) : dip[0]; L[i] *= g; if (R !== L) R[i] *= g; }
  }
  const curve = new Float32Array(n), k = 1 - Math.exp(-2 * Math.PI * 170 / 44100); let s1 = 0, s2 = 0;
  for (let i = 0; i < n; i++) { s1 += k * ((L[i] + R[i]) / 2 - s1); s2 += k * (s1 - s2); curve[i] = s2; }
  info.blocks = info.at.length;
  return { sr: 44100, left: L, right: R, curve, info };
}

/* What the player needs of a song: both channels and, when asked, the curves
   it draws: the bass of a real song, or each equation of a written one. */
function work(song, parts, curves, onProgress) {
  if (song.format === "m2m-wave") { const a = renderWave(song, onProgress); return { sr: a.sr, L: a.left, R: a.right, waves: [a.curve], info: a.info }; }
  const real = song.format === "m2m-beat", a = real ? renderBeat(song, parts, onProgress) : renderProject(song, parts), L = Float32Array.from(a.left);
  const out = { sr: a.sr, L, R: a.right === a.left ? L : Float32Array.from(a.right), waves: null };
  if (curves && real) { const w = new Float64Array(song.n); renderBass(song, w); out.waves = [Float32Array.from(w)]; }
  else if (curves) out.waves = a.parts.map((w) => Float32Array.from(w));
  return out;
}
return { unpack, work, compile, kit: { W_SIZES, W_FILL, W_LAND, W_LIFT, W_EDGE, W_SLOT, W_SLOT0, W_SLOT1, W_SLOTS, W_TABLES, cosineSum, crc32 } };
})();
