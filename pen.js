/* The pen: writes a song down, and reads what is written. Runs in the worker (dsp.js).
   waves()  any sound to an .m2m file of cosine waves, the format of src/wave_equation.py
   moments() any sound to text, all of it: lines like  mid(t-1.486077)*(812cos48-455cos59+312cos70)
   strike() any sound to lines like  a*exp(-k*(t-t0))*cos(2*pi*f*(t-t0)+p)*(t0<t<t1)
   sheet()  a text of equations, one sound on each line, back to sound */
const PEN = (() => {
  const SR = 44100, TAU = 2 * Math.PI, HALF = Math.sqrt(0.5), { W_SIZES, W_FILL, W_LAND, W_LIFT, W_EDGE, W_SLOT, W_SLOT0, W_SLOT1, W_SLOTS, W_TABLES, cosineSum, crc32 } = CORE.kit;
  const slopes = {}, sums = {}, slope = (h) => slopes[h] ||= Float64Array.from({ length: 2 * h }, (_, i) => Math.sin(Math.PI / 2 * Math.sin(Math.PI / 2 * (i + 0.5) / (2 * h)) ** 2)), dct = (x) => (sums[x.length] ||= cosineSum(x.length))(x), clamp = (v, a, b) => v < a ? a : v > b ? b : v;

  /* ================= waves: an .m2m file ================= */
  /* blocks back to back: fold the borders, then each block to its cosine strengths */
  function strengthsOf(s, plan) {
    const y = Float32Array.from(s);
    for (let i = 1; i < plan.length; i++) { const b = plan[i].a, h = Math.min(plan[i - 1].N, plan[i].N) >> 1, w = slope(h); for (let m = 0; m < h; m++) { const p = b - 1 - m, u = b + m, x = y[p], z = y[u]; y[p] = w[h + m] * x - w[h - 1 - m] * z; y[u] = w[h - 1 - m] * x + w[h + m] * z; } }
    for (const { a, N } of plan) dct(y.subarray(a, a + N)); return y;
  }
  /* and back again; then what lies above 16 kHz alone, and the spectrum upside down */
  function soundOf(X, plan) { const y = Float32Array.from(X); for (const { a, N } of plan) dct(y.subarray(a, a + N)); for (let i = 1; i < plan.length; i++) { const b = plan[i].a, h = Math.min(plan[i - 1].N, plan[i].N) >> 1, w = slope(h); for (let m = 0; m < h; m++) { const p = b - 1 - m, u = b + m, x = y[p], z = y[u]; y[p] = w[h + m] * x + w[h - 1 - m] * z; y[u] = w[h + m] * z - w[h - 1 - m] * x; } } return y; }
  const above = (X, plan) => { const y = Float32Array.from(X); for (const { a, si } of plan) y.fill(0, a, a + W_EDGE[si].at(-1)); return y; }, mirror = (y) => { for (let i = 1; i < y.length; i += 2) y[i] = -y[i]; return y; };
  const COUNT = W_EDGE.map((e) => e.length - 1), bark = (f) => 13 * Math.atan(0.00076 * f) + 3.5 * Math.atan((f / 7500) ** 2);
  const BANDS = W_SIZES.map((N, si) => Array.from({ length: COUNT[si] }, (_, b) => { const e0 = W_EDGE[si][b], e1 = W_EDGE[si][b + 1], hz = 22050 / N, k = (e0 + e1) / 2 * hz / 1000, ath = Math.min(60, 3.64 * k ** -0.8 - 6.5 * Math.exp(-0.6 * (k - 3.3) ** 2) + 0.001 * k ** 4); return { w: e1 - e0, hi: clamp((bark(k * 1000) - 9) / 9, 0, 1), z: bark(k * 1000), dz: Math.max(0.05, bark(e1 * hz) - bark(e0 * hz)), quiet: N / 2 * 10 ** ((ath - 93) / 10) / (e1 - e0) }; }));
  /* how much noise each band may carry unheard: loud neighbours hide it, tones hide less than noise */
  function hidden(x, y, a, si, hush) {
    const E = W_EDGE[si], B = BANDS[si], n = B.length, e = new Float64Array(n), up = new Float64Array(n), out = new Float64Array(n), tone = new Float64Array(n);
    for (let b = 0; b < n; b++) { let p = 0, l = 0; for (let k = E[b]; k < E[b + 1]; k++) { const v = x[a + k] ** 2 + (y ? y[a + k] ** 2 : 0); p += v; l += Math.log(v + 1e-14); } const w = B[b].w; e[b] = p / w / (y ? 2 : 1); tone[b] = clamp((0.42 - Math.exp(l / w) / (p / w + 1e-14)) / 0.3, 0, 1); up[b] = e[b] * w / B[b].dz; if (b) up[b] = Math.max(up[b], up[b - 1] * 10 ** (-1.1 * (B[b].z - B[b - 1].z))); }
    let down = 0; for (let b = n - 1; b >= 0; b--) { down = Math.max(e[b] * B[b].w / B[b].dz, b < n - 1 ? down * 10 ** (-2.6 * (B[b + 1].z - B[b].z)) : 0); out[b] = Math.max(B[b].quiet * hush, Math.max(up[b], down) * B[b].dz / B[b].w * 10 ** (-(9 - 5 * B[b].hi + (13 - 5 * B[b].hi) * tone[b]) / 10)); }
    return { e, allowed: out };
  }
  const stepOf = (allowed, gdb) => Math.round(4 * (0.5 * Math.log2(12 * 10 ** (gdb / 10) * allowed) + 17));
  /* long blocks for steady sound, short ones around a hit */
  function cut(s, t, total, gdb, say, hush) {
    const CELL = 128, cells = total / CELL, hit = new Float64Array(cells); for (const x of t ? [s, t] : [s]) for (let i = 2; i < total; i++) hit[i >> 7] += (x[i] - 2 * x[i - 1] + x[i - 2]) ** 2;
    const attack = (c0, c1) => { for (let c = Math.max(c0, 1); c < c1; c++) { let m = 0, k = 0; for (let j = Math.max(0, c - 10); j < c; j++) { m += hit[j]; k++; } if (hit[c] > 2e-4 && hit[c] > 9 * (m / k + 1e-6)) return true; } return false; };
    const price = [0, 1].map((si) => { const N = W_SIZES[si], plan = Array.from({ length: total / N }, (_, i) => ({ a: i * N, N })), x = strengthsOf(s, plan), cost = new Float64Array(total / 4096); say?.(0.04 + 0.05 * si); for (const { a } of plan) { const { allowed } = hidden(x, null, a, si, hush), E = W_EDGE[si]; let c = 0; for (let b = 0; b < COUNT[si]; b++) { const q = 1 / Math.sqrt(12 * 10 ** (gdb / 10) * allowed[b]); for (let k = E[b]; k < E[b + 1]; k++) c += Math.log2(1 + (x[a + k] * q) ** 2); } cost[Math.floor(a / 4096)] += c; } return cost; });
    const plan = [], place = (a, si) => { const N = W_SIZES[si]; if (si < 4 && attack(a / CELL, (a + N) / CELL)) { place(a, si + 1); place(a + N / 2, si + 1); } else if (si === 0 && price[1][a / 4096] < 0.985 * price[0][a / 4096]) { place(a, 1); place(a + 2048, 1); } else plan.push({ a, N, si }); };
    for (let a = 0; a < total; a += 4096) place(a, 0); return plan;
  }
  /* ---- the engine's ear, for small files: how much may be wrong unheard, every 256 samples and half a Bark. Tones hide less than noise, masking spreads upwards, bass keeps 20 dB. The same numbers as `hearing` in src/wave_equation.py ---- */
  const GRID = 256, FE = (() => { const e = []; let f = 0; for (let z = 0; z < bark(SR / 2) + 0.5; z += 0.5) { while (f < SR / 2 && bark(f) < z) f += 0.25; e.push(Math.min(f, SR / 2)); } return e; })(), ZN = FE.length - 1, FM = Array.from({ length: ZN }, (_, i) => (FE[i] + FE[i + 1]) / 2), WD = Array.from({ length: ZN }, (_, i) => Math.max(1, FE[i + 1] - FE[i])), CENTRE = W_SIZES.map((N, si) => Array.from({ length: COUNT[si] }, (_, b) => (W_EDGE[si][b] + W_EDGE[si][b + 1]) / 2 * 22050 / N)), ZONE = CENTRE.map((c) => c.map((f) => { let z = 0; while (z < ZN - 1 && FE[z + 1] <= f) z++; return z; }));
  function zones(xs, width, hop, count, tonal) {
    const F = fft(width), win = Float64Array.from({ length: width }, (_, i) => 0.5 - 0.5 * Math.cos(TAU * i / width)), sum = win.reduce((a, v) => a + v * v, 0), half = width / 2, at = (f) => Math.ceil(f * width / SR - 1e-9), lo = FE.slice(0, -1).map(at), hi = FE.slice(1).map(at), re = new Float64Array(width), im = new Float64Array(width), out = xs.map(() => new Float32Array(count * ZN)), ton = tonal && new Float32Array(count * ZN);
    for (let z = 0; z < ZN; z++) if (hi[z] <= lo[z]) { lo[z] = Math.min(Math.round(FM[z] * width / SR), half); hi[z] = lo[z] + 1; } const near = FM.map((f, z) => { const c = f * width / SR, r = Math.max(8, WD[z] * width / SR), h = Math.min(half + 1, Math.floor(c + r + 1)); return [Math.min(Math.floor(Math.max(1, c - r)), h - 8), h]; }), P = xs.map(() => new Float64Array(half + 2)), G = new Float64Array(half + 2);
    for (let i = 0; i < count; i++) {
      const a = i * hop + hop / 2 - half; for (let j = 0; j < width; j++) { const q = a + j, ok = q >= 0 && q < xs[0].length; re[j] = ok ? xs[0][q] * win[j] : 0; im[j] = ok && xs[1] ? xs[1][q] * win[j] : 0; } F(re, im);
      /* two channels in one transform; running sums, so that a zone is two look-ups */
      for (let c = 0; c < xs.length; c++) { const S = P[c]; S[0] = G[0] = 0; for (let k = 0; k <= half; k++) { const m = (width - k) & (width - 1), sg = c ? -1 : 1, x = re[k] + sg * re[m], y = im[k] - sg * im[m], v = (xs[1] ? (x * x + y * y) / 4 : re[k] * re[k] + im[k] * im[k]) / sum; S[k + 1] = S[k] + v; if (tonal) G[k + 1] = G[k] + Math.log(v + 1e-12); }
        for (let z = 0; z < ZN; z++) { out[c][i * ZN + z] = (S[hi[z]] - S[lo[z]]) / (hi[z] - lo[z]) + 1e-12; if (tonal) { const [n0, n1] = near[z], w = n1 - n0, flat = 10 * Math.log10((S[n1] - S[n0]) / w + 1e-20) - (G[n1] - G[n0]) / w * 10 / Math.LN10; ton[i * ZN + z] = Math.max(ton[i * ZN + z], clamp((flat - 4) / 16, 0, 1)); } } }
    }
    return { out, ton };
  }
  function ear(xs, say) {
    const n = xs[0].length, count = n >> 8, slow = zones(xs, 4096, 1024, n >> 10, true); say?.(0.4); const fast = zones(xs, 512, GRID, count, false); say?.(0.8); const h = Array.from({ length: 16 }, (_, i) => 0.5 - 0.5 * Math.cos(TAU * (i + 1) / 17)), hs = h.reduce((a, v) => a + v, 0), sharp = FM.map((f) => clamp((f - 150) / 350, 0, 1));
    const spread = FM.map((_, i) => { const r = FM.map((_, j) => { const d = (i - j) / 2; return 10 ** ((d >= 0 ? -13 * d : 27 * d) / 10); }), t = r.reduce((a, v) => a + v, 0); return Float64Array.from(r, (v) => v / t); }), line = (z) => z < 4 ? 20 - 0.75 * z : z < 9 ? 17 - 1.6 * (z - 4) : z < 13 ? 9 - (z - 9) : 5, least = FM.map((_, i) => 10 ** (-line(i / 2) / 10)), quiet = FM.map((f, i) => { const k = Math.max(f, 20) / 1000; return Math.min(1e-4, 10 ** ((3.64 * k ** -0.8 - 6.5 * Math.exp(-0.6 * (k - 3.3) ** 2) + 1e-3 * k ** 4 - 96) / 10) * 800 / WD[i]); });
    const sumA = Array.from({ length: ZN }, () => new Float64Array(count + 1)), sumT = Array.from({ length: ZN }, () => new Float64Array(count + 1)), all = new Float32Array(count * ZN), A = new Float64Array(ZN), power = new Float64Array(ZN), was = new Float64Array(ZN);
    for (let c = 0; c < xs.length; c++) { was.fill(0); const S = slow.out[c], Q = fast.out[c]; for (let i = 0; i < count; i++) {
      const s0 = Math.min(i >> 2, (n >> 10) - 1) * ZN; for (let z = 0; z < ZN; z++) { let m = 0; for (let j = 0; j < 16; j++) { const q = i + 7 - j; if (q >= 0 && q < count) m += h[j] * Q[q * ZN + z]; } power[z] = S[s0 + z] * (sharp[z] ? clamp(Q[i * ZN + z] / (m / hs + 1e-12), 1e-4, 30) ** sharp[z] : 1); const t = slow.ton[s0 + z]; A[z] = power[z] * WD[z] * 10 ** (-(t * (14.5 + z / 2) + (1 - t) * 5.5) / 10); }
      for (let z = 0; z < ZN; z++) { const r = spread[z]; let v = 0; for (let j = Math.max(0, z - 12), e = Math.min(ZN, z + 8); j < e; j++) v += A[j] * r[j]; v /= WD[z]; v = Math.min(v, Math.max(power[z] * least[z], v * 1e-3)); v = Math.max(v, was[z] * 0.55); was[z] = v; all[i * ZN + z] += Math.max(v, quiet[z]) / xs.length; } } }
    for (let z = 0; z < ZN; z++) for (let i = 0; i < count; i++) { sumA[z][i + 1] = sumA[z][i] + all[i * ZN + z] ** -0.3; sumT[z][i + 1] = sumT[z][i] + slow.ton[Math.min(i >> 2, (n >> 10) - 1) * ZN + z]; }
    /* a block may not hide noise in its quiet part: the mean leans to the smallest */
    return (a, si) => { const N = W_SIZES[si], i0 = Math.max(0, Math.floor((a - N / 4) / GRID)), i1 = Math.max(Math.min(count, Math.ceil((a + N + N / 4) / GRID)), i0 + 1), Zs = ZONE[si]; return { allowed: Zs.map((z) => ((sumA[z][i1] - sumA[z][i0]) / (i1 - i0)) ** (-1 / 0.3)), ton: Zs.map((z) => (sumT[z][i1] - sumT[z][i0]) / (i1 - i0)) }; };
  }
  /* the ear forgives a lot in loud moments, but a loud wave costs few bits more when it is exact. `share` is how much of the song's power may be wrong in all: no wave may miss more than the level that adds up to it */
  function most(S, total, share) {
    const N = 2048, plan = Array.from({ length: total / N }, (_, i) => ({ a: i * N, N, si: 1 })), many = new Float64Array(400), power = new Float64Array(400); let all = 0; for (const s of S) if (s) for (const v of strengthsOf(s, plan)) { const p = v * v; if (p < 1e-14) continue; const j = clamp(Math.floor(200 + 10 * Math.log2(p) / 2), 0, 399); many[j]++; power[j] += p; all += p; }
    let under = 0, over = many.reduce((a, v) => a + v, 0), j = 0; for (; j < 399; j++) { const t = 2 ** ((j + 1 - 200) / 5); over -= many[j]; under += power[j]; if (under + over * t > share * all) break; } return 2 ** ((j - 200) / 5);
  }
  /* the cheapest way to cut every 4096 samples, by estimated bits */
  function blocks(S, hearing, total, gdb, say) {
    const g = 12 * 10 ** (gdb / 10), floor = 10000 * 2 ** (-gdb / 6), cost = W_SIZES.map((N, si) => { const plan = Array.from({ length: total / N }, (_, i) => ({ a: i * N, N, si })), X = S.filter(Boolean).map((s) => strengthsOf(s, plan)), out = new Float64Array(plan.length), E = W_EDGE[si]; plan.forEach(({ a }, i) => { const { allowed, ton } = hearing(a, si); let c = 0; for (let b = 0; b < COUNT[si]; b++) { const q = 1 / (g * allowed[b]); let v = 1; let bits = 0; for (const x of X) for (let k = E[b]; k < E[b + 1]; k++) { v *= 1 + x[a + k] ** 2 * q; if (v > 1e200) { bits += Math.log2(v); v = 1; } } bits = (bits + Math.log2(v)) / 2; c += (CENTRE[si][b] > floor && ton[b] < 0.35 ? 0.15 : 1) * bits + 10; } out[i] = c; }); say?.((si + 1) / 6); return out; });
    let best = Float64Array.from(cost[5]), plan = Array.from(best, () => [5]); for (let si = 4; si >= 0; si--) { const c = cost[si], next = new Float64Array(c.length); plan = Array.from(c, (v, i) => { const two = best[2 * i] + best[2 * i + 1]; next[i] = Math.min(v, two); return v <= two ? [si] : [...plan[2 * i], ...plan[2 * i + 1]]; }); best = next; }
    const out = []; let a = 0; for (const si of plan.flat()) { out.push({ a, N: W_SIZES[si], si }); a += W_SIZES[si]; } return out;
  }
  /* The walk is the reader in core.js with the pen instead of the eye: the same questions in
     the same order, so a reader predicts every bit as it was predicted here. */
  function waves(L, R, meta = {}, gdb = -3, say, exact = 0.01 * 2.4 ** ((gdb + 1) / 5)) {
    /* clear files are two streams, version 2: up to 16 kHz, and the rest up to 22 kHz, mirrored so that the same pen can write it */
    const n = L.length; let two = false; for (let i = 0; i < n && !two; i += 7) two = Math.abs(L[i] - R[i]) > 1e-5; const chans = two ? 2 : 1, total = Math.max(1, Math.ceil(n / 4096)) * 4096, S = [new Float32Array(total), two ? new Float32Array(total) : null];
    for (let i = 0; i < n; i++) if (two) { S[0][i] = (L[i] + R[i]) * HALF; S[1][i] = (L[i] - R[i]) * HALF; } else S[0][i] = L[i];
    const wide = gdb <= -12, part = (from, to) => say && ((v) => say(from + (to - from) * v)), low = stream(S, two, total, gdb, part(0, wide ? 0.76 : 1), 1, two ? [L, R] : [L], exact), high = wide && stream(low.X.map((x) => x && mirror(soundOf(above(x, low.plan), low.plan))), two, total, gdb + 10, part(0.76, 1), 100).bytes;
    const text = new TextEncoder().encode(JSON.stringify(meta)), at = 10 + text.length, p = new Uint8Array(at + low.bytes.length + (wide ? 4 + high.length : 0)), d = new DataView(p.buffer); p[0] = wide ? 2 : 1; p[1] = chans; d.setUint32(2, n, true); d.setUint16(6, 65535, true); d.setUint16(8, text.length, true); p.set(text, 10);
    if (wide) { d.setUint32(at, low.bytes.length, true); p.set(low.bytes, at + 4); p.set(high, at + 4 + low.bytes.length); } else p.set(low.bytes, at); return wrap("W", p);
  }
  function stream(S, two, total, gdb, say, hush, sides, exact) {
    const weigh = !!sides, chans = two ? 2 : 1, hears = weigh && ear(sides.map((x) => { const y = new Float32Array(total); y.set(x.subarray(0, total)); return y; }), say && ((v) => say(0.12 * v))), cap = weigh ? most(S, total, exact) / 10 ** (gdb / 10) : 0, listening = weigh && ((a, si) => { const h = hears(a, si); for (let b = 0; b < h.allowed.length; b++) h.allowed[b] = 1 / (1 / h.allowed[b] + 1 / cap); return h; }), plan = weigh ? blocks(S, listening, total, gdb, say && ((v) => say(0.12 + 0.13 * v))) : cut(S[0], S[1], total, gdb, say, hush), X = S.map((s) => s && strengthsOf(s, plan)), { SQUASH, STRETCH, RATE, LOG16, LIN, SIZE } = W_TABLES(), OFF = [0, 448, 12992, 21184, 28352, 35520], HASH = 46272; say?.(weigh ? 0.25 : 0.15); const from = weigh ? 0.25 : 0.15;
    /* the loudness above 3.5 kHz, 256 samples at a time: the same Butterworth filter as the engine, forwards and backwards */
    const high = weigh && new Float64Array(total >> 8).fill(1e-9); if (weigh) for (const x of sides) { const y = new Float64Array(total); y.set(x.subarray(0, total)); const K = Math.tan(Math.PI * 3500 / SR), run = () => { for (const Q of [0.5411961001461969, 1.3065629648763766]) { const d = 1 + K / Q + K * K, b0 = 1 / d, a1 = 2 * (K * K - 1) / d, a2 = (1 - K / Q + K * K) / d; let z1 = 0, z2 = 0; for (let i = 0; i < total; i++) { const v = y[i], o = b0 * v + z1; z1 = -2 * b0 * v - a1 * o + z2; z2 = b0 * v - a2 * o; y[i] = o; } } }; run(); y.reverse(); run(); y.reverse(); for (let i = 0; i < total; i++) high[i >> 8] += y[i] * y[i]; }
    const cells = new Int32Array(HASH + 262144).fill(2097152), seen = new Uint8Array(cells.length), weights = new Int32Array((448 + 80) * 6).fill(15728), cx = new Int32Array(6), inp = new Int32Array(6), ct = new Int32Array(6), out = new Uint8Array(total * chans * 2 + 4096); let lo = 0, hi = 4294967295, end = 0;
    const range = (p, bit) => { const d = hi - lo, mid = lo + (d >>> 16) * p + (((d & 65535) * p) >>> 16); if (bit) hi = mid; else lo = mid + 1; while (((lo ^ hi) & 0xFF000000) === 0) { out[end++] = hi >>> 24; lo = (lo << 8) >>> 0; hi = ((hi << 8) | 255) >>> 0; } };
    const put = (row, learn, bit) => { const w0 = row * 6; let dot = 0; for (let i = 0; i < 6; i++) { const s = STRETCH[cells[cx[i]] >> 10]; inp[i] = s; dot += weights[w0 + i] * s; } let d = Math.floor(dot / 65536); d = d > 2047 ? 2047 : d < -2047 ? -2047 : d; const p = SQUASH[d + 2048]; range(p, bit); const err = ((bit << 16) - p) * learn; for (let i = 0; i < 6; i++) { weights[w0 + i] += (inp[i] * err + 131072) >> 18; const c = cx[i], k = seen[c], v = cells[c] + ((((bit << 22) - cells[c]) >> 6) * RATE[k] >> 9); cells[c] = v < 64 ? 64 : v > 4194240 ? 4194240 : v; if (k < 250) seen[c] = k + 1; } return bit; };
    const side = (kind, node, bit) => { for (let i = 0; i < 6; i++) cx[i] = HASH + (Math.imul(ct[i] + 2048 + 4096 * (node + 64 * (i + 8 * kind)), 0x9E3779B9) >>> 14); return put(448 + kind * 8 + Math.min(node, 7), 14, bit ? 1 : 0); };
    const num = (kind, v) => { if (side(kind, 0, v === 0)) return; const neg = side(kind, 1, v < 0), m = Math.abs(v); for (let k = 1; k < 127; k++) if (side(kind, Math.min(2 + 2 * k, 60) + neg, k === m)) return; };
    const ask = (a, b, c, d, e, f) => { ct[0] = a; ct[1] = b; ct[2] = c; ct[3] = d; ct[4] = e; ct[5] = f; }, clip = (v, m) => v > m ? m : v < -m ? -m : v, lin = (r) => LIN[(r > 128 ? 128 : r < -128 ? -128 : r) + 128], small = (v) => { const s = SIZE[v] - 5; return s < 0 ? 0 : s > 7 ? 7 : s; };
    /* small files weigh every number: a little more error, or a few more bits? The predictor answers what each choice would cost, and learns nothing yet */
    const COST = Float32Array.from({ length: 4097 }, (_, v) => v ? 12 - Math.log2(v) : 13), guess = (row) => { const w0 = row * 6; let dot = 0; for (let i = 0; i < 6; i++) dot += weights[w0 + i] * STRETCH[cells[cx[i]] >> 10]; let d = Math.floor(dot / 65536); d = d > 2047 ? 2047 : d < -2047 ? -2047 : d; return SQUASH[d + 2048] >> 4; }, LAM = 0.15;
    const writeWaves = (N, si, on, own, last, older, mid, ch, q, level, x, step) => {
      const E = W_EDGE[si], sz = Math.min(si, 5); for (let b = 0; b < COUNT[si]; b++) {
        if (!on[b]) continue; const sb = own[b], z = W_SLOT[si][b] >> 1; for (let k = E[b]; k < E[b + 1]; k++) {
          const c1 = k > 0 ? lin(level[k - 1] - sb) : 8, c2 = k > 1 ? lin(level[k - 2] - sb) : 8, c3 = k > 2 ? lin(level[k - 3] - sb) : 8, p0 = lin(last[k] - sb), pa = k > 0 ? lin(last[k - 1] - sb) : p0, pb = k + 1 < N ? lin(last[k + 1] - sb) : p0, pc = k + 2 < N ? lin(last[k + 2] - sb) : pb, pd = k > 1 ? lin(last[k - 2] - sb) : pa, r0 = lin(older[k] - sb);
          const cur = 2 * c1 + c2, prv = pa + 2 * p0 + pb, t = SIZE[Math.floor((cur + prv) * 2 / 3)], far = SIZE[c3 + c2 + pc + pd + 2 * r0], other = ch ? 8 + Math.min(2 * mid[k] + (k ? mid[k - 1] : 0) + (k + 1 < N ? mid[k + 1] : 0), 7) : Math.min(SIZE[r0] >> 1, 7);
          const f1 = OFF[1] + SIZE[cur] * 28 + SIZE[prv], f2 = OFF[2] + (small(c1) * 8 + small(c2)) * 8 + small(p0), f3 = OFF[3] + z * 14 + (t >> 1), f4 = OFF[4] + other * 28 + t, f5 = OFF[5] + (sz * 28 + far) * 4 + Math.min(t >> 3, 3), best = Math.abs(q[k]);
          if (x) {
            const y = Math.abs(x[k]) / step[b], top = Math.min(Math.floor(y + 0.5), 900); let m0 = 0; if (top) {
              cx[0] = t; cx[1] = f1; cx[2] = f2; cx[3] = f3; cx[4] = f4; cx[5] = f5; let v = guess(t), least = y * y + LAM * COST[4096 - v], spent = COST[v] + 1;
              for (let m = 1; m <= top; m++) { let stop = 2, go = 0.3; if (m < 15) { cx[0] = m * 28 + t; cx[1] = m * 784 + f1; cx[2] = m * 512 + f2; cx[3] = m * 448 + f3; cx[4] = m * 448 + f4; cx[5] = m * 672 + f5; v = guess(m * 28 + t); stop = COST[4096 - v]; go = COST[v]; } if (m >= top - 1) { const d = y - (m - W_LAND[Math.min(m, 3) - 1]), all = d * d + LAM * (spent + stop); if (all < least) { least = all; m0 = m; } } spent += go; }
            } q[k] = x[k] < 0 ? -m0 : m0; level[k] = sb + LOG16[m0]; continue;
          }
          cx[0] = t; cx[1] = f1; cx[2] = f2; cx[3] = f3; cx[4] = f4; cx[5] = f5;
          if (put(t, 6, best > 0 ? 1 : 0)) { range(32768, q[k] < 0 ? 1 : 0); let m = 1; for (; m < 15; m++) { cx[0] = m * 28 + t; cx[1] = m * 784 + f1; cx[2] = m * 512 + f2; cx[3] = m * 448 + f3; cx[4] = m * 448 + f4; cx[5] = m * 672 + f5; if (!put(m * 28 + t, 6, best > m ? 1 : 0)) break; } if (m === 15) { const v = best - 14, w = 31 - Math.clz32(v); for (let i = 0; i < w; i++) range(32768, 1); if (w < 12) range(32768, 0); for (let i = w - 1; i >= 0; i--) range(32768, (v >> i) & 1); } }
          level[k] = sb + LOG16[best > 1023 ? 1023 : best];
        }
      }
    };
    const resize = (level, n0, N, o) => { if (n0 >= N) { const r = n0 / N; for (let k = 0; k < N; k++) { let m = level[k * r]; for (let j = 1; j < r; j++) if (level[k * r + j] > m) m = level[k * r + j]; o[k] = m; } } else { const r = N / n0; for (let k = 0; k < N; k++) o[k] = level[Math.floor(k / r)]; } };
    let seed = 12345; const r3 = Math.sqrt(3), heard = (q, on, v, gap, si, x, z, first) => {
      const N = W_SIZES[si], E = W_EDGE[si]; for (let b = 0; b < COUNT[si]; b++) {
        const a = E[b], e = E[b + 1], o = a >= first && !on[b] ? z : x; let amp = v[b] > 0 || on[b] ? 2 ** (v[b] / 4 - 17) : 0, power = 1e-20, lift = 1;
        if (on[b]) { let used = 0, held = 1e-20; for (let k = a; k < e; k++) { const m = Math.abs(q[k]); if (m) { used++; held += (m - W_LAND[Math.min(m, 3) - 1]) ** 2; } } lift = Math.min(1.41, Math.sqrt(1 + W_LIFT * Math.max((e - a - used) * (Math.min(0.17, 0.045 + 0.55 * used / (e - a)) - W_FILL[gap] ** 2), 0) / held)); }
        for (let k = a; k < e; k++) { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; const u = (seed / 2147483648 - 1) * r3; if (on[b]) { const m = Math.abs(q[k]); if (m) { const w = (m - W_LAND[Math.min(m, 3) - 1]) * amp * lift; o[k] = q[k] > 0 ? w : -w; } else o[k] = u * amp * W_FILL[gap] * ((k === 0 || q[k - 1] === 0) && (k + 1 >= N || q[k + 1] === 0) ? 1 : 0.5); } else { o[k] = u; power += u * u; } }
        if (!on[b]) { amp /= Math.sqrt(power / (e - a)); for (let k = a; k < e; k++) o[k] *= amp; }
      }
    };
    const memory = [], length = [], kept = [], wasOn = [], wasGap = [1, 1], wasApart = new Int32Array(W_SLOTS); for (let c = 0; c < chans; c++) { memory.push([new Int32Array(4096).fill(-999), new Int32Array(4096).fill(-999)]); length.push([4096, 4096]); kept.push([new Int32Array(W_SLOTS).fill(40), new Int32Array(W_SLOTS).fill(40), new Int32Array(W_SLOTS)]); wasOn.push(new Int32Array(W_SLOTS)); }
    let before = 1, wasShaped = 0, told = 0;
    for (let i = 0; i < plan.length;) {
      const top = Math.floor(plan[i].a / 4096) * 4096, group = []; while (i < plan.length && plan[i].a < top + 4096) group.push(plan[i++]);
      { let g = 0; const todo = [0]; while (todo.length) { const si = todo.pop(), split = group[g].si > si; if (si < 5) { ask(0, si, si * 8 + before, before, 0, 0); side(8, 0, split); } if (split) todo.push(si + 1, si + 1); else { before = si; g++; } } }
      for (const { a, N, si } of group) {
        const bands = COUNT[si], E = W_EDGE[si], first = Math.floor(2000 * 2 * N / SR), S0 = W_SLOT0[si], S1 = W_SLOT1[si], SL = W_SLOT[si], { e: loud, allowed, ton } = weigh ? listening(a, si) : hidden(X[0], X[1], a, si, hush), apart = new Int32Array(bands), moved = new Int32Array(bands), W = [], Z = []; let midOn = new Int32Array(bands), mid = new Int32Array(N);
        if (N >= 512) {
          /* hiss is noise with a loudness of its own every 256 samples, in steps of 3 dB, so that a hi-hat stays a tick */
          let e = null; if (weigh) { const parts = N >> 8, at = a >> 8; let sum = 0; for (let i = 0; i < parts; i++) sum += high[at + i]; e = Array.from({ length: parts }, (_, i) => clamp(Math.round(Math.log2(high[at + i] * parts / sum)), -8, 5)); if (Math.max(...e) - Math.min(...e) < 2 || !e.some((v) => v)) e = null; }
          ask(0, wasShaped, si, 0, 0, 0); wasShaped = side(6, 0, e ? 1 : 0); if (e) { let p1 = 0, p2 = 0; e.forEach((v, i) => { ask(0, p1, i, p1 * 32 + p2, 0, 1); num(7, v - p1); p2 = p1; p1 = v; }); }
        }
        const T = X.map((x) => x && Float64Array.from(x.subarray(a, a + N))), gain = [new Float64Array(bands).fill(1), new Float64Array(bands).fill(1)];
        const texture = 10000 * 2 ** (-gdb / 6), loudest = (1 + 20 * exact) * cap * 10 ** (gdb / 10), finer = new Int32Array(bands), pair = (b, was) => {
          const e0 = E[b], e1 = E[b + 1], step = 2 ** (clamp(stepOf(allowed[b], gdb), 1, 120) / 4 - 17), unheard = step * step / 12; let mm = 1e-20, ms = 0; for (let k = e0; k < e1; k++) { mm += T[0][k] ** 2; ms += T[0][k] * T[1][k]; } const slope0 = clip(Math.round(8 * ms / mm), 8) / 8; let rest = 0; for (let k = e0; k < e1; k++) rest += (T[1][k] - slope0 * T[0][k]) ** 2;
          finer[b] = Math.round(2 * Math.log2((2 - Math.min(1, rest / (e1 - e0) / unheard)) / (1 + Math.abs(slope0)) ** 2)); const s0 = step * 2 ** (finer[b] / 4); let as2 = 0, lr = 0; for (let k = e0; k < e1; k++) { const m = T[0][k], d = T[1][k] - slope0 * m, l = (m + T[1][k]) * HALF, r = (m - T[1][k]) * HALF; as2 += Math.log2((1 + (m / s0) ** 2) * (1 + (d / step) ** 2)); lr += Math.log2((1 + (l / step) ** 2) * (1 + (r / step) ** 2)); } if (CENTRE[si][b] > texture && ton[b] < 0.35) return false; if (lr + (was ? -4 : 8) < as2) { finer[b] = 0; return true; } return false;
        };
        if (two) for (let b = 0, o1 = 0; b < bands; b++) {
          let el = 0, er = 0; for (let k = E[b]; k < E[b + 1]; k++) { const l = T[0][k] + T[1][k], r = T[0][k] - T[1][k]; el += l * l; er += r * r; } const w = 2 * (E[b + 1] - E[b]), lean = Math.max(el, er) / (Math.min(el, er) + 1e-12), own = weigh ? pair(b, wasApart[SL[b]]) : Math.max(el, er) / w > BANDS[si][b].quiet * hush && lean > (wasApart[SL[b]] ? 9 : 16);
          const w0 = wasApart[SL[b]]; ask(w0 * 2 + o1, SL[b] * 4 + w0 * 2 + o1, si * 4 + w0 * 2 + o1, wasApart[S1[b]] * 4 + w0 * 2 + o1, w0, wasOn[0][SL[b]] * 2 + w0); o1 = apart[b] = side(9, 0, own); for (let j = S0[b]; j <= S1[b]; j++) wasApart[j] = o1;
          if (o1) { for (let k = E[b]; k < E[b + 1]; k++) { const l = (T[0][k] + T[1][k]) * HALF, r = (T[0][k] - T[1][k]) * HALF; T[0][k] = l; T[1][k] = r; } if (!weigh) { gain[0][b] = el / w / (loud[b] + 1e-14); gain[1][b] = er / w / (loud[b] + 1e-14); } }
        }
        for (let ch = 0; ch < chans; ch++) {
          const x = T[ch], on = new Int32Array(bands), v = new Int32Array(bands), own = new Int32Array(bands), lean = new Int32Array(bands), q = new Int32Array(N), level = new Int32Array(N).fill(-999), last = new Int32Array(N), older = new Int32Array(N), K = kept[ch]; resize(memory[ch][0], length[ch][0], N, last); resize(memory[ch][1], length[ch][1], N, older); let left = 0, holes = 0;
          if (weigh) {
            const step = new Float64Array(bands), mute = (power, sl, b) => { if (power < 1e-13) return 0; const w = clamp(Math.round(4 * (0.5 * Math.log2(power) + 17)), 1, 120), was = K[1][sl], half2 = 0.5 * step[b] ** 2; return was > 0 && (Math.abs(w - was) <= (CENTRE[si][b] > 4000 ? 0 : 1) + (si < 3 ? 0 : 1) + (E[b + 1] - E[b] <= 12 ? 1 : 0) || (power * 12 < half2 && 4 ** (was / 4 - 17) * 12 < half2)) ? was : w; };
            for (let b = 0; b < bands; b++) {
              const sl = SL[b], e0 = E[b], e1 = E[b + 1], goal = clamp(stepOf(allowed[b], gdb) + (ch ? 0 : finer[b]), 1, 120), may = CENTRE[si][b] > texture && ton[b] < 0.35;
              /* what the middle already says about the side; a new slope has to earn its bits */
              if (ch && !apart[b]) { let c = 0, m2 = 1e-20, x2 = 0; for (let k = e0; k < e1; k++) { const m = W[0][k] + Z[0][k]; c += x[k] * m; m2 += m * m; x2 += x[k] ** 2; } const w0 = K[2][sl], after = (w) => x2 - w / 4 * c + (w / 8) ** 2 * m2, unheard = 4 ** (goal / 4 - 17) / 12 * (e1 - e0); let w = clip(Math.round(8 * c / m2), 8); if (si > 3 || after(w0) <= after(w) + unheard) w = w0; else if (x2 <= after(w) + unheard) w = 0; lean[b] = w; if (w) for (let k = e0; k < e1; k++) x[k] -= w / 8 * (W[0][k] + Z[0][k]); }
              let v0 = goal, most = 0, power = 0; if (Math.abs(v0 - K[0][sl]) <= 1 + (si < 2 ? 0 : si < 4 ? 1 : 2)) v0 = K[0][sl]; for (let k = e0; k < e1; k++) { power += x[k] ** 2; most = Math.max(most, Math.abs(x[k])); } while (most > 250 * 2 ** (v0 / 4 - 17) && v0 < 120) v0++;
              step[b] = 2 ** (v0 / 4 - 17); own[b] = 4 * v0; v[b] = v0; let noise = may && power / (e1 - e0) < loudest; if (noise) { let lg = 0; const m = power / (e1 - e0); for (let k = e0; k < e1; k++) lg += Math.log10(x[k] ** 2 + 1e-6 * m + 1e-30); noise = 10 * (Math.log10(m + 1e-30) - lg / (e1 - e0)) <= 5.5 + Math.min(5, 28 / Math.sqrt(e1 - e0)); } on[b] = most > 0.62 * step[b] && !noise ? 1 : 0; if (!on[b]) { v[b] = mute(power / (e1 - e0), sl, b); level.fill(v[b] ? 4 * v[b] - 5 : -999, e0, e1); }
            }
            writeWaves(N, si, on, own, last, older, mid, ch, q, level, x, step);
            for (let b = 0; b < bands; b++) if (on[b]) { const e0 = E[b], e1 = E[b + 1]; let used = 0, zero = 0, power = 0; for (let k = e0; k < e1; k++) { power += x[k] ** 2; if (q[k]) used++; else zero += x[k] ** 2; } if (used) { left += zero / step[b] ** 2; holes += e1 - e0 - used; } else { on[b] = 0; v[b] = mute(power / (e1 - e0), SL[b], b); } } level.fill(-999);
          } else for (let b = 0; b < bands; b++) {
            const sl = SL[b], e0 = E[b], e1 = E[b + 1]; if (ch && !apart[b]) { if (si > 3) lean[b] = K[2][sl]; else { let c = 0, p = 1e-12; for (let k = e0; k < e1; k++) { c += x[k] * W[0][k]; p += W[0][k] ** 2; } c = clip(8 * c / p, 8); lean[b] = Math.abs(c - K[2][sl]) < 0.8 ? K[2][sl] : Math.round(c); } if (lean[b]) for (let k = e0; k < e1; k++) x[k] -= lean[b] / 8 * W[0][k]; }
            const want = clamp(stepOf(Math.max(BANDS[si][b].quiet * hush, allowed[b] * gain[ch][b]), gdb), 0, 120), amp = 2 ** (want / 4 - 17); let used = 0, most = 0, power = 0; for (let k = e0; k < e1; k++) { const m = Math.abs(x[k]) / amp; power += x[k] ** 2; if (m > most) most = m; const u = m < 0.63 ? 0 : Math.max(1, Math.floor(m + 0.41)); if (u) { used += u; q[k] = x[k] < 0 ? -u : u; } }
            if (used && !(used === 1 && most < 0.86 && e1 - e0 > 6)) { on[b] = 1; v[b] = want; if (e0 >= first) for (let k = e0; k < e1; k++) if (!q[k]) { left += (x[k] / amp) ** 2; holes++; } } else { q.fill(0, e0, e1); const rms = Math.sqrt(power / (e1 - e0)); v[b] = e0 >= first && rms ** 2 > 0.5 * BANDS[si][b].quiet * hush ? clamp(Math.round(4 * (Math.log2(rms * 0.9) + 17)), 0, 120) : 0; }
          }
          let gap = 1; if (si <= 3) { const r = holes ? Math.sqrt(left / holes) * (weigh ? 0.5 : 0.72) : 0.14; gap = r < 0.07 ? 0 : r < 0.2 ? 1 : r < 0.33 ? 2 : 3; const g0 = wasGap[ch]; ask(0, g0, g0 * 8 + si, ch, ch * 4 + g0, 0); const h = side(4, 0, gap >> 1); ct[5] = h; side(4, 1 + h, gap & 1); wasGap[ch] = gap; }
          for (let b = 0, on1 = 0, d1 = 0, d2 = 0; b < bands; b++) {
            const sl = SL[b], t0 = wasOn[ch][sl], t1 = wasOn[ch][S1[b]], o = on[b]; ask(t0 * 4 + on1 * 2 + t1, sl * 4 + t0 * 2 + on1, si * 4 + t0 * 2 + on1, (ch ? midOn[b] : 2) * 4 + t0 * 2 + on1, sl * 8 + si, ch * 2 + t0); side(ch, 0, o);
            if (ch && !apart[b] && si <= 3) { const w0 = K[2][sl]; ask(w0, o * 32 + w0, sl, si * 2 + o, (b ? lean[b - 1] : 0) * 32 + w0, 0); num(5, lean[b] - w0); }
            const s0 = K[o ? 0 : 1][sl], da = clip(d1, 9), db = clip(d2, 9), lo_ = clip(b && on[b - 1] === o ? v[b - 1] - s0 : 99, 12); ask(da * 2 + o, (da * 32 + lo_) * 2 + o, sl * 2 + o, (moved[b] * 32 + da) * 2 + o, (db * 32 + da) * 2 + o, (si * 32 + da) * 2 + o); const d = v[b] - s0; num(3 - o, d);
            d2 = d1; d1 = d; moved[b] = clip(d, 9); on1 = o; own[b] = 4 * v[b]; for (let j = S0[b]; j <= S1[b]; j++) { K[o ? 0 : 1][j] = v[b]; wasOn[ch][j] = o; if (!apart[b]) K[2][j] = lean[b]; } if (!o) level.fill(v[b] ? 4 * v[b] - 5 : -999, E[b], E[b + 1]);
          }
          writeWaves(N, si, on, own, last, older, mid, ch, q, level); const y = new Float64Array(N), z = new Float64Array(N); heard(q, on, v, gap, si, y, z, first); W.push(y); Z.push(z);
          memory[ch].reverse(); length[ch][1] = length[ch][0]; length[ch][0] = N; memory[ch][0].set(level); if (!ch) { midOn = on; mid = q.map(Math.abs); }
        }
      }
      if (say && top / total > told + 0.02) { told = top / total; say(from + (1 - from) * told); }
    }
    for (let i = 24; i >= 0; i -= 8) out[end++] = (lo >>> i) & 255;
    return { bytes: out.slice(0, end), plan, X };
  }
  const wrap = (kind, p) => { const f = new Uint8Array(8 + p.length); f.set([77, 50, 77, kind.charCodeAt(0)]); new DataView(f.buffer).setUint32(4, crc32(p), true); f.set(p, 8); return f; };
  const squeeze = async (stream, bytes) => new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(stream)).arrayBuffer());
  /* a sheet of text as an .m2m file, and back */
  const seal = async (text) => { const z = await squeeze(new CompressionStream("deflate-raw"), new TextEncoder().encode(text)), p = new Uint8Array(1 + z.length); p[0] = 1; p.set(z, 1); return wrap("T", p); };
  const unseal = async (f) => { const p = f.subarray(8); if (crc32(p) !== new DataView(f.buffer, f.byteOffset).getUint32(4, true)) throw new Error("This .m2m file is damaged."); if (p[0] !== 1) throw new Error("This file was made by a newer version."); return new TextDecoder().decode(await squeeze(new DecompressionStream("deflate-raw"), p.slice(1))); };

  /* ================= strike: sounds that ring out, e to the power ================= */
  const turns = {}, fft = (n) => turns[n] ||= (() => { const c = Float64Array.from({ length: n / 2 }, (_, i) => Math.cos(TAU * i / n)), s = Float64Array.from({ length: n / 2 }, (_, i) => -Math.sin(TAU * i / n)), rev = new Uint32Array(n), bits = Math.log2(n); for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b); rev[i] = r; } return (re, im) => { for (let i = 0; i < n; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } } for (let m = 2; m <= n; m <<= 1) { const h = m >> 1, st = n / m; for (let i = 0; i < n; i += m) for (let j = 0, w = 0; j < h; j++, w += st) { const p = i + j, q = p + h, a = re[q] * c[w] - im[q] * s[w], b = re[q] * s[w] + im[q] * c[w]; re[q] = re[p] - a; im[q] = im[p] - b; re[p] += a; im[p] += b; } } }; })();
  function slower(x, q) { const half = 8 * q, h = new Float64Array(2 * half + 1), cut2 = 0.84 / q; let sum = 0; for (let i = -half; i <= half; i++) { const v = (i ? Math.sin(Math.PI * cut2 * i) / (Math.PI * i) : cut2) * (0.5 + 0.5 * Math.cos(Math.PI * i / (half + 1))); h[i + half] = v; sum += v; } const y = new Float64Array(Math.ceil(x.length / q)); for (let j = 0; j < y.length; j++) { const m = j * q; let s = 0; for (let i = Math.max(-half, -m), e = Math.min(half, x.length - 1 - m); i <= e; i++) s += h[i + half] * x[m + i]; y[j] = s / sum; } return y; }
  /* a line fades in and out so that it does not click; low notes need longer */
  const fadeOf = (f) => f < 330 ? 0.012 : f < 1350 ? 0.005 : 0.003, BEND = Float64Array.from({ length: 1025 }, (_, i) => 0.5 - 0.5 * Math.cos(Math.PI * i / 1024)), gate = (t, a, b, w) => { const x = (t - a) / w + 0.5, y = (b - t) / w + 0.5; return (x >= 1 ? 1 : x <= 0 ? 0 : BEND[Math.round(x * 1024)]) * (y >= 1 ? 1 : y <= 0 ? 0 : BEND[Math.round(y * 1024)]); };
  function ring(L, R, l) {
    const w = fadeOf(l.f), n = L.length, i0 = Math.max(0, Math.ceil((l.t0 - w / 2) * SR)), i1 = Math.min(n - 1, Math.floor((l.t1 + w / 2) * SR)), g = Math.exp(-l.k / SR), rr = g * Math.cos(TAU * l.f / SR), ri = g * Math.sin(TAU * l.f / SR), T = i0 / SR - l.t0, A = l.a * Math.exp(-l.k * T), ea = Math.ceil((l.t0 + w / 2) * SR), eb = Math.floor((l.t1 - w / 2) * SR), gl = 1 - (l.pan || 0), gr = 1 + (l.pan || 0); let zr = A * Math.cos(TAU * l.f * T + l.p), zi = A * Math.sin(TAU * l.f * T + l.p);
    for (let i = i0; i <= i1; i++) { const v = i < ea || i > eb ? zr * gate(i / SR, l.t0, l.t1, w) : zr; L[i] += v * gl; if (R !== L) R[i] += v * gr; const t = zr * rr - zi * ri; zi = zr * ri + zi * rr; zr = t; }
  }
  /* noise between two pitches, the same grains every time: a loop of three seconds */
  const HISS = 131072, hisses = {}; function hiss(a, b) { const key = a + "," + b; if (hisses[key]) return hisses[key]; const re = new Float64Array(HISS), im = new Float64Array(HISS), k0 = Math.max(1, Math.round(a * HISS / SR)), k1 = Math.min(HISS / 2 - 1, Math.round(b * HISS / SR)); let s = (1 + Math.round(a) * 65537 + Math.round(b)) >>> 0; for (let k = k0; k < k1; k++) { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; const p = TAU * s / 4294967296; re[k] = re[HISS - k] = Math.cos(p); im[k] = Math.sin(p); im[HISS - k] = -im[k]; } fft(HISS)(re, im); let e = 0; for (const v of re) e += v * v; const g = 1 / Math.sqrt(e / HISS + 1e-30); return hisses[key] = Float32Array.from(re, (v) => v * g); }
  function rush(L, R, l) { const w = 0.002, h = hiss(l.lo, l.hi), i0 = Math.max(0, Math.ceil((l.t0 - w / 2) * SR)), i1 = Math.min(L.length - 1, Math.floor((l.t1 + w / 2) * SR)), g = Math.exp(-l.k / SR), ea = Math.ceil((l.t0 + w / 2) * SR), eb = Math.floor((l.t1 - w / 2) * SR); let a = l.a * Math.exp(-l.k * (i0 / SR - l.t0)); for (let i = i0; i <= i1; i++) { const v = h[i & (HISS - 1)] * (i < ea || i > eb ? a * gate(i / SR, l.t0, l.t1, w) : a); L[i] += v; if (R !== L) R[i] += v; a *= g; } }

  const RANGES = [{ q: 16, lo: 28, hi: 330, win: 320, hop: 40, most: 4 }, { q: 4, lo: 330, hi: 1350, win: 640, hop: 128, most: 6 }, { q: 2, lo: 1350, hi: 7000, win: 512, hop: 192, most: 7 }], HISSES = [[1200, 2600], [2600, 5200], [5200, 9500], [9500, 16000]];
  /* one stretch of a song: the sounds that begin in its first `span` samples. `mid` and `sd` hold its middle and its side, and a little of what follows */
  function stretch(mid, sd, span, louds, most) {
    const n = mid.length, lines = [];
    RANGES.forEach((g, part) => {
      const rate = SR / g.q, r = slower(mid, g.q), s = sd && slower(sd, g.q), N = 1024, F = fft(N), W = g.win, hann = Float64Array.from({ length: W }, (_, i) => 0.5 - 0.5 * Math.cos(TAU * (i + 0.5) / W)), norm = 4 / W, bin = rate / N, b0 = Math.ceil(g.lo / bin), b1 = Math.floor(g.hi / bin), re = new Float64Array(N), im = new Float64Array(N), P = new Float64Array(N / 2 + 1), fade = fadeOf((g.lo + g.hi) / 2) * rate, far = Math.max(2, 2.1 * N / W); let loud = louds[part];
      /* one pitch, looked at through a soft window around sample c */
      const look = (c, f) => { let a = c - W / 2, x = 0, y = 0; const w = TAU * f / rate, cr = Math.cos(w), ci = -Math.sin(w); let zr = Math.cos(w * a), zi = -Math.sin(w * a); for (let i = 0; i < W; i++, a++) { if (a >= 0 && a < r.length) { const v = r[a] * hann[i]; x += v * zr; y += v * zi; } const t = zr * cr - zi * ci; zi = zr * ci + zi * cr; zr = t; } return [x * norm, y * norm]; };
      for (let c = 0; c < Math.min(r.length, span / g.q); c += g.hop) {
        re.fill(0); im.fill(0); for (let i = 0; i < W; i++) { const a = c - W / 2 + i; if (a >= 0 && a < r.length) re[i] = r[a] * hann[i]; } F(re, im); let top = 0; for (let b = b0 - 1; b <= b1 + 1; b++) { P[b] = Math.hypot(re[b], im[b]) * norm; if (P[b] > top) top = P[b]; } loud = Math.max(top, loud * 0.985); const least = Math.max(4e-4, 0.05 * top, 0.022 * loud), peaks = []; for (let b = b0; b <= b1; b++) if (P[b] > least && P[b] > P[b - 1] && P[b] >= P[b + 1]) peaks.push(b); peaks.sort((x, y) => P[y] - P[x]); const taken = [];
        for (const b of peaks) {
          if (taken.length >= g.most) break; if (taken.some((x) => Math.abs(x - b) < far)) continue; taken.push(b); const la = Math.log(P[b - 1] + 1e-12), lb = Math.log(P[b]), lc = Math.log(P[b + 1] + 1e-12); let f = (b + 0.5 * (la - lc) / (la - 2 * lb + lc || 1)) * bin; if (f < g.lo || f >= g.hi) continue;
          const z0 = look(c, f), m0 = Math.hypot(...z0), z1 = look(c + g.hop, f), m1 = Math.hypot(...z1); if (m0 < least * 0.8 || (m1 > 1.16 * m0 && c + g.hop < r.length)) continue;     // still growing: wait for its top
          /* follow it while it rings evenly */
          const lm = [Math.log(m0)], ph = [Math.atan2(z0[1], z0[0])], go = 2 * g.hop, most = Math.min(Math.ceil(2.5 * rate / go), Math.floor((r.length - c) / go)); let slope2 = 0, drift = 0, base = lm[0], start = ph[0], j = 1;
          for (; j < most; j++) { const z = look(c + j * go, f), m = Math.hypot(...z), l = Math.log(m + 1e-12); let p = Math.atan2(z[1], z[0]); const guess = ph[j - 1] + (j > 1 ? drift : 0); p += TAU * Math.round((guess - p) / TAU); if (l > lm[j - 1] + 0.3 || l < lm[0] - 2.6 || (j > 1 && Math.abs(p - guess) > 0.75) || (j > 3 && Math.abs(l - base - slope2 * j) > 0.5)) break; lm.push(l); ph.push(p);
            let sw = 0, sj = 0, sjj = 0, sl = 0, sjl = 0, sp = 0, sjp = 0; for (let i = 0; i <= j; i++) { const w = Math.exp(2 * (lm[i] - lm[0])) + 0.02; sw += w; sj += w * i; sjj += w * i * i; sl += w * lm[i]; sjl += w * i * lm[i]; sp += w * ph[i]; sjp += w * i * ph[i]; } const D = sw * sjj - sj * sj; slope2 = (sw * sjl - sj * sl) / D; base = (sl - slope2 * sj) / sw; drift = (sw * sjp - sj * sp) / D; start = (sp - drift * sj) / sw; }
          f += drift * rate / (TAU * go); const k = clamp(-slope2 * rate / go, -15, 160);
          /* where it really began: back through short pieces, to the first strong one */
          const piece = W >> 3, w0 = TAU * f / rate; let t0 = c; for (let i = 1; i <= 4; i++) { let x = 0, y = 0; for (let a = c - i * piece, e = a + piece; a < e; a++) if (a >= 0) { x += r[a] * Math.cos(w0 * a); y += r[a] * Math.sin(w0 * a); } if (Math.hypot(x, y) * 2 / piece < 0.5 * m0) break; t0 = c - i * piece; } t0 = Math.max(0, t0); const t1 = Math.min(r.length - 1, c + (j - 1) * go + W / 4); if (t1 - t0 < W / 5) continue;
          const i0 = Math.max(0, Math.ceil(t0 - fade / 2)), i1 = Math.min(r.length - 1, Math.floor(t1 + fade / 2)), len = i1 - i0 + 1, C = new Float64Array(len), S = new Float64Array(len); let cc = 0, ss = 0, cs = 0, rc = 0, rs = 0; const T = i0 - t0, e0 = Math.exp(-k * T / rate), g1 = Math.exp(-k / rate), cr = g1 * Math.cos(w0), ci = g1 * Math.sin(w0); let zr = e0 * Math.cos(w0 * T), zi = e0 * Math.sin(w0 * T); for (let i = 0; i < len; i++) { const a = i0 + i, e = a < t0 + fade / 2 || a > t1 - fade / 2 ? gate(a, t0, t1, fade) : 1, x = C[i] = e * zr, y = S[i] = e * zi, t = zr * cr - zi * ci; zi = zr * ci + zi * cr; zr = t; cc += x * x; ss += y * y; cs += x * y; rc += r[a] * x; rs += r[a] * y; } const D = cc * ss - cs * cs; if (D < 1e-12) continue; const x = (rc * ss - rs * cs) / D, y = (rs * cc - rc * cs) / D, a = Math.hypot(x, y); if (a < least * 0.45 || a > 2) continue;
          let e = 1e-12, es = 0; for (let i = 0; i < len; i++) { const v = x * C[i] + y * S[i]; r[i0 + i] -= v; if (s) { e += v * v; es += v * s[i0 + i]; } } lines.push({ a, k, f, p: Math.atan2(-y, x), t0: t0 / rate, t1: t1 / rate, pan: s ? clamp(-es / e, -1, 1) : 0 });
        }
      }
      louds[part] = loud;
    });
    /* what is left has no pitch: rushes of noise that die away */
    const rest = Float32Array.from(mid), back = new Float32Array(n); for (const l of lines) ring(back, back, { ...l, pan: 0 }); for (let i = 0; i < n; i++) rest[i] -= back[i]; const noise = [];
    { const N = 512, H = 256, F = fft(N), hann = Float64Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos(TAU * (i + 0.5) / N)), M = Math.floor(span / H), env = HISSES.map(() => new Float64Array(M)), re = new Float64Array(N), im = new Float64Array(N); for (let j = 0; j < M; j++) { for (let i = 0; i < N; i++) { const a = j * H + i - N / 2; re[i] = a >= 0 && a < n ? rest[a] * hann[i] : 0; } im.fill(0); F(re, im); HISSES.forEach(([lo, hi], b) => { let e = 0; for (let k = Math.round(lo * N / SR); k < Math.round(hi * N / SR); k++) e += re[k] ** 2 + im[k] ** 2; env[b][j] = 2 * e / (N * N * 0.375); }); }
      env.forEach((e, b) => { const l = Float64Array.from(e, (_, j) => 0.5 * Math.log((e[j - 1] ?? e[j]) * 0.25 + e[j] * 0.5 + (e[j + 1] ?? e[j]) * 0.25 + 1e-12)); let j = 0; while (j < M) { if (l[j] < -7.6) { j++; continue; } let e2 = j + 1, A = l[j], B = 0; while (e2 < M && e2 - j < 170) { const m = e2 - j + 1; let sj = 0, sjj = 0, sl = 0, sjl = 0; for (let i = 0; i < m; i++) { sj += i; sjj += i * i; sl += l[j + i]; sjl += i * l[j + i]; } const nb = (m * sjl - sj * sl) / (m * sjj - sj * sj), na = (sl - nb * sj) / m; if (l[e2] > l[e2 - 1] + 0.42 || Math.abs(l[e2] - (m > 3 ? A + B * (m - 1) : l[e2])) > 0.55 || l[e2] < -8.2) break; A = na; B = nb; e2++; } const t0 = Math.max(0, (j - 0.5) * H / SR), t1 = (e2 - 0.5) * H / SR, k = clamp(-B * SR / H, -40, 300); noise.push({ a: Math.exp(A - B * 0.5), k, lo: HISSES[b][0], hi: HISSES[b][1], t0, t1 }); j = e2; } }); }
    /* keep the lines that matter most to the ear */
    const worth = (l) => { const d = l.t1 - l.t0, e = Math.abs(l.k) < 0.5 ? d : (1 - Math.exp(-2 * l.k * d)) / (2 * l.k), f = l.f || (l.lo + l.hi) / 2; return l.a ** 2 * e * (l.f ? 1 : 0.6) * (0.25 + Math.min(1, f / 700)) / (1 + (f / 9000) ** 2); }, keep = (a, m) => a.sort((x, y) => worth(y) - worth(x)).slice(0, m), part = Math.min(noise.length, Math.round(most * 0.36)); return [...keep(lines, most - part), ...keep(noise, part)].sort((x, y) => x.t0 - y.t0);
  }
  /* a whole song, six seconds at a time, so that the first lines are there at once. What a stretch found is taken out of the song: a note that rings on is not written twice */
  function lines(L, R, name = "", perSecond = 110, say, out) {
    const n = L.length, mid = new Float32Array(n), sd = new Float32Array(n), SPAN = 6 * SR, louds = [0, 0, 0], all = [], secs = n / SR; let wide = 0, power = 1e-12; for (let i = 0; i < n; i++) { mid[i] = (L[i] + R[i]) / 2; power += mid[i] ** 2; wide = Math.max(wide, Math.abs(sd[i] = (L[i] - R[i]) / 2)); }
    const head = `# Music2Math score. Every line is one sound; add them all. t is in seconds.\n# length ${secs.toFixed(2)}\n${name ? `# name ${name.replace(/\s+/g, " ")}\n` : ""}`; out?.(head);
    for (let a = 0; a < n; a += SPAN) {
      const b = Math.min(n, a + SPAN), z = Math.min(n, b + 1.3 * SR | 0); let p = 0; for (let i = a; i < b; i++) p += mid[i] ** 2; const loud = clamp(Math.sqrt(p / (b - a) / (power / n)), 0.2, 1.2), found = stretch(mid.slice(a, z), wide > 1e-4 ? sd.slice(a, z) : null, b - a, louds, Math.ceil(perSecond * (b - a) / SR * loud));
      for (const l of found) { l.t0 += a / SR; l.t1 = Math.min(secs, l.t1 + a / SR); if (l.f) { ring(mid, mid, { ...l, a: -l.a, pan: 0 }); if (wide > 1e-4 && l.pan) ring(sd, sd, { ...l, a: l.a * l.pan, pan: 0 }); } }
      const part = found.map(write); all.push(...part); say?.(b / n); out?.(part.join("\n") + "\n");
    }
    return { text: head + all.join("\n") + "\n", count: all.length };
  }
  function strike(L, R, name, perSecond, say, out) { const s = lines(L, R, name, perSecond, say && ((v) => say(0.85 * v)), out); return { text: s.text, lines: s.count, ...sheet(s.text, L.length, say && ((v) => say(0.85 + 0.15 * v))) }; }
  const signed = (v, d) => (v < 0 ? "-" : "+") + Math.abs(v).toFixed(d);
  /* numbers are rounded first and the start angle follows, so the text itself is what you hear */
  function write(l) { const t0 = +l.t0.toFixed(3), d = t0 - l.t0, T = `(t-${t0})`, when = `*(${t0}<t<${+l.t1.toFixed(3)})`, k = +l.k.toFixed(1), a = +(l.a * Math.exp(-l.k * d)).toPrecision(3); if (l.lo) return `${a}*exp(${-k}*${T})*noise(${l.lo},${l.hi})${when}`; const f = +l.f.toFixed(2); let p = (l.p + TAU * l.f * d) % TAU; if (p < 0) p += TAU; return `${a}*exp(${-k}*${T})*cos(2*pi*${f}*${T}${signed(p, 2)})${when}${Math.abs(l.pan) > 0.04 ? ` # pan ${l.pan.toFixed(2)}` : ""}`; }

  /* ================= moments: the whole song as text ================= */
  /* A line is one moment: cosine waves under a hill of 93 ms. The moments start 2048 samples apart and overlap, so that their sum is the song.
     812cos48 stands for 812*cos(2*pi*48*u), where u runs from the start of the moment. Its pitches are (k + 1/2) * 44100/4096 Hz, rounded to
     whole numbers: they lie 10.77 Hz apart, so the reader knows which one is meant. src/score_text.py reads the same lines */
  const MOMENT = 2048, TONE = SR / 4096, evenly = (total) => Array.from({ length: total / MOMENT }, (_, i) => ({ a: i * MOMENT, N: MOMENT, si: 1 }));
  /* keeps a wave if the ear would miss it, or if the sum needs it: all waves left out hold at most `share` of the song's power. Above 16 kHz only the sum counts */
  function moments(L, R, name = "", share = 0.002, say) {
    const n = L.length, blocks = Math.ceil((n + MOMENT / 2) / MOMENT), total = (blocks + 2) * MOMENT, plan = evenly(total), E = [...W_EDGE[1], MOMENT], NB = COUNT[1] + 1, part = (from, to) => say && ((v) => say(from + (to - from) * v)); let two = false; for (let i = 0; i < n && !two; i += 7) two = Math.abs(L[i] - R[i]) > 1e-5;
    const put = (f) => { const x = new Float32Array(total); for (let i = 0; i < n; i++) x[MOMENT + i] = f(i); return x; }, hears = ear(two ? [put((i) => L[i]), put((i) => R[i])] : [put((i) => L[i])], part(0, 0.5)), X = (two ? [put((i) => (L[i] + R[i]) * HALF), put((i) => (L[i] - R[i]) * HALF)] : [put((i) => (L[i] + R[i]) * HALF)]).map((x) => strengthsOf(x, plan)); say?.(0.6);
    /* one look at every wave: how low may the common threshold be for this one to stay? */
    const G = 12 * 0.4 * 10 ** 0.3, LOUD = Array.from({ length: blocks }, (_, b) => Float64Array.from([...hears((b + 1) * MOMENT, 1).allowed, Infinity], (v) => v * G)), power = new Float64Array(1200); let all = 1e-20, sure = 0;
    for (const x of X) { for (const v of x) all += v * v; for (let b = 0; b < blocks; b++) { const o = (b + 1) * MOMENT; for (let j = 0; j < NB; j++) { const limit = LOUD[b][j]; for (let k = E[j]; k < E[j + 1]; k++) { const p = x[o + k] ** 2; if (p >= limit) sure += p; else if (p > 1e-16) power[clamp(Math.floor(600 + 10 * Math.log2(p / (1 - p / limit))), 0, 1199)] += p; } } } }
    let j0 = 1199, kept = sure; while (j0 > 0 && kept < (1 - share) * all) kept += power[j0--]; const T = j0 === 1199 ? Infinity : 2 ** ((j0 + 1 - 600) / 10); say?.(0.75);
    /* strengths are whole numbers of a small unit: most have two digits */
    const some = []; let step = 0; for (const x of X) for (let b = 0; b < blocks; b++) { const o = (b + 1) * MOMENT; for (let j = 0; j < NB; j++) { const t = 1 / (1 / T + 1 / LOUD[b][j]); for (let k = E[j]; k < E[j + 1]; k++) if (x[o + k] ** 2 > t && !(step++ % 13)) some.push(Math.abs(x[o + k])); } } some.sort((a, b) => a - b);
    const SCALE = HALF / 32, unit = +((some[Math.floor(some.length / 5)] || 1) * SCALE / 10).toPrecision(1), lines = []; let waves = 0, xy = 0, yy = 1e-20;
    for (let b = 0; b < blocks; b++) { const o = (b + 1) * MOMENT; X.forEach((x, c) => { let q = ""; for (let j = 0; j < NB; j++) { const t = 1 / (1 / T + 1 / LOUD[b][j]); for (let k = E[j]; k < E[j + 1]; k++) { const v = x[o + k], u = Math.abs(v) * SCALE / unit, a = u < 10 ? Math.round(10 * u) / 10 : Math.round(u); if (v * v <= t || !a) continue; q += (v < 0 ? "-" : q ? "+" : "") + a + "cos" + Math.round((k + 0.5) * TONE); waves++; const w = a * unit / SCALE; xy += Math.abs(v) * w; yy += w * w; } } if (q) lines.push(`${c ? "side" : "mid"}(t-${+(b * MOMENT / SR).toFixed(6)})*(${q})`); }); if (!(b & 127)) say?.(0.8 + 0.2 * b / blocks); }
    const head = `# Music2Math: a song as equations. Add up all lines. t is in seconds.\n# 812cos48 is 812*cos(2*pi*48*u): a wave of 48 Hz. u = t - the start of the line's moment.\n# mid(u) = ${unit}*sin(pi/2*sin(pi*(${TONE.toFixed(4)}*u+1/4))^2) from u = -0.0232 to 0.0697, else 0: a hill that opens and closes the moment\n# side(u) is the same hill, added on the left and taken away on the right\n# length ${+(n / SR).toFixed(5)}\n${name ? `# name ${name.replace(/\s+/g, " ")}\n` : ""}`;
    return { text: head + lines.join("\n") + "\n", waves, count: lines.length, match: 100 * xy * xy / (all * yy) };
  }
  const START = /^(?:re\()?(?:mid|side)\(/, WAVE = /([-+]?(?:\d+\.?\d*|\.\d+))\*?(?:cos(?:\((\d+\.?\d*)\)|(\d+\.?\d*))|e\^\((\d+\.?\d*)i\))/y;
  /* adds the moments to L and R; a wave between two pitches, or a moment between two starts, is played as its formula says */
  function hear(list, unit, L, R, say) {
    const n = L.length, total = (Math.ceil((n + MOMENT / 2) / MOMENT) + 2) * MOMENT, X = [null, null], odd = []; let waves = 0;
    list.forEach((q, i) => {
      const bad = () => { throw new Error("This line cannot be read: " + q.slice(0, 80)); }; let s = q.replace(/\s+/g, ""); const arrow = s.startsWith("re("); if (arrow) s = s.endsWith(")") ? s.slice(3, -1) : bad(); const m = /^(mid|side)\(t-([\d.]+(?:e-?\d+)?)\)\*\(/.exec(s); if (!m || !s.endsWith(")")) bad();
      const c = m[1] === "side" ? 1 : 0, t0 = +m[2], b = Math.round(t0 * SR / MOMENT), even = Math.abs(t0 * SR / MOMENT - b) < 0.002, o = (b + 1) * MOMENT, end = s.length - 1, x = o < total && (X[c] ||= new Float32Array(total)); let at = m[0].length;
      while (at < end) { WAVE.lastIndex = at; const w = WAVE.exec(s); if (!w || WAVE.lastIndex > end) throw new Error("This wave cannot be read: " + s.slice(at, at + 30)); at = WAVE.lastIndex; const a = w[1] * unit; const f = +(w[2] ?? w[3] ?? w[4]), k = Math.round(f / TONE - 0.5); if ((w[4] !== undefined) !== arrow) throw new Error("Write e^(48i) inside re( ), and cos48 without it: " + q.slice(0, 60)); waves++; if (even && k < MOMENT && Math.abs((k + 0.5) * TONE - f) <= 0.51) { if (x) x[o + k] += a * 32; } else odd.push([c, t0, a, f]); }
      if (!(i & 255)) say?.(0.7 * i / list.length);
    });
    const plan = evenly(total); X.forEach((x, c) => { if (!x) return; const y = soundOf(x, plan), g = c ? -1 : 1; for (let i = 0; i < n; i++) { L[i] += y[MOMENT + i]; R[i] += g * y[MOMENT + i]; } say?.(0.85 + 0.15 * c); });
    for (const [c, t0, a, f] of odd) for (let i = Math.max(0, Math.ceil(t0 * SR - 1024.5)), g = c ? -1 : 1; i < n; i++) { const u = (i + 0.5) / SR - t0, x = u * TONE + 0.25; if (x >= 1) break; if (x <= 0) continue; const v = a * Math.sin(Math.PI / 2 * Math.sin(Math.PI * x) ** 2) * Math.cos(TAU * f * u); L[i] += v; R[i] += g * v; }
    return waves;
  }

  /* ================= sheet: text to sound ================= */
  const NUM = "[-+]?(?:\\d+\\.?\\d*|\\.\\d+)(?:[eE][-+]?\\d+)?", WHEN = `\\*\\((${NUM})<t<(${NUM})\\)`, PAN = `(?:#pan(${NUM}))?$`, STRUCK = new RegExp(`^(${NUM})\\*exp\\((${NUM})\\*\\(t-(${NUM})\\)\\)\\*cos\\(2\\*pi\\*(${NUM})\\*\\(t-(${NUM})\\)([-+]${NUM.slice(5)})?\\)${WHEN}${PAN}`), RUSH = new RegExp(`^(${NUM})\\*exp\\((${NUM})\\*\\(t-(${NUM})\\)\\)\\*noise\\((${NUM}),(${NUM})\\)${WHEN}${PAN}`), TWIN = new RegExp(`^re\\((${NUM})\\*exp\\(\\((${NUM})([-+]${NUM.slice(5)})i\\)\\*\\(t-(${NUM})\\)([-+]${NUM.slice(5)})i\\)\\)${WHEN}${PAN}`);
  function read(line) {
    const s = line.replace(/\s+/g, ""); let m = STRUCK.exec(s); if (m) return { a: +m[1], k: -m[2], t0: +m[3], f: +m[4], p: +(m[6] || 0) - TAU * m[4] * (m[5] - m[3]), t1: +m[8], pan: +(m[9] || 0) };
    if ((m = RUSH.exec(s))) return { a: +m[1], k: -m[2], t0: +m[3], lo: +m[4], hi: +m[5], t1: +m[7] }; if ((m = TWIN.exec(s))) return { a: +m[1], k: -m[2], f: m[3] / TAU, t0: +m[4], p: +m[5], t1: +m[7], pan: +(m[8] || 0) }; return null;
  }
  /* the same line with a complex number upstairs: a*e^((-k+iw)(t-t0)+ip) is a turning arrow that shrinks */
  const toComplex = (text) => text.split("\n").map((q) => { if (/^(mid|side)\(/.test(q)) return `re(${q.replace(/cos(\d+\.?\d*)/g, "e^($1i)")})`; if (q.startsWith("# 812cos48")) return "# 812e^(48i) is 812*e^(2*pi*i*48*u): an arrow that turns 48 times a second. re() is its shadow, the wave. u = t - the start of the line's moment."; const l = !q.startsWith("#") && read(q); return l && l.f ? `re(${l.a}*exp((${-l.k}${signed(TAU * l.f, 2)}i)*(t-${l.t0})${signed(l.p, 2)}i))*(${l.t0}<t<${l.t1})${l.pan ? ` # pan ${l.pan}` : ""}` : q; }).join("\n");

  /* and the moments back again */
  const toPlain = (text) => text.replace(/^re\(((?:mid|side)\(.*)\)$/gm, (_, q) => q.replace(/e\^\((\d+\.?\d*)i\)/g, "cos$1"));

  /* formulas as people write them: y = 3sin(2πt)e^(-t), powers with ^, forgotten times signs */
  const FN = /^(a?sin|a?cos|a?tan|arctan|atan2|sinh|cosh|tanh|exp|log|ln|log2|log10|sqrt|abs|sign|floor|ceil|minimum|maximum|min|max|pow|mod|sinc|cot|clip|gate|sigmoid|round|noise|re|im|arg|conj)$/;
  function tidy(src) {
    let s = src.replace(/#.*$/, "").replace(/[−–—]/g, "-").replace(/[·×∙⋅]/g, "*").replace(/÷/g, "/").replace(/π/g, " pi ").replace(/τ/g, " tau ").replace(/\u2211|\u03a3/g, "").replace(/[{\[]/g, "(").replace(/[}\]]/g, ")").replace(/[\u2070\u00b9\u00b2\u00b3\u2074-\u2079\u207b\u207a]+/g, (m) => "^(" + [...m].map((c) => "0123456789-+"["\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207b\u207a".indexOf(c)]).join("") + ")").replace(/\\(cdot|times)/g, "*").replace(/\\(left|right)/g, "").replace(/\\/g, "").replace(/\^/g, "**").replace(/^\s*[a-zA-Z]+\s*(\(\s*[a-zA-Z]\s*\))?\s*=(?!=)\s*/, "").replace(/Math\.|np\./g, "").replace(/\bln\b/g, "log").replace(/;\s*$/, "");
    const toks = s.match(/\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|[A-Za-z_]\w*|\*\*|\/\/|<=|>=|==|!=|\S/g) || [], out = []; for (const t of toks) { const w = /^[A-Za-z_]\w*$/.test(t) && !FN.test(t) && !/^(if|else|and|or|not|pi|tau|beat|rnd|ph)$/.test(t) && /^(pi|t|x|e|i)+$/.test(t) && t.length > 1 ? t.match(/pi|./g) : [t]; for (const u of w) { const low = u.toLowerCase(); if (u !== low && FN.test(low)) { if (out.length && /^([\d.].*|\)|t|x|e|i|pi|tau)$/.test(out.at(-1))) out.push("*"); out.push(low); continue; } const p = out.at(-1), left = p && (/^[\d.]/.test(p) || p === ")" || (/^[A-Za-z_]/.test(p) && !FN.test(p) && !/^(if|else|and|or|not)$/.test(p))), right = /^[\d.(A-Za-z_]/.test(u) && !/^(if|else|and|or|not)$/.test(u); if (left && right) out.push("*"); out.push(u); } }
    if (out.includes("x") && !out.includes("t")) out.forEach((t, i) => { if (t === "x") out[i] = "t"; }); return out;
  }
  /* complex numbers: every step leaves its real part in X and its imaginary part in Y */
  let X = 0, Y = 0; const A = new Float64Array(3);
  function complex(toks) {
    let i = 0; const bad = () => { throw new Error("This equation cannot be read: " + toks.join("").slice(0, 80)); }, need = (t) => { if (toks[i++] !== t) bad(); };
    const sum = () => { let a = term(); while (toks[i] === "+" || toks[i] === "-") { const s = toks[i++] === "+" ? 1 : -1, l = a, r = term(); a = () => { l(); const x = X, y = Y; r(); X = x + s * X; Y = y + s * Y; }; } return a; }, term = () => { let a = sign(); while (toks[i] === "*" || toks[i] === "/") { const o = toks[i++], l = a, r = sign(); a = o === "*" ? () => { l(); const x = X, y = Y; r(); const t = x * X - y * Y; Y = x * Y + y * X; X = t; } : () => { l(); const x = X, y = Y; r(); const d = X * X + Y * Y, t = (x * X + y * Y) / d; Y = (y * X - x * Y) / d; X = t; }; } return a; }, sign = () => { if (toks[i] === "-") { i++; const a = sign(); return () => { a(); X = -X; Y = -Y; }; } if (toks[i] === "+") i++; return power(); };
    const power = () => { const a = atom(); if (toks[i] !== "**") return a; i++; const b = sign(); return () => { a(); const x = X, y = Y; b(); const p = X, q = Y; if (!y && !q && x >= 0) { X = x ** p; Y = 0; return; } const m = Math.hypot(x, y); if (!m) { X = Y = 0; return; } const l = Math.log(m), g = Math.atan2(y, x), e = Math.exp(p * l - q * g), h = p * g + q * l; X = e * Math.cos(h); Y = e * Math.sin(h); }; };
    const DO = { exp: () => { const e = Math.exp(X), y = Y; X = e * Math.cos(y); Y = e * Math.sin(y); }, sin: () => { const x = X, y = Y; X = Math.sin(x) * Math.cosh(y); Y = Math.cos(x) * Math.sinh(y); }, cos: () => { const x = X, y = Y; X = Math.cos(x) * Math.cosh(y); Y = -Math.sin(x) * Math.sinh(y); }, re: () => { Y = 0; }, im: () => { X = Y; Y = 0; }, abs: () => { X = Math.hypot(X, Y); Y = 0; }, arg: () => { X = Math.atan2(Y, X); Y = 0; }, conj: () => { Y = -Y; }, sqrt: () => { const m = Math.sqrt(Math.hypot(X, Y)), g = Math.atan2(Y, X) / 2; X = m * Math.cos(g); Y = m * Math.sin(g); }, floor: () => { X = Math.floor(X); Y = 0; }, sign: () => { X = Math.sign(X); Y = 0; }, tanh: () => { X = Math.tanh(X); Y = 0; }, tan: () => { X = Math.tan(X); Y = 0; }, log: () => { const m = Math.log(Math.hypot(X, Y)); Y = Math.atan2(Y, X); X = m; } };
    const atom = () => { const t = toks[i++]; if (t === "(") { const a = sum(); need(")"); return a; } if (/^[\d.]/.test(t || "")) { const v = +t; return () => { X = v; Y = 0; }; } if (t === "t") return () => { X = A[0]; Y = 0; }; if (t === "u") return () => { X = A[1]; Y = 0; }; if (t === "rnd") return () => { X = A[2]; Y = 0; }; if (t === "i") return () => { X = 0; Y = 1; }; const c = { pi: Math.PI, e: Math.E, tau: TAU }[t]; if (c) return () => { X = c; Y = 0; }; if (t === "mod") { need("("); const a = sum(); need(","); const b = sum(); need(")"); return () => { a(); const x = X; b(); const m = x % X; X = m && (m < 0) !== (X < 0) ? m + X : m; Y = 0; }; } if (DO[t]) { need("("); const a = sum(); need(")"); const f = DO[t]; return () => { a(); f(); }; } return bad(); };
    const f = sum(); if (i !== toks.length) bad(); return (t, u, r) => { A[0] = t; A[1] = u; A[2] = r; f(); return X; };
  }
  /* a formula may run over several lines: a line that starts with an operator, or open brackets, goes on */
  function linesOf(text) { const out = []; for (const raw of text.split(/\r?\n/)) { const q = raw.trim(); if (!q || q.startsWith("#") || q.startsWith("//")) continue; if (START.test(q)) { out.push(q); continue; } const p = out.at(-1), open = p ? (p.match(/\(/g) || []).length > (p.match(/\)/g) || []).length : false; if (p !== undefined && (open || /^[+*\/)%^]/.test(q) || /[-+*\/(,=]$/.test(p))) out[out.length - 1] = p + " " + q; else out.push(q); } return out; }
  function sheet(text, limit = SR * 240, say) {
    text = inside(text); const told = /^#\s*length\s+([\d.]+)/im.exec(text), title = /^#\s*name\s+(.+)$/im.exec(text), quick = [], slow = [], many = []; for (const q of linesOf(text)) { if (START.test(q)) { many.push(q); continue; } const l = read(q); l ? quick.push(l) : slow.push(q); } if (!quick.length && !slow.length && !many.length) throw new Error("There is no equation in this text."); if (slow.length > 400) throw new Error("This text does not look like equations.");
    const last = quick.reduce((m, l) => Math.max(m, l.t1), many.reduce((m, q) => Math.max(m, 0.07 + (+/t-([\d.]+)/.exec(q)?.[1] || 0)), 0)), loop = !told && slow.length > 0, n = Math.min(limit, Math.max(SR / 2, Math.round((told ? +told[1] : loop ? Math.max(706560 / SR, last) : last + 0.3) * SR))), L = new Float32Array(n), R = new Float32Array(n), BEAT = 22080, white = hiss(20, 20000);
    const waves = many.length ? hear(many, +(/^#\s*mid\(u\)\s*=\s*([\d.]+(?:e-?\d+)?)\*/im.exec(text)?.[1] || 0.0003), L, R, say) : 0; quick.forEach((l, i) => { (l.lo ? rush : ring)(L, R, l); if (say && !(i & 1023)) say(i / quick.length); });
    if (slow.length) { const y = new Float64Array(n); slow.forEach((q, j) => { let grain = white; const toks = tidy(q), at = toks.indexOf("noise"); if (at >= 0) { const a = +toks[at + 2], b = +toks[at + 4]; if (!(b > a)) throw new Error("Write noise as noise(1000,4000): from one pitch to a higher one."); grain = hiss(a, b); toks.splice(at, 6, "rnd"); } const f = toks.some((t) => /^(i|re|im|arg|conj)$/.test(t)) ? complex(toks) : (() => { const g = CORE.compile(toks.join(" ")); return (t, u, r, s) => g(t, u, s, 440, 1, TAU * 440 * t, r, BEAT / SR, t * SR / BEAT); })(); for (let i = 0; i < n; i++) { const b = i / BEAT, s = Math.floor(b), v = f(i / SR, b - s, grain[i & (HISS - 1)], s); if (v === v && v < 1e6 && v > -1e6) y[i] += v; } say?.((j + 1) / slow.length); });
      let mean = 0; for (const v of y) mean += v; mean /= n; let top = 0; for (let i = 0; i < n; i++) top = Math.max(top, Math.abs(y[i] -= mean)); if (top < 1e-7 && !quick.length && !many.length) throw new Error("This equation is silent: it never moves."); const g = quick.length || many.length ? 1 : top > 0.9 || top < 0.1 ? 0.6 / top : 1; for (let i = 0; i < n; i++) { L[i] += y[i] * g; R[i] += y[i] * g; } }
    let top = 0; for (let i = 0; i < n; i++) top = Math.max(top, Math.abs(L[i]), Math.abs(R[i])); if (top > 0.98) for (let i = 0; i < n; i++) { L[i] *= 0.95 / top; R[i] *= 0.95 / top; } return { L, R, name: title ? title[1].slice(0, 80) : "", count: quick.length + slow.length + many.length, waves };
  }
  /* ================= program: the same lines for another player ================= */
  /* dollchan.net/bytebeat plays JavaScript. In its Funcbeat mode the code runs once and gives back a function, and that one is asked for every sample:
     t in seconds goes in, left and right come out. So a song's text becomes a program: its lines as they are, and the few that add them up.
     A saved .txt is such a program, and sheet() reads it too. Only lines of our own kinds go in, so that a text from somebody else cannot bring code along */
  const HOW = "// To hear this text, paste all of it in dollchan.net/bytebeat, with Funcbeat and 44100Hz. Or open it on the Music2Math page.", OURS = /^[\w\s.,+*()<>#^-]+$/, BAND = 1 << 16;
  const ADD_MOMENTS = (unit, n, o) => `// ---- the rest of this text only adds up the lines above ----

// the hill that opens and closes every moment
const hill = u => ${unit}*sin(PI/2*sin(PI*(10.7666*u + 1/4))**2)

// reads the lines. Pitches lie 44100/4096 = 10.7666 Hz apart and are written in whole Hz
const moments = []
for (const [, side, start, waves] of song.matchAll(/(mid|side)\\(t-([\\d.]+)\\)\\*\\((.*)\\)/g)) {
  const w = [...waves.matchAll(/([-+]?[\\d.]+)(?:cos|e\\^\\()([\\d.]+)/g)], moment = moments[round(start*44100/2048)] ??= {}
  moment[side] = {much: Float64Array.from(w, q => q[1]), pitch: Int32Array.from(w, q => 2*round(q[2]*4096/44100 - .5) + 1)}
}

// adds up the waves of one moment. COS is a table of the cosine, so that your computer stays cool
const COS = Float64Array.from({length: 16384}, (_, i) => cos(2*PI*i/16384))
function add(waves, now) {
  let sum = 0
  if (waves) for (let i = 0, {much, pitch} = waves; i < much.length; i++) sum += much[i]*COS[pitch[i]*now & 16383]
  return sum
}

return t => {
  t = t % (${n}/44100) + ${o ? `(${o} + .5)` : ".5"}/44100                // when it is over, it starts again
  let mid = 0, side = 0
  const last = floor(t*44100/2048 + .5)
  for (const n of [last - 1, last]) if (moments[n]) {   // two moments overlap at any time
    const u = t - n*2048/44100, now = 88200*u + 16384.000001
    mid += hill(u)*add(moments[n].mid, now)
    side += hill(u)*add(moments[n].side, now)
  }
  return [mid + side, mid - side]                       // left and right
}
`, ADD_SOUNDS = (n, o) => `// ---- the rest of this text only adds up the lines above ----

// reads the lines: how loud, how fast it fades, its pitch, when it starts and ends, and its place between left and right
const sounds = [], hiss = {}
for (const line of song.trim().split("\\n")) {
  const n = line.match(/-?[\\d.]+(?:e-?\\d+)?/g).map(Number), noise = line.includes("noise"), arrow = line.startsWith("re(")
  const [start, end, pan = 0] = n.slice(noise || arrow ? 5 : 7), turn = arrow ? n[2] : 2*PI*n[4], phase = arrow ? n[4] : n[6]
  const soft = noise ? .002 : turn < 660*PI ? .012 : turn < 2700*PI ? .005 : .003
  const sound = {much: n[0], grow: n[1], start, end, pan, turn, phase, soft, grains: noise && (hiss[[n[3], n[4]]] ??= grains(n[3], n[4]))}
  for (let i = max(0, floor(start*10 - .1)); i <= end*10 + .1; i++) (sounds[i] ??= []).push(sound)
}

// noise between two pitches: ${NOISE} waves that start anywhere
function grains(low, high) {
  const COS = Float64Array.from({length: ${BAND}}, (_, i) => cos(2*PI*i/${BAND})), out = new Float64Array(${BAND})
  for (let j = 0; j < ${NOISE}; j++) {
    const luck = abs(sin(j*12.9898 + low)*43758.5453) % 1, pitch = round((low + (high - low)*(j + luck)/${NOISE})*${BAND}/44100), first = floor(luck*7919*${BAND}) % ${BAND}
    for (let i = 0; i < ${BAND}; i++) out[i] += COS[pitch*i + first & ${BAND - 1}]*sqrt(2/${NOISE})
  }
  return out
}

// opens and closes a sound without a click
const rise = x => x >= 1 ? 1 : x <= 0 ? 0 : sin(PI/2*x)**2

return t => {
  t = t % (${n}/44100)${o ? ` + ${o}/44100` : ""}                                // when it is over, it starts again
  let left = 0, right = 0
  for (const s of sounds[floor(t*10)] || []) {
    const u = t - s.start, open = rise(u/s.soft + .5)*rise((s.end - t)/s.soft + .5)
    if (!open) continue
    const v = open*s.much*exp(s.grow*u)*(s.grains ? s.grains[round(t*44100) & ${BAND - 1}] : cos(s.turn*u + s.phase))
    left += v*(1 - s.pan)
    right += v*(1 + s.pan)
  }
  return [left, right]
}
`, NOISE = 240;
  /* `from`: the second to start at. `room`: how many characters of equations may go in; a part that is cut off goes round and round */
  function program(text, from = 0, room = Infinity) {
    text = inside(text); const plain = /^#\s*length\s+([\d.]+)/im.exec(text), rows = [], head = []; let at = 0; const no = () => { throw new Error("Dollchan can take the text of a song. Put in a song first."); };
    while (at < text.length) { let e = text.indexOf("\n", at); if (e < 0) e = text.length; const q = text.slice(at, e).trim(); at = e + 1; if (!q) continue; if (q.startsWith("#") || q.startsWith("//")) { if (!rows.length) head.push("//" + q.replace(/^(#|\/\/)/, "").replace(/\s+/g, " ")); } else rows.push(q); }
    let last = 0; if (!rows.length) no(); const many = START.test(rows[0]); if (!many && text.length > room) { const t0 = new Map(rows.map((q) => [q, read(q)?.t0 || 0])); rows.sort((p, q) => t0.get(p) - t0.get(q)); } const starts = rows.map((q) => { if (!OURS.test(q)) no(); if (many) { const m = START.test(q) && /^(?:re\()?(?:mid|side)\(t-([\d.]+)\)\*\(/.exec(q); if (!m) no(); last = Math.max(last, +m[1] + 0.07); return Math.round(m[1] * SR / MOMENT) * MOMENT; } const l = read(q); if (!l) no(); last = Math.max(last, l.t1 + 0.3); return l.t0 * SR; }), n = Math.round((plain ? +plain[1] : last) * SR);
    /* a part starts at the wanted second, or so late that there is enough left to fill the room */
    const sized = (a) => { let sum = 0, i = a; while (i < rows.length && sum + rows[i].length < room) sum += rows[i++].length + 1; return i; }; let a = 0, b = rows.length; if (sized(0) < b) { const last = (() => { let sum = 0, i = b; while (i > 0 && sum + rows[i - 1].length < room) sum += rows[--i].length + 1; return i; })(); while (a < last && starts[a] < from * SR) a++; if (many) while (a < last && starts[a] === starts[a - 1]) a++; b = Math.max(a + 2, sized(a)); if (many) while (b < rows.length && b > a + 2 && starts[b] === starts[b - 1]) b--; }
    const all = a === 0 && b === rows.length, o = all ? 0 : Math.round(starts[a]), end = b === rows.length ? Math.max(n, o + MOMENT) : Math.round(starts[b]), size = all ? n : Math.max(MOMENT, end - o), unit = /^#\s*mid\(u\)\s*=\s*([\d.]+(?:e-?\d+)?)\*/im.exec(text)?.[1] || "0.0003";
    return { code: `${HOW}\n${head.join("\n")}\nconst song = \`\n${(all ? rows : rows.slice(a, b)).join("\n")}\n\`\n\n${many ? ADD_MOMENTS(unit, size, o) : ADD_SOUNDS(size, o)}`, start: o / SR, secs: size / SR, all };
  }
  /* the plain text inside such a program; any other text stays as it is */
  function inside(text) { const m = /^const song = `\r?\n/m.exec(text.slice(0, 5000)); if (!m) return text; const a = m.index + m[0].length, b = text.indexOf("\n`", a - 1); return `${text.slice(0, m.index).split(/\r?\n/).filter((q) => q.startsWith("//") && !q.startsWith(HOW.slice(0, 24))).map((q) => "#" + q.slice(2)).join("\n")}\n${text.slice(a, b < 0 ? undefined : b)}\n`; }
  /* a link that opens the program with the mode and the rate already set: one byte for the mode, four for the rate, then the packed text. What stands after # stays in the browser */
  async function link(code) { const z = await squeeze(new CompressionStream("deflate-raw"), new TextEncoder().encode(code)), b = new Uint8Array(5 + z.length); b[0] = 3; new DataView(b.buffer).setFloat32(1, SR, true); b.set(z, 5); let s = ""; for (let i = 0; i < b.length; i += 24000) s += btoa(String.fromCharCode(...b.subarray(i, i + 24000))); return "https://dollchan.net/bytebeat/#4" + s; }

  /* one file in a .zip, stored as it is; and the first .m2m or .txt out of any .zip */
  function zip(name, bytes) { const nm = new TextEncoder().encode(name), crc = crc32(bytes), h = (sig, more) => { const b = new Uint8Array(sig === 0x04034b50 ? 30 : 46), d = new DataView(b.buffer), o = sig === 0x04034b50 ? 4 : 6; d.setUint32(0, sig, true); if (o === 6) d.setUint16(4, 20, true); d.setUint16(o, 20, true); d.setUint16(o + 2, 0x800, true); d.setUint16(o + 8, 0x5b9a, true); d.setUint32(o + 10, crc, true); d.setUint32(o + 14, bytes.length, true); d.setUint32(o + 18, bytes.length, true); d.setUint16(o + 22, nm.length, true); return b; }, a = h(0x04034b50), c = h(0x02014b50), e = new Uint8Array(22), d = new DataView(e.buffer); d.setUint32(0, 0x06054b50, true); d.setUint16(8, 1, true); d.setUint16(10, 1, true); d.setUint32(12, c.length + nm.length, true); d.setUint32(16, a.length + nm.length + bytes.length, true); return new Blob([a, nm, bytes, c, nm, e]); }
  async function unzip(b) { const d = new DataView(b.buffer, b.byteOffset, b.byteLength); let e = b.length - 22; while (e >= 0 && d.getUint32(e, true) !== 0x06054b50) e--; if (e < 0) throw new Error("This .zip file is damaged."); let p = d.getUint32(e + 16, true); for (let i = 0; i < d.getUint16(e + 10, true); i++) { const how = d.getUint16(p + 10, true), size = d.getUint32(p + 20, true), l = d.getUint16(p + 28, true), name = new TextDecoder().decode(b.subarray(p + 46, p + 46 + l)), at = d.getUint32(p + 42, true); if (/\.(m2m|txt)$/i.test(name) && !name.includes("__MACOSX")) { const s = at + 30 + d.getUint16(at + 26, true) + d.getUint16(at + 28, true), raw = b.slice(s, s + size); return { name: name.split("/").pop(), bytes: how ? await squeeze(new DecompressionStream("deflate-raw"), raw) : raw }; } p += 46 + l + d.getUint16(p + 30, true) + d.getUint16(p + 32, true); } throw new Error("There is no .m2m or .txt file in this .zip."); }
  return { ear, waves, moments, lines, strike, sheet, program, inside, link, seal, unseal, toComplex, toPlain, zip, unzip };
})();
