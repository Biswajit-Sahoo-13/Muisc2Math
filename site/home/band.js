/* A song, seen by the band: which share of every wave belongs to which player, and
   where its beats are. Runs in the worker while a song is read; the Deck uses both to
   take players out and to keep the band's own drums in time. */
const BAND = (() => {
  const SR = 44100, N = 2048, TAU = 2 * Math.PI, HZ = SR / (2 * N), clip = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v)), rise = (f, a, b) => { const x = clip((f - a) / (b - a)); return x * x * (3 - 2 * x); };
  /* fine steps for the low notes, wider ones above: 576 instead of 2048 */
  const EDGES = (() => { const e = []; for (let k = 0; k < 256; k++) e.push(k); for (let k = 256; k < 1024; k += 4) e.push(k); for (let k = 1024; k <= 2048; k += 8) e.push(k); return Uint16Array.from(e); })(), B = EDGES.length - 1;
  /* a hit is kick, clap or hats, a held note is bass, chords or melody, by its pitch */
  const ZONES = Array.from({ length: B }, (_, j) => { const f = (EDGES[j] + EDGES[j + 1]) / 2 * HZ, hats = rise(f, 4200, 7600), kick = 1 - rise(f, 140, 240), bass = 1 - rise(f, 170, 290); return { kick, clap: 1 - kick - hats, hats, bass, lead: 0.12 + 0.88 * rise(f, 220, 720), high: rise(f, 5000, 9000) }; });
  /* the middle value of a window that slides over `n` numbers, `step` apart */
  function middle(x, at, step, n, half, out) {
    const size = 2 * half + 1, w = new Float32Array(size), g = (i) => x[at + step * (i < 0 ? -i - 1 : i >= n ? 2 * n - 1 - i : i)], pick = (i) => g(clip(i, -n, 2 * n - 1)); for (let i = 0; i < size; i++) w[i] = pick(i - half); w.sort();
    for (let i = 0; i < n; i++) { out[at + step * i] = w[half]; const old = pick(i - half), fresh = pick(i + half + 1); let p = 0; while (w[p] !== old && p < size - 1) p++; while (p < size - 1 && w[p + 1] < fresh) { w[p] = w[p + 1]; p++; } while (p > 0 && w[p - 1] > fresh) { w[p] = w[p - 1]; p--; } w[p] = fresh; }
  }
  /* for each block and step two bytes: how much of it is a hit, and how much stands in the middle of the stage */
  function parts(C) {
    const M = C[0].length / N, S = new Float32Array(M * B), H = new Float32Array(M * B), V = new Float32Array(M * B), hit = new Uint8Array(M * B), mid = new Uint8Array(M * B), [l, r] = C;
    for (let b = 0; b < M; b++) for (let j = 0, o = b * N; j < B; j++) {
      let e = 0, p = 1e-12, c = 0; for (let k = EDGES[j]; k < EDGES[j + 1]; k++) { const q = o + k, x = l[q], y = r[q], dx = k && k < N - 1 ? l[q + 1] - l[q - 1] : 0, dy = k && k < N - 1 ? r[q + 1] - r[q - 1] : 0; e += x * x + dx * dx + y * y + dy * dy; p += x * x + y * y; c += x * y; } S[b * B + j] = Math.sqrt(e); mid[b * B + j] = 255 * clip(2 * c / p) ** 2;
    }
    for (let j = 0; j < B; j++) middle(S, j, B, M, 6, H); for (let b = 0; b < M; b++) middle(S, b * B, 1, B, 8, V);
    for (let i = 0; i < hit.length; i++) { const h = H[i] * H[i], v = V[i] * V[i], z = ZONES[i % B].high, p = v / (v + h + 1e-12); hit[i] = 255 * (p + (Math.sqrt(p) - p) * z); }
    return { hit, mid };
  }

  /* ---- where the beats are ---- */
  const HOP = 256, RATE = SR / HOP;
  function onsets(l, r) {
    const n = Math.floor(l.length / HOP), out = [0, 1, 2, 3, 4].map(() => new Float32Array(n)), a = 1 - Math.exp(-TAU * 150 / SR), h = 1 - Math.exp(-TAU * 2500 / SR), c = 1 - Math.exp(-TAU * 450 / SR), d4 = 1 - Math.exp(-TAU * 4500 / SR); let c1 = 0, c2 = 0, c3 = 0, p = 0, q = 0, u = 0, v = 0, w1 = 0, w2 = 0;
    for (let i = 0; i < n; i++) { let e0 = 0, e1 = 0, e2 = 0, e3 = 0, e4 = 0; for (let k = i * HOP, z = k + HOP; k < z; k++) { const x = (l[k] + r[k]) / 2; p += a * (x - p); q += a * (p - q); w1 += a * (q - w1); w2 += a * (w1 - w2); u += h * (x - u); v += h * (u - v); const m = v - q, t = x - u; e0 += q * q; e3 += w2 * w2; c1 += c * (x - c1); c2 += c * (x - c1 - c2); c3 += d4 * (x - c1 - c2 - c3); e4 += c3 * c3; e1 += m * m; e2 += t * t; } out[0][i] = e0; out[1][i] = e1; out[2][i] = e2; out[3][i] = e3; out[4][i] = e4; }
    return out.map((e) => { let top = 0; for (const x of e) top = Math.max(top, x); const f = Float32Array.from(e, (x) => Math.log(1 + 3000 * x / (top + 1e-12))), d = new Float32Array(n); let s = 0; for (let i = 3; i < n; i++) { d[i] = Math.max(0, f[i] - Math.max(f[i - 1], f[i - 2], f[i - 3])); s += d[i]; } s = s / n + 1e-9; for (let i = 0; i < n; i++) d[i] /= s; const w = new Float32Array(n); let m = 1e-12; for (let i = 3; i < n; i++) { w[i] = Math.max(0, Math.sqrt(e[i]) - Math.sqrt(e[i - 3])); m += w[i] / n; } for (let i = 0; i < n; i++) w[i] /= m; d.loud = w; return d; });
  }
  function beats(l, r) {
    const [low, mid, high, deep, crack] = onsets(l, r), n = low.length, secs = l.length / SR; if (n < RATE * 6) return null;
    const O = new Float32Array(n); for (let i = 1; i < n - 1; i++) { const v = (x) => 0.25 * x[i - 1] + 0.5 * x[i] + 0.25 * x[i + 1]; O[i] = Math.min(12, v(low) + 0.8 * v(mid) + 0.5 * v(high)); }
    let mean = 0, dev = 0; for (const v of O) mean += v / n; for (const v of O) dev += (v - mean) ** 2 / n; dev = Math.sqrt(dev) + 1e-9; for (let i = 0; i < n; i++) O[i] /= dev; const Z = O.map((v) => v - mean / dev), most = Math.min(n >> 1, Math.ceil(RATE * 4.2)), ac = new Float32Array(most); for (let t = Math.floor(RATE * 0.07); t < most; t++) { let s = 0; for (let i = t; i < n; i += 1) s += Z[i] * Z[i - t]; ac[t] = s / (n - t); }
    const at = (t) => { const i = Math.floor(t), w = t - i; return i + 1 < most ? ac[i] * (1 - w) + ac[i + 1] * w : 0; }; let T = 0, best = -1e9; for (let bpm = 62; bpm < 190; bpm *= 1.002) { const t = 60 / bpm * RATE, s = (at(t) + 0.7 * at(2 * t) + 0.6 * at(4 * t) + at(t / 2) + 0.5 * at(t / 4)) * Math.exp(-0.5 * (Math.log2(bpm / 120) / 0.7) ** 2); if (s > best) { best = s; T = t; } }
    if (best <= 0) return null;
    /* a true beat also repeats at its halves and quarters. Then walk through the song from beat to beat, along the way that meets the strongest onsets */
    const D = new Float32Array(n), from = new Int32Array(n).fill(-1), a = Math.round(T * 0.6), z = Math.round(T * 1.6), pull = Array.from({ length: z - a + 1 }, (_, i) => -100 * Math.log((i + a) / T) ** 2); for (let i = 0; i < n; i++) { let m = 0, w = -1; for (let t = a; t <= z && t <= i; t++) { const s = D[i - t] + pull[t - a]; if (s > m) { m = s; w = i - t; } } D[i] = O[i] + m; from[i] = w; }
    let e = n - 1; for (let i = Math.max(0, Math.floor(n - 1.5 * T)); i < n; i++) if (D[i] > D[e]) e = i; const path = []; for (let i = e; i >= 0; i = from[i]) path.push(i); path.reverse(); if (path.length < 8) return null;
    /* most songs keep one tempo: then a ruler is truer than the walk. Half a hop: an onset shows at the end of its rise */
    const fit = (idx) => { let s = 0, x = 0, y = 0, xx = 0, xy = 0; for (const [i, t] of idx) { s++; x += i; y += t; xx += i * i; xy += i * t; } const d = s * xx - x * x, k = (s * xy - x * y) / d; return [(y - k * x) / s, k]; }; let pts = path.map((t, i) => [i, t]), [t0, k] = fit(pts); for (let pass = 0; pass < 6; pass++) { const off = pts.map(([i, t]) => Math.abs(t - t0 - k * i)).sort((p, q) => p - q), lim = Math.max(3, 2.5 * off[off.length >> 1]); pts = path.map((t, i) => [i, t]).filter(([i, t]) => Math.abs(t - t0 - k * i) < lim); if (pts.length < 6) break; [t0, k] = fit(pts); }
    let even = pts.length > 0.6 * path.length; const list = [], walk = path.reduce((s, t) => s + O[t], 0) / path.length;
    if (even) { const hits = (p, q) => { let s = 0; for (let t = p; t < n - 1; t += q) if (t >= 0) { const i = Math.floor(t), w = t - i; s += O[i] * (1 - w) + O[i + 1] * w; } return s; }; let top = -1, p0 = t0, q0 = k; for (let dq = -6; dq <= 6; dq++) for (let dp = -4; dp <= 4; dp++) { const q = k + dq * 0.6 * RATE / n * 0.25, p = t0 + dp * 0.5, s = hits(p, q); if (s > top) { top = s; p0 = p; q0 = q; } } even = top / (n / q0) > 0.8 * walk; if (even) for (let t = p0 - Math.floor(p0 / q0) * q0 - q0; t < n + 2 * q0; t += q0) list.push(t); }
    if (!even) { const m = path.map((_, i) => { const w = path.slice(Math.max(0, i - 2), i + 3); return w.reduce((s, v) => s + v, 0) / w.length; }); m[0] = path[0]; for (let i = 1; i < m.length; i++) m[i] = 0.5 * m[i] + 0.5 * path[i]; const head = m[1] - m[0], tail = m.at(-1) - m.at(-2); for (let t = m[0] - head; t > -head; t -= head) list.unshift(t); list.push(...m); for (let t = m.at(-1) + tail; t < n + tail; t += tail) list.push(t); }
    /* the snare falls on two and four: there the crack above 450 Hz stands out more than the deep thump does. Loud hits count here, not sudden ones */
    const near = (x, t) => { let m = 0; for (let i = Math.max(0, Math.round(t) - 3); i <= Math.min(n - 1, Math.round(t) + 4); i++) m = Math.max(m, x[i]); return m; }, mean4 = (x) => { const v = [1e-9, 1e-9, 1e-9, 1e-9]; list.forEach((t, i) => { v[i % 4] += near(x.loud, t); }); return v; }, odd = (x) => { const v = mean4(x); return Math.log((v[1] + v[3]) / (v[0] + v[2])); }, bass = mean4(deep), first = odd(crack) + 0.3 * odd(high) - odd(deep) > 0 ? 0 : 1, one = bass[first] >= bass[first + 2] ? first : first + 2;
    const T1 = even ? (list.at(-1) - list[0]) / (list.length - 1) : list.map((t, i) => t - list[i - 1]).slice(1).sort((p, q) => p - q)[list.length >> 1]; return { bpm: 60 * RATE / T1, even, one, beats: Float64Array.from(list, (t) => (t - 0.5) * HOP / SR), secs };
  }
  return { EDGES, ZONES, B, parts, beats };
})();
