// Runs the player's own decoder outside a browser, so the tests can compare
// it with the Python renderer. The code comes straight out of site/beat.html.
//
//   node tools/beat_player_core.cjs song.m2m out.raw
//
// Writes interleaved stereo float64 samples and prints what it decoded.
"use strict";
const fs = require("node:fs"), path = require("node:path");
const html = fs.readFileSync(path.join(__dirname, "..", "site", "beat.html"), "utf8");
const core = html.slice(html.indexOf("/* CORE"), html.indexOf("/* END CORE */"));
const api = new Function(core.replace('"use strict";', "") + "; return { unpack, renderBeat, renderProject, findDrops, work };")();
(async () => {
  const [, , file, out] = process.argv;
  const song = await api.unpack(new Uint8Array(fs.readFileSync(file)));
  if (song.format === "m2m-wave") {
    const t = performance.now(), a = api.work(song), raw = new Float64Array(2 * song.n);
    for (let i = 0; i < song.n; i++) { raw[2 * i] = a.L[i]; raw[2 * i + 1] = a.R[i]; }
    fs.writeFileSync(out, Buffer.from(raw.buffer));
    return process.stdout.write(JSON.stringify({ song: { ...song, payload: song.payload.length }, waves: a.info.waves, blocks: a.info.blocks, top: a.info.freq.slice(0, 4), ms: Math.round(performance.now() - t) }));
  }
  const beat = song.format === "m2m-beat", a = beat ? api.renderBeat(song) : api.renderProject(song);
  const raw = new Float64Array(2 * a.left.length);
  for (let i = 0; i < a.left.length; i++) { raw[2 * i] = a.left[i]; raw[2 * i + 1] = a.right[i]; }
  fs.writeFileSync(out, Buffer.from(raw.buffer));
  process.stdout.write(JSON.stringify({ song, drops: beat ? api.findDrops(song) : [] }));
})().catch((e) => { process.stderr.write(e.message); process.exit(1); });
