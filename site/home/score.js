/* The score: a song as text. The tape writes itself down in the background; paste or
   change equations, hear them, and keep them as .m2m or .txt. The maths is in pen.js. */
{
  const { $, fine, app, seen } = Kit, box = $("sheet"), SHOW = 300; let plain = "", shown = "", name = "", complex = false, busy = false, example = true;
  const tell = (t) => { $("scoresay").textContent = t; }, many = (t) => t.split("\n").filter((q) => q.trim() && !q.trim().startsWith("#")).length, long = (s) => s < 60 ? `${Math.round(s)} seconds` : `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`, label = (n, more = "") => { $("lines").textContent = `${example && box.value === shown ? "An example: " : ""}${n.toLocaleString("en")} ${n === 1 ? "line" : "lines"}${more}`; }, count = () => label(many(text()));
  /* a long score shows its first lines; as long as nobody changes them, all of it plays and is saved */
  const text = () => box.value === shown && plain ? complex ? PEN.toComplex(plain) : plain : box.value;
  function show(t, title = "") { plain = t; name = title; example = false; const all = (complex ? PEN.toComplex(t) : t).split("\n"); box.value = all.length > SHOW + 30 ? all.slice(0, SHOW).join("\n") + `\n# and ${(all.length - SHOW).toLocaleString("en")} more lines: they play too, and the saved file has them all` : all.join("\n"); shown = box.value; box.scrollTop = 0; count(); }

  /* ---- the song on the tape, written down a stretch at a time while it plays ---- */
  let tape = null, turn = 0, writing = false;
  function begin(st) {
    const my = ++turn; Deck.rest(); writing = false; tape = { P: st.data.P, title: st.title, secs: st.data.P[0].length / Deck.SR, text: "", done: false, wait: true };
    if (box.value !== shown) return tell("Your own text is still here. Press Write down the tape to see the song's.");
    plain = box.value = shown = ""; name = st.title; example = false; $("lines").textContent = "Your song"; tell(fine ? "Your song is being written down\u2026" : "Your song is written down when you get here."); if (fine) write(my);
  }
  async function write(my = turn) {
    const t = tape; if (!t || !t.wait) return; t.wait = false; writing = true; let n = 0, full = false; const from = performance.now();
    try {
      const s = await Deck.bg("lines", [t.P[0], t.P[1], t.title, fine ? 110 : 80], (more) => { if (my !== turn) return; t.text += more; n += many(more); const at = Math.min(100, Math.round(600 * ((t.parts = (t.parts || 0) + 1) - 1) / t.secs)); if (box.value === shown) { if (!full) { full = n > SHOW; show(t.text, t.title); } plain = t.text; name = t.title; } label(n, " so far"); if (!busy) tell(`Writing your song down: ${at}%. The lines are its own, found in the sound.`); });
      if (my !== turn) return; t.text = s.text; t.done = true; if (box.value === shown) show(s.text, t.title); if (!busy) tell(`${s.count.toLocaleString("en")} lines for ${long(t.secs)} of music, found in ${Math.round((performance.now() - from) / 1000)} s. Press Hear the text to compare.`);
    } catch (e) { if (my === turn) tell(e.message); } if (my === turn) writing = false;
  }
  app.onTape = (st) => { if (st.data.live) { turn++; Deck.rest(); tape = null; writing = false; plain = box.value = shown = ""; $("lines").textContent = "Your song"; return tell("The radio is still listening. The score starts when the tape is finished."); } if (!st.text) begin(st); };
  if (!fine) setInterval(() => { if (tape?.wait && seen($("score"))) write(); }, 700);

  const work = async (what, job) => { if (busy) return; busy = true; const stop = (v) => tell(`${what} ${Math.round(100 * v)}%`); step = stop; stop(0); for (const b of BUTTONS) b.disabled = true; try { await job(); } catch (e) { tell(e.message); } busy = false; step = null; for (const b of BUTTONS) b.disabled = false; };
  let step = null; const BUTTONS = ["writeit", "playit", "savem", "savet"].map($); Deck.on("part", (v) => { if (typeof v === "number") step?.(v); });
  $("writeit").onclick = () => {
    if (tape && app.now()?.data.P === tape.P) { if (tape.done || writing) { show(tape.text, tape.title); return tell(tape.done ? "This is your song. Press Hear the text to compare." : "It is still being written."); } if (tape.wait) { plain = box.value = shown = ""; return write(); } }
    work("Writing it down:", async () => { const s = app.source(), t = performance.now(), r = await Deck.calc("strike", s.l, s.r, s.name, fine ? 110 : 80); show(r.text, s.name); await app.put({ ...r, name: s.name || "The score" }); tell(`${r.count.toLocaleString("en")} lines for ${long(s.l.length / Deck.SR)}, written in ${((performance.now() - t) / 1000).toFixed(0)} s. You are hearing the text now.`); });
  };
  /* how much of the song the text alone gives back */
  const match = (a, b) => { let xy = 0, xx = 1e-20, yy = 1e-20; const n = Math.min(a[0].length, b[0].length); for (const c of [0, 1]) for (let i = 0; i < n; i += 3) { const p = a[c][i], q = b[c][i]; xy += p * q; xx += p * p; yy += q * q; } return 100 * xy * xy / (xx * yy); };
  const play = () => work("Reading it:", async () => { const t = text(), own = tape && plain === tape.text && box.value === shown, r = await Deck.calc("sheet", t, Deck.SR * (fine ? 240 : 90)); await app.put({ ...r, text: t, name: r.name || name || "The score" }); tell(own ? `You are hearing the text now. These lines alone give back ${match(tape.P, r.P).toFixed(0)}% of the song.` : "You are hearing the text now."); }); $("playit").onclick = play;
  $("tapeit").onclick = () => app.back() ? tell("You are hearing the tape again.") : tell("There is no other tape in the radio.");
  $("savet").onclick = () => app.keep(`${app.clean(name) || "score"}.txt`, text(), tell); $("savem").onclick = () => work("Packing:", async () => { const { bytes } = await Deck.calc("seal", text()); await app.keep(`${app.clean(name) || "score"} text.m2m`, bytes, tell); }); $("opent").onclick = () => $("file").click();
  for (const b of document.querySelectorAll("#pick button")) b.onclick = () => { const v = b.dataset.c === "1"; if (v === complex) return; const same = box.value === shown && plain, was = example; if (!same) plain = box.value; complex = v; for (const o of document.querySelectorAll("#pick button")) o.setAttribute("aria-pressed", o === b); show(plain, name); example = was; count(); };
  box.addEventListener("input", count); box.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) play(); });
  /* paste anywhere: a file goes in the radio, a link is fetched, equations go on the sheet and play */
  addEventListener("paste", (e) => { if (/^(INPUT|TEXTAREA)$/.test(e.target.tagName)) return; const f = e.clipboardData?.files[0]; if (f) return app.load(f); const t = (e.clipboardData?.getData("text/plain") || "").trim(); if (/^(https?:\/\/|www\.|youtu)\S+$/i.test(t)) { e.preventDefault(); app.link?.(t); return; } if (t.length > 3 && /[=*^+()\/]/.test(t) && /[a-z0-9]/i.test(t)) { e.preventDefault(); $("score").scrollIntoView(); show(t); play(); } });
  show(`# Every line is one sound, and they are added up. t is in seconds.
0.6*exp(-7*mod(t,0.5))*sin(2*pi*(48*mod(t,0.5)+5*(1-exp(-28*mod(t,0.5)))))
0.16*exp(-45*mod(t+0.25,0.5))*noise(6000,14000)
0.22*exp(-5*mod(t,0.25))*sin(2*pi*220*2^(floor(mod(2*t,8))*3/12)*t)
re(0.2*exp((-3+2765i)*mod(t,1)))`); example = true; count(); tell("This is an example. Put in a song, and its own equations appear here. Or paste yours."); app.onText = (t, title) => { turn++; Deck.rest(); writing = false; show(t, title); tell("You are hearing the text now."); };
}
