/* The score: a song as text. The tape writes itself down in the background: all of it, every moment a
   sum of waves, or a short version with one line for each sound. Paste or change equations, hear them,
   and keep them as .m2m or .txt. The maths is in pen.js. */
{
  const { $, fine, app, seen } = Kit, box = $("sheet"), pick = $("pick"), SHOW = 300, ROOM = 120000, MORE = /\n# and [\d,]+ more lines: [^\n]*$/; let plain = "", shown = "", rest = 0, hidden = 0, name = "", complex = false, busy = false, example = true, kind = "whole";
  const tell = (t) => { $("scoresay").textContent = t; }, num = (n) => n.toLocaleString("en"), many = (t) => { let n = 0; for (const q of t.split("\n")) if (q && !q.startsWith("#") && q.trim()) n++; return n; }, long = (s) => s < 60 ? `${Math.round(s)} seconds` : `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`, size = (n) => n < 1e6 ? `${Math.max(1, Math.round(n / 1000))} KB` : `${(n / 1e6).toFixed(1)} MB`;
  const label = (n, waves, more = "") => { $("lines").textContent = `${example && box.value === shown ? "An example: " : ""}${waves ? `${num(waves)} waves in ` : ""}${num(n)} ${n === 1 ? "line" : "lines"}${more}`; }, same = () => box.value === shown && !!plain;
  const count = () => { const w = same() && [tape?.whole, tape?.short].find((s) => s && s.text === plain); label(many(box.value) + (MORE.test(box.value) ? hidden : 0), w ? w.waves : 0); };
  /* a long score shows its first lines. The others play too, also when you change the ones you see */
  const turn = (t) => complex ? PEN.toComplex(t) : t, text = () => same() ? turn(plain) : rest && MORE.test(box.value) ? box.value.replace(MORE, () => "\n" + turn(plain.slice(rest))) : box.value;
  function show(t, title = "") {
    plain = t; name = title; example = false; let at = 0, n = 0; while (n < SHOW + 30 && at >= 0 && at < ROOM) { const e = t.indexOf("\n", at); if (e < 0) { at = t.length; break; } at = e + 1; n++; }
    rest = at < t.length ? at : 0; hidden = rest ? many(t.slice(rest)) : 0; const head = turn(rest ? t.slice(0, rest - 1) : t); box.value = hidden ? `${head}\n# and ${num(hidden)} more lines: they play too, and the saved file has them all` : head; shown = box.value; box.scrollTop = box.scrollLeft = 0; count();
  }

  /* ---- the song on the tape. The whole of it takes a moment; the short version is searched for a stretch at a time while it plays ---- */
  let tape = null, now = 0, writing = false; const quit = () => { now++; Deck.rest(); writing = false; }, press = () => { for (const b of pick.querySelectorAll("[data-k]")) { b.hidden = !tape; b.setAttribute("aria-pressed", b.dataset.k === kind); } for (const b of pick.querySelectorAll("[data-c]")) b.setAttribute("aria-pressed", (b.dataset.c === "1") === complex); };
  const blank = (t) => { plain = box.value = shown = ""; rest = hidden = 0; name = t; example = false; $("lines").textContent = "Your song"; };
  function begin(st) {
    quit(); const own = box.value !== shown; tape = { P: st.data.P, title: st.title, secs: st.data.P[0].length / Deck.SR, cut: !!st.data.cut, whole: null, short: null, wait: true }; press();
    if (own) return tell("Your own text is still here. Press Write down the tape to see the song's.");
    blank(st.title); tell(fine ? "Your song is being written down\u2026" : "Your song is written down when you get here."); if (fine) write();
  }
  const done = (s) => { const w = s === tape.whole; tell(w ? `${tape.cut ? `The first ${long(tape.secs)} of your song` : "Your whole song"} as equations. They hold ${share(s.match)}% of it. Press Hear the text to compare.` : `The short version: ${num(s.count)} lines for ${long(tape.secs)} of music, one for each sound that stands out. A sketch, not the whole song.`); };
  async function write() {
    const t = tape, my = now, how = kind; if (!t) return; t.wait = false; if (t[how]) { show(t[how].text, t.title); return done(t[how]); } writing = true; const free = () => my === now && !busy, mine = () => box.value === shown;
    try {
      let s; if (how === "whole") s = await Deck.bg("moments", [t.P[0], t.P[1], t.title], (v) => { if (free()) tell(`Writing your song down: ${Math.round(100 * v)}%`); });
      else { let got = "", n = 0, parts = 0, full = false; s = await Deck.bg("lines", [t.P[0], t.P[1], t.title, fine ? 110 : 80], (more) => { if (my !== now) return; got += more; n += many(more); if (mine()) { if (!full) { full = n > SHOW; show(got, t.title); } plain = got; } label(n, 0, " so far"); if (free()) tell(`Looking for the sounds that stand out: ${Math.min(100, Math.round(600 * parts++ / t.secs))}%`); }); }
      if (my !== now) return; t[how] = s; if (mine()) show(s.text, t.title); if (!busy) done(s);
    } catch (e) { if (my === now) tell(e.message); } if (my === now) writing = false;
  }
  app.onTape = (st) => { if (st.data.live) { quit(); tape = null; press(); blank(""); return tell("The radio is still listening. The score starts when the tape is finished."); } if (!st.text) begin(st); };
  if (!fine) setInterval(() => { if (tape?.wait && box.value === shown && seen($("score"))) write(); }, 700);

  const BUTTONS = ["writeit", "playit", "savem", "savet", "doll"].map($); let step = null; Deck.on("part", (v) => { if (typeof v === "number") step?.(v); });
  const work = async (what, job) => { if (busy) return; busy = true; if (what) { step = (v) => tell(`${what} ${Math.round(100 * v)}%`); step(0); } for (const b of BUTTONS) b.disabled = true; try { await job(); } catch (e) { tell(e.message); } busy = false; step = null; for (const b of BUTTONS) b.disabled = false; };
  $("writeit").onclick = () => {
    if (tape && app.now()?.data.P === tape.P) { if (writing) return tell("It is being written."); if (!tape[kind]) blank(tape.title); return write(); }
    work("Writing it down:", async () => { const s = app.source(), r = kind === "whole" ? await Deck.calc("moments", s.l, s.r, s.name) : await Deck.calc("lines", s.l, s.r, s.name, fine ? 110 : 80); show(r.text, s.name); await hear(); });
  };
  /* how much of the song the text alone gives back: both are compared sample by sample */
  const match = (a, b) => { let xy = 0, xx = 1e-20, yy = 1e-20; const n = Math.min(a[0].length, b[0].length); for (const c of [0, 1]) for (let i = 0; i < n; i += 3) { const p = a[c][i], q = b[c][i]; xy += p * q; xx += p * p; yy += q * q; } return 100 * xy * xy / (xx * yy); }, share = (v) => v > 99 ? (Math.floor(v * 10) / 10).toFixed(1) : v.toFixed(0);
  async function hear() {
    const t = text(), which = same() && tape && ["whole", "short"].find((k) => tape[k]?.text === plain), r = await Deck.calc("sheet", t, Deck.SR * (fine ? 240 : 90)); await app.put({ ...r, text: t, name: r.name || name || "The score" }); if (r.waves) label(many(box.value) + hidden, r.waves);
    const v = which && share(match(tape.P, r.P)); tell(which === "whole" ? `You are hearing the text now: ${num(r.waves)} waves, added up. They give back ${v}% of ${tape.cut ? "those minutes" : "the song"}.` : which ? `You are hearing the short version. Its ${num(r.count)} lines give back ${v}% of the song. Press Full for all of it.` : "You are hearing the text now.");
  }
  const play = () => work("Reading it:", hear); $("playit").onclick = play;
  $("tapeit").onclick = () => app.back() ? tell("You are hearing the tape again.") : tell("There is no other tape in the radio.");
  /* the text of a song is saved as a program: this page reads it, and Dollchan plays it as it is */
  $("savet").onclick = () => work("", async () => { const t = text(), p = await Deck.calc("program", t).catch(() => null), data = p ? p.code : t; await app.keep(`${app.clean(name) || "score"}.txt`, data, (m) => tell(m.startsWith("Saved") && p ? `${m} ${size(data.length)} of equations. Dollchan plays it too: paste all of it there, with Funcbeat and 44100Hz.${data.length > 1e6 ? " To send the song, save the .m2m: it is far smaller." : ""}` : m)); });
  /* somebody else's player, which gets nothing but the equations. The link takes as many as fit in a link, from where the tape is or else from the loudest part, and all of them are copied */
  const loudest = (P, secs) => { const step = Deck.SR, sums = []; for (let i = 0; i < P[0].length; i += step) { let e = 0; for (let j = i; j < Math.min(P[0].length, i + step); j += 5) e += P[0][j] ** 2 + P[1][j] ** 2; sums.push(e); } let best = 0, at = 0; for (let i = 0; i + secs <= sums.length; i++) { let e = 0; for (let j = 0; j < secs; j++) e += sums[i + j]; if (e > best * 1.02) { best = e; at = i; } } return at; };
  let packed = null; const CTRL = /mac|iphone|ipad/i.test(navigator.platform || "") ? "\u2318" : "Ctrl+", clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  $("doll").onclick = () => work("", async () => {
    const t = text(); if (packed?.t !== t) { tell("Packing the equations for Dollchan\u2026"); const now = app.now?.(), P = now?.data?.P || tape?.P, from = now && Deck.time > 3 ? Deck.time : P ? loudest(P, 8) : 0; packed = { t, ...(await Deck.calc("dollchan", t, from)) }; }
    const p = packed, copied = !p.all && fine && !!(await navigator.clipboard?.writeText(p.code).then(() => true, () => false)), w = window.open(p.url, "_blank"); if (!w) return tell("Your browser stopped the new tab. Press the key again, or allow it in the address bar."); w.opener = null;
    tell(`Dollchan is open with ${p.all ? "your whole song" : `${Math.round(p.secs)} seconds of your song, from ${clock(p.start)}`}. Press its play key.${copied ? ` For all of it, click into the text there and press ${CTRL}A, then ${CTRL}V: it is copied already.` : ""} It is not our player, and it gets nothing but these equations.`);
  });
  /* a short text is packed as it is. A whole song is packed as waves: the same sums, many times smaller than their text */
  $("savem").onclick = () => work("", async () => {
    const st = app.now(), t = text(); if (st && same() && tape?.whole && plain === tape.whole.text && st.data.P === tape.P) return app.pack(st, tell);
    if (t.length < 2e5) { const { bytes } = await Deck.calc("seal", t); return app.keep(`${app.clean(name) || "score"} text.m2m`, bytes, (m) => tell(m.startsWith("Saved") ? `${m} ${size(bytes.length)}.` : m)); }
    tell("Reading it\u2026"); const r = await Deck.calc("sheet", t, Deck.SR * (fine ? 240 : 90)); await app.pack({ data: r, title: r.name || name || "The score", text: t }, tell);
  });
  $("opent").onclick = () => $("file").click();
  pick.onclick = (e) => {
    const b = e.target.closest("button"); if (!b) return; if (b.dataset.k) { if (b.dataset.k === kind && (writing || (same() && plain === tape?.[kind]?.text))) return; kind = b.dataset.k; quit(); press(); if (!tape[kind]) blank(tape.title); return write(); }
    const v = b.dataset.c === "1"; if (v === complex) return; const was = example, t = same() ? plain : complex ? PEN.toPlain(text()) : text(); complex = v; press(); if (t) show(t, name); example = was; count();
  };
  box.addEventListener("input", count); box.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) play(); });
  /* paste anywhere: a file goes in the radio, a link is fetched, equations go on the sheet and play */
  addEventListener("paste", (e) => { if (/^(INPUT|TEXTAREA)$/.test(e.target.tagName)) return; const f = e.clipboardData?.files[0]; if (f) return app.load(f); const t = (e.clipboardData?.getData("text/plain") || "").trim(); if (/^(https?:\/\/|www\.|youtu)\S+$/i.test(t)) { e.preventDefault(); app.link?.(t); return; } if (t.length > 3 && /[=*^+()\/]/.test(t) && /[a-z0-9]/i.test(t)) { e.preventDefault(); $("score").scrollIntoView(); show(PEN.inside(t)); play(); } });
  show(`# Every line is one sound, and they are added up. t is in seconds.
0.6*exp(-7*mod(t,0.5))*sin(2*pi*(48*mod(t,0.5)+5*(1-exp(-28*mod(t,0.5)))))
0.16*exp(-45*mod(t+0.25,0.5))*noise(6000,14000)
0.22*exp(-5*mod(t,0.25))*sin(2*pi*220*2^(floor(mod(2*t,8))*3/12)*t)
re(0.2*exp((-3+2765i)*mod(t,1)))`); example = true; press(); count(); tell("This is an example. Put in a song, and its own equations appear here. Or paste yours."); app.onText = (t, title, waves) => { quit(); show(t, title); if (waves) label(many(box.value) + hidden, waves); tell("You are hearing the text now."); };
}
