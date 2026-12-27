/* The score: a song as text, right below the radio. The tape writes itself down in the background: all of
   it, every moment a sum of waves, or a short version with one line for each sound. Read it, hear it against
   the song, change it, keep it as .m2m or .txt, or play it in Dollchan. The maths is in pen.js. */
{
  const { $, fine, app, seen } = Kit, box = $("sheet"), pick = $("pick"), doll = $("doll"), SHOW = 300, ROOM = 120000, MORE = /\n# and [\d,]+ more lines: [^\n]*$/; let plain = "", shown = "", rest = 0, hidden = 0, name = "", complex = false, busy = false, example = true, kind = "whole";
  const tell = (t) => { $("scoresay").textContent = t; }, strip = (t) => { $("peek").textContent = t; }, num = (n) => n.toLocaleString("en"), many = (t) => { let n = 0; for (const q of t.split("\n")) if (q && !q.startsWith("#") && q.trim()) n++; return n; }, long = (s) => s < 60 ? `${Math.round(s)} seconds` : `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`, size = (n) => n < 1e6 ? `${Math.max(1, Math.round(n / 1000))} KB` : `${(n / 1e6).toFixed(1)} MB`;
  const label = (n, waves, more = "") => { $("lines").textContent = `${example && box.value === shown ? "An example: " : ""}${waves ? `${num(waves)} waves in ` : ""}${num(n)} ${n === 1 ? "line" : "lines"}${more}`; }, same = () => box.value === shown && !!plain;
  const count = () => { const w = same() && [tape?.whole, tape?.short].find((s) => s && s.text === plain); label(many(box.value) + (MORE.test(box.value) ? hidden : 0), w ? w.waves : 0); keys(); };
  /* a long score shows its first lines. The others play too, also when you change the ones you see */
  const turn = (t) => complex ? PEN.toComplex(t) : t, text = () => same() ? turn(plain) : rest && MORE.test(box.value) ? box.value.replace(MORE, () => "\n" + turn(plain.slice(rest))) : box.value;
  function show(t, title = "") {
    plain = t; name = title; example = false; let at = 0, n = 0; while (n < SHOW + 30 && at >= 0 && at < ROOM) { const e = t.indexOf("\n", at); if (e < 0) { at = t.length; break; } at = e + 1; n++; }
    rest = at < t.length ? at : 0; hidden = rest ? many(t.slice(rest)) : 0; const head = turn(rest ? t.slice(0, rest - 1) : t); box.value = hidden ? `${head}\n# and ${num(hidden)} more lines: they play too, and the saved file has them all` : head; shown = box.value; box.scrollTop = box.scrollLeft = 0; count();
  }

  /* ---- the song on the tape. The whole of it takes a moment; the short version is searched for a stretch at a time while it plays ---- */
  let tape = null, now = 0, writing = false; const quit = () => { now++; Deck.rest(); writing = false; }, press = () => { for (const b of pick.querySelectorAll("[data-k]")) { b.hidden = !tape; b.setAttribute("aria-pressed", b.dataset.k === kind); } for (const b of pick.querySelectorAll("[data-c]")) b.setAttribute("aria-pressed", (b.dataset.c === "1") === complex); keys(); };
  /* the keys say what you hear, and offer only what there is */
  function keys() { const h = app.hears(), w = $("writeit"); $("tapeit").disabled = !tape || busy; $("tapeit").setAttribute("aria-pressed", h === "tape"); $("playit").setAttribute("aria-pressed", h === "text"); w.hidden = tape ? writing || same() : !example; w.textContent = tape ? "Write the song down again" : "Write down the band"; } for (const k of ["play", "base"]) Deck.on(k, keys);

  /* ---- Dollchan: somebody else's player, which gets nothing but the equations. The link is made ahead, so that the key is a plain link: a browser opens those at once and never blocks them ---- */
  let part = null, why = "", asked = false, aims = 0, soon = 0; const unaim = (t) => { aims++; clearTimeout(soon); part = null; why = t; doll.removeAttribute("href"); doll.setAttribute("aria-disabled", "true"); }, clock = (v) => `${Math.floor(v / 60)}:${String(Math.floor(v % 60)).padStart(2, "0")}`;
  const loudest = (P, secs) => { const step = Deck.SR, sums = []; for (let i = 0; i < P[0].length; i += step) { let e = 0; for (let j = i; j < Math.min(P[0].length, i + step); j += 5) e += P[0][j] ** 2 + P[1][j] ** 2; sums.push(e); } let best = 0, at = 0; for (let i = 0; i + secs <= sums.length; i++) { let e = 0; for (let j = 0; j < secs; j++) e += sums[i + j]; if (e > best * 1.02) { best = e; at = i; } } return at; };
  async function aim(P) {
    unaim("One moment, the link is being made."); const my = aims;
    try { const l = await Deck.calc("dollchan", same() ? plain : text(), P ? loudest(P, 8) : 0); if (my !== aims) return; part = l; doll.href = l.url; doll.setAttribute("aria-disabled", "false"); if (asked) tell("Your song is ready. Press Open in Dollchan now."); }
    catch (e) { if (my === aims) { why = /^Dollchan/.test(e.message) ? e.message : "This browser cannot make the link. Save as .txt and paste it in Dollchan."; if (asked) tell(why); } } asked = false;
  }
  doll.onclick = (e) => {
    if (!part) { e.preventDefault(); asked = !example; return tell(why); }
    tell(`Dollchan opens in a new tab with ${part.all ? "your whole song" : `${Math.round(part.secs)} seconds of your song, from ${clock(part.start)}`}. Press its play key.${part.all ? "" : " For all of it, press Copy on the sheet. Then click into the text there and press " + CTRL + "A and " + CTRL + "V."} It is not our player, and it gets nothing but these equations.`);
  };
  const CTRL = /mac|iphone|ipad/i.test(navigator.platform || "") ? "\u2318" : "Ctrl+";

  const blank = (t) => { plain = box.value = shown = ""; rest = hidden = 0; name = t; example = false; $("lines").textContent = "Your song"; };
  function begin(st) {
    quit(); const own = box.value !== shown; heard = null; asked = false; tape = { P: st.data.P, title: st.title, secs: st.data.P[0].length / Deck.SR, cut: !!st.data.cut, whole: null, short: null, wait: true }; press();
    if (own) return tell("Your own text is still here. Press Write the song down again to see the song's.");
    blank(st.title); unaim("Dollchan is ready when your song is written down."); strip("Your song in equations"); tell(fine ? "Your song is being written down\u2026" : "Your song is written down when you get here."); if (fine) write();
  }
  const done = (s) => { const w = s === tape.whole; tell(w ? `${tape.cut ? `The first ${long(tape.secs)} of your song` : "Your whole song"} as equations: they hold ${share(s.match)}% of it. Press The equations and The song to compare them by ear.` : `The short version: ${num(s.count)} lines for ${long(tape.secs)} of music, one for each sound that stands out. A sketch, not the whole song.`); };
  async function write() {
    const t = tape, my = now, how = kind; if (!t) return; t.wait = false; if (t[how]) { show(t[how].text, t.title); aim(t.P); return done(t[how]); } writing = true; keys(); const far = (v) => { const p = `${Math.round(100 * v)}%`; strip(`Writing your song down: ${p}`); if (free()) tell(`Writing your song down: ${p}${asked ? ". Then Open in Dollchan is ready." : ""}`); }; const free = () => my === now && !busy, mine = () => box.value === shown;
    try {
      let s; if (how === "whole") s = await Deck.bg("moments", [t.P[0], t.P[1], t.title], far);
      else { let got = "", n = 0, parts = 0, full = false; s = await Deck.bg("lines", [t.P[0], t.P[1], t.title, fine ? 110 : 80], (more) => { if (my !== now) return; got += more; n += many(more); if (mine()) { if (!full) { full = n > SHOW; show(got, t.title); } plain = got; } label(n, 0, " so far"); if (free()) tell(`Looking for the sounds that stand out: ${Math.min(100, Math.round(600 * parts++ / t.secs))}%`); }); }
      if (my !== now) return; t[how] = s; writing = false; strip(how === "whole" ? `Your song in ${num(s.waves)} waves` : `Your song in ${num(s.count)} lines`); if (mine()) { show(s.text, t.title); aim(t.P); } if (!busy) done(s);
    } catch (e) { if (my === now) { tell(e.message); strip("The score"); } } if (my === now) { writing = false; keys(); }
  }
  app.onTape = (st) => { if (st.data.live) { quit(); tape = null; press(); blank(""); unaim("Dollchan is ready when the tape is finished and written down."); strip("The radio is listening"); return tell("The radio is still listening. The score starts when the tape is finished."); } if (st.text || (tape && tape.P === st.data.P)) return keys(); begin(st); };
  if (!fine) setInterval(() => { if (tape?.wait && box.value === shown && seen($("score"))) write(); }, 700);

  const BUTTONS = ["writeit", "playit", "savem", "savet", "copyit"].map($); let step = null; Deck.on("part", (v) => { if (typeof v === "number") step?.(v); });
  const work = async (what, job) => { if (busy) return; busy = true; if (what) { step = (v) => tell(`${what} ${Math.round(100 * v)}%`); step(0); } for (const b of BUTTONS) b.disabled = true; keys(); try { await job(); } catch (e) { tell(e.message); } busy = false; step = null; for (const b of BUTTONS) b.disabled = false; keys(); };
  $("writeit").onclick = () => {
    if (tape && app.now()?.data.P === tape.P) { if (writing) return tell("It is being written."); if (!tape[kind]) blank(tape.title); return write(); }
    work("Writing it down:", async () => { const s = app.source(), r = kind === "whole" ? await Deck.calc("moments", s.l, s.r, s.name) : await Deck.calc("lines", s.l, s.r, s.name, fine ? 110 : 80); show(r.text, s.name); aim([s.l, s.r]); strip(`${s.name} in ${num(r.waves || r.count)} ${r.waves ? "waves" : "lines"}`); await hear(); });
  };
  /* how much of the song the text alone gives back: both are compared sample by sample */
  const match = (a, b) => { let xy = 0, xx = 1e-20, yy = 1e-20; const n = Math.min(a[0].length, b[0].length); for (const c of [0, 1]) for (let i = 0; i < n; i += 3) { const p = a[c][i], q = b[c][i]; xy += p * q; xx += p * p; yy += q * q; } return 100 * xy * xy / (xx * yy); }, share = (v) => v > 99 ? (Math.floor(v * 10) / 10).toFixed(1) : v.toFixed(0);
  /* going from the song to its equations keeps the place, and the second time it takes no time */
  let heard = null; const place = () => { const P = app.sound(); return P && (P === tape?.P || P === heard?.r.P) ? Deck.time : 0; };
  async function hear() {
    const t = text(), which = same() && tape && ["whole", "short"].find((k) => tape[k]?.text === plain), r = heard?.t === t ? heard.r : await Deck.calc("sheet", t, Deck.SR * (fine ? 240 : 90)), from = which ? place() : 0; heard = { t, r }; await app.put({ ...r, text: t, name: r.name || name || "The score" }, true, from); if (r.waves) label(many(box.value) + hidden, r.waves);
    const v = which && share(match(tape.P, r.P)); tell(which === "whole" ? `You are hearing the equations: ${num(r.waves)} waves, added up. They give back ${v}% of ${tape.cut ? "those minutes" : "the song"}.` : which ? `You are hearing the short version. Its ${num(r.count)} lines give back ${v}% of the song. Press Full for all of it.` : "You are hearing the text now.");
  }
  const play = () => work("Reading it:", hear); $("playit").onclick = () => app.hears() === "text" && heard?.t === text() ? Deck.stop() : play();
  $("tapeit").onclick = () => { if (app.hears() === "tape") return Deck.stop(); const from = place(); app.back(from); tell("You are hearing the song itself. Press The equations to compare."); };
  /* all of the text, ready for Dollchan and for this page */
  $("copyit").onclick = () => work("", async () => { tell("Copying\u2026"); const t = text(), p = await Deck.calc("program", t).catch(() => null), d = p ? p.code : t; try { await navigator.clipboard.writeText(d); } catch { return tell("Your browser did not let the page copy. Save as .txt: it holds the same text."); } tell(`Copied, ${size(d.length)}.${p ? ` In Dollchan, click into the text and press ${CTRL}A, then ${CTRL}V. Its settings are Funcbeat and 44100Hz.` : ""}`); });
  $("savet").onclick = () => work("", async () => { const t = text(), p = await Deck.calc("program", t).catch(() => null), data = p ? p.code : t; await app.keep(`${app.clean(name) || "score"}.txt`, data, (m) => tell(m.startsWith("Saved") && p ? `${m} ${size(data.length)} of equations. Dollchan plays it too: paste all of it there, with Funcbeat and 44100Hz.${data.length > 1e6 ? " To send the song, save the .m2m: it is far smaller." : ""}` : m)); });
  /* a short text is packed as it is. A whole song is packed as waves: the same sums, many times smaller than their text */
  $("savem").onclick = () => work("", async () => {
    const st = app.now(), t = text(); if (st && same() && tape?.whole && plain === tape.whole.text && st.data.P === tape.P) return app.pack(st, tell);
    if (t.length < 2e5) { const { bytes } = await Deck.calc("seal", t); return app.keep(`${app.clean(name) || "score"} text.m2m`, bytes, (m) => tell(m.startsWith("Saved") ? `${m} ${size(bytes.length)}.` : m)); }
    tell("Reading it\u2026"); const r = await Deck.calc("sheet", t, Deck.SR * (fine ? 240 : 90)); await app.pack({ data: r, title: r.name || name || "The score", text: t }, tell);
  });
  $("opent").onclick = () => $("file").click();
  /* the strip on top leads to the score, and back to the radio */
  const up = () => scrollY > $("score").offsetTop - innerHeight * 0.4; $("strip").onclick = (e) => { e.preventDefault(); scrollTo({ top: up() ? 0 : $("score").offsetTop, behavior: Kit.calm ? "auto" : "smooth" }); }; addEventListener("scroll", () => { $("strip").classList.toggle("up", up()); }, { passive: true });
  pick.onclick = (e) => {
    const b = e.target.closest("button"); if (!b) return; if (b.dataset.k) { if (b.dataset.k === kind && (writing || (same() && plain === tape?.[kind]?.text))) return; kind = b.dataset.k; quit(); press(); if (!tape[kind]) blank(tape.title); return write(); }
    const v = b.dataset.c === "1"; if (v === complex) return; const was = example, t = same() ? plain : complex ? PEN.toPlain(text()) : text(); complex = v; press(); if (t) show(t, name); example = was; count();
  };
  box.addEventListener("input", () => { count(); unaim("One moment, the link is being made."); soon = setTimeout(() => aim(), 900); }); box.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) play(); });
  /* paste anywhere: a file goes in the radio, a link is fetched, equations go on the sheet and play */
  addEventListener("paste", (e) => { if (/^(INPUT|TEXTAREA)$/.test(e.target.tagName)) return; const f = e.clipboardData?.files[0]; if (f) return app.load(f); const t = (e.clipboardData?.getData("text/plain") || "").trim(); if (/^(https?:\/\/|www\.|youtu)\S+$/i.test(t)) { e.preventDefault(); app.link?.(t); return; } if (t.length > 3 && /[=*^+()\/]/.test(t) && /[a-z0-9]/i.test(t)) { e.preventDefault(); $("score").scrollIntoView(); show(PEN.inside(t)); play(); } });
  show(`# Every line is one sound, and they are added up. t is in seconds.
0.6*exp(-7*mod(t,0.5))*sin(2*pi*(48*mod(t,0.5)+5*(1-exp(-28*mod(t,0.5)))))
0.16*exp(-45*mod(t+0.25,0.5))*noise(6000,14000)
0.22*exp(-5*mod(t,0.25))*sin(2*pi*220*2^(floor(mod(2*t,8))*3/12)*t)
re(0.2*exp((-3+2765i)*mod(t,1)))`); example = true; press(); count(); unaim("Put in a song first. Then its equations open in Dollchan."); tell("This is an example. Put in a song, and its own equations appear here. Or paste yours.");
  app.onText = (t, title, waves) => { quit(); tape = heard = null; press(); show(t, title); if (waves) label(many(box.value) + hidden, waves); strip(waves ? `${title} in ${num(waves)} waves` : title); tell("You are hearing the equations of this file."); heard = { t: text(), r: app.data() }; aim(app.sound()); };
}
