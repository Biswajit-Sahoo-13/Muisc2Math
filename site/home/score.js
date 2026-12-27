/* The score: a song as text. Write the tape down, paste or change equations, hear
   them, and keep them as .m2m or .txt. The maths is in pen.js. */
{
  const { $, fine, app } = Kit, box = $("sheet"), SHOW = 300; let plain = "", shown = "", name = "", complex = false, busy = false;
  const tell = (t) => { $("scoresay").textContent = t; }, many = (t) => t.split("\n").filter((q) => q.trim() && !q.trim().startsWith("#")).length, count = () => { const n = many(text()); $("lines").textContent = n === 1 ? "1 line" : `${n.toLocaleString("en")} lines`; };
  /* a long score shows its first lines; as long as nobody changes them, all of it plays and is saved */
  const text = () => box.value === shown && plain ? complex ? PEN.toComplex(plain) : plain : box.value;
  function show(t, title = "") { plain = t; name = title; const all = (complex ? PEN.toComplex(t) : t).split("\n"); box.value = all.length > SHOW + 30 ? all.slice(0, SHOW).join("\n") + `\n# and ${(all.length - SHOW).toLocaleString("en")} more lines: they play too, and the saved file has them all` : all.join("\n"); shown = box.value; box.scrollTop = 0; count(); }
  const work = async (what, job) => { if (busy) return; busy = true; const stop = (v) => tell(`${what} ${Math.round(100 * v)}%`); step = stop; stop(0); for (const b of BUTTONS) b.disabled = true; try { await job(); } catch (e) { tell(e.message); } busy = false; step = null; for (const b of BUTTONS) b.disabled = false; };
  let step = null; const BUTTONS = ["writeit", "playit", "savem", "savet"].map($); Deck.on("part", (v) => step?.(v));
  $("writeit").onclick = () => work("Writing it down:", async () => { const s = app.source(), t = performance.now(), r = await Deck.calc("strike", s.l, s.r, s.name, fine ? 110 : 80); show(r.text, s.name); await app.put({ ...r, name: s.name || "The score" }); tell(`${r.count.toLocaleString("en")} lines for ${Math.round(s.l.length / Deck.SR)} seconds, written in ${((performance.now() - t) / 1000).toFixed(0)} s. You are hearing the text now.`); });
  const play = () => work("Reading it:", async () => { const t = text(), r = await Deck.calc("sheet", t, Deck.SR * (fine ? 240 : 90)); await app.put({ ...r, text: t, name: r.name || name || "The score" }); tell("You are hearing the text now."); }); $("playit").onclick = play;
  $("tapeit").onclick = () => app.back() ? tell("You are hearing the tape again.") : tell("There is no other tape in the radio.");
  $("savet").onclick = () => app.keep(`${app.clean(name) || "score"}.txt`, text(), tell); $("savem").onclick = () => work("Packing:", async () => { const { bytes } = await Deck.calc("seal", text()); await app.keep(`${app.clean(name) || "score"}.m2m`, bytes, tell); }); $("opent").onclick = () => $("file").click();
  for (const b of document.querySelectorAll("#pick button")) b.onclick = () => { const v = b.dataset.c === "1"; if (v === complex) return; const same = box.value === shown && plain; if (!same) plain = box.value; complex = v; for (const o of document.querySelectorAll("#pick button")) o.setAttribute("aria-pressed", o === b); show(plain, name); };
  box.addEventListener("input", count); box.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) play(); });
  /* paste anywhere: a file goes in the radio, a link opens beside it, equations go on the sheet and play */
  addEventListener("paste", (e) => { if (/^(INPUT|TEXTAREA)$/.test(e.target.tagName)) return; const f = e.clipboardData?.files[0]; if (f) return app.load(f); const t = (e.clipboardData?.getData("text/plain") || "").trim(); if (/^(https?:\/\/|www\.|youtu)\S+$/i.test(t)) { e.preventDefault(); app.link?.(t); return; } if (t.length > 3 && /[=*^+()\/]/.test(t) && /[a-z0-9]/i.test(t)) { e.preventDefault(); $("score").scrollIntoView(); show(t); play(); } });
  show(`# Every line is one sound, and they are added up. t is in seconds.
0.6*exp(-7*mod(t,0.5))*sin(2*pi*(48*mod(t,0.5)+5*(1-exp(-28*mod(t,0.5)))))
0.16*exp(-45*mod(t+0.25,0.5))*noise(6000,14000)
0.22*exp(-5*mod(t,0.25))*sin(2*pi*220*2^(floor(mod(2*t,8))*3/12)*t)
re(0.2*exp((-3+2765i)*mod(t,1)))`); app.onText = (t, title) => { show(t, title); tell("You are hearing the text now."); };
}
