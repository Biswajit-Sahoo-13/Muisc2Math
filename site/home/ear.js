/* The ear: paste a link, its video opens in a small window, and the radio listens.
   Nothing is fetched from the other site. The browser asks the visitor first and then
   passes on the sound of that one tab; it becomes waves as it comes in, plays less
   than half a second later, and is on the tape when it ends. */
{
  const { $, fine, app } = Kit, form = $("link"), url = $("url"), air = $("air"), go = $("go"), undo = $("undo"), { SR, N } = Deck, MOST = 240, LOUD = 0.002;
  const FILES = /\.(mp3|m4a|aac|ogg|oga|opus|flac|wav|mp4|m4v|mov|webm|m2m|txt|zip)$/i, can = () => !!navigator.mediaDevices?.getDisplayMedia && !!navigator.mediaDevices.getSupportedConstraints().suppressLocalAudioPlayback;
  /* the key says what it does next, and the glass explains it */
  const KEYS = { idle: go.innerHTML, busy: "Wait", open: "Listen", air: "Stop", done: "New link" }, HELP = {
    idle: "Paste a YouTube link. The video opens in a small window, and the radio listens and plays it as waves.", busy: "One moment.", open: "Your browser shows a list. Pick the video there, leave its sound on, and press Share.",
    air: "You hear the video through its waves. Turn the big knob while it plays. Stop puts it on the tape.", done: "Press Play to hear it again, or write it down in the score. Press here for another link.",
  };
  let mode = "idle", now = null, on = null, told = 0, last = 0, mine = null, clear = 0;
  const show = (m, text = "") => { mode = m; url.hidden = m !== "idle"; air.hidden = m === "idle"; undo.hidden = m !== "open"; air.textContent = text; go.innerHTML = KEYS[m]; go.classList.toggle("main", m === "open"); go.classList.toggle("wide", m !== "idle"); go.disabled = m === "busy" || (m === "open" && !can()); go.setAttribute("aria-label", m === "idle" ? "Open the link" : KEYS[m]); app.tips.link = HELP[m]; if (form.matches(":hover,:focus-within")) app.explain(HELP[m]); clearTimeout(clear); if (m === "air") clear = setTimeout(() => app.explain(""), 5000); };
  const wrong = (t) => { url.setCustomValidity(t); url.reportValidity(); };

  /* YouTube writes one video in many ways; all of them become the plain page of that video */
  function read(t) {
    let u; try { u = new URL(/^[a-z]+:\/\//i.test(t = t.trim()) ? t : "https://" + t); } catch { return null; } if (!/^https?:$/.test(u.protocol) || !u.hostname.includes(".")) return null;
    const host = u.hostname.replace(/^(www|m|music)\./, ""), tube = /^youtube(-nocookie)?\.com$/.test(host), id = host === "youtu.be" ? u.pathname.slice(1) : tube ? u.searchParams.get("v") || (/^\/(?:shorts|live|embed)\/([^/]+)/.exec(u.pathname) || [])[1] : null, at = parseInt(u.searchParams.get("t") || u.searchParams.get("start"), 10);
    if (id) return /^[\w-]{11}$/.test(id) ? { url: `https://www.youtube.com/watch?v=${id}${at > 0 ? `&t=${at}s` : ""}`, name: "From YouTube" } : null; return { url: u.href, name: tube ? "From YouTube" : `From ${host}`, file: FILES.test(u.pathname) && decodeURIComponent(u.pathname.split("/").pop()) };
  }
  async function open(q) {
    now = q; if (q.file) { show("busy", "Fetching the file\u2026"); try { const r = await fetch(q.url); if (!r.ok) throw 0; await app.load(new File([await r.blob()], q.file)); url.value = ""; return show("idle"); } catch { url.value = ""; show("idle"); return wrong("That site keeps its files to itself. Download the file and drop it in the radio."); } }
    if (!can()) return show("open", "This browser cannot hear another tab. Use Chrome or Edge."); Deck.stop();
    const w = 520, h = 400, small = window.open("about:blank", "", `popup,width=${w},height=${h},left=${Math.round(screenX + outerWidth - w - 20)},top=${Math.round(screenY + outerHeight - h - 20)}`); if (small) { small.opener = null; small.location = q.url; }
    show("open", small ? "Video ready? Press Listen and pick it in the list." : "The window was blocked. Open the video in a new tab, then press Listen.");
  }
  async function listen() {
    const hand = window.CaptureController ? new CaptureController() : null; let s; Deck.wake();
    try { s = await navigator.mediaDevices.getDisplayMedia({ video: { displaySurface: "browser" }, audio: { suppressLocalAudioPlayback: true, echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 2 }, selfBrowserSurface: "exclude", surfaceSwitching: "exclude", systemAudio: "exclude", monitorTypeSurfaces: "exclude", ...(hand && { controller: hand }) }); } catch { return show("open", "Nothing was shared. Press Listen to try again."); }
    try { hand?.setFocusBehavior("no-focus-change"); } catch { /* the browser decides */ }
    const [track] = s.getAudioTracks(); if (!track) { s.getTracks().forEach((x) => x.stop()); return show("open", "It came without sound. Try again and leave the sound on."); }
    show("busy", "Tuning in\u2026"); const t = await Deck.record(track, MOST); t.name = now?.name || "From a tab"; t.picture = s.getVideoTracks(); t.mute = !track.getSettings().suppressLocalAudioPlayback; on = t; told = -1; last = 0; track.onended = () => finish(); show("air", "Listening\u2026");
  }
  Deck.on("heard", (t) => {
    if (t !== on) return; const o = (t.got - 1) * N; let top = 0; for (const p of t.P) for (let i = o; i < o + N; i += 3) top = Math.max(top, Math.abs(p[i])); if (top > LOUD) last = t.got;
    if (t.got === 5) app.put(t); const sec = Math.floor(t.got * N / SR); if (sec !== told) { told = sec; air.textContent = !last && sec > 6 ? "I hear nothing yet. Is the video playing?" : `Listening, ${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`; }
    if (t.got > 5 && Deck.base !== t) { drop(); return show("open", "You changed the station. Press Listen to go on."); } if (t.got * N >= t.P[0].length) finish(true); else if (last && (t.got - last) * N / SR > 5) finish();
  });
  Deck.on("play", (p) => { if (!p && on && on.got > 5) finish(); }); Deck.on("base", (s) => { if (mode === "done" && s !== mine) { url.value = ""; show("idle"); } });
  const drop = () => { const t = on; on = null; t.picture.forEach((x) => x.stop()); t.end(); return t; };
  /* cut the silence at both ends, and the tape is an ordinary song */
  async function finish(full) {
    if (!on) return; const t = drop(), [l, r] = t.P, loud = (i) => Math.abs(l[i]) > LOUD || Math.abs(r[i]) > LOUD; let a = 0, b = t.got * N; while (a < b && !loud(a)) a++; while (b > a && !loud(b - 1)) b--; Deck.stop(); show("busy", "Winding back\u2026");
    if (b - a < SR / 2) { app.home(); return show("open", "I heard nothing. Was the video playing?"); }
    const s = await Deck.calc("sound", l.slice(a = Math.max(0, a - 1500), b = Math.min(t.got * N, b + SR / 5)), r.slice(a, b)); mine = { ...s, name: t.name, size: 0 }; await app.put(mine, false); show("done", `${full ? "The tape is full: 4 minutes." : "On the tape."} Save it only if you may.`);
  }

  form.onsubmit = (e) => { e.preventDefault(); if (mode === "air") return finish(); if (mode === "open") return listen(); if (mode === "done") { url.value = ""; show("idle"); return url.focus(); } const q = read(url.value); q ? open(q) : wrong("That is not a link. A YouTube link looks like youtube.com/watch?v=\u2026"); };
  url.oninput = () => url.setCustomValidity(""); undo.onclick = () => { show("idle"); url.focus(); url.select(); };
  /* phones cannot hear another tab, and inside another site the browser forbids it */
  if (!fine || window !== window.top) form.remove(); else { show("idle"); app.link = (t) => { const q = read(t); if (!q || mode === "air") return false; url.value = t.trim(); scrollTo({ top: 0 }); open(q); return true; }; }
}
