/* Links. A sound file is fetched as it is. YouTube gives its sound to no website, so a
   YouTube link goes to the free engine on the visitor's own computer, which fetches it
   in the background; the page finds that engine by itself when it served the page, and
   asks before it looks for it from the public one.
   Without an engine the radio can listen along instead, and the visitor chooses: the video opens in a small window,
   the browser asks, and the sound of that one tab becomes waves as it comes in. */
{
  const { $, fine, app } = Kit, form = $("link"), url = $("url"), air = $("air"), go = $("go"), undo = $("undo"), ways = $("ways"), WIN = /win/i.test(navigator.userAgentData?.platform || navigator.platform || ""), { SR, N } = Deck, MOST = 240, LOUD = 0.002;
  const FILES = /\.(mp3|m4a|aac|ogg|oga|opus|flac|wav|mp4|m4v|mov|webm|m2m|txt|zip)$/i, can = () => !!navigator.mediaDevices?.getDisplayMedia && !!navigator.mediaDevices.getSupportedConstraints().suppressLocalAudioPlayback;
  /* the key says what it does next, and the glass explains it */
  const KEYS = { idle: go.innerHTML, busy: "Wait", open: "Listen", air: "Stop", done: "New link" }, HELP = {
    idle: "Paste a YouTube link, or a link to a sound file, and press the arrow.", busy: "One moment. You can go on using the radio.", open: "Your browser shows a list. Pick the video there, leave its sound on, and press Share.",
    air: "You hear the video through its waves. Turn the big knob while it plays. Stop puts it on the tape.", done: "Press Play to hear it again, or write it down in the score. Press here for another link.",
  };
  let mode = "idle", now = null, on = null, told = 0, last = 0, mine = null, clear = 0;
  const show = (m, text = "") => { mode = m; ways.hidden = true; url.hidden = m !== "idle"; air.hidden = m === "idle"; undo.hidden = m !== "open"; air.textContent = text; go.innerHTML = KEYS[m]; go.classList.toggle("main", m === "open"); go.classList.toggle("wide", m !== "idle"); go.disabled = m === "busy" || (m === "open" && !can()); go.setAttribute("aria-label", m === "idle" ? "Open the link" : KEYS[m]); app.tips.link = HELP[m]; if (form.matches(":hover,:focus-within")) app.explain(HELP[m]); clearTimeout(clear); if (m === "air") clear = setTimeout(() => app.explain(""), 5000); };
  /* a YouTube link, and no engine that is known: the visitor chooses how. `why` is what went wrong, if anything did */
  const choose = (why = "") => { show("idle"); $("why").textContent = why || "YouTube gives its sound to no website. There are two ways to hear it here:"; ways.hidden = false; ways.focus({ preventScroll: true }); };
  const wrong = (t) => { url.setCustomValidity(t); url.reportValidity(); };

  /* YouTube writes one video in many ways; all of them become the plain page of that video */
  function read(t) {
    let u; try { u = new URL(/^[a-z]+:\/\//i.test(t = t.trim()) ? t : "https://" + t); } catch { return null; } if (!/^https?:$/.test(u.protocol) || !u.hostname.includes(".")) return null;
    const host = u.hostname.replace(/^(www|m|music)\./, ""), tube = /^youtube(-nocookie)?\.com$/.test(host), id = host === "youtu.be" ? u.pathname.slice(1) : tube ? u.searchParams.get("v") || (/^\/(?:shorts|live|embed)\/([^/]+)/.exec(u.pathname) || [])[1] : null, at = parseInt(u.searchParams.get("t") || u.searchParams.get("start"), 10);
    if (id) return /^[\w-]{11}$/.test(id) ? { tube: true, url: `https://www.youtube.com/watch?v=${id}${at > 0 ? `&t=${at}s` : ""}`, name: "From YouTube" } : null; return { url: u.href, name: tube ? "From YouTube" : `From ${host}`, file: FILES.test(u.pathname) && decodeURIComponent(u.pathname.split("/").pop()) };
  }
  /* ---- the engine on this computer ---- */
  const local = location.protocol === "http:", near = (path, o) => fetch((local ? "" : "http://127.0.0.1:8765") + path, o), KEY = "m2m-engine", known = () => { try { return local || localStorage.getItem(KEY) === "1"; } catch { return local; } };
  async function find(ms) { const c = new AbortController(), t = setTimeout(() => c.abort(), ms); try { const j = await (await near("/api/health", { signal: c.signal })).json(); return j.ok ? j : null; } catch { return null; } finally { clearTimeout(t); } }
  /* A page may not start a program, but it may open a link of a kind that a program has registered: the small engine for Windows does that when it is set up, and start-radio.bat. The browser asks first, and where nothing is registered nothing happens. `asking` leaves time for the browser's own question the first time */
  const pause = (ms) => new Promise((ok) => setTimeout(ok, ms)); async function rouse(asking) {
    let j = await find(asking ? 30000 : 2500); if (j || !fine) return j; const f = document.createElement("iframe"); f.hidden = true; f.src = "music2math://start"; document.body.append(f); const t0 = performance.now();
    while (!j && performance.now() - t0 < 20000) { air.textContent = `Starting your engine\u2026 ${Math.round((performance.now() - t0) / 1000)} s`; await pause(500); j = await find(1500); } f.remove(); return j;
  }
  async function fetched(q, asking) {
    show("busy", "Looking for your engine\u2026"); const j = await rouse(asking); if (!j) return choose("I cannot reach the program on this computer. Is it set up? You can also listen along:"); if (!j.links) return choose("Your engine needs yt-dlp to read YouTube. Install it with: pip install yt-dlp"); try { localStorage.setItem(KEY, "1"); } catch { /* private window */ }
    const t0 = performance.now(), tick = setInterval(() => { air.textContent = `Your engine is fetching it, ${Math.round((performance.now() - t0) / 1000)} s`; }, 500); air.textContent = "Your engine is fetching it\u2026";
    try {
      const r = await near("/api/link", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url: q.url }) }); if (!r.ok) throw new Error((await r.json()).error); const name = decodeURIComponent(r.headers.get("X-Song-Name") || "From YouTube").replace(/[\\/:*?"<>|]+/g, " ").trim(), b = await r.blob(), f = new File([b], `${name}.${/mp4/.test(b.type) ? "m4a" : "weba"}`, { type: b.type }); f.from = "YouTube";
      clearInterval(tick); air.textContent = "Turning it into waves\u2026"; await app.load(f); url.value = ""; show("idle"); app.explain("");
    } catch (e) { choose(e.message || "That did not work. Try again."); } finally { clearInterval(tick); }
  }
  async function open(q) {
    now = q; Deck.wake(); if (q.tube) return known() ? fetched(q) : choose(); if (q.file) { show("busy", "Fetching the file\u2026"); try { const r = await fetch(q.url); if (!r.ok) throw 0; await app.load(new File([await r.blob()], q.file)); url.value = ""; return show("idle"); } catch { url.value = ""; show("idle"); return wrong("That site keeps its files to itself. Download the file and drop it in the radio."); } }
    return along(q);
  }
  function along(q) {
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
  if (!can()) { $("along").disabled = true; $("ways1").textContent = "Nothing to install, but it needs Chrome or Edge: this browser cannot hear another tab."; }
  if (!WIN) { $("ways2").textContent = "The free engine fetches it quietly. On your system it needs Python: the four commands are at the end of this page."; const g = $("get"); g.textContent = "Show me"; g.removeAttribute("download"); g.href = "#encore"; }
  $("get").addEventListener("click", () => { if (!WIN) return; $("ways2").textContent = "Open the file you just got and press Set it up. Windows may say it does not know it yet: More info, then Run anyway."; $("have").textContent = "It is set up"; });
  $("along").onclick = () => along(now); $("have").onclick = () => fetched(now, true); $("shut").onclick = () => { show("idle"); url.focus(); }; ways.addEventListener("keydown", (e) => { if (e.key === "Escape") $("shut").click(); });
  url.oninput = () => url.setCustomValidity(""); undo.onclick = () => { show("idle"); url.focus(); url.select(); };
  /* phones have no engine and cannot hear another tab, and inside another site the browser forbids both */
  if (!fine || window !== window.top) { form.remove(); ways.remove(); } else { show("idle"); app.link = (t) => { const q = read(t); if (!q || mode === "air") return false; url.value = t.trim(); scrollTo({ top: 0 }); open(q); return true; }; }
}
