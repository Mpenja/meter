// Meter phone app: records from the microphone, analyzes on the device in a
// background worker, keeps history and corrections on the phone.

import { saveListen, getListen, deleteListen, allListens, toWav } from "./store.js";
import { makeZip } from "./zip.js";

const $ = id => document.getElementById(id);
const APP_VERSION = "1.1.0";
const SR = 44100;
const TIME_SIGNATURES = ["2/4", "4/4", "2/2", "3/4", "6/8", "12/8", "9/8", "5/4", "5/8", "7/4", "7/8"];

// ---------------------------------------------------------------- offline cache & updates
let swReg = null;
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("sw.js").then(reg => {
    swReg = reg;
    if (reg.waiting && navigator.serviceWorker.controller) updateReady(null);
    reg.addEventListener("updatefound", () => watchInstall(reg.installing));
  }).catch(() => {});
  let reloading = false;
  navigator.serviceWorker.addEventListener("controllerchange", () => {
    if (restartRequested && !reloading) { reloading = true; location.reload(); }
  });
}
let restartRequested = false, latestInfo = null;
function watchInstall(sw) {
  if (!sw) return;
  sw.addEventListener("statechange", () => {
    if (sw.state === "installed" && navigator.serviceWorker.controller) updateReady(latestInfo);
  });
}
function updateReady(info) {
  $("updDot").hidden = false;
  $("restartUpd").hidden = false;
  $("updMsg").textContent = (info ? "Version " + info.version + " is ready" + (info.notes ? ": " + info.notes : ".") : "A new version is ready.")
    + " Restart to start using it.";
}
const standalone = matchMedia("(display-mode: standalone)").matches || navigator.standalone;
if (!standalone && /iPhone|iPad|iPod/.test(navigator.userAgent)) $("install").hidden = false;

// ---------------------------------------------------------------- worker
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let ready = false, pending = null;
const setStatus = (ok, text) => { const s = $("status"); s.className = "status " + (ok ? "ok" : "off"); s.textContent = text; };
const showErr = msg => { const e = $("error"); e.textContent = msg; e.hidden = !msg; };
worker.onmessage = e => {
  const m = e.data;
  if (m.type === "loading") setStatus(false, "downloading detector… " + (m.bytes / 1e6).toFixed(1) + " MB");
  else if (m.type === "ready") { ready = true; setStatus(true, "ready · works offline"); $("detText").textContent = "ready · works offline"; }
  else if (m.type === "progress" && pending) pending.progress(m);
  else if (m.type === "result" && pending) { pending.resolve(m.result); pending = null; }
  else if (m.type === "error") {
    if (pending) { pending.reject(new Error(m.message)); pending = null; }
    else { setStatus(false, "detector failed to load"); showErr("The detector couldn't load: " + m.message + ". Check your connection and reload."); }
  }
};
worker.postMessage({ type: "load" });
function analyze(audio, onProgress) {
  return new Promise((resolve, reject) => {
    pending = { resolve, reject, progress: onProgress };
    worker.postMessage({ type: "analyze", id: Date.now(), audio }, [audio.buffer]);
  });
}

// ---------------------------------------------------------------- recording
let seconds = 20;
$("dur").addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b) return;
  [...$("dur").children].forEach(x => x.classList.toggle("on", x === b));
  seconds = +b.dataset.s;
});
const C = 2 * Math.PI * 104;
function setProgress(f) { const p = $("prog"); p.style.strokeDashoffset = C * (1 - Math.max(0, Math.min(1, f))); p.style.opacity = f > 0 ? 1 : 0; }

// Raw microphone (no voice processing), mono float samples at 44100 Hz.
async function record(secs) {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
  });
  let ctx;
  try { ctx = new AudioContext({ sampleRate: SR }); } catch (e) { ctx = new (window.AudioContext || window.webkitAudioContext)(); }
  await ctx.resume();
  const rate = ctx.sampleRate, src = ctx.createMediaStreamSource(stream), proc = ctx.createScriptProcessor(4096, 1, 1);
  const chunks = [], need = Math.round(secs * rate);
  let n = 0;
  const samples = await new Promise(resolve => {
    proc.onaudioprocess = ev => {
      const d = ev.inputBuffer.getChannelData(0);
      chunks.push(new Float32Array(d)); n += d.length;
      let pk = 0; for (let i = 0; i < d.length; i += 8) pk = Math.max(pk, Math.abs(d[i]));
      $("level").firstElementChild.style.width = Math.min(100, Math.sqrt(pk) * 140) + "%";
      setProgress(n / need);
      $("listen").firstChild.textContent = Math.max(0, Math.ceil((need - n) / rate)) + " s";
      if (n >= need) {
        proc.disconnect(); src.disconnect(); stream.getTracks().forEach(t => t.stop());
        const out = new Float32Array(need);
        let o = 0; for (const c of chunks) { out.set(c.subarray(0, Math.min(c.length, need - o)), o); o += c.length; if (o >= need) break; }
        resolve(out);
      }
    };
    src.connect(proc); proc.connect(ctx.destination);
  });
  ctx.close();
  return rate === SR ? samples : await resample(samples, rate, SR);
}

// Browser-quality resampling via an offline audio graph.
async function resample(x, from, to) {
  const len = Math.round(x.length * to / from), off = new OfflineAudioContext(1, len, to);
  const buf = off.createBuffer(1, x.length, from); buf.copyToChannel(x, 0);
  const s = off.createBufferSource(); s.buffer = buf; s.connect(off.destination); s.start();
  return (await off.startRendering()).getChannelData(0).slice();
}

let busy = false, current = null;
$("listen").addEventListener("click", async () => {
  if (busy) return;
  busy = true; showErr(""); $("saved").textContent = "";
  const btn = $("listen");
  btn.classList.add("busy"); $("level").classList.add("on");
  btn.innerHTML = '…<span class="sub">listening</span>';
  try {
    const audio = await record(seconds);
    $("level").classList.remove("on"); setProgress(0);
    const wav = toWav(audio, SR);
    if (!ready) btn.innerHTML = 'Loading…<span class="sub">downloading the detector</span>';
    const result = await analyze(audio, m => {
      setProgress(m.fraction);
      btn.innerHTML = Math.round(100 * m.fraction) + '%<span class="sub">' + m.stage.toLowerCase() + '</span>';
    });
    const id = new Date().toISOString().replace(/[:.]/g, "-");
    current = { id, time: new Date().toISOString(), result, wav, label: null };
    await saveListen(current);
    show(current); // ---------------------------------------------------------------- settings
$("verText").textContent = APP_VERSION;
async function openSettings() {
  const n = (await allListens()).length;
  $("countText").textContent = n + " recording" + (n === 1 ? "" : "s");
  $("detText").textContent = ready ? "ready · works offline" : $("status").textContent;
  $("scrim").classList.add("on"); $("settings").classList.add("on");
}
function closeSettings() { $("settings").classList.remove("on"); $("scrim").classList.remove("on"); }
$("settingsBtn").onclick = openSettings; $("closeSettings").onclick = closeSettings;
$("scrim").addEventListener("click", closeSettings);

$("checkUpd").onclick = async () => {
  const msg = $("updMsg"), btn = $("checkUpd");
  btn.disabled = true; msg.textContent = "Checking…";
  try {
    const r = await fetch("version.json?t=" + Date.now(), { cache: "no-store" });
    if (!r.ok) throw new Error(r.status);
    latestInfo = await r.json();
    if (latestInfo.version === APP_VERSION) {
      msg.textContent = "You're up to date (version " + APP_VERSION + ").";
      return;
    }
    if (!swReg) {                                   // no offline cache: a reload gets the new files
      msg.textContent = "Version " + latestInfo.version + " is available.";
      $("restartUpd").hidden = false; return;
    }
    if (swReg.waiting) { updateReady(latestInfo); return; }
    msg.textContent = "Downloading version " + latestInfo.version + "…";
    await swReg.update();
    if (swReg.waiting) updateReady(latestInfo);
    else if (swReg.installing) watchInstall(swReg.installing);
    else msg.textContent = "Version " + latestInfo.version + " is on the way; try again in a minute.";
  } catch (e) {
    msg.textContent = "Couldn't check for updates. Are you online?";
  } finally { btn.disabled = false; }
};
$("restartUpd").onclick = () => {
  restartRequested = true;
  if (swReg && swReg.waiting) swReg.waiting.postMessage("skipWaiting");
  else location.reload();
};

loadHistory();
  } catch (e) {
    if (e.name === "NotAllowedError") showErr("Microphone access was blocked. Allow it when asked (or in Settings › Safari › Microphone), then try again.");
    else showErr("Something went wrong: " + (e.message || e));
  } finally {
    busy = false; btn.classList.remove("busy"); $("level").classList.remove("on"); setProgress(0);
    btn.innerHTML = 'Listen<span class="sub">tap, then play music</span>';
  }
});

// ---------------------------------------------------------------- result card
const pct = p => Math.round((p || 0) * 100) + "%";
const keyText = k => (k || "").replace(/^([A-G])b /, "$1♭ ").replace(/^([A-G])# /, "$1♯ ");
const levelOf = p => p >= .75 ? ["high", "var(--good)"] : p >= .5 ? ["medium", "var(--warn)"] : ["low", "var(--bad)"];
const labelText = l => l.exact + (l.feel === "compound duple" && l.exact === "4/4" ? " (felt in threes)" : "");
let playerUrl = null;
function show(item) {
  const r = item.result;
  $("result").hidden = false;
  if (playerUrl) URL.revokeObjectURL(playerUrl);
  if (item.wav) { playerUrl = URL.createObjectURL(item.wav); $("player").src = playerUrl; $("player").hidden = false; }
  if (!r.time_signature) {
    $("num").textContent = "?"; $("den").textContent = "?";
    $("feel").textContent = r.note || "No steady beat found.";
    $("confbar").style.width = "0"; $("conftxt").textContent = ""; $("alt").textContent = "";
    $("bpm").textContent = "–"; $("bpmsub").textContent = "";
  } else {
    const [a, b] = r.time_signature.split("/");
    $("num").textContent = a; $("den").textContent = b;
    $("feel").textContent = r.feel_label;
    const [lv, col] = levelOf(r.feel_confidence);
    $("confbar").style.width = pct(r.feel_confidence); $("confbar").style.background = col;
    $("conftxt").textContent = pct(r.feel_confidence) + " · " + lv;
    const alt = [];
    if (r.phrasing_alternative && r.phrasing_confidence < .8) alt.push("Could also be written " + r.phrasing_alternative + ".");
    if (r.feel_confidence < .6 && r.feel_runner_up_label) alt.push("Other possibility: " + r.feel_runner_up_label + " (" + pct(r.feel_runner_up_confidence) + ").");
    $("alt").textContent = alt.join(" ");
    $("bpm").textContent = Math.round(r.bpm) + " BPM";
    $("bpmsub").textContent = "or " + Math.round(r.bpm_alternatives[0]) + " / " + Math.round(r.bpm_alternatives[1]);
  }
  $("key").textContent = r.key ? keyText(r.key) : "–";
  $("keysub").textContent = r.relative_key ? "same notes as " + keyText(r.relative_key) : "";
  $("saved").textContent = item.label ? "You marked this as " + labelText(item.label) + "." : "";
  $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------------- history
const esc = s => s.replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
async function loadHistory() {
  const items = await allListens(), ul = $("hist");
  ul.innerHTML = "";
  $("exportBtn").disabled = !items.some(i => i.label);
  if (!items.length) { ul.innerHTML = '<li class="empty">Nothing yet. Tap Listen.</li>'; return; }
  for (const it of items) {
    const r = it.result, li = document.createElement("li");
    const when = new Date(it.time).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
    let tag = "";
    if (it.label) {
      const right = it.label.exact === r.time_signature;
      tag = `<span class="tag ${right ? "" : "wrong"}">${right ? "✓ right" : "✗ " + esc(labelText(it.label))}</span>`;
    }
    li.innerHTML = `<div class="mini">${r.time_signature || "?"}</div>
      <div class="meta"><b>${it.label && it.label.song ? esc(it.label.song) : keyText(r.key)}</b><br>${when}${r.bpm ? " · " + Math.round(r.bpm) + " BPM" : ""}</div>${tag}`;
    li.onclick = async () => { current = await getListen(it.id); show(current); };
    ul.appendChild(li);
  }
}

// ---------------------------------------------------------------- correct it
let pick = null;
function openSheet() {
  if (!current) return;
  const chips = $("chips"); chips.innerHTML = "";
  pick = current.label ? current.label.exact : null;
  for (const s of TIME_SIGNATURES) {
    const c = document.createElement("button"); c.className = "chip" + (s === pick ? " on" : ""); c.textContent = s;
    c.onclick = () => { pick = s; [...chips.children].forEach(x => x.classList.toggle("on", x === c)); };
    chips.appendChild(c);
  }
  $("shuffle").checked = !!(current.label && current.label.feel);
  $("song").value = current.label && current.label.song || "";
  $("scrim").classList.add("on"); $("sheet").classList.add("on");
}
function closeSheet() { $("scrim").classList.remove("on"); $("sheet").classList.remove("on"); }
$("correctBtn").onclick = openSheet; $("cancel").onclick = closeSheet; $("scrim").onclick = closeSheet;
$("save").onclick = async () => {
  if (!pick) return;
  const label = { exact: pick };
  if ($("shuffle").checked) label.feel = "compound duple";
  const song = $("song").value.trim(); if (song) label.song = song.slice(0, 120);
  current.label = label; await saveListen(current); closeSheet();
  const n = (await allListens()).filter(i => i.label).length;
  $("saved").textContent = "Saved as " + labelText(label) + ". " + n + " labeled recording" + (n === 1 ? "" : "s") + " on this phone.";
  // ---------------------------------------------------------------- settings
$("verText").textContent = APP_VERSION;
async function openSettings() {
  const n = (await allListens()).length;
  $("countText").textContent = n + " recording" + (n === 1 ? "" : "s");
  $("detText").textContent = ready ? "ready · works offline" : $("status").textContent;
  $("scrim").classList.add("on"); $("settings").classList.add("on");
}
function closeSettings() { $("settings").classList.remove("on"); $("scrim").classList.remove("on"); }
$("settingsBtn").onclick = openSettings; $("closeSettings").onclick = closeSettings;
$("scrim").addEventListener("click", closeSettings);

$("checkUpd").onclick = async () => {
  const msg = $("updMsg"), btn = $("checkUpd");
  btn.disabled = true; msg.textContent = "Checking…";
  try {
    const r = await fetch("version.json?t=" + Date.now(), { cache: "no-store" });
    if (!r.ok) throw new Error(r.status);
    latestInfo = await r.json();
    if (latestInfo.version === APP_VERSION) {
      msg.textContent = "You're up to date (version " + APP_VERSION + ").";
      return;
    }
    if (!swReg) {                                   // no offline cache: a reload gets the new files
      msg.textContent = "Version " + latestInfo.version + " is available.";
      $("restartUpd").hidden = false; return;
    }
    if (swReg.waiting) { updateReady(latestInfo); return; }
    msg.textContent = "Downloading version " + latestInfo.version + "…";
    await swReg.update();
    if (swReg.waiting) updateReady(latestInfo);
    else if (swReg.installing) watchInstall(swReg.installing);
    else msg.textContent = "Version " + latestInfo.version + " is on the way; try again in a minute.";
  } catch (e) {
    msg.textContent = "Couldn't check for updates. Are you online?";
  } finally { btn.disabled = false; }
};
$("restartUpd").onclick = () => {
  restartRequested = true;
  if (swReg && swReg.waiting) swReg.waiting.postMessage("skipWaiting");
  else location.reload();
};

loadHistory();
};
$("del").onclick = async () => {
  if (!current || !confirm("Delete this recording and its result from your phone?")) return;
  await deleteListen(current.id); current = null; closeSheet(); $("result").hidden = true; // ---------------------------------------------------------------- settings
$("verText").textContent = APP_VERSION;
async function openSettings() {
  const n = (await allListens()).length;
  $("countText").textContent = n + " recording" + (n === 1 ? "" : "s");
  $("detText").textContent = ready ? "ready · works offline" : $("status").textContent;
  $("scrim").classList.add("on"); $("settings").classList.add("on");
}
function closeSettings() { $("settings").classList.remove("on"); $("scrim").classList.remove("on"); }
$("settingsBtn").onclick = openSettings; $("closeSettings").onclick = closeSettings;
$("scrim").addEventListener("click", closeSettings);

$("checkUpd").onclick = async () => {
  const msg = $("updMsg"), btn = $("checkUpd");
  btn.disabled = true; msg.textContent = "Checking…";
  try {
    const r = await fetch("version.json?t=" + Date.now(), { cache: "no-store" });
    if (!r.ok) throw new Error(r.status);
    latestInfo = await r.json();
    if (latestInfo.version === APP_VERSION) {
      msg.textContent = "You're up to date (version " + APP_VERSION + ").";
      return;
    }
    if (!swReg) {                                   // no offline cache: a reload gets the new files
      msg.textContent = "Version " + latestInfo.version + " is available.";
      $("restartUpd").hidden = false; return;
    }
    if (swReg.waiting) { updateReady(latestInfo); return; }
    msg.textContent = "Downloading version " + latestInfo.version + "…";
    await swReg.update();
    if (swReg.waiting) updateReady(latestInfo);
    else if (swReg.installing) watchInstall(swReg.installing);
    else msg.textContent = "Version " + latestInfo.version + " is on the way; try again in a minute.";
  } catch (e) {
    msg.textContent = "Couldn't check for updates. Are you online?";
  } finally { btn.disabled = false; }
};
$("restartUpd").onclick = () => {
  restartRequested = true;
  if (swReg && swReg.waiting) swReg.waiting.postMessage("skipWaiting");
  else location.reload();
};

loadHistory();
};

// ---------------------------------------------------------------- export
// One .zip: the labeled recordings, labels.json (the format test_meter.py
// reads) and results.json (what the detector said).
$("exportBtn").onclick = async () => {
  const items = (await allListens()).filter(i => i.label);
  if (!items.length) return;
  const files = [], labels = {}, results = {};
  for (const it of items) {
    const name = it.id + ".wav";
    files.push({ name: "recordings/" + name, data: new Uint8Array(await it.wav.arrayBuffer()) });
    labels[name] = it.label; results[name] = it.result;
  }
  const enc = new TextEncoder();
  files.push({ name: "recordings/labels.json", data: enc.encode(JSON.stringify(labels, null, 1)) });
  files.push({ name: "recordings/results.json", data: enc.encode(JSON.stringify(results, null, 1)) });
  const zip = makeZip(files), fname = "meter-recordings-" + new Date().toISOString().slice(0, 10) + ".zip";
  const file = new File([zip], fname, { type: "application/zip" });
  if (navigator.canShare && navigator.canShare({ files: [file] })) {
    try { await navigator.share({ files: [file], title: "Meter recordings" }); return; } catch (e) { if (e.name === "AbortError") return; }
  }
  const a = document.createElement("a"); a.href = URL.createObjectURL(file); a.download = fname; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
};

// ---------------------------------------------------------------- settings
$("verText").textContent = APP_VERSION;
async function openSettings() {
  const n = (await allListens()).length;
  $("countText").textContent = n + " recording" + (n === 1 ? "" : "s");
  $("detText").textContent = ready ? "ready · works offline" : $("status").textContent;
  $("scrim").classList.add("on"); $("settings").classList.add("on");
}
function closeSettings() { $("settings").classList.remove("on"); $("scrim").classList.remove("on"); }
$("settingsBtn").onclick = openSettings; $("closeSettings").onclick = closeSettings;
$("scrim").addEventListener("click", closeSettings);

$("checkUpd").onclick = async () => {
  const msg = $("updMsg"), btn = $("checkUpd");
  btn.disabled = true; msg.textContent = "Checking…";
  try {
    const r = await fetch("version.json?t=" + Date.now(), { cache: "no-store" });
    if (!r.ok) throw new Error(r.status);
    latestInfo = await r.json();
    if (latestInfo.version === APP_VERSION) {
      msg.textContent = "You're up to date (version " + APP_VERSION + ").";
      return;
    }
    if (!swReg) {                                   // no offline cache: a reload gets the new files
      msg.textContent = "Version " + latestInfo.version + " is available.";
      $("restartUpd").hidden = false; return;
    }
    if (swReg.waiting) { updateReady(latestInfo); return; }
    msg.textContent = "Downloading version " + latestInfo.version + "…";
    await swReg.update();
    if (swReg.waiting) updateReady(latestInfo);
    else if (swReg.installing) watchInstall(swReg.installing);
    else msg.textContent = "Version " + latestInfo.version + " is on the way; try again in a minute.";
  } catch (e) {
    msg.textContent = "Couldn't check for updates. Are you online?";
  } finally { btn.disabled = false; }
};
$("restartUpd").onclick = () => {
  restartRequested = true;
  if (swReg && swReg.waiting) swReg.waiting.postMessage("skipWaiting");
  else location.reload();
};

loadHistory();
