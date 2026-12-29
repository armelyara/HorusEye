// HorusEye interface - talks to the FastAPI bridge (server.py) over the real Q3 loop.
"use strict";

const $ = (id) => document.getElementById(id);
const feed = $("feed"), overlays = $("overlays"), inner = document.querySelector(".inner"), camera = $("camera");
const thread = $("thread"), txtin = $("txtin"), micbtn = $("micbtn");
const vstate = $("vstate"), cstate = $("cstate"), statustx = $("statustx");

let MODEL = "gemini";
const FRAME = "emerg.jpg";    // the current frame fed to HorusEye (Horus_dev-relative)
let QWEN_URL = "";            // filled from /config; if the server is healthy, the mic uses Whisper (better French)
let WHISPER_OK = false;       // true only when the Qwen GPU server actually answers /health

// Discover the Qwen GPU server and CHECK it is reachable, so the mic only uses
// Whisper when it really works and otherwise falls back to browser recognition.
fetch("/config").then((r) => r.json()).then(async (c) => {
  QWEN_URL = c.qwen_url || "";
  if (!QWEN_URL) return;
  try {
    const h = await fetch(QWEN_URL.replace(/\/$/, "") + "/health", { signal: AbortSignal.timeout(4000) });
    const j = await h.json();
    WHISPER_OK = !!(j && j.ok);
  } catch (e) { WHISPER_OK = false; }
}).catch(() => {});

// ---- clocks ----
const t0 = Date.now();
setInterval(() => {
  const n = new Date();
  $("clock").textContent = String(n.getHours()).padStart(2, "0") + ":" + String(n.getMinutes()).padStart(2, "0");
  const s = Math.floor((Date.now() - t0) / 1000);
  $("rectime").textContent = String((s / 60) | 0).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
}, 1000);

// ---- conversation ----
function addMsg(who, text) {
  if (!text) return;
  const m = document.createElement("div");
  m.className = "msg " + (who === "horus" ? "horus" : "op");
  m.innerHTML = `<div class="who">${who === "horus" ? "HORUSEYE" : "OPÉRATEUR"}</div><div class="tx"></div>`;
  m.querySelector(".tx").textContent = text;
  inner.appendChild(m);
  thread.scrollTop = thread.scrollHeight;
}

// ---- reticles over the feed (box_2d = [ymin,xmin,ymax,xmax] normalized 0-1000) ----
let LAST = null;
function coverRect() {
  const w = feed.clientWidth, h = feed.clientHeight, nw = feed.naturalWidth, nh = feed.naturalHeight;
  if (!nw || !nh) return { x: 0, y: 0, w, h };
  const s = Math.max(w / nw, h / nh);
  const dw = nw * s, dh = nh * s;
  return { x: (w - dw) / 2, y: (h - dh) / 2, w: dw, h: dh };
}
function drawReticles(data) {
  overlays.innerHTML = "";
  if (!data || !data.victims) return;
  const r = coverRect();
  const vetoP = (data.veto && data.veto.perception) || [];
  data.victims.forEach((v, i) => {
    const b = v.box_2d; if (!b || b.length !== 4) return;
    const [ymin, xmin, ymax, xmax] = b;
    const el = document.createElement("div");
    const status = (vetoP[i] && vetoP[i].status) || "uncalibrated";
    const ok = status === "proceed";                     // only a CALIBRATED pass is "certified"
    el.className = "retic " + (ok ? "ok" : "unsure");
    el.style.left = (r.x + (xmin / 1000) * r.w) + "px";
    el.style.top = (r.y + (ymin / 1000) * r.h) + "px";
    el.style.width = ((xmax - xmin) / 1000 * r.w) + "px";
    el.style.height = ((ymax - ymin) / 1000 * r.h) + "px";
    const conf = (v.posture_confidence != null ? v.posture_confidence : 0).toFixed(2);
    const tag = ok ? `CERTIFIÉ · ${conf}` : `${(v.posture || "?")} · ${conf} · NON CERTIFIÉ`;
    if (ok) {
      el.innerHTML = `<div class="c" style="left:0;top:0;border-left:1.4px solid;border-top:1.4px solid"></div>
        <div class="c" style="right:0;top:0;border-right:1.4px solid;border-top:1.4px solid"></div>
        <div class="c" style="left:0;bottom:0;border-left:1.4px solid;border-bottom:1.4px solid"></div>
        <div class="c" style="right:0;bottom:0;border-right:1.4px solid;border-bottom:1.4px solid"></div>`;
    }
    const lab = document.createElement("div"); lab.className = "lab"; lab.textContent = tag;
    el.appendChild(lab);
    overlays.appendChild(el);
  });
  LAST = data;
}

// ---- focus framing: zoom the camera onto one victim box (pure view op, no model change) ----
let FOCUSED = false;
function focusOn(b) {
  if (!b || b.length !== 4) return;
  const r = coverRect();
  const [ymin, xmin, ymax, xmax] = b;
  const cx = r.x + ((xmin + xmax) / 2 / 1000) * r.w;
  const cy = r.y + ((ymin + ymax) / 2 / 1000) * r.h;
  const bw = Math.max(1, (xmax - xmin) / 1000 * r.w), bh = Math.max(1, (ymax - ymin) / 1000 * r.h);
  const vw = camera.clientWidth, vh = camera.clientHeight;
  const scale = Math.min(3.2, Math.max(1.5, 0.55 * Math.min(vw / bw, vh / bh)));
  [feed, overlays].forEach((el) => {
    el.style.transformOrigin = cx + "px " + cy + "px";
    el.style.transform = "translate(" + (vw / 2 - cx) + "px," + (vh / 2 - cy) + "px) scale(" + scale + ")";
  });
  FOCUSED = true;
  statustx.textContent = "FOCUS · VICTIME";
}
function unfocus() {
  if (!FOCUSED) return;
  [feed, overlays].forEach((el) => { el.style.transform = "none"; el.style.transformOrigin = "50% 50%"; });
  FOCUSED = false;
}
document.addEventListener("keydown", (e) => { if (e.key === "Escape") unfocus(); });
camera.addEventListener("dblclick", unfocus);
window.addEventListener("resize", () => { drawReticles(LAST); if (LAST && LAST.focus) focusOn(LAST.focus); });

// ---- render a situation payload ----
function render(data) {
  if (data.error) { addMsg("horus", "Erreur : " + data.error); vstate.textContent = "· erreur ·"; return; }
  const sc = data.scene || {}, c = data.counts || {}, plan = data.plan || {};
  statustx.textContent = `AUTONOME · ${String(sc.label || "scène").toUpperCase()} · 360°`;
  const people = `${c.victim || 0} victime(s), ${c.responder || 0} secours, ${c.bystander || 0} badaud(s)`;
  vstate.textContent = "· parle ·";
  addMsg("horus", `${sc.label || "Scène"} détecté. Sur zone : ${people}.`);
  if (plan.recommendation) addMsg("horus", plan.recommendation);
  if (plan.uncertainty) addMsg("horus", "Incertain : " + plan.uncertainty);
  drawReticles(data);
  if (data.focus) focusOn(data.focus); else unfocus();
  setTimeout(() => (vstate.textContent = "· en veille ·"), 1200);
}

async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return r.json();
}

async function perceive() {
  unfocus();
  vstate.textContent = "· perçoit… ·"; cstate.textContent = "analyse de la scène…";
  try { const d = await post("/perceive", { image_path: FRAME, model: MODEL }); render(d); }
  catch (e) { addMsg("horus", "Backend injoignable. Le serveur tourne-t-il ?"); }
  cstate.textContent = "";
}

async function respond(feedback) {
  addMsg("op", feedback);
  vstate.textContent = "· réfléchit… ·"; cstate.textContent = "HorusEye recadre…";
  try {
    const d = await post("/respond", { feedback, model: MODEL });
    const plan = d.plan || {};
    if (plan.recommendation) addMsg("horus", plan.recommendation);
    if (plan.uncertainty) addMsg("horus", "Incertain : " + plan.uncertainty);
    drawReticles(d);
    if (d.focus) focusOn(d.focus);   // operator targeted a victim -> frame on it
  } catch (e) { addMsg("horus", "Backend injoignable."); }
  vstate.textContent = "· en veille ·"; cstate.textContent = "";
}

// ---- text fallback: type a precise instruction, Enter sends ----
txtin.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && txtin.value.trim()) { const t = txtin.value.trim(); txtin.value = ""; respond(t); }
});

// ---- voice: Whisper on the GPU server when available (good French), else Web Speech ----
let mediaRec = null, chunks = [], webrec = null, recording = false;

async function startWhisper() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  chunks = [];
  mediaRec = new MediaRecorder(stream);
  mediaRec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
  mediaRec.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());
    micbtn.classList.remove("on"); vstate.textContent = "· transcrit… ·";
    const blob = new Blob(chunks, { type: "audio/webm" });
    const fd = new FormData(); fd.append("audio", blob, "a.webm");
    try {
      const r = await fetch(QWEN_URL.replace(/\/$/, "") + "/transcribe", { method: "POST", body: fd });
      const j = await r.json();
      vstate.textContent = "· en veille ·";
      if (j.text && j.text.trim()) respond(j.text.trim());
      else cstate.textContent = "rien compris — réessaie ou écris";
    } catch (e) {
      WHISPER_OK = false;
      cstate.textContent = "serveur voix KO — reclique (reconnaissance navigateur)";
      vstate.textContent = "· en veille ·";
    }
  };
  mediaRec.start(); micbtn.classList.add("on"); vstate.textContent = "· à l'écoute · (reclique pour envoyer)";
}

function startWebSpeech() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) { cstate.textContent = "voix indisponible — écris ta consigne"; return; }
  if (!webrec) {
    webrec = new SR(); webrec.lang = "fr-FR"; webrec.interimResults = true; webrec.continuous = false; webrec.maxAlternatives = 1;
    let fin = "";
    webrec.onstart = () => { micbtn.classList.add("on"); vstate.textContent = "· à l'écoute ·"; txtin.value = ""; fin = ""; };
    webrec.onresult = (e) => {
      fin = ""; let it = "";
      for (const res of e.results) { if (res.isFinal) fin += res[0].transcript; else it += res[0].transcript; }
      txtin.value = (fin + it).trim();
    };
    webrec.onerror = (e) => { cstate.textContent = "micro : " + e.error; micbtn.classList.remove("on"); };
    webrec.onend = () => { micbtn.classList.remove("on"); vstate.textContent = "· en veille ·"; const t = txtin.value.trim(); if (t) { txtin.value = ""; respond(t); } };
  }
  try { webrec.start(); } catch (_) {}
}

micbtn.onclick = () => {
  // VOICE IS THE PRIMARY INPUT. Whisper (good French) only when the GPU server is
  // healthy; otherwise browser recognition. Either way the mic always does something.
  if (recording) {
    if (mediaRec && mediaRec.state === "recording") mediaRec.stop();   // Whisper: 2nd click = send
    recording = false; return;
  }
  if (WHISPER_OK) {
    recording = true;
    startWhisper().catch(() => { recording = false; WHISPER_OK = false; cstate.textContent = "micro : bascule navigateur"; startWebSpeech(); });
  } else {
    startWebSpeech();
  }
};

// ---- model selector ----
document.querySelectorAll(".msel").forEach((b) => b.addEventListener("click", () => {
  MODEL = b.dataset.m;
  document.querySelectorAll(".msel").forEach((x) => x.classList.toggle("on", x === b));
  inner.querySelectorAll(".msg").forEach((m) => m.remove());
  overlays.innerHTML = ""; unfocus();
  perceive();
}));

// ---- go ----
if (feed.complete) perceive(); else feed.addEventListener("load", perceive, { once: true });
