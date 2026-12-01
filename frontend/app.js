// Companion user app: hands-free conversation.
//
//   asleep     -> listens for any speech, sends it as a "wake" check; the server only answers
//                 if it starts with "Hi <persona>" (otherwise it's ignored silently)
//   listening  -> after a reply, follow-up speech is sent straight away (no wake word) until
//                 FOLLOWUP seconds of quiet, or the user says goodbye
//   hearing    -> speech detected, recording until END_OF_SPEECH seconds of silence
//   thinking / speaking -> microphone input is ignored (so the assistant can't hear itself)
//
// Voice activity detection runs in the browser; audio is sent to the server as 16 kHz WAV.
//
// Profiles: with PROFILE_MODE=multi (several testers on one device) the start screen lists the
// profiles; tapping one (or "Start a new profile") is the tap that unlocks the microphone. The
// WebSocket is bound to it with {"type": "hello", "profile_id": N} and API calls add ?profile_id=N.

const $ = (id) => document.getElementById(id);
const talkBtn = $("talkBtn");
const talkLabel = $("talkLabel");
const statusText = $("statusText");
const conversation = $("conversation");

const cfg = {
  persona: "Ronnie",
  endOfSpeechMs: 1800,   // "mid-long" silence that ends an utterance; older speakers pause more
  followupMs: 20000,     // how long to keep listening without the wake word after a reply
  minSpeechMs: 350,      // ignore clicks and coughs shorter than this
  maxUtteranceMs: 300000,
  preRollMs: 400,        // audio kept from just before speech started, so the first word isn't cut
};

let ws = null;
let reconnectDelay = 1000;
let state = "off";
let mode = "wake";            // which mode the next utterance is sent in
let afterReply = "conversation";
let voiceSpeed = 0.9;
let assistantBubble = null;
let followupTimer = null;
let showTimings = false;
let profileMode = "multi";    // "single": one user per device, no picker
let profileId = null;         // the profile this screen is talking for
let micStarted = false;

// API path for the current profile.
const withProfile = (path) => profileId == null ? path
  : `${path}${path.includes("?") ? "&" : "?"}profile_id=${profileId}`;

const LABELS = () => ({
  off: ["Start", ""],
  asleep: [`Say “Hi ${cfg.persona}”`, `I'm here. Just say “Hi ${cfg.persona}” when you'd like to talk.`],
  listening: ["I'm listening", "Go ahead, I'm listening."],
  hearing: ["Hearing you…", "I'm listening. I'll answer when you pause."],
  checking: [`Say “Hi ${cfg.persona}”`, "…"],
  thinking: ["One moment", "Thinking…"],
  speaking: ["Tap to stop", "Speaking…"],
  offline: ["Please wait", "Reconnecting…"],
});

function setState(s, message) {
  state = s;
  const [label, status] = LABELS()[s];
  talkBtn.dataset.state = s;
  talkLabel.textContent = label;
  statusText.textContent = message || status;
}

// ------------------------------------------------------------------ storage (best effort)
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* ignore */ } },
};

// ------------------------------------------------------------------ clock
function tickClock() {
  const now = new Date();
  $("clock").textContent = now.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  $("date").textContent = now.toLocaleDateString([], { weekday: "long", day: "numeric", month: "long" });
}
tickClock();
setInterval(tickClock, 15000);

// ------------------------------------------------------------------ conversation view
function addBubble(role, text, extraClass) {
  const div = document.createElement("div");
  div.className = `bubble ${role}${extraClass ? " " + extraClass : ""}`;
  div.textContent = text;
  conversation.appendChild(div);
  while (conversation.children.length > 40) conversation.firstChild.remove();
  conversation.scrollTop = conversation.scrollHeight;
  return div;
}

function appendAssistant(text) {
  if (!assistantBubble) assistantBubble = addBubble("assistant", text);
  else assistantBubble.textContent += " " + text;
  conversation.scrollTop = conversation.scrollHeight;
}

function showTiming(t) {
  const el = $("timing");
  if (!showTimings || !t) { el.hidden = true; return; }
  const parts = [];
  if (t.stt != null) parts.push(`heard ${t.stt}s`);
  if (t.llm_first_sentence != null) parts.push(`first sentence ${t.llm_first_sentence}s`);
  if (t.first_audio_sent != null) parts.push(`started speaking ${t.first_audio_sent}s`);
  parts.push(`done ${t.total}s`);
  if (t.llm) {
    parts.push(`(LLM: ${t.llm.prompt_tokens} prompt tok in ${t.llm.prompt_s}s, ` +
      `${t.llm.output_tokens} tok in ${t.llm.output_s}s, load ${t.llm.load_s}s)`);
  }
  el.textContent = "⏱ " + parts.join(" · ");
  el.hidden = false;
  console.info("turn timing", t);
}

// ------------------------------------------------------------------ audio playback queue
const playQueue = [];
let playing = false;
let currentAudio = null;
let replyDone = true;

function enqueue(item) {
  playQueue.push(item);
  if (!playing) playNext();
}

function playNext() {
  const item = playQueue.shift();
  if (!item) {
    playing = false;
    currentAudio = null;
    if (replyDone) setTimeout(afterSpeaking, 400); // let the room's echo die down
    return;
  }
  playing = true;
  setState("speaking");
  if (item.audio) {
    currentAudio = new Audio("data:audio/wav;base64," + item.audio);
    currentAudio.onended = playNext;
    currentAudio.onerror = playNext;
    currentAudio.play().catch(() => speakWithBrowser(item.text));
  } else {
    speakWithBrowser(item.text);
  }
}

function speakWithBrowser(text) {
  if (!("speechSynthesis" in window)) return playNext();
  const u = new SpeechSynthesisUtterance(text);
  u.rate = voiceSpeed;
  u.lang = "en";
  u.onend = playNext;
  u.onerror = playNext;
  speechSynthesis.speak(u);
}

function stopSpeaking() {
  playQueue.length = 0;
  if (currentAudio) { currentAudio.onended = null; currentAudio.pause(); currentAudio = null; }
  if ("speechSynthesis" in window) speechSynthesis.cancel();
  playing = false;
}

function afterSpeaking() {
  if (playing || !replyDone || state === "hearing") return;
  if (afterReply === "sleep") goToSleep();
  else startFollowup();
}

// ------------------------------------------------------------------ conversation modes
function goToSleep(message) {
  clearTimeout(followupTimer);
  mode = "wake";
  setState("asleep", message);
}

function startFollowup() {
  clearTimeout(followupTimer);
  mode = "conversation";
  setState("listening");
  followupTimer = setTimeout(() => {
    if (state === "listening") goToSleep();
  }, cfg.followupMs);
}

// ------------------------------------------------------------------ websocket
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onopen = () => {
    reconnectDelay = 1000;
    if (profileId != null) ws.send(JSON.stringify({ type: "hello", profile_id: profileId }));
  };
  ws.onmessage = (e) => handleMessage(JSON.parse(e.data));
  ws.onclose = () => {
    setState("offline");
    setTimeout(connect, reconnectDelay);
    reconnectDelay = Math.min(reconnectDelay * 2, 15000);
  };
}

function handleMessage(msg) {
  switch (msg.type) {
    case "ready":
      // Single mode: the server already knows the profile. Multi mode: wait for "profile" (after hello).
      if (msg.profile_mode === "single" && (state === "off" || state === "offline")) goToSleep();
      break;
    case "profile":
      $("whoLabel").textContent = msg.profile.name ? `Talking with ${msg.profile.name}` : "New profile";
      $("whoLabel").hidden = profileMode === "single";
      if (state === "off" || state === "offline") goToSleep();
      break;
    case "need_profile":
      // No profile chosen, or it was deleted on the caregiver dashboard.
      profileId = null;
      showPicker();
      break;
    case "ignored":
      // Not the wake phrase (asleep), or just noise (listening): carry on quietly.
      if (mode === "conversation") startFollowup(); else goToSleep();
      break;
    case "status":
      if (msg.state === "thinking") { setState("thinking"); replyDone = false; }
      break;
    case "transcript":
      clearTimeout(followupTimer);
      if (msg.text) addBubble("user", msg.text, msg.uncertain ? "uncertain" : "");
      assistantBubble = null;
      replyDone = false;
      if (state !== "speaking") setState("thinking");
      break;
    case "say":
      replyDone = false;
      appendAssistant(msg.text);
      enqueue(msg);
      break;
    case "done":
      replyDone = true;
      assistantBubble = null;
      afterReply = msg.next === "sleep" ? "sleep" : "conversation";
      showTiming(msg.timing);
      if (!playing) afterSpeaking();
      break;
    case "reminder":
      $("reminderText").textContent = msg.text;
      $("reminderBanner").hidden = false;
      afterReply = "conversation"; // let them answer without the wake word
      replyDone = true;
      enqueue(msg);
      loadToday();
      break;
  }
}

function sendText(text) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  stopSpeaking();
  clearTimeout(followupTimer);
  addBubble("user", text);
  assistantBubble = null;
  replyDone = false;
  setState("thinking");
  ws.send(JSON.stringify({ type: "text", text }));
}

// ------------------------------------------------------------------ always-on microphone + VAD
const WORKLET = `
class Tap extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Float32Array(1024); this.n = 0; }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) for (let i = 0; i < ch.length; i++) {
      this.buf[this.n++] = ch[i];
      if (this.n === this.buf.length) { this.port.postMessage(this.buf.slice(0)); this.n = 0; }
    }
    return true;
  }
}
registerProcessor("tap", Tap);`;

const vad = {
  rate: 48000,
  noise: 0.005,
  preRoll: [],      // recent blocks before speech
  blocks: [],       // current utterance
  inSpeech: false,
  loudBlocks: 0,
  speechMs: 0,
  silenceMs: 0,
  utteranceMs: 0,
};

async function startMicrophone() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
  });
  const ctx = new AudioContext();
  vad.rate = ctx.sampleRate;
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" })));
  const tap = new AudioWorkletNode(ctx, "tap");
  const mute = ctx.createGain();
  mute.gain.value = 0;
  ctx.createMediaStreamSource(stream).connect(tap).connect(mute).connect(ctx.destination);
  tap.port.onmessage = (e) => onBlock(e.data);
  // Browsers may suspend audio when the tab is hidden; resume when it comes back.
  document.addEventListener("visibilitychange", () => { if (!document.hidden) ctx.resume(); });
}

function onBlock(block) {
  const ms = (block.length / vad.rate) * 1000;
  const accepting = state === "asleep" || state === "listening" || state === "hearing";
  if (!accepting) { resetUtterance(); return; }

  let sum = 0;
  for (const v of block) sum += v * v;
  const rms = Math.sqrt(sum / block.length);
  const threshold = Math.max(0.012, vad.noise * 3.5);

  if (!vad.inSpeech) {
    vad.noise = vad.noise * 0.97 + Math.min(rms, 0.05) * 0.03; // follow the room's background level
    vad.preRoll.push(block);
    while (vad.preRoll.length * ms > cfg.preRollMs) vad.preRoll.shift();
    vad.loudBlocks = rms > threshold ? vad.loudBlocks + 1 : 0;
    if (vad.loudBlocks >= 3) {               // ~60 ms of sound: speech has started
      vad.inSpeech = true;
      vad.blocks = [...vad.preRoll];
      vad.speechMs = vad.loudBlocks * ms;
      vad.silenceMs = 0;
      vad.utteranceMs = vad.blocks.length * ms;
      clearTimeout(followupTimer);
      setState("hearing");
    }
    return;
  }

  vad.blocks.push(block);
  vad.utteranceMs += ms;
  if (rms > threshold * 0.7) { vad.speechMs += ms; vad.silenceMs = 0; } else vad.silenceMs += ms;

  if (vad.silenceMs >= cfg.endOfSpeechMs || vad.utteranceMs >= cfg.maxUtteranceMs) {
    const blocks = vad.blocks;
    const enough = vad.speechMs >= cfg.minSpeechMs;
    resetUtterance();
    if (enough) sendUtterance(blocks);
    else if (mode === "conversation") startFollowup(); else goToSleep();
  }
}

function resetUtterance() {
  vad.inSpeech = false;
  vad.blocks = [];
  vad.loudBlocks = 0;
  vad.speechMs = vad.silenceMs = vad.utteranceMs = 0;
}

function sendUtterance(blocks) {
  if (!ws || ws.readyState !== WebSocket.OPEN) { goToSleep("I can't reach the server just now."); return; }
  const wav = encodeWav(downsample(blocks, vad.rate, 16000), 16000);
  ws.send(JSON.stringify({ type: "audio", mode }));
  ws.send(wav);
  // Asleep: stay quiet-looking until the server confirms the wake phrase (most noise is ignored).
  setState(mode === "wake" ? "checking" : "thinking");
}

function downsample(blocks, from, to) {
  const total = blocks.reduce((n, b) => n + b.length, 0);
  const input = new Float32Array(total);
  let o = 0;
  for (const b of blocks) { input.set(b, o); o += b.length; }
  const ratio = from / to;
  const out = new Float32Array(Math.floor(total / ratio));
  for (let i = 0; i < out.length; i++) {           // average each window (simple low-pass)
    const start = Math.floor(i * ratio), end = Math.min(total, Math.floor((i + 1) * ratio));
    let s = 0;
    for (let j = start; j < end; j++) s += input[j];
    out[i] = s / Math.max(1, end - start);
  }
  return out;
}

function encodeWav(samples, rate) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const str = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); str(8, "WAVE");
  str(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return buf;
}

// The big button is optional: tap to talk without the wake word, or to stop Ronnie speaking.
talkBtn.addEventListener("click", () => {
  if (state === "speaking") { stopSpeaking(); replyDone = true; startFollowup(); return; }
  if (state === "asleep") startFollowup();
});

$("textForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("textInput").value.trim();
  if (!text || state === "thinking" || state === "offline") return;
  $("textInput").value = "";
  sendText(text);
});

$("reminderOk").addEventListener("click", () => { $("reminderBanner").hidden = true; });

// ------------------------------------------------------------------ today's reminders and calendar
function minutesOf(label) {  // "2:30 PM" -> 870; "All day" sorts first
  const m = /^(\d+):(\d+)\s*(AM|PM)$/i.exec(label || "");
  if (!m) return -1;
  return ((+m[1] % 12) + (m[3].toUpperCase() === "PM" ? 12 : 0)) * 60 + +m[2];
}

// The sidebar: today's reminders plus the next few appointments, grouped by day.
// Returns true when the list was updated, false when it couldn't be loaded.
async function loadToday() {
  try {
    if (profileMode === "multi" && profileId == null) return false;
    $("calendarLink").href = withProfile("/calendar");
    const res = await fetch(withProfile("/api/today?upcoming=5"));
    if (!res.ok) return false;
    const { reminders, upcoming = [] } = await res.json();
    const todayKey = new Date().toLocaleDateString("en-CA");  // YYYY-MM-DD in local time
    const groups = new Map([["Today", []]]);
    for (const r of reminders) {
      groups.get("Today").push({ time: r.time, text: r.text, done: r.done, kind: "reminder" });
    }
    for (const e of upcoming) {
      const label = e.day === todayKey ? "Today" : e.day_label;
      if (!groups.has(label)) groups.set(label, []);
      groups.get(label).push({ time: e.time, text: e.summary, where: e.location, done: e.done, kind: "event" });
    }
    const box = $("todayList");
    box.replaceChildren();
    for (const [label, items] of groups) {
      items.sort((a, b) => minutesOf(a.time) - minutesOf(b.time));
      const h = document.createElement("h3");
      h.className = "agenda-day";
      h.textContent = label;
      const list = document.createElement("ul");
      list.className = "today-list";
      if (!items.length) {
        const li = document.createElement("li");
        li.className = "empty";
        li.textContent = "Nothing else today.";
        list.appendChild(li);
      }
      box.append(h, list);
      renderItems(list, items);
    }
    if (!upcoming.length && !reminders.length) {
      const p = document.createElement("p");
      p.className = "hint";
      p.textContent = `Nothing coming up. Tell ${cfg.persona} about an appointment and it'll appear here.`;
      box.appendChild(p);
    }
    return true;
  } catch { return false; /* offline; try again later */ }
}

// The "Refresh" button next to the calendar: reload now and say whether it worked.
$("refreshCalendar").addEventListener("click", async () => {
  const btn = $("refreshCalendar");
  if (btn.disabled) return;
  btn.disabled = true;
  btn.textContent = "Refreshing…";
  const ok = await loadToday();
  btn.textContent = ok ? "Updated ✓" : "Couldn't refresh";
  setTimeout(() => { btn.textContent = "↻ Refresh"; btn.disabled = false; }, 2000);
});

function renderItems(list, items) {
    for (const r of items) {
      const li = document.createElement("li");
      li.className = [r.kind, r.done ? "done" : ""].join(" ").trim();
      const time = document.createElement("span");
      time.className = "time";
      time.textContent = r.time;
      const what = document.createElement("span");
      what.className = "what";
      const whatText = document.createElement("span");
      whatText.className = "what-text";
      whatText.textContent = r.text;
      what.append(whatText);
      if (r.where && r.where !== "home") {
        const where = document.createElement("span");
        where.className = "where";
        where.textContent = r.where;
        what.append(where);
      }
      li.append(time, what);
      li.title = [r.time, r.text, r.where && r.where !== "home" ? r.where : ""].filter(Boolean).join(" · ");
      list.appendChild(li);
    }
}

// Tap a sidebar item to show its full text (touch screens have no hover).
$("todayList").addEventListener("click", (e) => {
  const li = e.target.closest("li");
  if (li && !li.classList.contains("empty")) li.classList.toggle("expanded");
});
setInterval(loadToday, 60000);

// ------------------------------------------------------------------ settings
function markChoice(setting, value) {
  document.querySelectorAll(`[data-setting="${setting}"] button`).forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.value === String(value)));
  });
}

function applyTextSize(size) {
  document.documentElement.dataset.size = size;
  markChoice("textSize", size);
}

async function saveSettings(body) {
  try {
    const res = await fetch(withProfile("/api/settings"), {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    return await res.json();
  } catch { return null; }
}

async function loadSettings() {
  applyTextSize(store.get("textSize") || "normal");
  showTimings = store.get("showTimings") === "1" || new URLSearchParams(location.search).has("debug");
  $("timingToggle").checked = showTimings;
  try {
    if (profileMode === "multi" && profileId == null) return;
    const s = await (await fetch(withProfile("/api/settings"))).json();
    voiceSpeed = s.voice_speed;
    cfg.persona = s.persona;
    cfg.endOfSpeechMs = s.end_of_speech_seconds * 1000;
    cfg.followupMs = s.followup_seconds * 1000;
    markChoice("voiceSpeed", voiceSpeed);
    $("shareToggle").checked = s.share_transcripts;
    document.title = s.persona;
    $("startTitle").textContent = `Hello! I'm ${s.persona}.`;
    $("startHint").textContent = `Tap Start once. After that, just say “Hi ${s.persona}” whenever you want to talk.`;
  } catch { /* use defaults */ }
}

document.querySelector('[data-setting="textSize"]').addEventListener("click", (e) => {
  const v = e.target.dataset?.value;
  if (!v) return;
  store.set("textSize", v);
  applyTextSize(v);
});
document.querySelector('[data-setting="voiceSpeed"]').addEventListener("click", async (e) => {
  const v = e.target.dataset?.value;
  if (!v) return;
  voiceSpeed = Number(v);
  markChoice("voiceSpeed", v);
  await saveSettings({ voice_speed: voiceSpeed });
});
$("shareToggle").addEventListener("change", (e) => saveSettings({ share_transcripts: e.target.checked }));
$("timingToggle").addEventListener("change", (e) => {
  showTimings = e.target.checked;
  store.set("showTimings", showTimings ? "1" : "0");
  if (!showTimings) $("timing").hidden = true;
});
$("settingsBtn").addEventListener("click", () => $("settingsDialog").showModal());

// ------------------------------------------------------------------ profiles (PROFILE_MODE=multi)
function timeAgo(ts) {
  if (!ts) return "";
  const d = new Date(ts.replace(" ", "T"));
  return d.toLocaleString([], { weekday: "short", day: "numeric", month: "short", hour: "numeric", minute: "2-digit" });
}

async function showPicker() {
  stopSpeaking();
  clearTimeout(followupTimer);
  if (micStarted) setState("off", "");
  $("startScreen").hidden = false;
  $("startBtn").hidden = true;
  $("startTitle").textContent = "Who's talking today?";
  $("startHint").textContent = "Tap your name. Testing something new? Start a new profile.";
  const list = $("profileList");
  list.hidden = false;
  $("caregiverLink").hidden = false;
  list.replaceChildren();
  let profiles = [];
  try {
    profiles = (await (await fetch("/api/profiles")).json()).profiles;
  } catch {
    $("startHint").textContent = "I can't reach the server just now. Please try again in a moment.";
  }
  for (const p of profiles) {
    const card = document.createElement("button");
    card.className = "profile-card";
    const left = document.createElement("span");
    left.textContent = p.name || "New profile (not set up yet)";
    const meta = document.createElement("span");
    meta.className = "meta";
    meta.textContent = p.last_active ? `Last chat ${timeAgo(p.last_active)} · ${p.turns} messages`
      : `Created ${timeAgo(p.created_at)}`;
    left.append(meta);
    const id = document.createElement("span");
    id.className = "pid";
    id.textContent = `#${p.id}`;
    card.append(left, id);
    card.addEventListener("click", () => chooseProfile(p.id));
    list.append(card);
  }
  const fresh = document.createElement("button");
  fresh.className = "profile-card new";
  fresh.textContent = "+ Start a new profile";
  fresh.addEventListener("click", async () => {
    try {
      const p = await (await fetch("/api/profiles", { method: "POST" })).json();
      chooseProfile(p.id);
    } catch { $("startHint").textContent = "Couldn't create a profile. Please try again."; }
  });
  list.append(fresh);
}

async function chooseProfile(id) {
  profileId = id;
  conversation.replaceChildren();
  assistantBubble = null;
  await start();
  await loadSettings();
  loadToday();
  if (ws && ws.readyState === WebSocket.OPEN) {
    setState("offline", "Switching…");
    ws.send(JSON.stringify({ type: "hello", profile_id: id }));
  }
}

$("switchBtn").addEventListener("click", showPicker);

// ------------------------------------------------------------------ start (one tap unlocks mic + audio)
async function start() {
  if (!micStarted) {
    try {
      await startMicrophone();
      micStarted = true;
    } catch (err) {
      $("startHint").textContent = "I need the microphone to hear you. Please allow it and tap again.";
      console.error(err);
      return;
    }
  }
  $("startScreen").hidden = true;
  if (!ws) {
    setState("offline", "Connecting…");
    connect();
  }
}
$("startBtn").addEventListener("click", start);

async function init() {
  try {
    profileMode = (await (await fetch("/api/profiles")).json()).mode;
  } catch { /* server not up yet: assume multi */ }
  if (profileMode === "single") {
    loadSettings();
    loadToday();
    return; // the plain Start button
  }
  $("switchBtn").hidden = false;
  showPicker();
}

if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
init();
