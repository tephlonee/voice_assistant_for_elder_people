const $ = (id) => document.getElementById(id);
let pin = "";
let pid = null;   // the profile being looked at; every /api/caregiver call is scoped to it
try {
  pin = sessionStorage.getItem("cgPin") || "";
  pid = Number(sessionStorage.getItem("cgProfile")) || null;
} catch { /* ignore */ }

const scoped = (path) => path.startsWith("/api/caregiver") && pid != null
  ? `${path}${path.includes("?") ? "&" : "?"}profile_id=${pid}` : path;

const TRAIT_LABELS = {
  extraversion: "Sociable", agreeableness: "Warm / agreeable", conscientiousness: "Disciplined",
  neuroticism: "Worries easily", openness: "Open to new things",
};

async function api(path, options = {}) {
  const res = await fetch(scoped(path), {
    ...options,
    headers: { "Content-Type": "application/json", "X-Caregiver-Pin": pin, ...(options.headers || {}) },
  });
  if (res.status === 401) { lock("Wrong PIN."); throw new Error("unauthorised"); }
  return res;
}

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const c of children) if (c != null) e.append(c);
  return e;
}

function fmt(ts) {
  const d = new Date(ts.replace(" ", "T"));
  return d.toLocaleString([], { weekday: "short", day: "numeric", month: "short", hour: "numeric", minute: "2-digit" });
}

function fill(list, items, render, emptyText) {
  list.replaceChildren(...(items.length ? items.map(render) : [el("li", { class: "empty" }, emptyText)]));
}

function lock(message) {
  pin = "";
  try { sessionStorage.removeItem("cgPin"); } catch { /* ignore */ }
  $("app").hidden = true;
  $("login").hidden = false;
  $("loginError").textContent = message || "";
}

function renderProfileSelect(profiles) {
  $("profileSelect").replaceChildren(...profiles.map((p) => {
    const o = el("option", { value: p.id }, `#${p.id} ${p.name || "(not set up yet)"}`);
    if (p.id === pid) o.selected = true;
    return o;
  }));
}

async function load() {
  const { profiles } = await (await api("/api/profiles")).json();
  if (!profiles.some((p) => p.id === pid)) pid = profiles.length ? profiles[0].id : null;
  renderProfileSelect(profiles);
  const none = pid == null;
  $("noProfiles").hidden = !none;
  document.querySelector("main.grid").hidden = none;
  $("profileSelect").hidden = $("deleteProfileBtn").hidden = none;
  if (none) {
    $("login").hidden = true;
    $("app").hidden = false;
    $("title").textContent = "Caregiver dashboard";
    $("subtitle").textContent = "";
    return;
  }
  const data = await (await api("/api/caregiver/overview")).json();
  $("login").hidden = true;
  $("app").hidden = false;
  const p = data.profile;
  $("title").textContent = p.name ? `${p.name}'s dashboard` : "Caregiver dashboard";
  $("subtitle").textContent = p.onboarded
    ? `Using the companion since ${fmt(p.created_at)}`
    : "Still getting started (introduction not finished yet)";
  $("condition").value = p.condition;
  $("aTown").value = p.town || "";
  $("aCountry").value = p.country || "";

  renderConcerns(data.concerns);
  renderMood(data.mood_by_day);
  renderLoneliness(data.loneliness);
  renderTraits(data.traits, data.questionnaire_progress);
  fill($("reminders"), data.reminders, (r) => el("li", {},
    el("span", {}, r.text, el("br"), el("span", { class: "meta" },
      `${fmt(r.due_at)}${r.repeat === "daily" ? " · every day" : ""} · added by ${r.created_by}`)),
    el("button", { class: "btn ghost", onclick: () => deleteReminder(r.id) }, "Remove")), "No reminders set.");
  fill($("meals"), data.meals, (m) => el("li", {},
    el("span", {}, m.description, el("br"), el("span", { class: "meta" }, fmt(m.ts))),
    removeBtn("meals", m.id, m.description)), "No meals mentioned yet.");
  fill($("memories"), data.memories, (m) => el("li", {},
    el("span", {}, m.content, el("br"), el("span", { class: "meta" },
      `${m.kind === "fact" ? "learned in conversation" : "from the introduction"} · ${fmt(m.ts)}`),
      m.evidence && m.kind === "fact" ? el("span", { class: "quote" }, ` · they said: “${m.evidence}”`) : null),
    removeBtn("memories", m.id, m.content)), "Nothing yet.");
  fill($("questionnaire"), data.questionnaire, (q) => el("li", {},
    el("span", {}, `${q.item_id}: ${q.phrasing}`, el("br"),
      el("span", { class: "quote" }, `“${q.answer_text}”`), el("br"),
      el("span", { class: "meta" }, `${q.score == null ? "not answered" : `scored ${q.score}`} · ${fmt(q.ts)}`)),
    removeBtn("questionnaire", q.id, `the answer to ${q.item_id}`)), "No questions asked yet.");
  await Promise.all([loadConversations(p.share_transcripts), loadCalendar()]);
}

// Events come back in Google Calendar API format (start.dateTime, or start.date for all-day events).
async function loadCalendar() {
  const box = $("calendar");
  const res = await api("/api/caregiver/calendar?days=7");
  if (!res.ok) {
    box.replaceChildren(el("p", { class: "error" }, (await res.json()).detail || "Calendar unavailable."));
    return;
  }
  const { provider, events } = await res.json();
  $("calSource").textContent = provider === "mock" ? "(simulated calendar)" : "";
  const byDay = new Map();
  for (const e of events) {
    const day = (e.start.date || e.start.dateTime).slice(0, 10);
    if (!byDay.has(day)) byDay.set(day, []);
    byDay.get(day).push(e);
  }
  if (!byDay.size) { box.replaceChildren(el("p", { class: "muted" }, "Nothing booked this week.")); return; }
  box.replaceChildren(...[...byDay].flatMap(([day, list]) => [
    el("h3", { class: "cal-day" }, new Date(day + "T00:00").toLocaleDateString([], { weekday: "long", day: "numeric", month: "short" })),
    el("ul", { class: "list compact" }, ...list.map((e) => {
      const by = e.extendedProperties?.private?.createdBy;
      const time = e.start.date ? "All day"
        : new Date(e.start.dateTime).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
      return el("li", {},
        el("span", {}, `${time} · ${e.summary}`, by === "caregiver" ? el("span", { class: "cal-tag" }, "added by you") : null,
          e.location ? el("br") : null, e.location ? el("span", { class: "meta" }, e.location) : null),
        el("button", { class: "btn ghost", onclick: () => deleteEvent(e.id, e.summary) }, "Cancel"));
    })),
  ]));
}

async function deleteEvent(id, summary) {
  if (!confirm(`Cancel "${summary}"?`)) return;
  const res = await api(`/api/caregiver/calendar/${encodeURIComponent(id)}`, { method: "DELETE" });
  if (!res.ok) alert((await res.json()).detail || "Could not cancel the event.");
  loadCalendar();
}

$("eventForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const res = await api("/api/caregiver/calendar", {
    method: "POST",
    body: JSON.stringify({ summary: $("eSummary").value.trim(), start: $("eStart").value,
      duration_minutes: +$("eDuration").value, location: $("eWhere").value.trim() }),
  });
  if (!res.ok) { alert((await res.json()).detail || "Could not add the event."); return; }
  e.target.reset();
  loadCalendar();
});

function renderConcerns(concerns) {
  const open = concerns.filter((c) => !c.acknowledged);
  $("concernsCard").querySelector("h2").textContent = open.length ? `Safety alerts (${open.length} new)` : "Safety alerts";
  fill($("concerns"), concerns.slice(0, 15), (c) => el("li", { class: c.acknowledged ? "acked" : "" },
    el("span", {}, el("span", { class: `sev ${c.severity}` }, c.severity), " ",
      c.category.replace("_", " "), ": “", c.text, "”", el("br"), el("span", { class: "meta" }, fmt(c.ts))),
    c.acknowledged ? null : el("button", { class: "btn", onclick: () => ack(c.id) }, "Mark as seen")),
    "No alerts. All quiet.");
}

function renderMood(rows) {
  const days = [];
  for (let i = 13; i >= 0; i--) {
    const d = new Date(); d.setDate(d.getDate() - i);
    days.push(d.toLocaleDateString("en-CA")); // YYYY-MM-DD
  }
  const byDay = {};
  for (const r of rows) (byDay[r.day] ||= {})[r.mood] = r.n;
  const max = Math.max(1, ...days.map((d) => Object.values(byDay[d] || {}).reduce((a, b) => a + b, 0)));
  $("moodChart").replaceChildren(...days.map((d) => {
    const counts = byDay[d] || {};
    const col = el("div", { class: "mood-day", title: `${d}: ${JSON.stringify(counts)}` });
    for (const m of ["low", "neutral", "positive"]) {
      if (counts[m]) {
        const bar = el("i", { class: m });
        bar.style.height = `${(counts[m] / max) * 100}%`;
        col.append(bar);
      }
    }
    return col;
  }));
}

function renderLoneliness(l) {
  if (l.score == null) {
    $("loneliness").replaceChildren(el("p", { class: "muted" }, "Not measured yet."));
    return;
  }
  const label = l.score >= 6 ? "Often feels lonely" : l.score >= 4.5 ? "Sometimes feels lonely" : "Rarely feels lonely";
  $("loneliness").replaceChildren(
    el("div", { class: "big-number" }, String(l.score)),
    el("p", { class: "muted" }, `${label}${l.items < 3 ? ` (based on ${l.items} of 3 questions)` : ""}`));
}

function renderTraits(traits, progress) {
  $("traits").replaceChildren(...Object.entries(TRAIT_LABELS).map(([key, label]) => {
    const t = traits[key];
    const bar = el("span");
    bar.style.width = t.score == null ? "0" : `${Math.round(t.score * 100)}%`;
    return el("div", { class: "trait-row" }, el("span", {}, label), el("div", { class: "bar" }, bar),
      el("span", { class: "val" }, t.score == null ? "–" : `${Math.round(t.score * 100)}%`));
  }));
  $("qProgress").textContent =
    `${progress.answered} of ${progress.total} questions answered so far. Scores firm up as more are answered.`;
}

async function loadConversations(shared) {
  const box = $("conversations");
  if (!shared) {
    box.replaceChildren(el("p", { class: "muted" },
      "Conversations are private. The user can choose to share them in the app's Settings."));
    return;
  }
  const rows = await (await api("/api/caregiver/conversations?limit=150")).json();
  box.replaceChildren(...rows.map((m) => el("div", { class: `msg ${m.role}` },
    el("span", { class: "who" }, m.role === "user" ? "Them:" : "Companion:"), m.content,
    el("span", { class: "meta" }, ` · ${fmt(m.ts)}`))));
  box.scrollTop = box.scrollHeight;
}

// Remove a record that note-taking got wrong (memory, meal or questionnaire answer).
function removeBtn(kind, id, label) {
  return el("button", { class: "btn ghost", onclick: async () => {
    if (!confirm(`Remove “${label}”?`)) return;
    const res = await api(`/api/caregiver/records/${kind}/${id}`, { method: "DELETE" });
    if (!res.ok) alert((await res.json()).detail || "Could not remove it.");
    load();
  } }, "Remove");
}

$("profileSelect").addEventListener("change", (e) => {
  pid = Number(e.target.value);
  try { sessionStorage.setItem("cgProfile", String(pid)); } catch { /* ignore */ }
  load();
});

$("deleteProfileBtn").addEventListener("click", async () => {
  const label = $("profileSelect").selectedOptions[0]?.textContent || `#${pid}`;
  if (!confirm(`Delete profile ${label} and ALL of its conversations, memories, answers and reminders? `
    + "This can't be undone.")) return;
  const res = await api(`/api/profiles/${pid}`, { method: "DELETE" });
  if (!res.ok) { alert((await res.json()).detail || "Could not delete the profile."); return; }
  pid = null;
  load();
});

async function ack(id) { await api(`/api/caregiver/concerns/${id}/ack`, { method: "POST" }); load(); }
async function deleteReminder(id) { await api(`/api/caregiver/reminders/${id}`, { method: "DELETE" }); load(); }

$("reminderForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  await api("/api/caregiver/reminders", {
    method: "POST",
    body: JSON.stringify({ text: $("rText").value.trim(), due_at: $("rWhen").value, repeat: $("rRepeat").value }),
  });
  e.target.reset();
  load();
});

$("aboutForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  await api("/api/caregiver/profile", {
    method: "POST",
    body: JSON.stringify({ town: $("aTown").value.trim(), country: $("aCountry").value.trim() }),
  });
  $("aboutSaved").hidden = false;
  setTimeout(() => { $("aboutSaved").hidden = true; }, 2000);
});

$("condition").addEventListener("change", async (e) => {
  await api("/api/caregiver/condition", { method: "POST", body: JSON.stringify({ condition: e.target.value }) });
});

$("exportLink").addEventListener("click", async (e) => {
  e.preventDefault();
  const blob = await (await api("/api/caregiver/export")).blob();
  const a = el("a", { href: URL.createObjectURL(blob), download: `companion-profile${pid}-${Date.now()}.json` });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});

$("loginForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  pin = $("pin").value;
  try { sessionStorage.setItem("cgPin", pin); } catch { /* ignore */ }
  try { await load(); } catch { /* lock() already shown */ }
});
$("refreshBtn").addEventListener("click", load);
$("logoutBtn").addEventListener("click", () => lock());

if (pin) load().catch(() => {});
setInterval(() => { if (pin && !$("app").hidden) load().catch(() => {}); }, 60000);
