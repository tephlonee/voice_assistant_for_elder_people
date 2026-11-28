// Full calendar page: a month grid and the selected day's appointments.
// Profile comes from ?profile_id=N (the "See the full calendar" link adds it).
"use strict";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const profileId = params.get("profile_id");
const withProfile = (path) => profileId == null ? path
  : `${path}${path.includes("?") ? "&" : "?"}profile_id=${encodeURIComponent(profileId)}`;

try {  // same text size as the main screen
  const size = localStorage.getItem("textSize");
  if (size) document.documentElement.dataset.size = size;
} catch { /* storage blocked */ }

const keyOf = (d) => d.toLocaleDateString("en-CA");  // YYYY-MM-DD, local time
const today = new Date();
let month = new Date(today.getFullYear(), today.getMonth(), 1);
let selected = keyOf(today);
let byDay = new Map();
let daily = [];

function minutesOf(label) {
  const m = /^(\d+):(\d+)\s*(AM|PM)$/i.exec(label || "");
  if (!m) return -1;
  return ((+m[1] % 12) + (m[3].toUpperCase() === "PM" ? 12 : 0)) * 60 + +m[2];
}

function gridStart(m) {  // the Monday on or before the 1st
  const d = new Date(m);
  d.setDate(d.getDate() - ((d.getDay() + 6) % 7));
  return d;
}

function showMessage(text) {
  $("calMessage").textContent = text;
  $("calMessage").hidden = !text;
}

async function load() {
  const start = gridStart(month);
  const end = new Date(start);
  end.setDate(end.getDate() + 41);
  $("monthTitle").textContent = month.toLocaleDateString("en-GB", { month: "long", year: "numeric" });
  try {
    const res = await fetch(withProfile(`/api/calendar?start=${keyOf(start)}&end=${keyOf(end)}`));
    if (res.status === 400) {
      showMessage("Please open the calendar from the main screen, after choosing who's talking.");
      return render(start);
    }
    if (!res.ok) throw new Error(res.status);
    const data = await res.json();
    byDay = new Map();
    const add = (day, item) => { if (!byDay.has(day)) byDay.set(day, []); byDay.get(day).push(item); };
    for (const e of data.events) {
      add(e.day, { time: e.time, text: e.summary, where: e.location, mine: e.created_by === "user",
                   allDay: e.all_day, kind: "event" });
    }
    for (const r of data.reminders) add(r.day, { time: r.time, text: `Reminder: ${r.text}`, kind: "reminder" });
    for (const items of byDay.values()) items.sort((a, b) => minutesOf(a.time) - minutesOf(b.time));
    daily = data.daily_reminders || [];
    showMessage("");
  } catch {
    showMessage("The calendar couldn't be loaded just now. Please try again in a moment.");
  }
  render(start);
}

function render(start) {
  const grid = $("calGrid");
  grid.replaceChildren();
  for (const name of ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]) {
    const h = document.createElement("div");
    h.className = "cal-weekday";
    h.setAttribute("role", "columnheader");
    h.textContent = name;
    grid.appendChild(h);
  }
  const todayKey = keyOf(today);
  for (let i = 0; i < 42; i++) {
    const d = new Date(start);
    d.setDate(d.getDate() + i);
    const key = keyOf(d);
    const items = byDay.get(key) || [];
    const cell = document.createElement("button");
    cell.type = "button";
    cell.className = "cal-day";
    if (d.getMonth() !== month.getMonth()) cell.classList.add("other-month");
    if (key === todayKey) cell.classList.add("today");
    if (key < todayKey) cell.classList.add("past");
    cell.setAttribute("role", "gridcell");
    cell.setAttribute("aria-selected", String(key === selected));
    const full = d.toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long" });
    cell.setAttribute("aria-label", `${full}: ${items.length ? `${items.length} planned` : "nothing planned"}`);

    const num = document.createElement("span");
    num.className = "cal-num";
    num.textContent = d.getDate();
    cell.appendChild(num);
    for (const it of items.slice(0, 3)) {
      const chip = document.createElement("span");
      chip.className = "cal-chip" + (it.mine ? " mine" : "");
      chip.textContent = it.allDay ? it.text : `${it.time.replace(":00", "")} ${it.text}`;
      cell.appendChild(chip);
    }
    if (items.length > 3) {
      const more = document.createElement("span");
      more.className = "cal-more";
      more.textContent = `+${items.length - 3} more`;
      cell.appendChild(more);
    }
    if (items.length) {
      const count = document.createElement("span");
      count.className = "cal-count";
      count.textContent = items.length;
      cell.appendChild(count);
    }
    cell.addEventListener("click", () => {
      selected = key;
      grid.querySelectorAll(".cal-day").forEach((c) => c.setAttribute("aria-selected", "false"));
      cell.setAttribute("aria-selected", "true");
      renderDay(d);
    });
    grid.appendChild(cell);
  }
  const [y, m, dd] = selected.split("-").map(Number);
  renderDay(new Date(y, m - 1, dd));
}

function renderDay(d) {
  const key = keyOf(d);
  const todayKey = keyOf(today);
  const label = d.toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long" });
  $("dayTitle").textContent = key === todayKey ? `Today, ${label}` : label;
  const list = $("dayList");
  list.replaceChildren();
  const items = byDay.get(key) || [];
  if (!items.length) {
    const li = document.createElement("li");
    li.className = "empty";
    li.textContent = "Nothing planned.";
    list.appendChild(li);
  }
  for (const it of items) {
    const li = document.createElement("li");
    li.className = [it.kind, it.mine ? "mine" : ""].join(" ").trim();
    const time = document.createElement("span");
    time.className = "time";
    time.textContent = it.time;
    const what = document.createElement("span");
    what.className = "what";
    what.textContent = it.text;
    if (it.where && it.where !== "home") {
      const where = document.createElement("span");
      where.className = "where";
      where.textContent = it.where;
      what.append(where);
    }
    if (it.mine) {
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = "You mentioned this in conversation";
      what.append(tag);
    }
    li.append(time, what);
    list.appendChild(li);
  }
  const note = $("dailyNote");
  note.hidden = !daily.length;
  note.textContent = daily.length
    ? "Every day: " + daily.map((r) => `${r.text} at ${r.time}`).join("; ") + "."
    : "";
}

function shift(months) {
  month = new Date(month.getFullYear(), month.getMonth() + months, 1);
  const sameMonth = selected.startsWith(keyOf(month).slice(0, 7));
  if (!sameMonth) selected = months === 0 ? keyOf(today) : keyOf(month);
  load();
}

$("prevBtn").addEventListener("click", () => shift(-1));
$("nextBtn").addEventListener("click", () => shift(1));
$("todayBtn").addEventListener("click", () => {
  month = new Date(today.getFullYear(), today.getMonth(), 1);
  selected = keyOf(today);
  load();
});

load();
setInterval(load, 5 * 60 * 1000);  // pick up appointments added in conversation
