// Demo UI for the permission-aware RAG API. Vanilla JS, no build step, no CDN.
// Identity: the page only sends "Authorization: Bearer demo-<user>"; the server maps it to a role.

const USERS = [
  { token: "demo-ingrid", name: "Ingrid Solberg", role: "employee" },
  { token: "demo-tomas", name: "Tomas Vik", role: "hr" },
  { token: "demo-leila", name: "Leila Haddad", role: "finance" },
  { token: "demo-mats", name: "Mats Eriksen", role: "sales" },
  { token: "demo-sanna", name: "Sanna Lund", role: "engineering" },
  { token: "demo-karim", name: "Karim Benali", role: "admin" },
];
const ROLE_COLORS = {
  employee: ["#6b7383", "#eceef1"],
  hr: ["#a2477a", "#f7e7f0"],
  finance: ["#2f64ad", "#e5eefa"],
  sales: ["#b46d12", "#fbf0df"],
  engineering: ["#3f7d32", "#e6f2e2"],
  admin: ["#1c2330", "#e2e5ea"],
};
const SUGGESTIONS = [
  ["Salary bands", "What are the salary bands?"],
  ["Cold-chain incident", "How much did the August cold-chain incident cost and what caused it?"],
  ["FL-101 price, discount, margin", "For FL-101, what is the retail price, the key-account discount and the margin?"],
  ["Holidays for band L4", "How many holiday days does an employee in salary band L4 get?"],
  ["VPN setup", "Which VPN do I need before deploying plant software?"],
];
const NO_ANSWER_PREFIX = "I can't answer this";

let current = USERS[0];
let compareSet = [USERS[0], USERS[1]];
let firstTurn = true;

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const initials = (n) => n.split(" ").map((w) => w[0]).join("");
const avatar = (u, cls = "") => `<span class="avatar ${cls}" style="background:${ROLE_COLORS[u.role][0]}">${initials(u.name)}</span>`;
const roleBadge = (role) => `<span class="role" style="color:${ROLE_COLORS[role][0]};background:${ROLE_COLORS[role][1]}">${role}</span>`;

async function api(path, token, body) {
  const res = await fetch(path, {
    method: body ? "POST" : "GET",
    headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.detail || res.statusText);
    err.status = res.status;
    throw err;
  }
  return data;
}

// ---------- sidebar ----------
function renderUsers() {
  $("users").innerHTML = USERS.map((u, i) => `
    <button class="user ${u === current ? "active" : ""}" data-i="${i}">
      ${avatar(u)}
      <span class="user-main">
        <span class="user-name">${esc(u.name)}</span>
        <span class="user-sub">${roleBadge(u.role)}<span class="docs">${u.docs ?? "…"}</span></span>
      </span>
    </button>`).join("");
  document.querySelectorAll(".user").forEach((b) => (b.onclick = () => {
    current = USERS[b.dataset.i];
    renderUsers();
    if (!$("tab-audit").hidden) loadAudit();
  }));
}

async function loadDocCounts() {
  await Promise.all(USERS.map(async (u) => {
    try {
      const me = await api("/me", u.token);
      u.docs = `${me.visible_docs}/${me.total_docs} docs`;
    } catch { u.docs = ""; }
  }));
  renderUsers();
}

// ---------- compare mode ----------
function renderComparePick() {
  $("compare-users").innerHTML = USERS.map((u, i) => `
    <button type="button" class="pick ${compareSet.includes(u) ? "on" : ""}" data-i="${i}">${avatar(u, "sm")}${esc(u.name.split(" ")[0])}</button>`).join("");
  document.querySelectorAll(".pick").forEach((b) => (b.onclick = () => {
    const u = USERS[b.dataset.i];
    if (compareSet.includes(u)) {
      if (compareSet.length > 2) compareSet = compareSet.filter((x) => x !== u);
    } else {
      compareSet = [...compareSet, u].slice(-3);
    }
    renderComparePick();
  }));
}
$("compare-toggle").onchange = (e) => { $("compare-pick").hidden = !e.target.checked; };

// ---------- answers ----------
function statusPill(r) {
  if (r.status === "answered" && !r.answer.startsWith(NO_ANSWER_PREFIX)) return `<span class="pill ok">✓ answered</span>`;
  if (r.status === "answered" || r.status === "no_context") return `<span class="pill no">no access</span>`;
  if (r.status === "blocked") return `<span class="pill bad">blocked by safety check</span>`;
  if (r.status === "quota") return `<span class="pill bad">AI quota reached</span>`;
  return `<span class="pill bad">${esc(r.status)}</span>`;
}

function modelLabel(m) {
  if (!m) return null;
  if (m.includes("flash-lite")) return "Gemini Flash-Lite";
  if (m.includes("flash")) return "Gemini Flash";
  return m;
}

function answerHtml(u, r) {
  const refusal = r.status !== "answered" || r.answer.startsWith(NO_ANSWER_PREFIX);
  const sources = Object.fromEntries((r.sources || []).map((s) => [s.chunk_id, s]));
  const chip = (id) => sources[id]
    ? `<button class="cite" data-src='${esc(JSON.stringify(sources[id]))}'>${esc(id)}</button>`
    : `<span class="cite">${esc(id)}</span>`;
  const text = esc(r.answer)
    .replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")
    .replace(/\[([^\]]*?[\w-]+#\d+[^\]]*?)\]/g, (m, inner) => {
      const ids = inner.match(/[\w-]+#\d+/g) || [];
      return ids.map(chip).join("");
    });
  const pills = [statusPill(r)];
  if (r.cache_hit) pills.push(`<span class="pill fast">⚡ cached · no AI call</span>`);
  else if (modelLabel(r.model)) pills.push(`<span class="pill">${esc(modelLabel(r.model))}</span>`);
  else pills.push(`<span class="pill">no AI call</span>`);
  const s = r.latency_ms / 1000;
  pills.push(`<span class="pill">${s < 1 ? s.toFixed(2) : s.toFixed(1)} s</span>`);
  if (r.hidden_count) pills.push(`<span class="pill lock">🔒 ${r.hidden_count} passages hidden by access rules</span>`);
  return `
    <div class="answer-card ${refusal ? "refusal" : ""}">
      <div class="answer-head">${avatar(u, "sm")}<span><b>${esc(u.name)}</b> · ${esc(u.role)}</span></div>
      <div class="text">${text}</div>
      <div class="pills">${pills.join("")}</div>
    </div>`;
}

function errorHtml(u, e) {
  const msg = e.status === 503 ? "Answers are disabled on this server (no Gemini key). Retrieval still works." : e.message;
  return `<div class="answer-card refusal"><div class="answer-head">${avatar(u, "sm")}<span><b>${esc(u.name)}</b></span></div>
    <div class="text">${esc(msg)}</div><div class="pills"><span class="pill bad">error</span></div></div>`;
}

async function ask(question) {
  const people = $("compare-toggle").checked ? compareSet : [current];
  if (firstTurn) { $("thread").innerHTML = ""; firstTurn = false; }
  const turn = document.createElement("div");
  turn.className = "turn";
  turn.innerHTML = `
    <div class="question"><div class="bubble">${esc(question)}</div></div>
    <div class="answers cols-${people.length}">
      ${people.map((u) => `<div class="answer-card"><div class="answer-head">${avatar(u, "sm")}<span><b>${esc(u.name)}</b> · ${esc(u.role)}</span></div>
        <div class="loading">Reading the documents ${esc(u.name.split(" ")[0])} may see<span class="dots"></span></div></div>`).join("")}
    </div>`;
  $("thread").appendChild(turn);
  turn.scrollIntoView({ behavior: "smooth", block: "start" });
  const slots = turn.querySelectorAll(".answers > .answer-card");
  $("send").disabled = true;
  await Promise.all(people.map(async (u, i) => {
    try {
      const r = await api("/ask", u.token, { question });
      slots[i].outerHTML = answerHtml(u, r);
    } catch (e) {
      slots[i].outerHTML = errorHtml(u, e);
    }
  }));
  $("send").disabled = false;
}

$("ask-form").onsubmit = (e) => {
  e.preventDefault();
  const q = $("q").value.trim();
  if (!q) return;
  $("q").value = "";
  ask(q);
};

$("suggestions").innerHTML = SUGGESTIONS.map(([label, q]) => `<button type="button" class="suggestion" data-q="${esc(q)}">${esc(label)}</button>`).join("");
document.querySelectorAll(".suggestion").forEach((b) => (b.onclick = () => ask(b.dataset.q)));

// ---------- citation popover ----------
document.addEventListener("click", (e) => {
  const pop = $("popover");
  const btn = e.target.closest(".cite");
  if (!btn) { if (!e.target.closest(".popover")) pop.hidden = true; return; }
  const s = JSON.parse(btn.dataset.src);
  pop.innerHTML = `<b>${esc(s.title)}</b>
    <div class="row"><span>Chunk</span><span>${esc(s.chunk_id)}</span></div>
    <div class="row"><span>Department</span><span>${esc(s.department)}</span></div>
    <div class="row"><span>Classification</span><span>${esc(s.classification)}</span></div>`;
  const r = btn.getBoundingClientRect();
  pop.style.top = `${window.scrollY + r.bottom + 6}px`;
  pop.style.left = `${Math.min(window.scrollX + r.left, window.scrollX + document.documentElement.clientWidth - 290)}px`;
  pop.hidden = false;
});

// ---------- tabs and audit ----------
document.querySelectorAll(".tab").forEach((t) => (t.onclick = () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
  $("tab-chat").hidden = t.dataset.tab !== "chat";
  $("tab-audit").hidden = t.dataset.tab !== "audit";
  if (t.dataset.tab === "audit") loadAudit();
}));
$("audit-refresh").onclick = () => loadAudit();

async function loadAudit() {
  if (current.role !== "admin") {
    $("audit").innerHTML = `<div class="locked"><div>🔒</div><p><b>${esc(current.name)}</b> cannot see the audit log.<br>Only administrators can. Switch to <b>Karim Benali</b> on the left.</p></div>`;
    return;
  }
  $("audit").innerHTML = `<p class="muted">Loading…</p>`;
  try {
    const lines = (await api("/audit?limit=20", current.token)).reverse();
    $("audit").innerHTML = `<table>
      <tr><th>Time (UTC)</th><th>User</th><th>Question</th><th>Status</th><th>Returned</th><th>Hidden</th><th>Model</th></tr>
      ${lines.map((l) => `<tr>
        <td>${esc((l.timestamp || "").slice(11, 19))}</td>
        <td>${esc(l.user_id)} ${l.role && ROLE_COLORS[l.role] ? roleBadge(l.role) : ""}</td>
        <td>${esc(l.query)}</td>
        <td>${esc(l.status)}${l.cache_hit ? ' <span class="pill fast">⚡</span>' : ""}</td>
        <td>${(l.returned || []).length}</td>
        <td>${l.hidden_count ?? ""}</td>
        <td>${esc(modelLabel(l.model) || "")}</td></tr>`).join("")}
    </table>`;
  } catch (e) {
    $("audit").innerHTML = `<p class="muted">Error: ${esc(e.message)}</p>`;
  }
}

renderUsers();
renderComparePick();
loadDocCounts();
