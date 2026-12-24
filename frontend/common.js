// Helpers shared by both pages (Home = index.html + app.js, Job Explorer =
// jobs.html + jobs.js): value formatters, job-status labels, and the top
// navigation bar with its live "N running" badge. Plain script, no build
// step -- it must be loaded before app.js / jobs.js.

// ---------- Formatting helpers ----------

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let val = bytes / 1024;
  let i = 0;
  while (val >= 1024 && i < units.length - 1) { val /= 1024; i++; }
  return `${val.toFixed(1)} ${units[i]}`;
}

// Always in GB (the Job Explorer's Size column is specified in GB); a
// non-empty job that rounds to 0.00 shows "<0.01 GB" rather than a
// misleading zero.
function formatGB(bytes) {
  if (!bytes) return "0 GB";
  const gb = bytes / (1024 ** 3);
  return gb < 0.01 ? "<0.01 GB" : `${gb.toFixed(2)} GB`;
}

function formatDuration(totalSec) {
  totalSec = Math.round(totalSec);
  const s = totalSec % 60;
  const totalMinutes = Math.floor(totalSec / 60);
  const m = totalMinutes % 60;
  const totalHours = Math.floor(totalMinutes / 60);
  const h = totalHours % 24;
  const totalDays = Math.floor(totalHours / 24);
  const d = totalDays % 365;
  const y = Math.floor(totalDays / 365);

  // Escalates unit as the value grows so the string always stays short
  // (two components max) and never needs to wrap in a table cell.
  if (y > 0) return `${y}y ${d}d`;
  if (totalDays > 0) return `${totalDays}d ${h}h`;
  if (totalHours > 0) return `${h}h ${m}m`;
  if (totalMinutes > 0) return `${m}m ${s}s`;
  return `${s}s`;
}

function formatCount(n) {
  const units = [{ v: 1e9, s: "B" }, { v: 1e6, s: "M" }, { v: 1e3, s: "K" }];
  for (const u of units) {
    if (n >= u.v) return `${(n / u.v).toFixed(1).replace(/\.0$/, "")}${u.s}`;
  }
  return `${n}`;
}

function formatCost(dollars) {
  return `$${dollars.toFixed(2)}`;
}

// ---------- Job status ----------

// Server statuses (backend/jobs.py + job_store.py) -> label and CSS class.
const STATUS_INFO = {
  running: { label: "Running", cls: "running" },
  completed: { label: "Completed", cls: "ok" },
  completed_with_failures: { label: "Completed with failures", cls: "warning" },
  cancelled: { label: "Cancelled", cls: "neutral" },
  failed: { label: "Failed", cls: "fail" },
  interrupted: { label: "Interrupted", cls: "neutral" },
};

function statusInfo(status) {
  return STATUS_INFO[status] || { label: status, cls: "neutral" };
}

// A coloured pill for a job status. Built with DOM methods (not innerHTML)
// so nothing from the server is ever interpreted as markup.
function statusBadge(status) {
  const info = statusInfo(status);
  const el = document.createElement("span");
  el.className = `status-badge status-badge--${info.cls}`;
  el.textContent = info.label;
  return el;
}

function shortJobId(id) {
  return id.slice(0, 8);
}

// ---------- Top navigation (Home / Job Explorer + running-jobs badge) ----------

const RUNNING_POLL_MS = 4000;

function initNav(activePage) {
  const host = document.getElementById("top-nav");
  if (!host) return;
  host.className = "top-nav";
  host.innerHTML = "";

  const links = [
    { id: "home", href: "/", text: "Home" },
    { id: "jobs", href: "/jobs.html", text: "Job Explorer" },
  ];
  for (const l of links) {
    const a = document.createElement("a");
    a.href = l.href;
    a.textContent = l.text;
    a.className = "nav-link" + (l.id === activePage ? " active" : "");
    if (l.id === activePage) a.setAttribute("aria-current", "page");
    host.appendChild(a);
  }

  const badge = document.createElement("a");
  badge.id = "running-badge";
  badge.className = "running-badge";
  badge.href = "/jobs.html";
  badge.hidden = true;
  host.appendChild(badge);

  async function poll() {
    try {
      const res = await fetch("/api/jobs/running");
      if (!res.ok) throw new Error();
      const { count, max } = await res.json();
      badge.hidden = count === 0;
      badge.textContent = `${count} of ${max} running`;
      badge.classList.toggle("at-cap", count >= max);
    } catch (e) {
      badge.hidden = true; // server unreachable -- say nothing rather than something stale
    }
  }
  poll();
  setInterval(poll, RUNNING_POLL_MS);
}
