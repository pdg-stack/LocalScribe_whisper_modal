// Job Explorer: lists every kept job (GET /api/jobs, newest first) and
// opens the selected one on the Home page at /?job=<id>. Refreshes itself
// while any job is running so statuses/durations stay current.

initNav("jobs");

const jobsTable = document.getElementById("jobs-table");
const jobsTableBody = document.getElementById("jobs-table-body");
const jobsStatus = document.getElementById("jobs-status");
const jobsEmpty = document.getElementById("jobs-empty");
const jobsFootnote = document.getElementById("jobs-footnote");

const REFRESH_RUNNING_MS = 3000;  // something is in progress -- keep it lively
const REFRESH_IDLE_MS = 5000;     // nothing running -- just notice new jobs (e.g. one started in another tab)

function td(content, className) {
  const cell = document.createElement("td");
  if (className) cell.className = className;
  if (content instanceof Node) cell.appendChild(content);
  else if (content !== undefined) cell.textContent = content;
  return cell;
}

function executionLabel(job) {
  return job.execution === "modal" ? `Modal.com${job.gpu ? ` (${job.gpu})` : ""}` : "Local";
}

// Seconds the job took: the measured processing time once it has
// finished, the elapsed wall-clock time while it runs, nothing otherwise
// (an interrupted job's real end is unknown).
function jobDurationSec(job) {
  if (job.result && typeof job.result.total_sec === "number") return job.result.total_sec;
  if (job.status === "running") return (Date.now() - new Date(job.created_at).getTime()) / 1000;
  return null;
}

function summaryCell(job) {
  const cell = document.createElement("td");
  cell.className = "summary-cell";
  const main = document.createElement("div");
  const r = job.result;
  if (job.status === "running") {
    main.textContent = "In progress…";
  } else if (job.status === "interrupted") {
    main.textContent = "Stopped before finishing (the server stopped).";
  } else if (r) {
    const parts = [`${r.succeeded} succeeded`, `${r.failed} failed`];
    if (r.skipped) parts.push(`${r.skipped} skipped`);
    main.textContent = parts.join(" · ");
  } else {
    main.textContent = "—";
  }
  const detail = document.createElement("div");
  detail.className = "hint";
  const bits = [`${job.model} model`, executionLabel(job)];
  if (r && job.execution === "modal") bits.push(formatCost(r.total_cost));
  if (r && r.per_file_sec) bits.push(`${formatDuration(r.per_file_sec)} per file`);
  detail.textContent = bits.join(" · ");
  cell.append(main, detail);
  return cell;
}

function idCell(job) {
  const cell = document.createElement("td");
  const code = document.createElement("code");
  code.textContent = shortJobId(job.id);
  code.title = job.id;
  const copy = document.createElement("button");
  copy.type = "button";
  copy.className = "copy-btn";
  copy.title = "Copy full job ID";
  copy.setAttribute("aria-label", "Copy job ID");
  copy.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
  copy.addEventListener("click", async (e) => {
    e.stopPropagation(); // copying must not also open the job
    try { await navigator.clipboard.writeText(job.id); } catch (err) { return; }
    copy.classList.add("copied");
    setTimeout(() => copy.classList.remove("copied"), 1500);
  });
  cell.append(code, copy);
  return cell;
}

// Real cost of a finished Modal.com job. Local jobs cost nothing, and a
// running or interrupted job has no final figure yet -- all shown as "—".
function costText(job) {
  const r = job.result;
  if (job.execution !== "modal" || !r || typeof r.total_cost !== "number") return "—";
  return formatCost(r.total_cost);
}

function openJob(id) {
  window.location.href = `/job.html?id=${encodeURIComponent(id)}`;
}

function renderJobs(jobs) {
  jobsTableBody.innerHTML = "";
  jobsEmpty.hidden = jobs.length > 0;
  jobsTable.hidden = jobs.length === 0;
  jobsFootnote.hidden = jobs.length === 0;

  for (const job of jobs) {
    const tr = document.createElement("tr");
    tr.className = "job-row";
    tr.tabIndex = 0;
    tr.title = "Open this job";
    tr.addEventListener("click", () => openJob(job.id));
    tr.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openJob(job.id); }
    });

    const dur = jobDurationSec(job);
    tr.append(
      idCell(job),
      td(new Date(job.created_at).toLocaleString()),
      td(statusBadge(job.status)),
      td(String(job.file_count), "num"),
      td(job.total_bytes ? formatGB(job.total_bytes) : "—", "num"), // 0 = not recorded (jobs imported from old logs)
      summaryCell(job),
      td(costText(job), "num"),
      td(dur === null ? "—" : formatDuration(dur), "num"),
    );
    jobsTableBody.appendChild(tr);
  }
}

let refreshTimer = null;

async function loadJobs() {
  clearTimeout(refreshTimer);
  let anyRunning = false;
  try {
    const res = await fetch("/api/jobs");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const body = await res.json();
    jobsStatus.hidden = true;
    renderJobs(body.jobs);
    anyRunning = body.jobs.some((j) => j.status === "running");
  } catch (e) {
    jobsStatus.textContent = "Could not load jobs — is the LocalScribe server running?";
    jobsStatus.className = "status error";
    jobsStatus.hidden = false;
  }
  refreshTimer = setTimeout(loadJobs, anyRunning ? REFRESH_RUNNING_MS : REFRESH_IDLE_MS);
}

// Coming back to this tab: refresh right away instead of waiting out the timer.
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) loadJobs();
});

loadJobs();
