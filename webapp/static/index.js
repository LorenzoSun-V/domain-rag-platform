// The display order never changes queue_order. Sort before paginating, including older jobs.
header("/");

const collator = new Intl.Collator("zh-CN", { numeric: true, sensitivity: "base" });
const groups = [
  ["", "全部任务", "layout-grid"], ["running", "生成中", "activity"], ["queued", "排队中", "clock-3"],
  ["done", "已完成", "circle-check"], ["failed", "失败", "circle-x"], ["cancelled", "已取消", "circle-minus"],
];
let jobs = [], loading = false, loaded = false;
let statusFilter = groups.some(([key]) => key === param("status")) ? param("status") : "";
let page = Math.max(1, parseInt(param("page"), 10) || 1);
const initialCategory = param("category");
const metrics = groups.map(([key, title, symbol]) => {
  const count = el("strong", {}, "—");
  const button = el("button", { class: "metric " + (key || "all"), onclick: () => {
    statusFilter = key === statusFilter ? "" : key;
    change();
  } }, el("span", { class: "metric-icon" }, icon(symbol)), el("span", {}, title, count));
  $("#metrics").append(button);
  return { key, count, button };
});

$("#q").value = param("q") || "";
$("#mine").checked = param("mine") === "1";
if (initialCategory) $("#category").append(el("option", { value: initialCategory, selected: true }, initialCategory));
for (const key of ["sort", "method", "limit"]) {
  const select = $("#" + key);
  if (Array.from(select.options).some(o => o.value === param(key))) select.value = param(key);
}

function change(nextPage = 1) {
  page = nextPage;
  if (loaded) render();
  const query = new URLSearchParams();
  for (const key of ["q", "category", "method", "sort", "limit"]) {
    const field = $("#" + key);
    if (field.value && field.value !== field.options?.[0].value) query.set(key, field.value);
  }
  if (statusFilter) query.set("status", statusFilter);
  if ($("#mine").checked) query.set("mine", "1");
  if (page > 1) query.set("page", page);
  history.replaceState(null, "", query.size ? "/?" + query : "/");
}

function clearFilters() {
  statusFilter = "";
  $("#q").value = $("#category").value = $("#method").value = "";
  $("#mine").checked = false;
  change();
}

function sortTasks(list, sort) {
  // Ties keep the API order (newest first), including duplicate names.
  if (sort === "old") list.reverse();
  else if (sort === "queue") {
    list.sort((a, b) => (a.queue_position ?? jobs.length) - (b.queue_position ?? jobs.length));
  } else if (sort === "name" || sort === "name-desc") {
    const direction = sort === "name" ? 1 : -1;
    list.sort((a, b) => direction * collator.compare(a.name, b.name));
  }
}

function thumbnail(job) {
  const symbol = icon(job.method === "A" ? "layers" : "wand-sparkles");
  const box = el("span", { class: "thumbnail method-" + job.method }, symbol);
  if (job.preview_seq != null) {
    box.replaceChildren(el("img", { src: `/files/jobs/${job.id}/items/${job.preview_seq}/preview`,
      loading: "lazy", alt: "", onerror: () => box.replaceChildren(symbol) }));
  }
  return box;
}

function taskRow(job) {
  const href = `/jobs/${job.id}`;
  const state = [badge(job.status, job.cancel_requested ? "取消中" : null)];
  if (job.status === "queued") state.push(el("small", {}, `队列第 ${job.queue_position} 位`));
  if (job.cleaned_at) state.push(el("small", {}, "文件已清理"));
  const done = job.ok + job.failed;
  let eta = null;
  if (job.status === "queued") {
    const wait = job.starts_in_s < 1 ? "即将开始" : `约 ${duration(job.starts_in_s)}后开始`;
    eta = el("small", {}, el("span", { class: "eta-start" }, wait + " · "), `耗时 ${duration(job.remaining_s)}`);
  } else if (job.status === "running") {
    eta = el("small", {}, job.remaining_s < 1 ? "即将完成" : `约剩 ${duration(job.remaining_s)}`);
  }
  const name = el("a", { class: "task-link", href, title: job.name }, thumbnail(job),
    el("span", { class: "task-label" }, el("strong", {}, job.name), el("small", {}, job.category,
      el("span", { class: "mobile-method" }, " · " + METHOD[job.method]))));
  const copy = el("a", { class: "icon-button", href: `/new?copy=${job.id}`, title: "复制为新任务", "aria-label": `复制任务 ${job.name}` }, icon("copy"));
  const row = el("tr", { class: "click", onclick: e => {
    if (!e.target.closest("a,button") && !window.getSelection().toString()) location.href = href;
  } },
    el("td", { class: "task-title" }, name),
    el("td", { class: "task-method" }, METHOD[job.method]),
    el("td", { class: "task-status" }, state),
    el("td", { class: "task-progress" },
      el("div", { class: "row" }, progress(job), el("span", {}, `${done} / ${job.total}`)),
      job.failed ? el("small", { class: "bad-text" }, `${job.failed} 张失败`) : null,
      eta),
    el("td", { class: "task-owner" }, el("span", { title: job.submitter }, job.submitter || "未填写"),
      job.mine ? el("span", { class: "self" }, "我") : null),
    el("td", { class: "task-time", title: job.created_at.replace("T", " ") }, when(job.created_at)),
    el("td", { class: "task-actions" }, el("div", { class: "row" },
      el("a", { href, "aria-label": `查看 ${job.name}` }, "查看"), copy)));
  return row;
}

function render() {
  const text = $("#q").value.trim().toLowerCase();
  const category = $("#category").value, method = $("#method").value, mine = $("#mine").checked;
  const matching = jobs.filter(j => (!text || [j.name, j.category, j.submitter].some(s => s.toLowerCase().includes(text)))
    && (!category || j.category.split("+").includes(category)) && (!method || j.method === method) && (!mine || j.mine));
  for (const { key, count, button } of metrics) {
    count.textContent = key ? matching.filter(j => j.status === key).length : matching.length;
    button.setAttribute("aria-pressed", String(statusFilter === key));
  }
  const list = matching.filter(j => !statusFilter || j.status === statusFilter);
  const sort = $("#sort").value;
  sortTasks(list, sort);
  const limit = Number($("#limit").value), pages = Math.max(Math.ceil(list.length / limit), 1);
  page = Math.min(page, pages);
  const start = (page - 1) * limit;
  $("#rows").replaceChildren(...list.slice(start, start + limit).map(taskRow));
  for (const button of document.querySelectorAll("[data-sort]")) {
    const byName = button.dataset.sort === "name";
    const selected = byName ? sort.startsWith("name") : ["new", "old"].includes(sort);
    const asc = sort === "name" || sort === "old";
    button.parentElement.setAttribute("aria-sort", selected ? (asc ? "ascending" : "descending") : "none");
    button.replaceChildren(byName ? "任务名称" : "提交时间", icon(selected ? (asc ? "arrow-up" : "arrow-down") : "arrow-up-down"));
  }
  const filtered = !!(text || category || method || mine || statusFilter);
  $("#reset").hidden = !filtered;
  $("#empty").hidden = !!list.length;
  if (!list.length) $("#empty").replaceChildren(icon(filtered ? "search" : "inbox"),
    el("strong", {}, filtered ? "没有符合条件的任务" : "还没有生成任务"),
    filtered ? el("button", { onclick: clearFilters }, "清空筛选")
      : el("a", { class: "button primary", href: "/new" }, icon("plus"), "新建第一个任务"));
  $("#pages").hidden = !list.length;
  $("#count").textContent = `共 ${list.length} 条任务`;
  $("#page").textContent = `${page} / ${pages}`;
  $("#prev").disabled = page <= 1;
  $("#next").disabled = page >= pages;
}

async function load(manual = false) {
  if (loading) return;
  loading = true;
  $("#refresh").disabled = true;
  try {
    const next = await api("/api/jobs?compact=true");
    // Leave focus, image loads and the current selection intact on an unchanged poll.
    if (!loaded || JSON.stringify(next) !== JSON.stringify(jobs)) {
      jobs = next;
      const select = $("#category"), current = select.value;
      const categories = new Set(jobs.flatMap(j => j.category.split("+")));
      if (current) categories.add(current);
      select.replaceChildren(el("option", { value: "" }, "全部类别"),
        ...[...categories].sort(collator.compare).map(c => el("option", { value: c, selected: c === current }, c)));
      render();
      loaded = true;
    }
    $("#load-error").hidden = true;
    $("#note").textContent = "每 5 秒自动刷新";
    $("#note").title = "上次更新 " + new Date().toLocaleTimeString();
    if (manual) toast("任务列表已更新");
  } catch (e) {
    $("#load-error").hidden = false;
    $("#load-error").textContent = (loaded ? "刷新失败，暂时显示上次结果。" : "任务加载失败。") + e.message;
    $("#note").textContent = "即将重试";
    if (!loaded) $("#empty").replaceChildren(el("button", { onclick: () => load() }, "重新加载"));
  } finally {
    loading = false;
    $("#refresh").disabled = false;
  }
}

for (const key of ["q", "category", "method", "mine", "sort", "limit"]) {
  $("#" + key).addEventListener("input", () => change());
}
for (const button of document.querySelectorAll("[data-sort]")) button.addEventListener("click", () => {
  const sort = $("#sort"), key = button.dataset.sort;
  sort.value = sort.value === key ? (key === "name" ? "name-desc" : "old") : key;
  change();
});
$("#reset").addEventListener("click", clearFilters);
$("#refresh").addEventListener("click", () => load(true));
for (const step of [-1, 1]) $(step === -1 ? "#prev" : "#next").addEventListener("click", () => {
  change(page + step);
  $(".job-list").scrollIntoView({ block: "start" });
});
document.addEventListener("keydown", e => {
  if (e.key === "/" && !e.ctrlKey && !e.metaKey && !e.altKey && !$("dialog[open]") && !e.target.matches("input,select,textarea")) {
    e.preventDefault(); $("#q").focus();
  }
});
document.addEventListener("visibilitychange", () => { if (!document.hidden) load(); });
load();
setInterval(() => { if (!document.hidden) load(); }, 5000);
