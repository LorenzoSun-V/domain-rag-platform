// Admin page (PRD 3, F-CAT-4, F-CAT-6, 5.9 model service, 5.10 disk usage and clean-up).
async function start() {
  const me = await header("/admin");
  const admin = me && me.admin;
  $("#login").classList.toggle("hidden", admin);
  $("#admin").classList.toggle("hidden", !admin);
  if (!admin) return;
  const tabs = document.querySelectorAll("[data-section]");
  function activate(section) {
    for (const tab of tabs) {
      const selected = tab.dataset.section === section;
      tab.setAttribute("aria-pressed", String(selected));
      $("#" + tab.dataset.section).hidden = !selected;
    }
  }
  for (const tab of tabs) tab.addEventListener("click", () => {
    activate(tab.dataset.section);
    history.replaceState(null, "", "#" + tab.dataset.section);
    if (tab.dataset.section === "disk") storage();
    if (tab.dataset.section === "runtime") { service(); gpus(); log(); }
  });
  activate(["#disk", "#labels"].includes(location.hash) ? location.hash.slice(1) : "runtime");
  await service(); gpus(); log(); storage(); categories(); tables();
  const today = new Date(), month = new Date(today.getFullYear(), today.getMonth() - 1, 1);
  const day = d => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
  $("#clean-start").value = day(month); $("#clean-end").value = day(today);
  setInterval(service, 5000);
  setInterval(() => { if (!$("#runtime").hidden && $("#gpu-auto").checked) gpus(); }, 10000);
  setInterval(() => { if (!$("#runtime").hidden && serviceState && serviceState.status !== "stopped") log(); }, 5000);
}

$("#login").addEventListener("submit", async event => {
  event.preventDefault();
  $("#login-go").disabled = true;
  if (await attempt(() => api("/api/admin/login", { body: { password: $("#password").value } }))) location.reload();
  else { $("#login-go").disabled = false; $("#password").select(); }
});
$("#logout").addEventListener("click", async () => { await attempt(() => api("/api/admin/logout", { method: "POST" })); location.reload(); });

const GB = 1024 ** 3;
function size(bytes) {
  if (bytes === null || bytes === undefined) return "—";
  if (bytes >= GB) return `${(bytes / GB).toFixed(1)} GB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

// ---------------------------------------------------------------- model service (5.9)
let serviceState = null;

async function service() {
  const s = await attempt(() => api("/api/admin/service"));
  if (!s) return;
  const changed = serviceState && (serviceState.status !== s.status || serviceState.process_left !== s.process_left);
  serviceState = s;
  if (changed) { gpus(); log(); }   // the start buttons depend on the status
  const live = ["running", "starting", "stopping"].includes(s.status);
  const step = s.step ? `${s.step}（${duration(s.step_age_s)}）${s.stuck ? "，超过 " + duration(s.stuck_seconds || 300) + "，可能卡死，可以强制停止" : ""}` : "—";
  const actions = [];
  if (s.status === "running")
    actions.push(el("button", { onclick: () => stop("after_item") }, "当前这张完成后停止"),
      el("button", { onclick: () => stop("after_job") }, "当前任务完成后停止"));
  if (s.status === "starting" && s.pid)
    actions.push(el("button", { class: "danger", onclick: () => forceStop("取消启动：终止正在加载的进程，确认显存释放后回到“未启动”。确定？") }, "取消启动"));
  if (["running", "stopping"].includes(s.status) || s.process_left)
    actions.push(el("button", { class: "danger", onclick: () => forceStop("强制停止：先发 SIGTERM，30 秒后仍未退出就发 SIGKILL。正在执行的任务标为“失败：被强制停止”，之后可以继续生成。确定？") }, "强制停止"));
  replaceContent($("#service"), el("div", { class: "kv" },
    el("span", {}, "状态"), el("span", {}, badge(s.status === "running" ? "ready" : s.status, s.status === "running" ? "运行中" : STATUS[s.status]), s.fake ? " 模拟服务" : ""),
    el("span", {}, "显卡"), el("span", {}, s.gpu_label ? `${s.gpu_label} ${s.gpu_uuid || ""}` : "—"),
    el("span", {}, "进程"), el("span", {}, s.pid || "—"), el("span", {}, "启动时间"), el("span", {}, when(s.started_at)),
    el("span", {}, "心跳"), el("span", {}, s.heartbeat_age_s === null ? "—" : `${Math.round(s.heartbeat_age_s)} 秒前`),
    el("span", {}, "当前任务"), el("span", {}, s.job_id ? el("a", { href: `/jobs/${s.job_id}` }, s.job_name || "查看任务") : "—"),
    el("span", {}, "当前步骤"), el("span", { style: s.stuck ? "color:var(--bad)" : "" }, step),
    el("span", {}, "说明"), el("span", { class: "message" }, s.message || (s.stop_request ? `已请求停止：${s.stop_request === "after_item" ? "当前这张完成后" : "当前任务完成后"}` : "—"))),
    s.process_left ? el("div", { class: "notice bad" }, `进程 ${s.pid} 还在，可能卡死，请强制停止后再启动。`) : null,
    s.status === "stopping" && !s.stop_request && s.step === "正在退出" ? el("p", { class: "muted small" }, "等进程退出、显存释放后变为“未启动”。") : null,
    actions.length ? el("div", { class: "row", style: "margin-top:10px" }, ...actions) : null);
}

async function stop(mode) {
  if (await attempt(() => api("/api/admin/service/stop", { body: { mode } }))) service();
}

async function forceStop(question) {
  if (!confirm(question)) return;
  if (await attempt(() => api("/api/admin/service/force-stop", { method: "POST" }))) service();
}

async function gpus() {
  const list = await attempt(() => api("/api/admin/gpus"));
  if (!list) return;
  if (!list.length) { $("#gpus").replaceChildren(el("p", { class: "muted" }, "未检测到可用显卡")); return; }
  const startable = serviceState && ["stopped", "error"].includes(serviceState.status) && !serviceState.process_left;
  const threshold = serviceState ? serviceState.threshold_gb : 31;
  $("#gpus").replaceChildren(el("table", {}, el("thead", {}, el("tr", {}, ["编号", "型号", "UUID", "已用", "剩余", "利用率", "卡上进程", ""].map(t => el("th", {}, t)))),
    el("tbody", {}, list.map(g => {
      const freeGb = g.free_mib / 1024;
      return el("tr", {},
        el("td", {}, g.index), el("td", {}, g.name), el("td", { class: "small muted" }, g.uuid),
        el("td", {}, `${(g.used_mib / 1024).toFixed(1)} GB`),
        el("td", { style: freeGb < threshold ? "color:var(--warn)" : "" }, `${freeGb.toFixed(1)} GB`),
        el("td", {}, g.utilization === null ? "—" : `${g.utilization}%`),
        el("td", { class: "small" }, g.processes.map(p => `${p.user}（${p.pid}，${(p.used_mib / 1024).toFixed(1)} GB）${p.ours ? " 本服务" : ""}`).join("；") || "—"),
        el("td", {}, startable ? el("button", { class: freeGb >= threshold ? "primary" : "", onclick: () => startOn(g) }, "在这张卡启动") : null));
    }))));
}

async function startOn(gpu, confirmLow = false) {
  const result = await attempt(() => api("/api/admin/service/start", { body: { gpu_uuid: gpu.uuid, confirm: confirmLow } }));
  if (!result) return;
  if (result.warning) { if (confirm(result.warning)) return startOn(gpu, true); return; }
  toast(`已在 ${gpu.index} 号卡启动，正在加载模型（通常需要 1～2 分钟）`);
  await service(); gpus(); log();
}

async function log() {
  const result = await attempt(() => api("/api/admin/service/log?lines=200"));
  if (!result) return;
  const box = $("#log");
  const atEnd = box.scrollTop + box.clientHeight >= box.scrollHeight - 4;
  box.textContent = result.text || "（还没有日志）";
  if (atEnd) box.scrollTop = box.scrollHeight;
}

$("#gpu-refresh").addEventListener("click", gpus);
$("#log-refresh").addEventListener("click", log);
$("#storage-refresh").addEventListener("click", storage);

// ---------------------------------------------------------------- disk usage and clean-up (5.10)
async function storage() {
  const u = await attempt(() => api("/api/admin/storage"));
  if (!u) return;
  const low = u.disks.filter(d => d.low);
  $("#disk-warning").replaceChildren(...low.map(d => el("div", { class: "notice bad" }, `${d.name}（${d.path}）只剩 ${size(d.free)}，低于 ${u.warn_gb} GB`)));
  replaceContent($("#storage"),
    el("div", { class: "kv" },
      el("span", {}, "平台数据合计"), el("span", {}, size(u.total)),
      el("span", {}, "任务数据"), el("span", {}, size(u.jobs.bytes)),
      el("span", {}, "上传底库"), el("span", {}, size(u.libraries)),
      el("span", {}, "底库缓存"), el("span", {}, size(u.library_cache)),
      el("span", {}, "未提交的上传"), el("span", {}, `${size(u.pending.bytes)}（${u.pending.count} 项）`),
      ...u.disks.flatMap(d => [el("span", {}, `${d.name}剩余`), el("span", { style: d.low ? "color:var(--bad)" : "" },
        d.error ? `读取失败：${d.error}` : `${size(d.free)} / ${size(d.total)}（${d.path}）`)])),
    el("h3", {}, "任务数据（按提交月份）"),
    el("table", {}, el("thead", {}, el("tr", {}, ["月份", "任务数", "其中已清理", "大小"].map(t => el("th", {}, t)))),
      el("tbody", {}, u.jobs.months.map(m => el("tr", {}, el("td", {}, m.month), el("td", {}, m.jobs), el("td", {}, m.cleaned), el("td", {}, size(m.bytes)))))),
    u.cleanups.length ? el("h3", {}, "清理记录") : null,
    u.cleanups.length ? el("table", {}, el("thead", {}, el("tr", {}, ["时间", "内容", "释放", "状态", ""].map(t => el("th", {}, t)))),
      el("tbody", {}, u.cleanups.map(c => el("tr", {}, el("td", {}, when(c.created_at)),
        el("td", {}, c.kind === "jobs" ? `${c.jobs.length} 个任务` : "未提交的上传"), el("td", {}, size(c.freed)),
        el("td", {}, c.status === "running" ? "进行中" : c.status === "interrupted" ? "中断" : c.leftovers.length ? `${c.leftovers.length} 个文件没删掉` : "完成",
          c.leftovers.length ? el("details", {}, el("summary", { class: "small" }, "查看"), el("pre", { class: "log" }, c.leftovers.join("\n"))) : null),
        el("td", {}, c.kind === "jobs" && c.status !== "running" && (c.leftovers.length || c.status === "interrupted") ?
          el("button", { onclick: async () => { if (await attempt(() => api(`/api/admin/storage/cleanups/${c.id}/retry`, { method: "POST" }))) setTimeout(storage, 1000); } }, "重试") : null)))))
      : null);
  stale();
}

$("#clean-list").addEventListener("click", async () => {
  const start = $("#clean-start").value, end = $("#clean-end").value;
  const found = await attempt(() => api(`/api/admin/storage/candidates?start=${start}&end=${end}`));
  if (!found) return;
  if (!found.jobs.length) { $("#clean").replaceChildren(el("p", { class: "muted" }, "这段时间没有可以清理的任务（只列已完成、已取消、失败且还没清理的）。")); return; }
  const boxes = new Map();
  const total = el("span", {});
  const sum = () => { const chosen = found.jobs.filter(j => boxes.get(j.id).checked); total.textContent = `选中 ${chosen.length} 个，可释放 ${size(chosen.reduce((a, j) => a + j.bytes, 0))}`; return chosen; };
  const rows = found.jobs.map(j => {
    const box = el("input", { type: "checkbox", checked: true, "aria-label": "选择 " + j.name, onchange: sum });
    boxes.set(j.id, box);
    return el("tr", {}, el("td", {}, box), el("td", {}, el("a", { href: `/jobs/${j.id}` }, j.name)), el("td", {}, j.submitter || "—"),
      el("td", {}, j.category), el("td", {}, METHOD[j.method]), el("td", {}, badge(j.status)), el("td", {}, when(j.created_at)),
      el("td", {}, size(j.bytes)), el("td", {}, j.last_export ? when(j.last_export) : "没导出过"));
  });
  const go = el("button", { class: "danger", onclick: async () => {
    const chosen = sum();
    if (!chosen.length || !confirm(`删除这 ${chosen.length} 个任务的文件？删除后不能再查看图片、复核、导出或继续生成。`)) return;
    const result = await attempt(() => api("/api/admin/storage/clean", { body: { job_ids: chosen.map(j => j.id) } }));
    if (!result) return;
    const skipped = chosen.filter(j => result.skipped.includes(j.id)).map(j => j.name);
    toast((result.marked.length ? `已开始清理 ${result.marked.length} 个任务` : "没有清理任何任务") +
      (skipped.length ? `，已跳过状态变化或正在导出的任务（${skipped.join("、")}）` : ""));
    $("#clean").replaceChildren(); setTimeout(storage, 1500);
  } }, "清理选中的任务");
  $("#clean").replaceChildren(el("table", {}, el("thead", {}, el("tr", {}, ["", "任务", "提交人", "类别", "方案", "状态", "提交时间", "大小", "最近导出"].map(t => el("th", {}, t)))),
    el("tbody", {}, rows)), el("div", { class: "row", style: "margin-top:8px" }, total, go));
  sum();
});

async function stale() {
  const found = await attempt(() => api("/api/admin/storage/uploads"));
  if (!found) return;
  const count = found.backgrounds.length + found.imports.length;
  replaceContent($("#stale"),
    el("p", {}, `24 小时以前的：底图 ${found.backgrounds.length} 张，未确认的导入 ${found.imports.length} 批，共 ${size(found.bytes)}。`),
    count ? el("button", { class: "danger", onclick: async () => {
      if (!confirm("清理 24 小时以前上传了但没提交任务的底图，以及没有确认导入的素材？")) return;
      const result = await attempt(() => api("/api/admin/storage/uploads/clean", { method: "POST" }));
      if (result) { toast(`已清理 ${result.backgrounds} 张底图、${result.imports} 批导入，释放 ${size(result.freed)}`); storage(); }
    } }, "一键清理") : null);
}

async function categories() {
  const list = await attempt(() => api("/api/categories?all=true")) || [];
  $("#categories").replaceChildren(el("table", {}, el("thead", {}, el("tr", {}, ["类别", "默认尺寸范围 px", "接缝 px", "方案 A 边缘提示词", "方案 B 默认提示词", "场景描述", "启用", ""].map(t => el("th", {}, t)))),
    el("tbody", {}, list.map(c => {
      const inputs = { min_size: el("input", { type: "number", value: c.min_size }), max_size: el("input", { type: "number", value: c.max_size }),
        seam_radius: el("input", { type: "number", value: c.seam_radius }), a_prompt: el("textarea", {}, c.a_prompt),
        b_prompt: el("textarea", {}, c.b_prompt), scene: el("textarea", {}, c.scene), enabled: el("input", { type: "checkbox", checked: c.enabled }) };
      const save = el("button", { onclick: async () => {
        const body = Object.fromEntries(Object.entries(inputs).map(([k, n]) => [k, n.type === "checkbox" ? n.checked : n.value]));
        if (await attempt(() => api(`/api/admin/categories/${encodeURIComponent(c.name)}`, { body }))) toast(`已保存 ${c.name}`);
      } }, "保存");
      return el("tr", {}, el("td", {}, c.name, c.builtin ? el("div", { class: "muted small" }, "快捷类别") : null),
        el("td", {}, el("div", { class: "row" }, inputs.min_size, "～", inputs.max_size)), el("td", {}, inputs.seam_radius),
        el("td", {}, inputs.a_prompt), el("td", {}, inputs.b_prompt), el("td", {}, inputs.scene), el("td", {}, inputs.enabled), el("td", {}, save));
    }))));
}

async function tables() {
  const list = await attempt(() => api("/api/class-tables")) || [];
  $("#tables").replaceChildren(el("table", {}, el("tbody", {}, list.map(t => el("tr", {}, el("td", {}, t.name),
    el("td", {}, t.names.map((n, i) => `${i} ${n}`).join("，")),
    el("td", {}, t.builtin ? el("span", { class: "muted small" }, "内置") : el("button", { class: "danger", onclick: async () => {
      if (!confirm(`删除预设类别表“${t.name}”？`)) return;
      if (await attempt(() => api(`/api/admin/class-tables/${t.id}`, { method: "DELETE" }))) tables(); } }, "删除")))))));
}

$("#table-add").addEventListener("click", async () => {
  if (await attempt(() => api("/api/admin/class-tables", { body: { name: $("#table-name").value, text: $("#table-text").value } }))) {
    $("#table-name").value = ""; $("#table-text").value = ""; tables();
  }
});

start();
