// Library list (F-LIB-10), registration (F-LIB-2, admin), upload import (F-IMP-1).
let me = null, libraries = [], refreshTimer, listRound = 0;

async function load() {
  clearTimeout(refreshTimer);
  const round = ++listRound;
  const next = await attempt(() => api("/api/libraries?all=true"));
  if (round !== listRound) return;
  if (!next) {
    $("#no-libraries").hidden = false;
    $("#no-libraries").textContent = "底库刷新失败，请重试";
    return;
  }
  libraries = next;
  render();
  // Filtering the table shouldn't change the import destination.
  const uploadsOnly = libraries.filter(lib => lib.kind === "upload");
  const current = $("#imp-library").value;
  $("#imp-library").replaceChildren(el("option", { value: "" }, "新建上传底库…"),
    ...uploadsOnly.map(lib => el("option", { value: lib.id, selected: String(lib.id) === current }, lib.name)));
  $("#imp-new-wrap").classList.toggle("hidden", !!$("#imp-library").value);
  if (libraries.some(lib => lib.status === "scanning")) refreshTimer = setTimeout(load, 3000);
}

function render() {
  const category = $("#category").value;
  const term = $("#find").value.trim().toLowerCase();
  const shown = libraries.filter(lib => (!category || lib.counts[category] > 0) && lib.name.toLowerCase().includes(term));
  $("#total").textContent = `共 ${shown.length} 个底库`;
  $("#no-libraries").hidden = !!shown.length;
  $("#no-libraries").textContent = category || term ? "没有匹配的底库" : "还没有底库，可以在下方上传图片和标注";
  $("#rows").replaceChildren(...shown.map(lib => {
    const counts = Object.entries(lib.counts).filter(([k]) => !category || category === k);
    const href = `/libraries/${lib.id}` + (category ? `?category=${encodeURIComponent(category)}` : "");
    const tools = [el("a", { href }, "浏览")];
    if (me && me.admin) {
      if (lib.kind === "server") tools.push(el("button", { onclick: async () => { await attempt(() => api(`/api/admin/libraries/${lib.id}/rescan`, { method: "POST" })); load(); } }, "重新扫描"));
      tools.push(el("button", { onclick: async () => { await attempt(() => api(`/api/admin/libraries/${lib.id}/enabled`, { body: { enabled: !lib.enabled } })); load(); } }, lib.enabled ? "停用" : "启用"));
      tools.push(el("button", { class: "danger", onclick: async () => {
        if (!confirm(lib.kind === "upload" ? "删除这个上传底库和它的文件？" : "删除登记和缓存？服务器上的原目录不会动。")) return;
        await attempt(() => api(`/api/admin/libraries/${lib.id}`, { method: "DELETE" })); load(); } }, "删除"));
    }
    return el("tr", {}, el("td", {}, el("a", { href, class: "library-link" }, icon("database"), lib.name),
      lib.enabled ? "" : el("span", { class: "muted small" }, "（已停用）")),
      el("td", {}, lib.kind === "server" ? "服务器目录" : "上传底库"), el("td", {}, lib.format === "yolo" ? "YOLO" : "LabelMe"),
      el("td", {}, badge(lib.status), lib.error ? el("div", { class: "small", style: "color:var(--bad)" }, lib.error) : null),
      el("td", {}, counts.length ? counts.map(([k, v]) => el("a", { class: "category-count",
        href: `/libraries/${lib.id}?category=${encodeURIComponent(k)}` }, `${k} · ${v}`)) : "—"),
      el("td", { class: "small" }, when(lib.scanned_at)), el("td", {}, el("div", { class: "row" }, tools)));
  }));
}

function showFormat() {
  const yolo = $("#imp-format").value === "yolo", all = $("#imp-scope").value === "all";
  const server = $("#imp-source").value === "server";
  document.querySelectorAll(".yolo-only").forEach(n => n.classList.toggle("hidden", !yolo));
  document.querySelectorAll(".labelme-only").forEach(n => n.classList.toggle("hidden", yolo));
  document.querySelectorAll(".scope-one").forEach(n => n.classList.toggle("hidden", all || (n.classList.contains("yolo-only") && !yolo)));
  document.querySelectorAll(".scope-all").forEach(n => n.classList.toggle("hidden", !all));
  document.querySelectorAll(".source-local").forEach(n => n.classList.toggle("hidden", server));
  document.querySelectorAll(".source-server").forEach(n => n.classList.toggle("hidden", !server));
  $("#imp-go-label").textContent = server ? "读取并校验" : "上传并校验";
  $("#imp-error").classList.add("hidden");
}

for (const id of ["#imp-format", "#imp-scope", "#imp-source"]) $(id).addEventListener("change", showFormat);
$("#imp-library").addEventListener("change", () => $("#imp-new-wrap").classList.toggle("hidden", !!$("#imp-library").value));
$("#imp-choose").addEventListener("click", () => $("#imp-files").click());
const pickedFiles = () => { $("#imp-picked").textContent = `已选 ${$("#imp-files").files.length} 个文件`; };
$("#imp-files").addEventListener("change", pickedFiles);
const drop = $("#imp-drop");
drop.addEventListener("dragover", event => { event.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", event => {
  event.preventDefault();
  drop.classList.remove("over");
  if (!event.dataTransfer.files.length || $("#imp-go").disabled) return;
  $("#imp-files").files = event.dataTransfer.files;
  pickedFiles();
});
$("#category").addEventListener("change", render);
$("#find").addEventListener("input", render);
$("#reload").addEventListener("click", load);

$("#imp-go").addEventListener("click", () => {
  const files = $("#imp-files").files, all = $("#imp-scope").value === "all";
  const server = $("#imp-source").value === "server", path = $("#imp-path").value.trim();
  if (!all && !$("#imp-category").value.trim()) { $("#imp-category").focus(); return toast("请填写归属类别", true); }
  if (!$("#imp-library").value && !$("#imp-new").value.trim()) { $("#imp-new").focus(); return toast("请填写新底库名称", true); }
  if (server && !path) { $("#imp-path").focus(); return toast("请填写服务器上的目录", true); }
  if (!server && !files.length) return toast("先选择文件", true);
  $("#imp-error").classList.add("hidden");
  const form = new FormData();
  if (server) form.append("source", path);
  else for (const file of files) form.append("files", file, file.webkitRelativePath || file.name);
  form.append("format", $("#imp-format").value);
  form.append("all_labels", all ? "1" : "");
  form.append("category", all ? "" : $("#imp-category").value.trim());
  form.append("class_id", all ? "" : $("#imp-class-id").value);
  form.append("aliases", $("#imp-aliases").value);
  form.append("library_id", $("#imp-library").value);
  form.append("library_name", $("#imp-library").value ? "" : $("#imp-new").value.trim());
  const request = new XMLHttpRequest();
  request.open("POST", "/api/imports");
  $("#imp-go").disabled = $("#imp-choose").disabled = $("#imp-source").disabled = true;
  $("#imp-status").textContent = server ? "正在读取并校验服务器目录，文件多时要等一会…" : "";
  if (!server) {   // a server path sends no files: the hidden file area keeps its text
    request.upload.onload = () => { $("#imp-picked").textContent = "正在校验文件…"; };
    request.upload.onprogress = e => { if (e.lengthComputable) $("#imp-picked").textContent = `上传中 ${Math.round(100 * e.loaded / e.total)}%`; };
  }
  request.onloadend = () => {
    if (request.status !== 200) {
      $("#imp-go").disabled = $("#imp-choose").disabled = $("#imp-source").disabled = false;
      $("#imp-status").textContent = "";
      if (!server) pickedFiles();
      const message = request.status ? requestError(request) : (server ? "请求失败，请重试" : "上传失败，请重试");
      // Long messages (such as how to grant read access) stay on the page so the commands can be copied.
      $("#imp-error").textContent = message;
      $("#imp-error").classList.remove("hidden");
      return toast(message.split("\n")[0], true);
    }
    location.href = `/imports/${JSON.parse(request.responseText).id}`;
  };
  request.send(form);
});

$("#reg-go").addEventListener("click", async () => {
  const body = { name: $("#reg-name").value.trim(), root: $("#reg-root").value.trim(), format: $("#reg-format").value,
    subdirs: $("#reg-subdirs").value.split(/[,，]/).map(s => s.trim()).filter(Boolean),
    class_table: $("#reg-table").value.trim() || null, aliases: Object.fromEntries($("#reg-aliases").value.split(/[,，]/)
      .map(s => s.split("=").map(t => t.trim())).filter(p => p.length === 2 && p[0] && p[1])) };
  const result = await attempt(() => api("/api/admin/libraries", { body }));
  if (result) { toast("已登记，后台扫描中"); load(); }
});

(async () => {
  me = await header("/libraries");
  const categories = await attempt(() => api("/api/categories")) || [];
  $("#category").append(...categories.map(c => el("option", { value: c.name }, c.name)));
  $("#category-list").replaceChildren(...categories.map(c => el("option", { value: c.name })));
  if (param("category")) {
    $("#imp-category").value = param("category");
    if (categories.some(c => c.name === param("category"))) $("#category").value = param("category");
  }
  $("#register").classList.toggle("hidden", !(me && me.admin));
  $("#register-link").hidden = !(me && me.admin);
  showFormat();
  load();
})();
