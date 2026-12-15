// Import report (F-IMP-3, F-IMP-4, F-IMP-7).
const importId = Number(location.pathname.split("/").pop());
header("/libraries");
const LEVELS = { file: "文件级错误", annotation: "标注级错误", warning: "警告" };
let report = null, level = "";

function render() {
  const s = report.summary || {};
  const checked = report.status === "checked";
  const target = report.target_name || report.library_name || "底库已删除";
  const fixes = [], what = report.all_labels ? "所有标签" : report.category;
  if (checked && report.format === "yolo" && !report.all_labels) {
    const input = el("input", { type: "number", min: 0, value: s.class_id ?? "" });
    fixes.push(el("label", { class: "field" }, el("span", {}, `${report.category} 对应的 class id`), input),
      el("button", { onclick: () => recheck({ class_id: input.value }) }, "按这个 ID 重新校验"));
  }
  if (checked && report.format === "labelme") {
    const input = el("input", { type: "text", style: "width:300px", value: Object.entries(report.aliases).map(([k, v]) => `${k}=${v}`).join(", ") });
    fixes.push(el("label", { class: "field" }, el("span", {}, "标签别名"), input),
      el("button", { onclick: () => recheck({ aliases: input.value }) }, "按这些别名重新校验"));
  }
  const buttons = [];
  if (checked) buttons.push(el("button", { class: "primary", disabled: !s.images, onclick: commit }, `只导入通过的（${s.images || 0} 张图，${s.defects || 0} 个缺陷）`),
    el("button", { class: "danger", onclick: discard }, "全部放弃"));
  const done = report.status === "imported" ? el("div", { class: "notice info" }, `已导入 ${(report.added || []).length} 张图，后台扫描完即可使用。`,
    " ", el("a", { href: `/libraries/${report.library_id}` + (report.all_labels ? "" : `?category=${encodeURIComponent(report.category)}`) }, "去浏览")) :
    report.status === "discarded" ? el("div", { class: "notice" }, report.source ? "已放弃这次导入，服务器上的原目录没有改动。" : "已放弃这次导入。") : null;
  $("#title").textContent = `导入报告 · ${what} → ${target}`;
  const classes = Object.entries(s.classes || {}).map(([k, v]) => `${k} ${v}`).join("，");
  replaceContent($("#summary"), el("div", { class: "kv" },
    report.source ? [el("span", {}, "服务器目录"), el("span", { style: "word-break:break-all" }, report.source)] : null,
    el("span", {}, "格式"), el("span", {}, report.format === "yolo" ? "YOLO" : "LabelMe"), el("span", {}, "通过校验"), el("span", {}, `${s.images ?? 0} 张图，${s.defects ?? 0} 个缺陷`),
    report.all_labels ? [el("span", {}, "各类别缺陷数"), el("span", {}, classes || "无")] : null,
    el("span", {}, "文件级错误"), el("span", {}, s.file_errors ?? 0), el("span", {}, "标注级错误"), el("span", {}, s.annotation_errors ?? 0),
    el("span", {}, "警告"), el("span", {}, s.warnings ?? 0),
    el("span", {}, "跳过的其他类别"), el("span", {}, Object.entries(s.skipped_other_classes || {}).map(([k, v]) => `${k} ${v} 条`).join("，") || "无")),
    fixes.length ? el("div", { class: "row", style: "margin-top:10px" }, fixes) : null,
    done, el("div", { class: "row", style: "margin-top:12px" }, buttons));
  const counts = {};
  $("#no-problems").hidden = !!report.problems.length;
  for (const p of report.problems) counts[p.level] = (counts[p.level] || 0) + 1;
  $("#levels").replaceChildren(el("button", { class: "chip" + (level === "" ? " on" : ""), onclick: () => { level = ""; render(); } }, `全部 ${report.problems.length}`),
    ...Object.keys(LEVELS).filter(k => counts[k]).map(k => el("button", { class: "chip" + (level === k ? " on" : ""), onclick: () => { level = k; render(); } }, `${LEVELS[k]} ${counts[k]}`)));
  $("#problems").replaceChildren(...report.problems.filter(p => !level || p.level === level).slice(0, 2000).map(p =>
    el("tr", {}, el("td", {}, badge(p.level === "warning" ? "warn" : "failed", LEVELS[p.level])), el("td", {}, p.file), el("td", {}, p.where), el("td", {}, p.reason))));
}

// The buttons stay disabled while a request runs, so a double click sends it once.
async function busy(request) {
  for (const button of document.querySelectorAll("#summary button")) button.disabled = true;
  try { return await attempt(request); } finally { render(); }
}
async function recheck(body) {
  const next = await busy(() => api(`/api/imports/${importId}/check`, { body }));
  if (next) { report = next; render(); }
}
async function commit() {
  const next = await busy(() => api(`/api/imports/${importId}/commit`, { method: "POST" }));
  if (next) { report = next; render(); }
}
async function discard() {
  if (!confirm(report.source ? "放弃这次导入？服务器上的原目录不会动。" : "放弃这次导入？上传的文件会被删除。")) return;
  if (await busy(() => api(`/api/imports/${importId}/discard`, { method: "POST" }))) { report.status = "discarded"; render(); }
}

(async () => { report = await attempt(() => api(`/api/imports/${importId}`)); if (report) render(); })();
