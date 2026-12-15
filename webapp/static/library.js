// Library browser (F-LIB-11, F-LIB-12): paged thumbnails; a defect opens on its source image.
const libraryId = Number(location.pathname.split("/").pop());
header("/libraries");
let library = null, categories = [];
const gallery = defectGallery(libraryId, $("#grid"), $("#count"), $("#more"), $("#no-defects"));

async function start() {
  library = await attempt(() => api(`/api/libraries/${libraryId}`));
  if (!library) return;
  categories = await attempt(() => api("/api/categories")) || [];
  $("#title").textContent = library.name;
  document.title = library.name + " · 缺陷底库";
  const report = library.report || {};
  replaceContent($("#info"), el("div", { class: "kv" },
    el("span", {}, "状态"), el("span", {}, badge(library.status), library.error ? ` ${library.error}` : ""),
    el("span", {}, "路径"), el("span", {}, library.root + (library.subdirs.length ? `（子目录 ${library.subdirs.join(", ")}）` : "")),
    el("span", {}, "缺陷数"), el("span", {}, Object.entries(library.counts).map(([k, v]) => `${k} ${v}`).join("，") || "—"),
    el("span", {}, "跳过的其他类别"), el("span", {}, Object.entries(report.skipped || {}).map(([k, v]) => `${k} ${v}`).join("，") || "无"),
    el("span", {}, "扫描"), el("span", {}, `${when(library.scanned_at)}，${report.scanned_files ?? "—"} 个文件，${report.seconds ?? "—"} 秒`)),
    library.problems.length ? el("details", { style: "margin-top:8px" }, el("summary", {}, `扫描问题（${library.problems.length}）`),
      el("table", {}, el("tbody", {}, library.problems.map(p => el("tr", {}, el("td", {}, p.level), el("td", {}, p.file), el("td", {}, p.where), el("td", {}, p.reason)))))) : null);
  const names = Object.keys(library.counts);
  $("#category").replaceChildren(...names.map(n => el("option", { value: n }, n)));
  if (param("category") && names.includes(param("category"))) $("#category").value = param("category");
  if (library.status === "scanning") {
    $("#count").textContent = "扫描完成后会自动显示缺陷";
    $("#more").hidden = true;
    setTimeout(start, 3000);
  } else if (library.status === "ready") reload();
  else $("#more").hidden = true;
}

async function reload() {
  const category = $("#category").value;
  $("#use-library").hidden = !category || !library.enabled || library.status !== "ready";
  $("#use-library").href = `/new?library=${libraryId}&category=${encodeURIComponent(category)}`;
  return gallery(category, categories.find(c => c.name === category), $("#min").value, $("#max").value);
}

$("#category").addEventListener("change", reload);
$("#min").addEventListener("change", reload);
$("#max").addEventListener("change", reload);
start();
