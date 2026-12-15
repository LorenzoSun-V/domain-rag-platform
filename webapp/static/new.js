// Submit page (PRD 4.1, 4.2, 5.3-5.6).
const capabilities = header("/new");

const state = { categories: [], libraries: [], backgrounds: [], chosenLibraries: new Set(),
  loadingLibraries: false, uploading: 0, checking: false, ready: false };
const method = () => document.querySelector("input[name=method]:checked").value;
const categoryName = () => $("#category").value.trim();
const isRandom = () => !fixedMix() && $("#count-mode").value === "random";
const selectedCounts = () => Array.from(document.querySelectorAll("#count-options :checked"), n => Number(n.value));
const draftKey = "defectgen:new:" + location.search;
const draftFields = document.querySelectorAll(".form-sections :is(input,textarea,select)[id]:not([type=file])");

// Keep form values in this tab. Uploads always come from the server, never from the draft.
function saveDraft() {
  if (!state.ready) return;
  const fields = {};
  for (const field of draftFields) fields[field.id] = field.value;
  try {
    sessionStorage.setItem(draftKey, JSON.stringify({ fields, method: method(), counts: selectedCounts(),
      libraries: [...state.chosenLibraries], mixForms: mix.forms, advanced: $(".advanced").open }));
    $("#draft-status").textContent = "本标签页已保存草稿";
    $("#reset-fields").hidden = false;
  } catch { $("#draft-status").textContent = "浏览器未允许保存草稿"; }
}

function clearDraft() {
  try { sessionStorage.removeItem(draftKey); } catch { /* Storage may be disabled. */ }
}

function restoreDraft() {
  let draft;
  try { draft = JSON.parse(sessionStorage.getItem(draftKey)); } catch { return false; }
  // A draft from an older page or a broken one is dropped instead of stopping the page start.
  if (!draft?.fields || typeof draft.fields !== "object" || !["A", "B"].includes(draft.method)
      || !Array.isArray(draft.counts) || !Array.isArray(draft.libraries)) {
    if (draft !== null) clearDraft();
    return false;
  }
  for (const field of draftFields) {
    if (Object.hasOwn(draft.fields, field.id)) field.value = draft.fields[field.id];
  }
  document.querySelector(`input[name=method][value=${draft.method}]`).checked = true;
  setCounts(draft.counts);
  if (draft.mixForms) {
    for (const kind of ["A", "B"]) restoreMix(draft.mixForms[kind]?.rows, draft.mixForms[kind]?.mode, kind);
  } else restoreMix(draft.mixRows, draft.fields["mix-mode"], "A");
  $("#mix-mode").value = mix.forms[draft.method].mode;
  state.chosenLibraries = new Set(draft.libraries);
  $(".advanced").open = draft.advanced;
  setCategory(categoryName(), true);
  $("#draft-status").textContent = "已恢复本标签页的草稿";
  $("#reset-fields").hidden = false;
  return true;
}

$("#reset-fields").addEventListener("click", () => {
  if (!confirm("重置本页的任务信息和生成参数？已上传的底图会保留。")) return;
  clearDraft();
  location.reload();
});
window.addEventListener("pageshow", event => {
  if (event.persisted) { loadBackgrounds(); loadLibraries(); loadMixLibraries(); }
});

function setCounts(counts) {
  for (const field of document.querySelectorAll("#count-options input")) field.checked = counts.includes(Number(field.value));
}

function updatePlan() {
  const images = state.backgrounds.filter(b => !b.error).length;
  const count = isMixed() ? new Set(mix.rows.flatMap(r => r.library_ids)).size : chosenLibraryIds().length;
  const loading = isMixed() ? mix.loading : state.loadingLibraries;
  const repeats = Number($("#repeats").value || 1);
  $("#plan-category").textContent = (isMixed() ? mix.rows.map(r => r.category).join(" + ") : categoryName()) || "待填写";
  $("#plan-method").textContent = METHOD[method()];
  $("#plan-libraries").textContent = loading ? "加载中…" : count + " 个";
  $("#plan-images").textContent = images + " 张";
  $("#random-count").hidden = $("#random-hint").hidden = !isRandom();
  $("#count-control").hidden = fixedMix();
  $("#fixed-count").hidden = fixedMix() || isRandom();
  $("#plan-defects").textContent = fixedMix() ? mixTotal("count") + " 个" :
    defectCountLabel(isRandom() ? selectedCounts() : $("#per_image").value || "—");
  $("#plan-total").textContent = $("#repeats").validity.valid ? images * repeats + " 张" : "—";
  const todo = [];
  if (isMixed()) {
    updateMixTotals();
    if (mixError()) todo.push("完善类别组合");
  } else {
    if (!categoryName()) todo.push("填写类别");
    if (!count && method() === "A") todo.push("选择参考底库");
  }
  if (!images) todo.push("上传底图");
  if (isRandom() && selectedCounts().length < 2) todo.push("至少选择两个缺陷数量");
  $("#plan-hint").textContent = state.uploading ? "底图上传和检查完成后即可确认。" : todo.length ?
    "请" + todo.join("、") + "。" : "确认时可查看预计 GPU 用时。";
  $("#confirm").disabled = !state.ready || !!state.uploading || state.checking || loading;
}

$(".form-sections").addEventListener("input", () => { updatePlan(); saveDraft(); });
$(".form-sections").addEventListener("change", saveDraft);

async function loadCategories() {
  state.categories = await attempt(() => api("/api/categories")) || [];
  $("#quick").replaceChildren(...state.categories.filter(c => c.builtin).map(c =>
    el("button", { class: "chip" + (c.name === categoryName() ? " on" : ""), onclick: () => {
      if (c.name !== categoryName()) setCategory(c.name);
      saveDraft();
    } }, c.name)));
  $("#category-list").replaceChildren(...state.categories.map(c => el("option", { value: c.name })));
}

function categoryConfig() { return state.categories.find(c => c.name === categoryName()); }

function setCategory(name, keepPrompts = false) {
  $("#category").value = name;
  const config = categoryConfig();
  $("#category-note").textContent = config ? `默认缺陷最长边 ${config.min_size}～${config.max_size} px，可在生成方案里改`
    : (/^[A-Za-z0-9_-]{1,32}$/.test(name) ? "提交时将创建新类别，默认最长边 8～320 px" : "请输入 1～32 个字母、数字、下划线或短横线，区分大小写");
  if (!keepPrompts) {
    $("#size-low").value = config ? config.min_size : 8;
    $("#size-high").value = config ? config.max_size : 320;
    $("#a-prompt").value = config ? config.a_prompt : "";
    $("#b-prompts").value = config ? config.b_prompt : "";
    $("#scene").value = config ? config.scene : "";
  }
  for (const button of $("#quick").children) {
    button.classList.toggle("on", button.textContent === name);
    button.setAttribute("aria-pressed", String(button.textContent === name));
  }
  loadLibraries();
  checkPrompts();
}

function libraryHint() {
  $("#library-hint").textContent = method() === "A" ? "至少选一个" : "可选，用参考缺陷补全尺寸、方向和位置";
}

// The chosen libraries this category offers: a library ticked under another category is not used.
function chosenLibraryIds() {
  return [...state.chosenLibraries].filter(id => state.libraries.some(l => l.id === id));
}

let librariesRound = 0;
async function loadLibraries() {
  const round = ++librariesRound;
  const name = categoryName();
  $("#add-library").href = `/libraries?category=${encodeURIComponent(name)}#upload`;
  state.libraries = [];
  state.loadingLibraries = !!name;
  $("#libraries").textContent = name ? "正在查找底库…" : "请先选择类别";
  updatePlan();
  if (!name) return;
  const libraries = await attempt(() => api("/api/libraries?category=" + encodeURIComponent(name)));
  if (round !== librariesRound) return;
  state.loadingLibraries = false;
  state.libraries = (libraries || []).filter(lib => lib.status === "ready");
  updatePlan();
  libraryHint();
  checkPrompts();   // "取自参考缺陷" follows the libraries of this category
  if (!state.libraries.length) {
    $("#libraries").replaceChildren(el("span", { class: "muted" }, libraries ?
      `没有含 ${name} 缺陷的可用底库` : "底库加载失败，请刷新底库重试")); return;
  }
  $("#libraries").replaceChildren(...state.libraries.map(lib => {
    const box = el("input", { type: "checkbox", checked: state.chosenLibraries.has(lib.id) });
    box.addEventListener("change", () => {
      box.checked ? state.chosenLibraries.add(lib.id) : state.chosenLibraries.delete(lib.id);
      updatePlan();
      checkPrompts();   // "取自参考缺陷" or "默认"
    });
    return el("span", { class: "library-choice" },
      el("label", { class: "check" }, box, lib.name, el("small", {}, `${lib.category_count} 个`)),
      el("button", { class: "text-button", "aria-label": "浏览 " + lib.name, onclick: () => browseLibrary(lib, box) }, "浏览"));
  }));
}
$("#reload-library").addEventListener("click", loadLibraries);

function browseLibrary(lib, box, name = categoryName()) {
  const count = el("span", { class: "muted small", role: "status" });
  const grid = el("div", { class: "grid" });
  const more = el("button", {}, "加载更多");
  const empty = el("p", { class: "empty" }, "没有符合条件的缺陷");
  const dialog = previewDialog(el("div", { class: "gallery-dialog" },
    el("div", { class: "row" }, el("h2", {}, lib.name + " · " + name),
      el("button", { onclick: () => dialog.close() }, icon("arrow-left"), "返回任务"),
      box.checked ? null : el("button", { class: "primary", onclick: () => {
        box.click();
        dialog.close();
      } }, "选用并返回")),
    el("div", { class: "row" }, count),
    el("div", { class: "gallery-list" }, grid, empty, el("div", { class: "dialog-actions" }, more))));
  defectGallery(lib.id, grid, count, more, empty)(name, state.categories.find(c => c.name === name));
}

// ---------------------------------------------------------------- backgrounds

let backgroundsRound = 0;   // an upload and a delete can refresh at once: the latest request wins
async function loadBackgrounds() {
  const round = ++backgroundsRound;
  const backgrounds = await attempt(() => api("/api/backgrounds")) || [];
  if (round !== backgroundsRound) return;
  state.backgrounds = backgrounds;
  renderBackgrounds();
}

function renderBackgrounds() {
  const good = state.backgrounds.filter(b => !b.error).length, bad = state.backgrounds.length - good;
  updatePlan();
  $("#bg-tools").hidden = !state.backgrounds.length;
  $("#clear-bad").hidden = !bad;
  $("#bg-count").textContent = `可用 ${good} 张` + (bad ? `，不合规 ${bad} 张（不会进入任务）` : "");
  $("#backgrounds").replaceChildren(...state.backgrounds.map(b => el("div", { class: "tile" + (b.error ? " bad" : ""), title: b.error || b.name },
    b.error ? el("div", { style: "aspect-ratio:1;padding:8px;font-size:12px;color:var(--bad)" }, b.error)
      : el("button", { class: "bg-preview", "aria-label": "查看底图 " + b.name, onclick: () => previewBackground(b) },
        el("img", { src: `/files/backgrounds/${b.id}`, alt: b.name, loading: "lazy" })),
    el("div", { class: "caption" }, b.name), el("div", { class: "caption muted" }, b.width ? `${b.width}×${b.height}` : ""),
    el("button", { class: "remove", "aria-label": "移除 " + b.name, title: "移除", onclick: async event => {
      event.stopPropagation();
      await attempt(() => api(`/api/backgrounds/${b.id}`, { method: "DELETE" })); loadBackgrounds(); } }, icon("x")))));
}

function previewBackground(b) {
  const pane = Viewer.pane(`/files/backgrounds/${b.id}?original=true`, "底图", [], b.width, b.height);
  const dialog = previewDialog(el("div", { class: "gallery-dialog" },
    el("div", { class: "row" }, el("h2", {}, b.name), el("span", { class: "muted small" }, `${b.width}×${b.height}`),
      el("button", { onclick: () => viewer.fit() }, "整张"),
      el("button", { class: "primary", onclick: () => dialog.close() }, icon("arrow-left"), "返回任务")),
    el("div", { class: "viewer" }, pane)));
  const viewer = new Viewer([pane], b.width, b.height);
  requestAnimationFrame(() => viewer.fit());
}

function upload(files) {
  if (!files.length) return;
  state.uploading++;
  updatePlan();
  const form = new FormData();
  for (const file of files) form.append("files", file, file.name);
  const request = new XMLHttpRequest();
  request.open("POST", "/api/backgrounds");
  request.upload.onprogress = event => { if (event.lengthComputable) $("#upload-state").textContent = `上传中 ${Math.round(100 * event.loaded / event.total)}%`; };
  // The server checks the images before it answers: say so once the bytes are sent.
  request.upload.onload = () => { $("#upload-state").textContent = "上传完成，正在检查…"; };
  request.onloadend = async () => {
    if (request.status !== 200) toast(request.status ? requestError(request) : "上传失败，请重试", true);
    await loadBackgrounds();
    state.uploading--;
    if (!state.uploading) $("#upload-state").textContent = "";
    updatePlan();
  };
  $("#upload-state").textContent = "正在上传…";
  request.send(form);
}

function showBackgroundSource() {
  const server = $("#bg-source").value === "server";
  document.querySelectorAll(".bg-local").forEach(n => n.classList.toggle("hidden", server));
  document.querySelectorAll(".bg-server").forEach(n => n.classList.toggle("hidden", !server));
  $("#bg-error").classList.add("hidden");
}
$("#bg-source").addEventListener("change", showBackgroundSource);
$("#bg-read").addEventListener("click", async () => {
  const path = $("#bg-path").value.trim();
  if (!path) { $("#bg-path").focus(); return toast("请填写服务器上的目录", true); }
  $("#bg-error").classList.add("hidden");
  $("#bg-read").disabled = true;
  state.uploading++;
  updatePlan();
  const form = new FormData();
  form.append("source", path);
  try {
    const response = await fetch("/api/backgrounds", { method: "POST", body: form });
    if (!response.ok) {
      const message = (await response.json().catch(() => ({}))).error || `读取失败（${response.status}）`;
      // Long messages (such as how to grant read access) stay on the page so the commands can be copied.
      $("#bg-error").textContent = message;
      $("#bg-error").classList.remove("hidden");
      toast(message.split("\n")[0], true);
    } else {
      toast(`已读取 ${(await response.json()).length} 张`);
    }
  } catch (error) {
    toast("读取失败，请重试", true);
  } finally {
    $("#bg-read").disabled = false;
    await loadBackgrounds();
    state.uploading--;
    updatePlan();
  }
});

const drop = $("#drop");
$("#choose-files").addEventListener("click", () => $("#files").click());
drop.addEventListener("dragover", event => { event.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", event => { event.preventDefault(); drop.classList.remove("over"); upload(event.dataTransfer.files); });
$("#files").addEventListener("change", event => { upload(event.target.files); event.target.value = ""; });
$("#clear-bad").addEventListener("click", async () => {
  for (const b of state.backgrounds.filter(b => b.error)) await attempt(() => api(`/api/backgrounds/${b.id}`, { method: "DELETE" }));
  loadBackgrounds();
});
$("#clear-all").addEventListener("click", async () => {
  if (!confirm("删除全部已上传的底图？")) return;
  await attempt(() => api("/api/backgrounds", { method: "DELETE" })); loadBackgrounds();
});

// ---------------------------------------------------------------- prompt checks (F-B-1, F-B-2, F-B-3, F-B-8)

function ranges() {
  const result = {};
  for (const key of ["length", "width", "angle"]) {
    const low = $(`#${key}-low`).value, high = $(`#${key}-high`).value;
    if (low !== "" || high !== "") result[key] = [Number(low === "" ? high : low), Number(high === "" ? low : high)];
  }
  return result;
}

function tokenCount(line, report, withScene) {
  if (line.tokens === null || line.tokens === undefined) return null;
  const over = line.tokens > report.limit;
  return el("span", { class: over ? "bad" : "" },
    `（${withScene ? "含场景描述 " : ""}${line.tokens}/${report.limit} token${over ? "，超出的部分会被截断" : ""}）`);
}

// One request for every line; an answer overtaken by a later edit is dropped.
let promptTimer = null, promptRound = 0;
const promptCache = new WeakMap();
function checkPrompts() {
  clearTimeout(promptTimer);
  const round = ++promptRound;
  promptTimer = setTimeout(async () => {
    const b = method() === "B";
    if (b && isMixed()) {
      const nodes = document.querySelectorAll("#mix-panel .mix-check");
      await Promise.all(mix.rows.map(async (row, i) => {
        const body = { method: "B", ...bPromptSettings(row) };
        const key = JSON.stringify(body);
        const cached = promptCache.get(row);
        const report = cached?.key === key ? cached.report : await attempt(() => api("/api/prompts/check", { body }));
        if (!report || round !== promptRound || !nodes[i]?.isConnected) return;
        promptCache.set(row, { key, report });
        showPromptReport(nodes[i], body, report, row.library_ids.length);
        if (report.lines.some(line => line.generic)) {
          nodes[i].append(el("div", { class: "mix-warning" }, "这是通用描述，请补充 " + row.category + " 的外观特征。"));
        }
      }));
      return;
    }
    const body = b ? { method: "B", prompts: $("#b-prompts").value.split("\n"), scene: $("#scene").value, ranges: ranges() }
      : { method: "A", prompts: isMixed() ? mix.rows.map(r => r.prompt) : [$("#a-prompt").value] };
    const report = await attempt(() => api("/api/prompts/check", { body }));
    if (!report || round !== promptRound || b !== (method() === "B")) return;
    if (isMixed()) {
      document.querySelectorAll(".mix-check").forEach((node, i) => {
        const line = report.lines.find(l => l.prompt === mix.rows[i].prompt.trim());
        node.replaceChildren();
        if (line?.error) node.append(el("span", { class: "bad-text" }, line.error));
        else if (line) node.append(tokenCount(line, report, false) || "");
      });
      return;
    }
    showPromptReport(b ? $("#geometry") : $("#a-check"), body, report, chosenLibraryIds().length);
  }, 300);
}

function showPromptReport(target, body, report, hasReferences) {
  const b = body.method === "B";
  const missing = hasReferences ? "取自参考缺陷" : "默认";
  const r = body.ranges || {};
  const out = report.lines.map(line => {
    if (line.error) return el("div", { class: "geometry" }, el("span", { class: "bad" }, `“${line.prompt}”：${line.error}`));
    const node = el("div", { class: "geometry" });
    if (b) {
      const g = line.geometry;
      const show = (key, unit) => r[key] ? `范围 ${r[key][0]}～${r[key][1]}${unit}`
        : (g[key] !== null ? `${Math.round(g[key] * 10) / 10}${unit}` : missing);
      const shape = g.aspect === null ? missing : (g.aspect >= 1 ? "圆形" : "细长");
      node.append(`“${line.prompt}”：长度 ${show("length", " px")}，宽度 ${show("width", " px")}，角度 ${show("angle", "°")}，形状 ${shape}`);
    } else node.append("边缘融合提示词");
    const count = tokenCount(line, report, b && body.scene.trim() !== "");
    if (count) node.append(count);
    if (b && line.clash.length) node.append(el("div", { class: "bad" },
      `提示词里已经指定了${line.clash.map(key => ({ length: "长度", width: "宽度", angle: "角度" })[key]).join("、")}` +
      "（数值，或 tiny、horizontal 这类会读成数值的词），又设置了范围：二选一"));
    if (b && line.size_words.length) node.append(el("div", { class: "warn" },
      `提示词里有描述尺寸的词 ${line.size_words.join("、")}，可能和设置的范围矛盾：FLUX 会按词画，不按范围画`));
    return node;
  });
  if (!b && out.length && !report.lines[0].error && report.lines[0].tokens === null) out.length = 0;
  const extra = [];
  if (report.range_error) extra.push(el("div", { class: "geometry" }, el("span", { class: "bad" }, `取值范围：${report.range_error}`)));
  if (report.scene_error) extra.push(el("div", { class: "geometry" }, el("span", { class: "bad" }, `场景描述：${report.scene_error}`)));
  if (b && !report.counted && report.lines.length) extra.push(el("div", { class: "geometry" }, "这台服务器读不到模型的分词器，不显示 token 数"));
  target.replaceChildren(...out, ...extra);
}
for (const id of ["b-prompts", "a-prompt", "scene"]) $("#" + id).addEventListener("input", checkPrompts);
for (const key of ["length", "width", "angle"]) for (const end of ["low", "high"]) $(`#${key}-${end}`).addEventListener("input", checkPrompts);

function showMethod() {
  const b = method() === "B";
  $("#mix-selector").hidden = !mix.enabled[method()];
  $("#mix-panel").hidden = !isMixed();
  $("#single-controls").hidden = $("#size-control").hidden = $("#single-prompt").hidden = isMixed();
  $("#mix-hint").textContent = !isMixed() ? "" : fixedMix() ? "每张按指定数量生成，合计最多 5 个" :
    "按权重独立抽取，单图可重复或只有一类。总数在生成参数中设置。";
  renderMix();
  $("#params-a").classList.toggle("hidden", b);
  $("#params-b").classList.toggle("hidden", !b || isMixed());
  $("#single-scene").hidden = isMixed();
  for (const node of document.querySelectorAll(".b-only")) node.classList.toggle("hidden", !b);
  $("#size-label").textContent = b ? "缺陷最长边 px（选了参考底库时，只参考这个范围内的缺陷）"
    : "缺陷最长边 px（只从底库挑这个范围内的缺陷）";
  libraryHint(); checkPrompts(); updatePlan();
}
for (const radio of document.querySelectorAll("input[name=method]")) radio.addEventListener("change", () => {
  $("#mix-mode").value = mix.forms[method()].mode;
  showMethod();
  saveDraft();
});
$("#mix-mode").addEventListener("change", () => {
  mix.forms[method()].mode = $("#mix-mode").value;
  if (isMixed() && !mix.rows.length && (mixLibraries(categoryName()).length ||
    (method() === "B" && /^[A-Za-z0-9_-]{1,32}$/.test(categoryName())))) addMixRow(categoryName(), true);
  showMethod();
  saveDraft();
});
$("#mix-reload").addEventListener("click", async () => {
  await loadCategories();
  await Promise.all([loadMixLibraries(), loadLibraries()]);
});
$("#category").addEventListener("change", () => setCategory(categoryName()));

// ---------------------------------------------------------------- confirm and submit (F-JOB-1, F-JOB-10)

function form() {
  const value = id => $("#" + id).value;
  const body = {
    name: value("name").trim(), method: method(),
    upload_ids: state.backgrounds.filter(b => !b.error).map(b => b.id), repeats: value("repeats"),
    per_image: fixedMix() ? mixTotal("count") : isRandom() ? selectedCounts() : Number(value("per_image")),
    steps: value("steps") || null, submitter: value("submitter"),
  };
  if (isMixed()) body.mix = mixPayload();
  else Object.assign(body, { category: categoryName(), library_ids: chosenLibraryIds(), size: [value("size-low"), value("size-high")] });
  if (body.method === "A") {
    if (!isMixed()) body.prompts = [value("a-prompt")];
    Object.assign(body, { scale: [value("scale-low"), value("scale-high")], rotation: value("rotation") });
  } else {
    if (!isMixed()) Object.assign(body, { prompts: value("b-prompts"), ranges: ranges(), scene: value("scene") });
    Object.assign(body, { guidance: value("guidance"),
      resolution: value("resolution"), max_attempts: value("max_attempts") });
  }
  return body;
}

$("#confirm").addEventListener("click", async () => {
  const body = form();
  function missing(selector, message) {
    $(selector).focus();
    $(selector).scrollIntoView({ block: "center" });
    toast(message, true);
  }
  if (isMixed()) {
    if (mixError()) return missing("#mix-options", mixError());
  } else {
    if (!/^[A-Za-z0-9_-]{1,32}$/.test(body.category)) return missing("#category", "请填写有效的缺陷类别");
    if (body.method === "A" && !body.library_ids.length) return missing("#libraries", "贴图融合至少需要一个参考底库");
  }
  if (!body.upload_ids.length) return missing($("#bg-source").value === "server" ? "#bg-path" : "#choose-files", "请上传至少一张合规底图");
  if (isRandom() && body.per_image.length < 2) return missing("#count-options input", "请至少选择两项，或改用固定数量");
  if (!fixedMix() && !isRandom() && !$("#per_image").reportValidity()) return;
  state.checking = true;
  updatePlan();
  const shown = await attempt(() => api("/api/jobs/preview", { body }));
  state.checking = false;
  updatePlan();
  if (!shown) return;
  body.name = shown.name;
  if (shown.preview_seed) body.preview_seed = shown.preview_seed;
  const rows = [
    ["任务名称", shown.name], ["提交人", body.submitter.trim() || "未填写"],
    ["类别", shown.category], ["方案", shown.method === "A" ? "A：参考缺陷贴图" : "B：提示词生成"],
    ["底图", `${shown.images} 张`], ["预计生成", `${shown.total} 张`], ["单图缺陷数", defectCountLabel(shown.per_image)],
    ["预计 GPU 时间", duration(shown.estimate_s)],
  ];
  if (shown.mix) {
    rows.push(["混合方式", shown.mix.mode === "fixed" ? "固定组合" : "按权重随机"]);
    for (const spec of shown.mix.classes) {
      const usage = shown.reuse?.by_class[spec.category];
      const libs = spec.library_ids.map(id => shown.libraries.find(l => l.id === id).name).join("、");
      const amount = spec.count ? `每张 ${spec.count} 个` : `权重 ${spec.weight}`;
      if (shown.method === "B") {
        const refs = shown.references[spec.category];
        rows.push([spec.category, el("div", {}, el("strong", {}, `${amount} · 计划 ${shown.class_counts[spec.category]} 个`),
          el("div", {}, spec.prompts.join(" / ")),
          el("div", { class: "small muted" }, rangeSummary(spec.ranges)),
          el("div", { class: "small muted" }, libs ? `${libs} · 参考最长边 ${spec.size.join("～")} px · 可用 ${refs} 个` : "纯提示词"),
          el("details", { class: "small muted" }, el("summary", {}, "场景描述"), spec.scene || "不加"))]);
        continue;
      }
      rows.push([spec.category, el("div", {}, el("strong", {}, `${amount} · 计划 ${usage.needed} 个`),
        el("div", {}, `${libs} · ${spec.size.join("～")} px · 可用 ${usage.candidates} 个` +
          (usage.reuses ? ` · 复用 ${usage.reuses} 次` : "")),
        el("details", { class: "small muted" }, el("summary", {}, "边缘融合提示词"), spec.prompt))]);
    }
  } else {
    rows.push(["底库", shown.libraries.length ? shown.libraries.map(l => `${l.name}（${l.count} 个）`).join("，") : "不用底库"],
      ["提示词", shown.prompts.join(" / ")]);
  }
  if (shown.count_distribution) rows.push(["本次计划", Object.entries(shown.count_distribution)
    .map(([n, images]) => `${n} 个 × ${images} 张`).join(" · ")]);
  if (shown.scene !== null && shown.scene !== undefined) rows.push(["场景描述", shown.scene || "不加"]);
  if (shown.reuse) rows.push(["参考缺陷", `候选 ${shown.reuse.candidates} 个，需要 ${shown.reuse.needed} 个` +
    (shown.reuse.reuses ? `，将复用 ${shown.reuse.reuses} 次（换位置）` : "")]);
  const content = el("div", {}, el("h2", {}, "确认任务"), el("div", { class: "kv" }, rows.flatMap(([k, v]) => [el("span", {}, k), el("span", {}, v)])),
    shown.warnings.map(w => el("div", { class: "notice" }, w)),
    shown.method === "B" ? el("div", { class: "notice info" }, "方案 B 每个缺陷约 14～19 秒，比方案 A 慢 6～8 倍；只有复核后标为保留的结果才会被导出。") : null,
    shown.service_running ? null : el("div", { class: "notice" }, "模型服务未启动，任务会先排队，请联系管理员。"));
  const submit = el("button", { class: "primary" }, "提交任务");
  const dialog = modal(el("div", {}, content, el("div", { class: "dialog-actions" },
    el("button", { onclick: () => dialog.close() }, "返回修改"), submit)));
  submit.addEventListener("click", async () => {
    if (shown.long && !confirm(`预计 ${duration(shown.estimate_s)}，期间后面的任务都要排队。确定提交？`)) return;
    submit.disabled = true;
    submit.textContent = "正在提交…";
    const result = await attempt(() => api("/api/jobs", { body }));
    if (result) {
      clearDraft();
      try { localStorage.setItem("submitter", body.submitter); } catch { /* Optional browser preference. */ }
      location.replace(`/jobs/${result.id}`);
    } else {
      submit.disabled = false;
      submit.textContent = "提交任务";
    }
  });
});

// ---------------------------------------------------------------- start

(async () => {
  try { $("#submitter").value = localStorage.getItem("submitter") || ""; } catch { /* Storage is optional. */ }
  const initialLibrary = Number(param("library"));
  if (initialLibrary) state.chosenLibraries.add(initialLibrary);
  const [me] = await Promise.all([capabilities, loadCategories()]);
  mix.enabled = { A: !!me?.mixed_a, B: !!me?.mixed_b };
  await loadMixLibraries();
  const restored = restoreDraft();
  const copy = !restored && param("copy");
  if (copy) {
    const job = await attempt(() => api(`/api/jobs/${copy}/copy`));
    if (job?.mix != null && (!mix.enabled[job.method] || !["fixed", "weighted"].includes(job.mix.mode)
        || !Array.isArray(job.mix.classes) || job.mix.classes.length < 2
        || !restoreMix(job.mix.classes, job.mix.mode, job.method))) {
      toast("无法恢复原任务的混合配置，请重新选择类别和参数。", true);
    } else if (job) {
      document.querySelector(`input[name=method][value=${job.method}]`).checked = true;
      job.library_ids.forEach(id => state.chosenLibraries.add(id));
      if (job.mix) {
        $("#mix-mode").value = job.mix.mode;
        setCategory(mix.rows[0].category);
      } else setCategory(job.category, true);
      $("#repeats").value = job.repeats;
      if (Array.isArray(job.per_image)) {
        $("#count-mode").value = "random";
        setCounts(job.per_image);
      } else $("#per_image").value = job.per_image;
      if (job.steps) $("#steps").value = job.steps;
      if (Array.isArray(job.size)) { $("#size-low").value = job.size[0]; $("#size-high").value = job.size[1]; }
      if (job.method === "A") {
        $("#a-prompt").value = job.prompts[0]; $("#scale-low").value = job.scale[0]; $("#scale-high").value = job.scale[1];
        $("#rotation").value = job.rotation;
      } else {
        if (!job.mix) {
          $("#b-prompts").value = job.prompts.join("\n"); $("#scene").value = job.scene;
          for (const [key, bounds] of Object.entries(job.ranges || {})) if (bounds) { $(`#${key}-low`).value = bounds[0]; $(`#${key}-high`).value = bounds[1]; }
        }
        $("#guidance").value = job.guidance; $("#resolution").value = job.resolution; $("#max_attempts").value = job.max_attempts;
      }
      $("#name").value = job.name.slice(0, 59).replace(/[\uD800-\uDBFF]$/, "") + " · 副本";
      $("#copy-info").hidden = false;
      $("#copy-info").textContent = `已复制“${job.name}”的参数。原任务的底图未复制，请确认本次使用的底图。`;
    }
  }
  if (!restored && !categoryName()) {
    setCategory(param("category") || "Dirty");
  }
  showMethod();
  showBackgroundSource();
  await loadBackgrounds();
  state.ready = true;
  updatePlan();
})();
