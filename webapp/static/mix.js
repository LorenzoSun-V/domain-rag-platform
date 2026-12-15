// Switching methods never sends a blending prompt to the text-to-defect generator.
const mix = {
  enabled: { A: false, B: false }, libraries: [], loading: false,
  forms: { A: { rows: [], mode: "single" }, B: { rows: [], mode: "single" } },
  get rows() { return this.forms[method()].rows; },
};
const isMixed = () => mix.enabled[method()] && $("#mix-mode").value !== "single";
const fixedMix = () => isMixed() && $("#mix-mode").value === "fixed";
const mixTotal = key => mix.rows.reduce((n, row) => n + Number(row[key]), 0);
const mixLibraries = name => mix.libraries.filter(lib => lib.counts[name] > 0);

async function loadMixLibraries() {
  if (mix.loading || !(mix.enabled.A || mix.enabled.B)) return;
  mix.loading = $("#mix-reload").disabled = true;
  updatePlan();
  const libraries = await attempt(() => api("/api/libraries?mix=true"));
  mix.loading = $("#mix-reload").disabled = false;
  if (libraries) mix.libraries = libraries;
  renderMix();
  updatePlan();
}

function addMixRow(name, fromSingle = false) {
  const config = state.categories.find(c => c.name === name);
  const libs = mixLibraries(name);
  const b = method() === "B";
  const selected = b && !fromSingle ? [] : libs.filter(l => state.chosenLibraries.has(l.id)).map(l => l.id);
  if (!b && !selected.length && libs.length === 1) selected.push(libs[0].id);
  const row = {
    category: name, count: 1, weight: 1, library_ids: selected,
    size: fromSingle ? [$("#size-low").value, $("#size-high").value] : [config?.min_size ?? 8, config?.max_size ?? 320],
  };
  if (b) {
    row.prompts = fromSingle ? $("#b-prompts").value : config?.b_prompt ?? "";
    row.scene = fromSingle ? $("#scene").value : config?.scene ?? $("#scene").value;
    row.ranges = fromSingle ? ranges() : {};
  } else row.prompt = fromSingle ? $("#a-prompt").value : config?.a_prompt ?? "";
  mix.rows.push(row);
}

function restoreMix(rows, mode, kind = method()) {
  if (!Array.isArray(rows) || !rows.every(r => typeof r?.category === "string" && Array.isArray(r.library_ids)
    && Array.isArray(r.size) && r.size.length === 2 && (kind === "A" ? typeof r.prompt === "string"
      : (typeof r.prompts === "string" || Array.isArray(r.prompts)) && typeof r.scene === "string"))) return false;
  mix.forms[kind] = { mode: ["fixed", "weighted"].includes(mode) ? mode : "single",
    rows: rows.map(r => {
      const row = { count: 1, weight: 1, ...r };
      if (Array.isArray(row.prompts)) row.prompts = row.prompts.join("\n");
      if (kind === "B") row.ranges = Object.fromEntries(Object.entries(row.ranges || {})
        .filter(([key, pair]) => ["length", "width", "angle"].includes(key) && Array.isArray(pair)
          && pair.length === 2 && pair.some(value => value !== "")));
      return row;
    }) };
  return true;
}

function bPromptSettings(row) {
  const bounds = {};
  for (const [key, [low, high]] of Object.entries(row.ranges || {})) {
    if (low !== "" || high !== "") bounds[key] = [Number(low === "" ? high : low), Number(high === "" ? low : high)];
  }
  return { prompts: row.prompts.split("\n").map(p => p.trim()).filter(Boolean), scene: row.scene.trim(), ranges: bounds };
}

function mixPayload() {
  const key = fixedMix() ? "count" : "weight";
  return { mode: $("#mix-mode").value, classes: mix.rows.map(row => ({
    category: row.category, library_ids: [...row.library_ids],
    size: row.library_ids.length || validSize(row) ? row.size.map(Number) : null,
    ...(method() === "B" ? bPromptSettings(row) : { prompt: row.prompt.trim() }), [key]: Number(row[key]),
  })) };
}

function validSize(row) {
  const [low, high] = row.size.map(Number);
  return Number.isInteger(low) && Number.isInteger(high) && low >= 1 && high <= 8000 && low <= high;
}

function mixError() {
  if (mix.rows.length < 2) return "请至少选择两个类别";
  for (const row of mix.rows) {
    if (method() === "A" && !row.library_ids.length) return `请为 ${row.category} 选择参考底库`;
    if (method() === "B" && !row.prompts.trim()) return `请填写 ${row.category} 的英文缺陷提示词`;
    if (!row.library_ids.every(id => mixLibraries(row.category).some(l => l.id === id)))
      return `${row.category} 的原底库已不可用，请重新选择`;
    if (fixedMix() && (!Number.isInteger(Number(row.count)) || Number(row.count) < 1))
      return `${row.category} 的数量必须是正整数`;
    if (!fixedMix() && !(Number(row.weight) > 0)) return `${row.category} 的权重必须大于 0`;
    if (row.library_ids.length && !validSize(row))
      return `${row.category} 的最长边须在 1～8000 px 内，下限不能大于上限`;
  }
  if (fixedMix() && mixTotal("count") > 5) return "每张图合计不能超过 5 个缺陷";
  return "";
}

function updateMixTotals() {
  const error = mixError();
  const total = mixTotal(fixedMix() ? "count" : "weight");
  const node = $("#mix-totals");
  node.classList.toggle("bad-text", !!error);
  node.textContent = error || (fixedMix() ? `每张图共 ${total} 个缺陷` :
    mix.rows.map(r => `${r.category} 约 ${+(r.weight / total * 100).toFixed(1)}%`).join("  ·  "));
}

function toggleMixRow(name) {
  const index = mix.rows.findIndex(r => r.category === name);
  if (index === -1) addMixRow(name);
  else mix.rows.splice(index, 1);
  renderMix();
  updatePlan();
  saveDraft();
}

function addCustomClass() {
  const input = $("#mix-name"), name = input.value.trim();
  if (!/^[A-Za-z0-9_-]{1,32}$/.test(name)) {
    input.focus();
    return toast("类别名限 1～32 个字母、数字、下划线或短横线", true);
  }
  if (mix.rows.some(row => row.category === name)) return toast("已经选中该类别", true);
  input.value = "";
  toggleMixRow(name);
  $("#mix-rows .mix-card:last-child .mix-description").focus();
}
$("#mix-add").addEventListener("click", addCustomClass);
$("#mix-name").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); addCustomClass(); }
});

function bControls(row, choices, size) {
  const name = row.category;
  const fields = Object.entries({ length: "长度 px", width: "宽度 px", angle: "角度 °" }).map(([key, label]) => {
    const input = index => el("input", { type: "number", step: "any", value: row.ranges?.[key]?.[index] ?? "",
      placeholder: index ? "上限" : "下限", "aria-label": `${name} ${label} ${index ? "上限" : "下限"}`,
      oninput: event => {
        row.ranges[key] ??= ["", ""];
        row.ranges[key][index] = event.target.value;
        if (row.ranges[key].every(value => value === "")) delete row.ranges[key];
        checkPrompts();
      } });
    return el("div", {}, label, el("div", { class: "row" }, input(0), "～", input(1)));
  });
  // Show copied ranges initially, then respect the user's choice across renders.
  row.expanded ??= Object.keys(row.ranges).length > 0;
  const settings = el("details", { open: row.expanded, ontoggle: event => {
    if (!event.target.isConnected || row.expanded === event.target.open) return;
    row.expanded = event.target.open;
    saveDraft();
  } },
    el("summary", {}, "长度、宽度、角度与场景描述"),
    el("p", {}, "每个缺陷独立取值，填一端表示固定值。已设置范围的属性请从提示词中移除。"),
    el("div", { class: "mix-ranges" }, fields),
    el("label", { class: "field" }, el("span", {}, "场景描述（英文，清空后不追加）"),
      el("textarea", { "aria-label": name + " 场景描述", oninput: e => {
        row.scene = e.target.value; checkPrompts();
      } }, row.scene)));
  return el("div", { class: "mix-b" },
    el("label", { class: "field" }, el("span", {}, "缺陷提示词（英文，每行一条，在本类内轮换）"),
      el("textarea", { class: "mix-description", "aria-label": name + " 缺陷提示词", rows: 2,
        placeholder: "描述形状、颜色和纹理，例如 a thin dark curved fiber",
        oninput: e => { row.prompts = e.target.value; checkPrompts(); } }, row.prompts)),
    el("div", { class: "mix-check small" }), settings,
    choices.length ? el("details", { class: "mix-ref", open: !!row.library_ids.length },
      el("summary", {}, "参考底库（可选）"),
      el("div", { class: "row" }, choices), size,
      el("p", {}, "最长边只筛选参考缺陷。未指定的尺寸、方向和位置可以从参考缺陷补全。")) : null);
}

function renderMix() {
  if (!isMixed()) return;
  const fixed = fixedMix(), b = method() === "B";
  $("#mix-custom").hidden = !b;
  $("#mix-guide").textContent = b
    ? "各类分别生成和分割。如果任一缺陷放不下或重试后仍未画出，整张图会标为失败。成功图需复核后导出。"
    : "每类至少选择一个底库。底库数量为筛选前总数，确认时可查看可用数量。放不下完整组合的图会标为失败。";
  const available = new Set(mix.libraries.flatMap(l => Object.keys(l.counts).filter(name => l.counts[name] > 0)));
  if (b) {
    state.categories.forEach(c => available.add(c.name));
    mix.rows.forEach(r => available.add(r.category));
  }
  const options = Array.from(available).sort().map(name => {
    const active = mix.rows.some(row => row.category === name);
    return el("button", { class: "chip" + (active ? " on" : ""), "aria-pressed": String(active),
      onclick: () => toggleMixRow(name) }, name);
  });
  $("#mix-options").replaceChildren(...options);
  if (!b && options.length < 2) $("#mix-options").append(el("small", {}, mix.loading ? "正在加载…" : "请先在底库中添加至少两类缺陷"));
  $("#mix-rows").replaceChildren(...mix.rows.map((row, i) => {
    const name = row.category, key = fixed ? "count" : "weight";
    const amount = fixed ? "每张数量" : "抽取权重";
    const numeric = (label, value, change, attrs = {}) => el("input", {
      type: "number", value, required: true, "aria-label": name + " " + label, min: 1, step: 1, ...attrs,
      oninput: e => change(e.target.value),
    });
    const libs = mixLibraries(name);
    const choices = libs.map(lib => {
      const box = el("input", { type: "checkbox", checked: row.library_ids.includes(lib.id), oninput: () => {
        row.library_ids = row.library_ids.filter(id => id !== lib.id);
        if (box.checked) row.library_ids.push(lib.id);
        if (b) {
          hint.textContent = referenceText();
          size.hidden = !row.library_ids.length;
          checkPrompts();
        }
      } });
      return el("span", { class: "library-choice" },
        el("label", { class: "check" }, box, lib.name, el("small", {}, `${lib.counts[name]} 个`)),
        el("button", { class: "text-button", "aria-label": `浏览 ${lib.name} 的 ${name}`,
          onclick: () => browseLibrary(lib, box, name) }, "浏览"));
    });
    if (row.library_ids.some(id => !libs.some(l => l.id === id))) {
      choices.push(el("button", { class: "text-button danger", onclick: () => {
        row.library_ids = row.library_ids.filter(id => libs.some(l => l.id === id));
        renderMix(); updatePlan(); saveDraft();
      } }, "移除失效底库"));
    }
    const referenceText = () => row.library_ids.length ? `已选 ${row.library_ids.length} 个参考底库` : "纯提示词";
    const hint = el("small", { class: "mix-source" }, referenceText());
    const size = el("div", { class: "mix-size", hidden: b && !row.library_ids.length }, b ? "参考缺陷最长边（px）" : "缺陷最长边（px）",
      el("div", { class: "row" }, numeric("最长边下限", row.size[0], v => row.size[0] = v, { max: 8000 }),
        "～", numeric("最长边上限", row.size[1], v => row.size[1] = v, { max: 8000 })));
    return el("section", { class: "mix-card", "aria-label": name },
      el("div", { class: "mix-fields" },
        el("strong", {}, classSwatch(i), name),
        el("label", { class: "field" }, el("span", {}, amount),
          numeric(amount, row[key], v => row[key] = v, fixed ? { max: 5 } : { min: 0, step: "any" })),
        b ? hint : size,
        el("button", { class: "icon-button", "aria-label": "移除 " + name, title: "移除类别",
          onclick: () => toggleMixRow(name) }, icon("x"))),
      b ? bControls(row, choices, size) : el("div", { class: "row" }, ...choices),
      b ? null : el("details", {}, el("summary", {}, "边缘融合提示词"), el("textarea", {
        "aria-label": name + " 边缘融合提示词（英文）", placeholder: "留空使用类别默认提示词",
        oninput: e => { row.prompt = e.target.value; checkPrompts(); },
      }, row.prompt), el("div", { class: "mix-check small" })));
  }));
  checkPrompts();
}
