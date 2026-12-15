// Task page: progress (F-JOB-5), results and review (5.7), export (5.8).
const jobId = Number(location.pathname.split("/").pop());
header("/");
let job = null, items = [], filter = "all", lastSignature = "";
const picked = new Set();   // seqs ticked for a batch review (F-RES-5)
let batchReason = "";       // the batch bar is rebuilt when a new item arrives: keep the chosen reason
let reasonChoices = 0;      // how many times a batch reason was chosen: one chosen after a submit is the next batch's
let itemsRound = 0;         // the latest request for the item list wins
let jobRound = 0;           // ... and for the task itself: a stale "failed" would stop the polling

const REASONS = ["轮廓不贴合缺陷", "缺陷不符合描述", "看起来不真实", "其他"];

$("#shortcuts").addEventListener("click", showHelp);
$("#retry").addEventListener("click", load);
$("#rename").addEventListener("click", () => renameJob(job, name => {
  job.name = name;
  renderSummary();
  load();
}));

async function load() {
  const round = ++jobRound;
  const next = await attempt(() => api(`/api/jobs/${jobId}`));
  if (round !== jobRound) return;
  $("#load-error").hidden = !!next;
  if (!next) {
    if (!job) $("#summary").hidden = true;
    return;
  }
  job = next;
  $("#summary").hidden = false;
  renderSummary();
  if (job.status === "preparing") return;
  const signature = `${job.ok}/${job.failed}/${job.status}/${job.cleaned_at}`;
  if (signature !== lastSignature) {
    lastSignature = signature;
    if (await loadItems()) { renderResults(); await renderExport(); }
    else if (round === jobRound && !lastSignature) $("#load-error").hidden = false;
  }
  renderHistory();
}

// The items as the server has them. An answer overtaken by a later request (the one sent after a
// review, say) is dropped, so a poll that left before the review cannot undo it on screen.
async function loadItems() {
  const round = ++itemsRound;
  const fresh = await attempt(() => api(`/api/jobs/${jobId}/items`));
  if (round !== itemsRound) return false;
  if (!fresh) { lastSignature = ""; return false; }   // try again at the next poll
  items = fresh;
  return true;
}

function renderSummary() {
  document.title = `${job.name} · 工业缺陷图生成`;
  $("#title").textContent = job.name;
  $("#rename").hidden = !job.can_manage;
  $("#status").replaceChildren(badge(job.status, job.cancel_requested ? "取消中" : null));
  $("#settings").hidden = job.status === "preparing";
  if (job.status === "preparing") {
    $("#job-progress").textContent = "正在整理底图，完成后自动进入队列。";
    return;
  }
  const actions = [el("a", { class: "button", href: `/new?copy=${job.id}` }, icon("copy"), "复制为新任务")];
  if (job.ok && !job.cleaned_at) actions.push(el("a", { class: "button primary", href: "#export-panel" }, icon("download"), "导出结果"));
  if (job.can_manage && ["queued", "running"].includes(job.status) && !job.cancel_requested)
    actions.push(el("button", { class: "danger", onclick: async () => {
      if (!confirm(job.status === "running" ? "当前这张完成后停止，已生成的结果保留。确定取消？" : "确定取消这个任务？")) return;
      await attempt(() => api(`/api/jobs/${jobId}/cancel`, { method: "POST" })); load(); } }, "取消任务"));
  if (job.can_manage && job.status === "failed" && !job.cleaned_at)
    actions.push(el("button", { class: "primary", onclick: async () => {
      await attempt(() => api(`/api/jobs/${jobId}/resume`, { method: "POST" })); load(); } }, "继续生成"));
  $("#actions").replaceChildren(...actions);

  const done = job.ok + job.failed;
  const lines = [];
  if (job.status === "queued") lines.push(`排在第 ${job.queue_position} 位` +
    (job.service_running ? `，约 ${duration(job.starts_in_s)} 后开始` : "") + `，预计耗时 ${duration(job.remaining_s)}`);
  if (job.status === "running") lines.push(job.planned ? `正在生成，剩余约 ${duration(job.remaining_s)}` : "正在计算生成计划");
  if (job.cancel_requested) lines.push("正在取消：当前这张完成后停止");
  const notices = [];
  if (job.status === "queued" && !job.service_running) notices.push(el("div", { class: "notice" }, "模型服务未启动，请联系管理员。"));
  if (job.error) notices.push(el("div", { class: "notice bad" }, job.error));
  if (job.cleaned_at) notices.push(el("div", { class: "notice" }, `文件已于 ${when(job.cleaned_at)} 清理`));
  if (job.plan && job.plan.reuse && job.plan.reuse.reuses) notices.push(el("div", { class: "notice info" },
    `候选 ${job.plan.reuse.candidates} 个，需要 ${job.plan.reuse.needed} 个，复用 ${job.plan.reuse.reuses} 次（复用时换位置）`));
  const s = job.settings;
  const settings = [["底图", `${job.images} 张`],
    ["每张底图", `生成 ${s.repeats} 张`], ["单图缺陷数", defectCountLabel(s.per_image)]];
  if (s.mix) {
    settings.push(["混合方式", s.mix.mode === "fixed" ? "固定组合" : "按权重随机"]);
    for (const spec of s.mix.classes) {
      const amount = spec.count ? `每张 ${spec.count} 个` : `权重 ${spec.weight}`;
      const libs = spec.library_ids.map(id => job.libraries.find(l => l.key === "L" + id)?.name || "已删除的底库");
      if (job.method === "B") {
        const planned = job.plan?.class_counts?.[spec.category];
        settings.push([spec.category, amount + (planned == null ? "" : ` · 计划 ${planned} 个`) +
          (libs.length ? ` · ${libs.join("、")} · 参考最长边 ${spec.size.join("～")} px` : " · 纯提示词")],
          ["缺陷提示词", spec.prompts.join(" / ")], ["范围", rangeSummary(spec.ranges)], ["场景描述", spec.scene || "不加"]);
        continue;
      }
      const usage = job.plan?.reuse?.by_class?.[spec.category];
      settings.push([spec.category, `${amount} · ${spec.size.join("～")} px · ${libs.join("、")}` +
        (usage ? ` · 计划 ${usage.needed} 个，复用 ${usage.reuses} 次` : "")],
        ["融合提示词", spec.prompt]);
    }
  } else settings.push(["底库", job.libraries.map(l => l.name).join("，") || "不用底库"],
    ["提示词", (s.prompts || []).join(" / ")]);
  if (Array.isArray(s.size)) settings.push(["缺陷最长边", `${s.size[0]}～${s.size[1]} px`]);
  if (job.method === "A") settings.push(["缩放 / 旋转", `${s.scale[0]}～${s.scale[1]} / ${{ none: "不旋转", any: "随机 0～360°", right: "随机直角" }[s.rotation]}`]);
  else {
    if (!s.mix) settings.push(["场景描述", s.scene || "不加"], ["范围", rangeSummary(s.ranges)]);
    settings.push(["步数 / 引导 / 分辨率 / 尝试", `${s.steps || 28} / ${s.guidance} / ${s.resolution} / ${s.max_attempts}`]);
  }
  settings.push(["种子", s.seed]);
  const metadata = [job.category, `${METHOD[job.method]} · 方案 ${job.method}`, job.submitter || "未填写提交人", when(job.created_at) + " 提交"];
  $("#job-progress").replaceChildren(
    el("div", { class: "metadata" }, metadata.map(t => el("span", {}, t))),
    el("div", { class: "row" }, el("strong", {}, `已处理 ${done} / ${job.total} 张`), progress(job),
      el("span", {}, `成功 ${job.ok} 张`), el("span", { class: job.failed ? "bad-text" : "muted" }, `失败 ${job.failed} 张`)),
    ...lines.map(t => el("p", { class: "muted" }, t)), ...notices);
  $("#settings .kv").replaceChildren(...settings.flatMap(([k, v]) => [el("span", {}, k), el("span", {}, String(v ?? "—"))]));
}

function visible() {
  return items.filter(item => item.status === "ok" && (filter === "all" || item.review === filter || (filter === "flagged" && item.flagged)));
}

function renderResults() {
  $("#result-panel").hidden = false;
  $("#shortcuts").hidden = !job.ok || !!job.cleaned_at;
  if (job.cleaned_at) {   // F-DATA-3
    $("#tabs").replaceChildren();
    $("#review-actions").replaceChildren();
    $("#failed-panel").classList.add("hidden");
    $("#results").replaceChildren(el("p", { class: "muted", style: "grid-column:1/-1" }, "文件已清理，不能再查看图片、复核、导出或继续生成。可以复制为新任务并重新上传底图。"));
    $("#no-results").hidden = true;
    return;
  }
  const ok = items.filter(i => i.status === "ok");
  const tabs = [["all", `全部 ${ok.length}`], ["unreviewed", `未复核 ${ok.filter(i => i.review === "unreviewed").length}`],
    ["keep", `保留 ${ok.filter(i => i.review === "keep").length}`], ["reject", `剔除 ${ok.filter(i => i.review === "reject").length}`]];
  if (job.method === "B") tabs.push(["flagged", `自动检查不符 ${ok.filter(i => i.flagged).length}`]);
  $("#tabs").replaceChildren(...tabs.map(([key, text]) => el("button", { class: "chip" + (filter === key ? " on" : ""), "aria-pressed": String(filter === key),
    onclick: () => { filter = key; picked.clear(); renderResults(); } }, text)));
  const shown = visible();
  const visibleSeqs = new Set(shown.map(item => item.seq));
  for (const seq of picked) if (!visibleSeqs.has(seq)) picked.delete(seq);
  $("#results").replaceChildren(...shown.map((item, index) => el("div", {
    class: `tile ${item.flagged ? "flagged" : ""} ${item.review === "reject" ? "reject" : ""} ${picked.has(item.seq) ? "selected" : ""}`,
    title: item.name, onclick: () => openItem(index) },
    el("div", { class: "thumb" },   // the tick box is placed on the picture, not over the captions below it
      el("img", { src: `/files/jobs/${jobId}/items/${item.seq}/preview`, alt: "", loading: "lazy" }),
      item.defects > 1 || Array.isArray(job.settings?.per_image) ? el("span", { class: "corner-left badge" }, `共 ${item.defects} 个`) : null,
      el("span", { class: "corner" }, badge(item.review)),
      job.can_manage ? el("input", { type: "checkbox", class: "pick", title: "选中，批量复核", "aria-label": "选择 " + item.name, checked: picked.has(item.seq),
        onclick: event => {
          event.stopPropagation();
          event.target.checked ? picked.add(item.seq) : picked.delete(item.seq);
          event.target.closest(".tile").classList.toggle("selected", event.target.checked);
          renderReviewActions(shown, ok);
        } }) : null),
    el("button", { class: "caption preview-link", "aria-label": "对比 " + item.name }, item.name),
    item.classes ? el("div", { class: "caption small" }, item.classes.join(" + ")) : null,
    item.flagged ? el("div", { class: "caption small", style: "color:var(--warn)" }, "自动检查：尺寸或方向不符") : null,
    item.review === "reject" && item.review_reason ? el("div", { class: "caption small muted" }, `剔除：${item.review_reason}`) : null,
    item.note ? el("div", { class: "caption small", style: "color:var(--warn)" }, item.note) : null)));
  $("#no-results").hidden = shown.length > 0;
  if (!shown.length) $("#no-results").replaceChildren(icon("images"), ok.length ? "当前筛选下没有图片" :
    (["queued", "running"].includes(job.status) ? "生成的图片将在这里自动显示" : "没有成功生成的图片"));
  const failed = items.filter(i => i.status === "failed");
  $("#failed-panel").classList.toggle("hidden", !failed.length);
  $("#failed").replaceChildren(...failed.map(i => el("tr", {}, el("td", {}, i.name), el("td", {}, i.reason))));
  renderReviewActions(shown, ok);
}

function renderReviewActions(shown, ok) {
  if (!picked.size) batchReason = "";
  const reviewActions = [];
  if (job.can_manage && ok.length) {
    if (picked.size) {
      const reason = el("select", { onchange: event => { batchReason = event.target.value; reasonChoices++; } }, el("option", { value: "" }, "剔除原因（可选）"),
        REASONS.map(r => el("option", { value: r, selected: r === batchReason }, r)));
      reviewActions.push(el("strong", {}, `已选 ${picked.size} 张`),
        el("button", { class: "primary", onclick: () => batch("keep") }, "标为保留"),
        el("button", { class: "danger", onclick: () => batch("reject", reason.value || null) }, "标为剔除"), reason,
        el("button", { onclick: () => { picked.clear(); renderResults(); } }, "取消选择"));
    } else {
      if (job.method === "B" && ok.some(i => i.review === "unreviewed")) reviewActions.push(
        el("button", { onclick: () => review("keep", null, true) }, "未复核的全部标为保留"));
      if (shown.length) reviewActions.push(el("button", { onclick: () => { shown.forEach(item => picked.add(item.seq)); renderResults(); } }, "全选当前列表"));
    }
  }
  $("#review-actions").replaceChildren(...reviewActions);
}

async function batch(status, reason = null) {
  const seqs = [...picked], choices = reasonChoices;
  if (status === "reject" && !confirm(`把选中的 ${seqs.length} 张标为剔除？`)) return;
  if (await review(status, seqs, false, reason)) {
    for (const seq of seqs) picked.delete(seq);   // ticks made meanwhile are the next batch
    if (reasonChoices === choices) batchReason = "";   // a reason chosen meanwhile is the next batch's
  }
  renderResults();
}

async function review(status, seqs, onlyUnreviewed = false, reason = null) {
  const result = await attempt(() => api(`/api/jobs/${jobId}/review`, { body: { review: status, seqs, only_unreviewed: onlyUnreviewed, reason } }));
  if (!result) return false;
  // Read back what the server changed: "未复核的全部标为保留" must not also mark an item that
  // a poll brought in while the request was on its way.
  if (await loadItems()) { renderResults(); renderExport(); }
  return true;
}

// ---------------------------------------------------------------- viewer (F-RES-3, F-RES-4, F-RES-8)

// Whether the picture of a Viewer pane has loaded; false when it cannot be shown.
function imageShown(pane) {
  const image = pane.querySelector("img");
  if (!image) return Promise.resolve(false);   // already replaced by "原图不可用"
  if (image.complete) return Promise.resolve(image.naturalWidth > 0);
  return new Promise(resolve => {
    image.addEventListener("load", () => resolve(true), { once: true });
    image.addEventListener("error", () => resolve(false), { once: true });
  });
}

async function openItem(index) {
  let list = visible(), position = index, viewer = null, defectIndex = 0, shown = 0, marking = false;
  let rendered = null;   // the item on screen: K, D and the buttons review it, nothing while the next loads
  const side = el("div", { class: "side" });
  const panes = el("div", { class: "viewer" });
  const head = el("div", { class: "row viewer-head" });
  const dialog = modal(el("div", { style: "display:flex;flex-direction:column;height:100%" }, head,
    el("div", { class: "viewer-layout" }, panes, side)), true);

  async function show() {
    const item = list[position], round = ++shown;
    if (!item) return;
    rendered = null;
    const detail = await attempt(() => api(`/api/jobs/${jobId}/items/${item.seq}`));
    if (!detail || round !== shown) return;   // a later ← / → won: drop this answer
    if (!detail.size) {
      toast("结果文件不可用，无法打开对比视图", true);
      dialog.close();
      return;
    }
    const [width, height] = detail.size;
    const colors = job.settings?.mix ? detail.record.defects.filter(d => d.drawn !== false)
      .map(d => classColor(classIndex(d))) : [];
    const a = Viewer.pane(`/files/jobs/${jobId}/items/${item.seq}/background`, "底图", detail.polygons, width, height, colors);
    const b = Viewer.pane(`/files/jobs/${jobId}/items/${item.seq}/image`, "生成图", detail.polygons, width, height, colors);
    panes.replaceChildren(a, b);
    const outline = viewer ? viewer.outline : true;
    viewer = new Viewer([a, b], width, height);
    viewer.outline = outline;
    defectIndex = 0;
    requestAnimationFrame(() => detail.polygons.length ? viewer.focus(bbox(detail.polygons[0])) : viewer.fit());
    replaceContent(head, el("strong", { title: detail.name }, detail.name), badge(detail.review), detail.flagged ? el("span", { class: "badge warn" }, "尺寸或方向不符") : null,
      el("span", { class: "grow" }), el("span", { class: "muted small" }, `${position + 1}/${list.length}`),
      el("div", { class: "row viewer-tools" },
        el("button", { disabled: !position, onclick: () => move(-1) }, icon("chevron-left"), "上一张"),
        el("button", { disabled: position === list.length - 1, onclick: () => move(1) }, "下一张", icon("chevron-right")),
        el("button", { onclick: () => viewer.toggle(), title: "按空格键切换轮廓" }, "轮廓"),
        el("button", { onclick: () => viewer.fit() }, "整张")),
      el("button", { class: "icon-button", "aria-label": "关闭", title: "关闭", onclick: dialog.close }, icon("x")));
    renderSide(detail);
    // Reviewable once both pictures are settled: the generated one on screen, the background on
    // screen too, or shown as unavailable (it must not keep a result from being reviewed).
    const [, generated] = await Promise.all([imageShown(a), imageShown(b)]);
    if (!generated || round !== shown) return;
    rendered = item;
    for (const button of side.buttons || []) button.disabled = false;
  }

  function classIndex(defect) {
    return job.settings.mix.classes.findIndex(c => c.category === defect.class);
  }

  function renderSide(detail) {
    const record = detail.record;
    const defects = (record.defects || []).filter(d => d.drawn !== false);
    const blocks = defects.map((d, i) => {
      const info = job.method === "A"
        ? [["参考缺陷", `${job.libraries.find(lib => lib.key === d.reference.library)?.name || "参考底库"} · ${d.reference.source} 第 ${d.reference.line} 行`], ["位置", d.position_xy.join(", ")],
           ["缩放 / 旋转", `${Number(d.scale).toFixed(2)} / ${Math.round(d.rotation)}°`], ["复用", d.reused ? "是" : "否"]]
        : [["提示词", d.prompt], ["请求", `${Math.round(d.target.length)}×${Math.round(d.target.width)} px，${Math.round(d.target.angle)}°`],
           ["实测", d.measured ? `${Math.round(d.measured.length)}×${Math.round(d.measured.width)} px，${Math.round(d.measured.angle)}°` : "—"],
           ["自动检查", d.matches_request === false ? "不符" : "通过"]];
      if (job.method === "B" && d.geometry_reference) {
        const ref = d.geometry_reference;
        info.push(["参考缺陷", `${job.libraries.find(l => l.key === ref.library)?.name || "参考底库"} · ${ref.source} 第 ${ref.line} 行`]);
      }
      return el("div", { class: "panel", style: "padding:8px 10px;cursor:pointer", onclick: () => detail.polygons[i] && viewer.focus(bbox(detail.polygons[i])) },
        el("strong", {}, job.settings?.mix ? classSwatch(classIndex(d)) : null, `缺陷 ${i + 1}`,
          d.class ? " · " + d.class : ""), el("div", { class: "kv" }, info.flatMap(([k, v]) => [el("span", {}, k), el("span", {}, v)])));
    });
    const controls = [];
    if (job.can_manage) {
      const reason = el("select", {}, el("option", { value: "" }, "剔除原因（可选）"), REASONS.map(r => el("option", { value: r, selected: r === detail.review_reason }, r)));
      reason.onchange = () => reason.blur();   // keys are ignored while the select has focus: give K/D back
      side.buttons = [el("button", { class: "primary", disabled: true, onclick: () => mark("keep") }, "保留（K）"),
        el("button", { class: "danger", disabled: true, onclick: () => mark("reject", reason.value || null) }, "剔除（D）")];
      controls.push(el("div", { class: "row", style: "margin:8px 0" }, ...side.buttons), reason,
        el("div", { class: "muted small" }, REASONS.map((r, i) => `${i + 1} ${r}`).join("　")));
      side.reason = reason;
    }
    replaceContent(side, ...controls, record.note ? el("div", { class: "notice" }, record.note) : null, ...blocks,
      el("div", { class: "muted small" }, `种子 ${record.seed}，步数 ${record.steps}，耗时 ${record.seconds} 秒`));
  }

  async function mark(status, reason = null) {
    const item = rendered, at = position;
    if (!item || !job.can_manage || marking) return;   // K pressed twice: one review, one step
    marking = true;
    try {
      if (await review(status, [item.seq], false, status === "reject" ? (reason || (side.reason && side.reason.value) || null) : null)
          && position === at) {   // the person has not moved on meanwhile
        if (position < list.length - 1) move(1); else show();
      }
    } finally { marking = false; }
  }

  function move(step) {
    position = Math.min(Math.max(position + step, 0), list.length - 1);
    show();
  }

  function onKey(event) {
    if (event.target.tagName === "SELECT" || event.ctrlKey || event.metaKey || event.altKey) return;   // Ctrl+D is the browser's
    if (event.repeat && /^[kKdD]$/.test(event.key)) return;   // holding K must not keep a whole series
    if (event.key === "ArrowRight") move(1);
    else if (event.key === "ArrowLeft") move(-1);
    else if (event.key === "k" || event.key === "K") mark("keep");
    else if (event.key === "d" || event.key === "D") mark("reject");
    else if (event.key === " ") { event.preventDefault(); viewer && viewer.toggle(); }
    else if (/^[1-4]$/.test(event.key) && side.reason) side.reason.value = REASONS[Number(event.key) - 1];   // F-RES-9
  }
  document.addEventListener("keydown", onKey);
  dialog.back.onclose = () => document.removeEventListener("keydown", onKey);
  show();
}

// ---------------------------------------------------------------- export (F-EXP-1..11, F-CAT-6)

// The form is built once, so a refresh while the task runs keeps what the user typed; the
// counts, the buttons and the export records follow every refresh.
let exportForm = null, exportBuilding = null, exportRound = 0;

async function renderExport() {
  const box = $("#export"), round = ++exportRound;
  $("#export-panel").hidden = !!job.cleaned_at || !job.ok;
  if (job.cleaned_at || !job.ok) { exportForm = null; box.replaceChildren(); return; }
  const summary = await attempt(() => api(`/api/jobs/${jobId}/export`));
  if (round !== exportRound) return;   // a later request (the one after a review, say) has the newer counts
  if (!summary) { exportForm = null; box.replaceChildren(el("p", { class: "muted" }, "这个任务不能导出。")); return; }
  if (!exportForm) {
    exportBuilding = exportBuilding || buildExport(summary);
    const form = await exportBuilding;
    if (round !== exportRound) return;   // the later round mounts it, or says why there is nothing to export
    exportBuilding = null;
    exportForm = form;
    box.replaceChildren(form.node);
  }
  exportForm.update(summary);
}

async function buildExport(summary) {   // builds the form; renderExport mounts it
  const me = await attempt(() => api("/api/me"));
  const format = el("select", {}, el("option", { value: "yolo" }, "YOLO 分割"), el("option", { value: "labelme" }, "LabelMe JSON"));
  const table = el("select", {}, summary.class_tables.map((t, i) => el("option", { value: i }, `${t.name}：${t.names.join(", ")}`)),
    el("option", { value: "text" }, "粘贴 classes.txt 或 data.yaml…"));
  const text = el("textarea", { class: "hidden", placeholder: "Dirty\nLine\n或 names: {0: Dirty, 1: Line}" });
  const result = el("div", { class: "small muted" });
  const tableRow = el("div", {}, el("label", { class: "field" }, el("span", {}, "类别-ID 映射表"), table), text, result);
  function describe() {
    const yolo = format.value === "yolo";
    tableRow.classList.toggle("hidden", !yolo);
    text.classList.toggle("hidden", table.value !== "text");
    if (table.value !== "text") {
      const t = summary.class_tables[Number(table.value)];
      const mapping = t?.class_ids ? Object.entries(t.class_ids).map(([name, id]) => name + " → " + id).join(" · ")
        : t ? `${summary.category} 的 ID 是 ${t.class_id}` : "";
      result.textContent = mapping + (t && t.result.length > t.names.length ? "（缺少的类别已追加到末尾）" : "");
    } else result.textContent = "已有编号保持不变，缺少的类别按任务顺序追加到末尾。";
  }
  format.addEventListener("change", describe); table.addEventListener("change", describe); describe();
  function choice() {
    if (table.value === "text") return { kind: "text", text: text.value };
    const t = summary.class_tables[Number(table.value)];
    return t ? { kind: t.kind, id: t.id } : null;
  }
  const counts = el("p", {});
  const download = el("button", { class: "primary", onclick: () => {
    const c = choice() || {};
    const formNode = el("form", { method: "POST", action: `/api/jobs/${jobId}/export/download`, class: "hidden" },
      el("input", { name: "format", value: format.value }), el("input", { name: "table_kind", value: c.kind || "" }),
      el("input", { name: "table_id", value: c.id === undefined ? "" : c.id }), el("textarea", { name: "table_text" }, c.text || ""));
    document.body.append(formNode); formNode.submit(); formNode.remove();
    setTimeout(load, 1500);
  } }, icon("download"), "下载 ZIP");
  const subpath = el("input", { type: "text", "aria-label": "导出子目录", placeholder: "填写已有子目录，留空保存到导出根目录" });
  const saved = el("div", {});
  let saving = false, count = 0;
  const save = el("button", { onclick: async () => {
    saving = true; update();
    let started;
    try {
      started = await api(`/api/jobs/${jobId}/export/save`, { body: { format: format.value, table: choice(), subpath: subpath.value } });
    } catch (error) {
      saving = false;
      update();
      saved.replaceChildren(el("div", { class: "notice bad", role: "alert" }, error.message));
      return;
    }
    saved.replaceChildren(el("span", { class: "muted" }, "正在保存…"));
    const poll = setInterval(async () => {
      let row = null;
      try { row = await api(`/api/exports/${started.id}`); } catch (error) { row = { status: "failed", error: error.message }; }
      if (row.status === "running") return;
      clearInterval(poll);
      saving = false; update();
      saved.replaceChildren(row.status === "done" ? el("div", { class: "notice info" }, `已保存：${row.path}，${row.files} 个文件`)
        : el("div", { class: "notice bad" }, `保存失败：${row.error}`));
      load();
    }, 1000);
  } }, "保存到服务器");
  const history = el("div", {});
  function update(next) {
    if (next) { summary = next; count = next.count; }
    counts.textContent = `将导出 ${summary.count} 张` + (summary.method === "B" && summary.unreviewed ? `，另有 ${summary.unreviewed} 张未复核，不会导出` : "");
    download.disabled = !count;
    save.disabled = saving || !count || !me || !me.export_root;
  }
  const node = el("div", {}, counts,
    el("div", { class: "export-fields" }, el("label", { class: "field" }, el("span", {}, "标签格式"), format), tableRow),
    el("div", { class: "row export-actions" }, download, el("span", { class: "muted" }, "或"), subpath, save,
      me && me.export_root ? el("span", { class: "muted small" }, `根目录 ${me.export_root}`) : el("span", { class: "muted small" }, "没有配置共享导出根目录")),
    saved, history);
  return { node, update, history };
}

function renderHistory() {
  if (!exportForm) return;
  const rows = (job.exports || []).map(e => el("tr", {}, el("td", {}, when(e.created_at)), el("td", {}, e.mode === "download" ? "下载" : "保存到服务器"),
    el("td", {}, e.format), el("td", {}, `${e.count} 张`), el("td", {}, badge(e.status === "done" ? "done" : e.status === "running" ? "running" : "failed",
      { done: "完成", running: "进行中", interrupted: "中断" }[e.status])), el("td", { class: "small" }, e.path || "", e.error ? ` ${e.error}` : "")));
  const open = exportForm.history.querySelector("details")?.open;
  exportForm.history.replaceChildren(rows.length ? el("details", { style: "margin-top:12px", open: !!open }, el("summary", {}, `导出记录（${rows.length}）`),
    el("div", { class: "table-wrap" }, el("table", {}, el("tbody", {}, rows)))) : "");
}

load();
// While the task runs, and while an export (a ZIP still downloading, say) has not finished.
setInterval(() => {
  if (job && (["preparing", "queued", "running"].includes(job.status) || (job.exports || []).some(e => e.status === "running"))) load();
}, 4000);
