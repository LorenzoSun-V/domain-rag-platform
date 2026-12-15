// Shared helpers for every page: API calls, elements, header, formatting, image viewer.

async function api(path, options = {}) {
  const init = { method: options.method || "GET", headers: {} };
  if (options.body instanceof FormData) init.body = options.body;
  else if (options.body !== undefined) {
    init.body = JSON.stringify(options.body);
    init.headers["Content-Type"] = "application/json";
  }
  if (init.body && init.method === "GET") init.method = "POST";
  const response = await fetch(path, init);
  let data = null;
  try { data = await response.json(); } catch (error) { data = null; }
  if (!response.ok) {
    const detail = data && (data.error || (Array.isArray(data.detail) ? data.detail.map(d => d.msg).join("；") : data.detail));
    throw new Error(detail || `请求失败（${response.status}）`);
  }
  return data;
}

// The error text of a finished XMLHttpRequest, also when the body is not JSON (a 413 from a proxy).
function requestError(request) {
  try { return JSON.parse(request.responseText || "{}").error || `上传失败（${request.status}）`; }
  catch (error) { return `上传失败（${request.status}）`; }
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "html") node.innerHTML = value;
    else if (value === true) node.setAttribute(key, "");
    else node.setAttribute(key, value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

const $ = (selector, root = document) => root.querySelector(selector);

// Native replaceChildren stringifies missing optional nodes as "null".
function replaceContent(node, ...children) {
  node.replaceChildren(...children.filter(child => child != null));
}

if ($(".back") && document.referrer) {
  const previous = new URL(document.referrer);
  const link = $(".back");
  if (previous.origin === location.origin && previous.pathname === link.pathname) link.search = previous.search;
}

// Local subset of Lucide. All pages, including the review dialog, work offline.
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  svg.setAttribute("class", "icon");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", `/static/lucide.svg#${name}`);
  svg.append(use);
  return svg;
}

for (const node of document.querySelectorAll("[data-icon]")) node.prepend(icon(node.dataset.icon));

function toast(message, bad = false) {
  // The topmost open dialog: a toast under a nested dialog's backdrop would not be seen.
  const root = [...document.querySelectorAll("dialog[open]")].at(-1) || document.body;
  $(".toast", root)?.remove();
  const node = el("div", { class: "toast" + (bad ? " bad" : ""), role: bad ? "alert" : "status" },
    icon(bad ? "circle-alert" : "circle-check"), message);
  root.append(node);
  setTimeout(() => node.remove(), bad ? 6000 : 2500);
}

async function attempt(action) {
  try { return await action(); } catch (error) { toast(error.message, true); return undefined; }
}

const STATUS = { preparing: "提交中", queued: "排队中", running: "生成中", done: "已完成", failed: "失败", cancelled: "已取消",
  ok: "成功", pending: "待生成", keep: "保留", reject: "剔除", unreviewed: "未复核",
  ready: "可用", scanning: "扫描中", stopped: "未启动", starting: "启动中", stopping: "停止中", error: "异常" };

function badge(status, text) { return el("span", { class: `badge ${status}` }, text || STATUS[status] || status); }

function duration(seconds) {
  if (seconds === null || seconds === undefined) return "—";
  if (seconds > 0 && seconds < 1) return "不到 1 秒";
  seconds = Math.round(seconds);
  if (seconds < 60) return `${seconds} 秒`;
  if (seconds < 3600) return `${Math.round(seconds / 60)} 分钟`;
  return `${(seconds / 3600).toFixed(1)} 小时`;
}

function when(iso) {
  if (!iso) return "—";
  return iso.replace("T", " ").slice(iso.startsWith(new Date().getFullYear() + "-") ? 5 : 0, 16);
}

const METHOD = { A: "贴图融合", B: "提示词生成" };

function defectCountLabel(value) {
  if (!Array.isArray(value)) return value + " 个";
  return value.length < 2 ? "请至少选择两项" : "随机 " + value.join(" 或 ") + " 个";
}

function progress(job) {
  const total = Math.max(job.total, 1);
  return el("div", { class: "progress " + job.status, role: "progressbar", "aria-label": "生成进度",
    "aria-valuenow": job.ok + job.failed, "aria-valuemax": total,
    "aria-valuetext": `共 ${job.total} 张，成功 ${job.ok} 张，失败 ${job.failed} 张` },
    el("div", { class: "ok", style: `width:${100 * job.ok / total}%` }),
    el("div", { class: "failed", style: `width:${100 * job.failed / total}%` }));
}

async function header(active) {
  const links = [["/", "任务中心", "list-checks"], ["/new", "新建任务", "square-plus"],
    ["/libraries", "缺陷底库", "database"], ["/admin", "系统管理", "settings"]];
  const status = el("span", { class: "service" });
  const brand = el("a", { class: "brand", href: "/", title: "工业缺陷图生成平台" },
    el("span", { class: "brand-icon" }, icon("layers")), "Domain-RAG");
  const nav = el("nav", { "aria-label": "主导航" }, links.map(([href, text, symbol]) =>
    el("a", { href, "aria-current": href === active ? "page" : null }, icon(symbol), text)));
  const help = el("button", { class: "icon-button", title: "使用帮助", "aria-label": "使用帮助", onclick: showHelp }, icon("circle-help"));
  document.body.prepend(el("header", { class: "top" }, el("div", { class: "shell" }, brand, nav, status, help)));
  async function refresh() {
    try {
      const me = await api("/api/me");
      const state = me.service.status;
      const running = state === "running" && me.service_running;
      document.body.classList.toggle("service-offline", !me.service_running);
      const label = running ? (me.service.fake ? "模拟服务运行中" : "模型服务运行中")
        : (state === "running" ? "等待模型心跳" : "模型服务" + (STATUS[state] || state));
      status.replaceChildren(badge(running ? "ready" : state === "running" ? "warn" : state, label));
      if (me.admin) status.append(el("span", { class: "admin-role" }, "管理员"));
      return me;
    } catch {
      document.body.classList.add("service-offline");
      status.replaceChildren(badge("warn", "服务状态未知"));
    }
  }
  setInterval(() => { if (!document.hidden) refresh(); }, 15000);
  return refresh();
}

function showHelp() {
  const dialog = modal(el("div", {}, el("h2", {}, "工业缺陷图生成指南"),
    el("h3", {}, "准备素材"), el("p", {}, "在缺陷底库检查可用类别。贴图融合需要真实缺陷作参考，提示词生成可直接使用英文描述。"),
    el("h3", {}, "新建任务"), el("p", {}, "上传无缺陷的底图，设置每张底图的生成数量。确认参数后任务按队列执行，列表排序不会改变执行顺序。"),
    el("h3", {}, "多类别混合"), el("p", {}, "两种方案都支持「固定组合」和「按权重随机」。固定组合指定每张图每类的数量，随机抽取时同一张图可能只出现一类。方案 B 的每类可独立设置提示词和参考底库，生成后请核对每个轮廓与类别。"),
    el("h3", {}, "复核与导出"), el("p", {}, "在结果页点击预览图进行对比。贴图融合默认保留，提示词生成只导出标为保留的结果。"),
    el("div", { class: "kv" }, ...[["← / →", "切换图片"], ["K / D", "保留或剔除"], ["1 ～ 4", "选择剔除原因"], ["空格", "切换轮廓"], ["Esc", "关闭窗口"]]
      .flatMap(([key, action]) => [el("kbd", {}, key), el("span", {}, action)])),
    el("div", { class: "dialog-actions" }, el("button", { class: "primary", onclick: () => dialog.close() }, "知道了"))));
}

function param(name) { return new URLSearchParams(location.search).get(name); }

function modal(content, wide = false) {
  const box = el("div", { class: "modal" + (wide ? " wide" : "") }, content);
  const back = el("dialog", { class: "modal-back", "aria-label": $("h2", box)?.textContent || "图片预览" }, box);
  back.addEventListener("mousedown", event => { if (event.target === back) close(); });
  function close() { back.close(); }
  back.addEventListener("close", () => back.remove());
  document.body.append(back);
  back.showModal();
  return { box, close, back };
}

function renameJob(job, onSave) {
  const input = el("input", { type: "text", value: job.name, required: true, maxlength: 64, autofocus: true });
  const save = el("button", { type: "submit", class: "primary" }, "保存名称");
  const form = el("form", {}, el("h2", {}, "重命名任务"),
    el("label", { class: "field" }, el("span", {}, "任务名称"), input),
    el("div", { class: "dialog-actions" }, el("button", { type: "button", onclick: () => dialog.close() }, "取消"), save));
  const dialog = modal(form);
  input.select();
  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (!input.value.trim()) { input.focus(); return toast("请输入任务名称", true); }
    save.disabled = true;
    const result = await attempt(() => api(`/api/jobs/${job.id}/rename`, { body: { name: input.value } }));
    save.disabled = false;
    if (!result) return;
    dialog.close();
    onSave(result.name);
    toast("任务已重命名");
  });
}

function rangeSummary(ranges) {
  const names = { length: "长度", width: "宽度", angle: "角度" };
  return Object.entries(ranges || {}).filter(([, bounds]) => bounds).map(([key, [lo, hi]]) =>
    `${names[key]} ${lo === hi ? lo : lo + "～" + hi}${key === "angle" ? "°" : " px"}`).join(" · ") || "未额外设置取值范围";
}

function classColor(index) {
  return ["#06c795", "#fc8b24", "#458dff", "#ec5092", "#9f75fa"][index] || `hsl(${index * 137.5} 85% 55%)`;
}

function classSwatch(index) {
  return el("span", { class: "class-swatch", "aria-hidden": "true", style: "background:" + classColor(index) });
}

// Linked zoom and pan over several panes, each showing an image of the same size with optional
// polygon outlines (F-RES-3, F-LIB-11).
class Viewer {
  constructor(panes, width, height) {
    this.panes = panes; this.width = width; this.height = height;
    this.scale = 1; this.x = 0; this.y = 0; this.outline = true;
    for (const pane of panes) this.bind(pane);
    const controls = el("div", { class: "zoom", onpointerdown: e => e.stopPropagation() });
    for (const [symbol, label, factor] of [["minus", "缩小", .8], ["plus", "放大", 1.25]]) {
      controls.append(el("button", { title: label, "aria-label": label, onclick: () => {
        this.zoom(factor, panes[0].clientWidth / 2, panes[0].clientHeight / 2);
      } }, icon(symbol)));
    }
    panes[0].append(controls);
  }
  static pane(src, label, polygons, width, height, colors = []) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("width", width); svg.setAttribute("height", height);
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    for (const [i, polygon] of (polygons || []).entries()) {
      const shape = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
      shape.setAttribute("points", polygon.map(p => p.join(",")).join(" "));
      shape.setAttribute("fill", "none"); shape.setAttribute("stroke", colors[i] || "#00ff66");
      svg.append(shape);
    }
    const image = el("img", { src, width, height, alt: label, draggable: "false" });
    image.addEventListener("error", () => layer.replaceWith(el("div", { class: "label", style: "top:40px" }, "原图不可用")));
    const layer = el("div", { class: "layer" }, image, svg);
    return el("div", { class: "pane" }, layer, el("span", { class: "label" }, label));
  }
  bind(pane) {
    pane.addEventListener("wheel", event => {
      event.preventDefault();
      const box = pane.getBoundingClientRect();
      const factor = event.deltaY < 0 ? 1.25 : 0.8;
      const px = event.clientX - box.left, py = event.clientY - box.top;
      this.zoom(factor, px, py);
    }, { passive: false });
    pane.addEventListener("pointerdown", event => {
      pane.setPointerCapture(event.pointerId);
      const start = [event.clientX, event.clientY, this.x, this.y];
      const move = e => { this.x = start[2] + e.clientX - start[0]; this.y = start[3] + e.clientY - start[1]; this.apply(); };
      pane.addEventListener("pointermove", move);
      pane.addEventListener("lostpointercapture", () => pane.removeEventListener("pointermove", move), { once: true });
    });
  }
  zoom(factor, px, py) {
    const next = Math.min(Math.max(this.scale * factor, 0.005), 64);
    this.x = px - (px - this.x) * next / this.scale;
    this.y = py - (py - this.y) * next / this.scale;
    this.scale = next;
    this.apply();
  }
  apply() {
    for (const pane of this.panes) {
      const layer = pane.querySelector(".layer");
      if (!layer) continue;
      layer.style.transform = `translate(${this.x}px, ${this.y}px) scale(${this.scale})`;
      const svg = layer.querySelector("svg");
      if (svg) {
        svg.style.display = this.outline ? "" : "none";
        // The CSS transform scales the entire SVG viewport, including its outlines.
        svg.style.strokeWidth = 1.5 / this.scale;
      }
    }
  }
  fit() { this.focus([0, 0, this.width, this.height], 1); }
  // Show the box [x0, y0, x1, y1] with some context around it.
  focus(box, context = 4) {
    const pane = this.panes[0], w = pane.clientWidth || 600, h = pane.clientHeight || 500;
    const bw = Math.max(box[2] - box[0], 8) * context, bh = Math.max(box[3] - box[1], 8) * context;
    this.scale = Math.min(w / bw, h / bh, 16);
    const cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2;
    this.x = w / 2 - cx * this.scale; this.y = h / 2 - cy * this.scale; this.apply();
  }
  toggle() { this.outline = !this.outline; this.apply(); }
}

function bbox(polygon) {
  const xs = polygon.map(p => p[0]), ys = polygon.map(p => p[1]);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}
