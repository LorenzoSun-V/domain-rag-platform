// Back steps out of a preview before leaving the task form. Explicit returns and
// Escape also consume their history entry, including the nested original-image view.
//
// previews holds the open previews oldest first, each owning one history entry tagged with an
// id unique to this page load. Every popstate keeps the previews up to the entry it landed on
// and closes the rest, so an entry left behind (reached again with Forward, or from an earlier
// load of the page) never matches, and a second close before the first Back has landed is
// already out of the list instead of being judged by a stale history.state.
const previews = [];
const previewPage = Math.random().toString(36).slice(2);
let previewCount = 0;

window.addEventListener("popstate", event => {
  const kept = previews.findIndex(preview => preview.id === event.state?.previewId);
  for (const preview of previews.splice(kept + 1)) preview.dialog.close();
});

function previewDialog(content) {
  const dialog = modal(content, true);
  const id = `${previewPage}:${++previewCount}`;
  previews.push({ id, dialog });
  history.pushState({ previewId: id }, "");
  dialog.back.addEventListener("close", () => {
    const index = previews.findIndex(preview => preview.dialog === dialog);
    if (index < 0) return;   // closed by Back: its entry has been consumed already
    const closing = previews.splice(index);
    for (const preview of closing) if (preview.dialog !== dialog) preview.dialog.close();
    history.go(-closing.length);
  });
  return dialog;
}

// The standalone library and the task form use the same paged gallery and crop viewer.
function defectGallery(libraryId, grid, count, moreButton, empty) {
  let category, config, minSize, maxSize, offset, loadRound = 0;
  moreButton.addEventListener("click", more);

  return function reload(name, limits, min, max) {
    category = name;
    config = limits;
    minSize = min;
    maxSize = max;
    offset = 0;
    grid.replaceChildren();
    count.textContent = "正在加载缺陷…";
    empty.hidden = moreButton.hidden = true;
    return more();
  };

  async function more() {
    const round = ++loadRound;
    moreButton.disabled = true;
    const query = new URLSearchParams({ category, offset, limit: 60 });
    if (minSize) query.set("min_size", minSize);
    if (maxSize) query.set("max_size", maxSize);
    const page = await attempt(() => api(`/api/libraries/${libraryId}/defects?${query}`));
    if (round !== loadRound || !grid.isConnected) return;
    moreButton.disabled = false;
    if (!page) { count.textContent = "加载失败，请重试"; moreButton.hidden = false; return; }
    empty.hidden = page.total > 0;
    for (const d of page.items) {
      const longest = Math.max(...d.size);
      const outside = config && (longest < config.min_size || longest > config.max_size);
      grid.append(el("button", { class: "tile" + (outside ? " flagged" : ""), title: d.source, onclick: () => openCrop(libraryId, d) },
        el("img", { src: `/files/libraries/${libraryId}/thumb/${encodeURIComponent(d.crop_id)}`, alt: d.source, loading: "lazy" }),
        el("div", { class: "caption" }, `${d.size[0]}×${d.size[1]}`), outside ? el("div", { class: "caption small", style: "color:var(--warn)" }, "超出默认尺寸范围") : null));
    }
    offset += page.items.length;
    count.textContent = `共 ${page.total} 个` + (config ? `（${config.name} 默认最长边 ${config.min_size}～${config.max_size} px，新建任务时可改）` : "");
    moreButton.hidden = offset >= page.total;
  }
}

function openCrop(libraryId, d) {
  const [width, height] = d.image_size;
  const pane = Viewer.pane(`/files/libraries/${libraryId}/source/${encodeURIComponent(d.crop_id)}`, "原图", [d.polygon], width, height);
  const crop = el("img", { src: `/files/libraries/${libraryId}/crop/${encodeURIComponent(d.crop_id)}`, style: "max-width:100%;image-rendering:pixelated;background:repeating-conic-gradient(#ddd 0 25%, #fff 0 50%) 0 0/16px 16px" });
  const dialog = previewDialog(el("div", { style: "display:flex;flex-direction:column;height:100%" },
    el("div", { class: "row viewer-head" }, el("strong", { title: d.source }, d.source), el("span", { class: "grow" }),
      el("button", { onclick: () => viewer.toggle() }, "轮廓"), el("button", { onclick: () => viewer.fit() }, "整张"),
      el("button", { onclick: () => dialog.close() }, "返回列表")),
    el("div", { class: "viewer-layout" }, el("div", { class: "viewer" }, pane),
      el("div", { class: "side" }, el("div", { class: "kv" }, el("span", {}, "类别"), el("span", {}, d.class), el("span", {}, "源图"), el("span", {}, d.source),
        el("span", {}, "行号 / 序号"), el("span", {}, d.line), el("span", {}, "缺陷块"), el("span", {}, `${d.size[0]}×${d.size[1]} px`)),
        el("p", { class: "muted small" }, "抠出的缺陷块："), crop))));
  const viewer = new Viewer([pane], width, height);
  requestAnimationFrame(() => viewer.focus(d.bbox_xyxy, 5));
}
