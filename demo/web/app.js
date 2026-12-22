// Rueckert vs DLIR comparison demo. Reads data/ written by `python -m demo.export`.
const METHODS = ["rueckert", "dlir"];
const NAME = { rueckert: "Rueckert", dlir: "DLIR" };
const COLOR = { rueckert: "#e9b949", dlir: "#9db1ff" };
const REDUCED_MOTION = matchMedia("(prefers-reduced-motion: reduce)").matches;

const $ = (selector) => document.querySelector(selector);
const el = (tag, props = {}, children = []) => {
  const node = Object.assign(document.createElement(tag), props);
  for (const child of [].concat(children)) node.append(child);
  return node;
};

let index;
const state = { dataset: null, folder: null, pair: null, plane: "axial", slice: 0,
                mode: "image", grid: true, contours: true, hover: null };

// ---------- formatting ----------
function fmtPrimary(value, primary) {
  if (value == null || !Number.isFinite(value)) return "–";
  if (primary.unit === "mm") return `${value.toFixed(2)} mm`;
  return value.toFixed(3);
}
function fmtSeconds(value) {
  if (value == null) return "–";
  if (value < 1) return `${Math.round(value * 1000)} ms`;
  if (value < 120) return `${value.toFixed(1)} s`;
  return `${(value / 60).toFixed(1)} min`;
}
function fmtPercent(value) {
  if (value == null) return "–";
  return value === 0 ? "0 %" : value < 0.01 ? "<0.01 %" : `${value.toFixed(2)} %`;
}

// ---------- results board ----------
function renderBoard() {
  const board = $("#board");
  board.replaceChildren();
  for (const ds of index.datasets) {
    const s = ds.summary;
    const before = s.before?.mean;
    const values = { before, rueckert: s.rueckert?.primary?.mean, dlir: s.dlir?.primary?.mean };
    const known = Object.values(values).filter((v) => v != null);
    const lo = Math.min(...known), hi = Math.max(...known);
    const pad = (hi - lo) * 0.12 || Math.abs(hi) * 0.05 || 1;
    const position = (v) => {
      const p = (v - (lo - pad)) / (hi - lo + 2 * pad);
      return 100 * (ds.primary.higher_is_better ? p : 1 - p);
    };

    const track = el("div", { className: "track" }, [el("div", { className: "axis" })]);
    for (const m of METHODS) {
      if (values[m] == null || before == null) continue;
      const a = position(before), b = position(values[m]);
      track.append(el("div", { className: "span", style:
        `left:${Math.min(a, b)}%;width:${Math.abs(b - a)}%;background:${COLOR[m]}` }));
    }
    for (const key of ["before", ...METHODS]) {
      const v = values[key];
      track.append(el("div", { className: `dot ${key}${v == null ? " missing" : ""}`,
        style: v == null ? "" : `left:${position(v)}%`,
        title: v == null ? "" : `${key === "before" ? "Before" : NAME[key]}: ${fmtPrimary(v, ds.primary)}` }));
    }
    track.append(el("span", { className: "metric-name",
      textContent: `${ds.primary.label}, before ${fmtPrimary(before, ds.primary)}` }));

    if (!s.rueckert && !s.dlir) {
      const row = el("div", { className: "row waiting", role: "row" }, [
        el("div", {}, [el("div", { className: "row-name", textContent: ds.title }),
                       el("div", { className: "row-meta", textContent: `${ds.modality}, ${ds.dim}D` })]),
        el("p", { className: "waiting-note",
                  textContent: `Not scored yet. Will report ${ds.primary.label[0].toLowerCase() + ds.primary.label.slice(1)} on the ${ds.split} split.` })]);
      board.append(row);
      continue;
    }
    const cell = (m, text) => el("span", { className: s[m] ? `num ${m}` : "num pending",
                                            textContent: s[m] ? text : "not run yet" });
    const figures = el("div", { className: "figures" }, [
      el("span", { className: "head", textContent: "" }),
      el("span", { className: "head", textContent: "Rueckert" }),
      el("span", { className: "head", textContent: "DLIR" }),
      el("span", { textContent: "Score" }),
      ...METHODS.map((m) => cell(m, fmtPrimary(s[m]?.primary?.mean, ds.primary))),
      el("span", { textContent: "Folding" }),
      ...METHODS.map((m) => cell(m, fmtPercent(s[m]?.folding?.mean))),
      el("span", { textContent: "Time / pair" }),
      ...METHODS.map((m) => cell(m, fmtSeconds(s[m]?.seconds?.mean))),
    ]);
    if (s.paired) {
      figures.append(el("span", { className: "wins",
        textContent: `DLIR scores better on ${s.dlir_wins} of ${s.paired} pairs` }));
    }

    const count = Math.max(s.rueckert?.primary?.n ?? 0, s.dlir?.primary?.n ?? 0);
    const row = el("button", { type: "button", className: "row", role: "row" }, [
      el("div", {}, [el("div", { className: "row-name", textContent: ds.title }),
                     el("div", { className: "row-meta",
                        textContent: `${ds.modality}, ${ds.dim}D, ${count} ${ds.split} pairs` })]),
      track, figures]);
    row.dataset.id = ds.id;
    row.disabled = !ds.viz.length;
    row.addEventListener("click", () => {
      selectDataset(ds.id);
      $("#viewer").scrollIntoView({ behavior: REDUCED_MOTION ? "auto" : "smooth" });
    });
    board.append(row);
  }
  const missing = index.datasets.filter((d) => !d.summary.dlir).map((d) => d.title);
  $("#data-note").textContent = missing.length
    ? `DLIR results are not in yet for ${missing.length} dataset${missing.length > 1 ? "s" : ""}. Train on the server, run the DLIR benchmark, then re-run python -m demo.export.`
    : "";
}

// ---------- volumes ----------
async function fetchArray(url, type) {
  const response = await fetch(url);
  if (!response.ok) return null;
  const buffer = await response.arrayBuffer();
  return type === "f32" ? new Float32Array(buffer) : new Uint8Array(buffer);
}

async function loadPair(dataset, folder) {
  const base = `data/${dataset}/${encodeURIComponent(folder)}/`;
  const meta = await (await fetch(base + "pair.json")).json();
  const shape = meta.shape.length === 2 ? [1, ...meta.shape] : meta.shape;
  const spacing = meta.spacing.length === 2 ? [1, ...meta.spacing] : meta.spacing;
  const pair = { meta, shape, spacing, is2d: meta.shape.length === 2, methods: {} };
  [pair.fixed, pair.moving] = await Promise.all([fetchArray(base + "fixed.u8"), fetchArray(base + "moving.u8")]);
  if (meta.labels) {
    [pair.fixedSeg, pair.movingSeg] = await Promise.all([
      fetchArray(base + "fixed_seg.u8"), fetchArray(base + "moving_seg.u8")]);
  }
  await Promise.all(Object.entries(meta.methods).map(async ([m, info]) => {
    const [warped, jac, seg, field] = await Promise.all([
      fetchArray(base + `${m}_warped.u8`), fetchArray(base + `${m}_jac.u8`),
      meta.labels ? fetchArray(base + `${m}_seg.u8`) : null, fetchArray(base + `${m}_field.f32`, "f32")]);
    const fshape = info.field_shape.length === 3 ? [1, ...info.field_shape] : info.field_shape;
    const fstep = info.field_step.length === 2 ? [1, ...info.field_step] : info.field_step;
    pair.methods[m] = { warped, jac, seg, field, fshape, fstep, metrics: info.metrics };
  }));
  return pair;
}

// Plane geometry: which array axes form rows/cols; coronal/sagittal show z upward.
const PLANES = {
  axial: { fixed: 0, rows: 1, cols: 2, flip: false },
  coronal: { fixed: 1, rows: 0, cols: 2, flip: true },
  sagittal: { fixed: 2, rows: 0, cols: 1, flip: true },
};

function extract(volume, shape, plane, index) {
  const g = PLANES[plane];
  const rows = shape[g.rows], cols = shape[g.cols];
  const stride = [shape[1] * shape[2], shape[2], 1];
  const out = new volume.constructor(rows * cols);
  for (let r = 0; r < rows; r++) {
    const rr = g.flip ? rows - 1 - r : r;
    for (let c = 0; c < cols; c++) {
      out[r * cols + c] = volume[index * stride[g.fixed] + rr * stride[g.rows] + c * stride[g.cols]];
    }
  }
  return { data: out, rows, cols };
}

// ---------- colour maps ----------
function ramp(stops) {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0;
    while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
    const [t0, c0] = stops[k], [t1, c1] = stops[k + 1];
    const u = Math.min(1, Math.max(0, (t - t0) / (t1 - t0)));
    for (let j = 0; j < 3; j++) lut[i * 3 + j] = c0[j] + (c1[j] - c0[j]) * u;
  }
  return lut;
}
const DIFF_LUT = ramp([[0, [0, 0, 0]], [0.35, [72, 40, 96]], [0.7, [214, 98, 82]], [1, [255, 232, 160]]]);
const JAC_LUT = ramp([[0, [192, 53, 122]], [0.5, [244, 241, 244]], [1, [47, 163, 126]]]);

// ---------- panel drawing ----------
function panelImage(pair, key, plane, index, mode) {
  const fixed = extract(pair.fixed, pair.shape, plane, index);
  const source = key === "fixed" ? pair.fixed : key === "moving" ? pair.moving : pair.methods[key]?.warped;
  if (!source) return null;
  const img = extract(source, pair.shape, plane, index);
  const { rows, cols } = img;
  const rgba = new Uint8ClampedArray(rows * cols * 4);
  const tile = Math.max(4, Math.round(Math.min(rows, cols) / 8));
  const jac = mode === "jacobian" && pair.methods[key] ? extract(pair.methods[key].jac, pair.shape, plane, index) : null;
  for (let i = 0; i < rows * cols; i++) {
    let r, g, b;
    const v = img.data[i];
    if (key !== "fixed" && mode === "difference") {
      const d = Math.min(255, Math.abs(fixed.data[i] - v) * 2.5);
      r = DIFF_LUT[d * 3]; g = DIFF_LUT[d * 3 + 1]; b = DIFF_LUT[d * 3 + 2];
    } else if (key !== "fixed" && mode === "checker") {
      const row = Math.floor(i / cols), col = i % cols;
      const w = (Math.floor(row / tile) + Math.floor(col / tile)) % 2 ? v : fixed.data[i];
      r = g = b = w;
    } else if (jac) {
      const q = jac.data[i];
      if (q === 0) { r = 255; g = 90; b = 79; }
      else {
        // Colour only where volume changes; unchanged tissue keeps its grey value.
        const alpha = Math.min(1, Math.abs(q - 127.5) / 127.5 * 3) * 0.85;
        const grey = v * 0.7;
        r = grey * (1 - alpha) + JAC_LUT[q * 3] * alpha;
        g = grey * (1 - alpha) + JAC_LUT[q * 3 + 1] * alpha;
        b = grey * (1 - alpha) + JAC_LUT[q * 3 + 2] * alpha;
      }
    } else { r = g = b = v; }
    rgba[i * 4] = r; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = b; rgba[i * 4 + 3] = 255;
  }
  const off = new OffscreenCanvas(cols, rows);
  off.getContext("2d").putImageData(new ImageData(rgba, cols, rows), 0, 0);
  return { canvas: off, rows, cols };
}

function fit(canvas, pair, plane, rows, cols) {
  const g = PLANES[plane];
  const sr = pair.spacing[g.rows], sc = pair.spacing[g.cols];
  const W = canvas.width, H = canvas.height;
  const scale = Math.min(W / (cols * sc), H / (rows * sr));
  const w = cols * sc * scale, h = rows * sr * scale;
  return { x0: (W - w) / 2, y0: (H - h) / 2, px: w / cols, py: h / rows, rows, cols };
}

function drawContours(ctx, labels, view, color, dash = []) {
  const { data, rows, cols } = labels;
  ctx.beginPath();
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = data[r * cols + c];
      if (c + 1 < cols && v !== data[r * cols + c + 1] && (v || data[r * cols + c + 1])) {
        const x = view.x0 + (c + 1) * view.px;
        ctx.moveTo(x, view.y0 + r * view.py); ctx.lineTo(x, view.y0 + (r + 1) * view.py);
      }
      if (r + 1 < rows && v !== data[(r + 1) * cols + c] && (v || data[(r + 1) * cols + c])) {
        const y = view.y0 + (r + 1) * view.py;
        ctx.moveTo(view.x0 + c * view.px, y); ctx.lineTo(view.x0 + (c + 1) * view.px, y);
      }
    }
  }
  ctx.setLineDash(dash);
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(1, devicePixelRatio);
  ctx.stroke();
  ctx.setLineDash([]);
}

// Deformation grid: every field sample moved by its in-plane displacement (scaled by t).
function drawGrid(ctx, pair, method, plane, index, view, t = 1, color = COLOR[method], width = 1, lines = 20) {
  const m = pair.methods[method];
  if (!m) return;
  const g = PLANES[plane];
  const [fz, fy, fx] = m.fshape;
  const fdims = [fz, fy, fx], comps = m.fshape[3];
  const step = m.fstep;
  const fi = Math.min(fdims[g.fixed] - 1, Math.round(index / step[g.fixed]));
  const nR = fdims[g.rows], nC = fdims[g.cols];
  const comp = (axis) => (comps === 2 ? axis - 1 : axis);   // 2D fields store (y, x)
  const point = (i, j) => {
    const idx = [0, 0, 0];
    idx[g.fixed] = fi; idx[g.rows] = i; idx[g.cols] = j;
    const base = ((idx[0] * fy + idx[1]) * fx + idx[2]) * comps;
    let row = i * step[g.rows] + t * m.field[base + comp(g.rows)];
    const col = j * step[g.cols] + t * m.field[base + comp(g.cols)];
    if (g.flip) row = view.rows - 1 - row;
    return [view.x0 + (col + 0.5) * view.px, view.y0 + (row + 0.5) * view.py];
  };
  // Thin the drawn lines to about `lines` per axis; each line still follows every sample.
  const everyR = Math.max(1, Math.round(nR / lines)), everyC = Math.max(1, Math.round(nC / lines));
  ctx.beginPath();
  for (let i = 0; i < nR; i += everyR) {
    for (let j = 0; j < nC; j++) { const [x, y] = point(i, j); j ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
  }
  for (let j = 0; j < nC; j += everyC) {
    for (let i = 0; i < nR; i++) { const [x, y] = point(i, j); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
  }
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.62;
  ctx.lineWidth = width * devicePixelRatio;
  ctx.stroke();
  ctx.globalAlpha = 1;
}

// ---------- viewer ----------
const PANELS = [
  { key: "fixed", title: "Fixed" },
  { key: "moving", title: "Moving" },
  { key: "rueckert", title: "Rueckert result" },
  { key: "dlir", title: "DLIR result" },
];

function buildPanels() {
  const host = $("#panels");
  host.replaceChildren();
  for (const p of PANELS) {
    const base = el("canvas"), overlay = el("canvas");
    overlay.style.position = "absolute"; overlay.style.inset = "0";
    const frame = el("div", { className: "frame" }, [base, overlay]);
    const metrics = el("dl");
    const node = el("div", { className: `panel ${p.key}` }, [el("h3", { textContent: p.title }), frame, metrics]);
    p.node = node; p.base = base; p.overlay = overlay; p.metrics = metrics;
    overlay.addEventListener("pointermove", (event) => hover(p, event));
    overlay.addEventListener("pointerleave", () => { state.hover = null; drawOverlays(); });
    host.append(node);
  }
}

function hover(panel, event) {
  const view = panel.view;
  if (!view) return;
  const rect = panel.overlay.getBoundingClientRect();
  const x = (event.clientX - rect.left) * (panel.overlay.width / rect.width);
  const y = (event.clientY - rect.top) * (panel.overlay.height / rect.height);
  const col = (x - view.x0) / view.px, row = (y - view.y0) / view.py;
  state.hover = col >= 0 && row >= 0 && col < view.cols && row < view.rows ? { row, col } : null;
  drawOverlays();
}

function drawOverlays() {
  for (const p of PANELS) {
    const ctx = p.overlay.getContext("2d");
    ctx.clearRect(0, 0, p.overlay.width, p.overlay.height);
    if (!state.hover || !p.view) continue;
    const x = p.view.x0 + state.hover.col * p.view.px, y = p.view.y0 + state.hover.row * p.view.py;
    ctx.strokeStyle = "rgba(255,255,255,.85)";
    ctx.lineWidth = devicePixelRatio;
    ctx.beginPath();
    ctx.moveTo(x - 9 * devicePixelRatio, y); ctx.lineTo(x - 3 * devicePixelRatio, y);
    ctx.moveTo(x + 3 * devicePixelRatio, y); ctx.lineTo(x + 9 * devicePixelRatio, y);
    ctx.moveTo(x, y - 9 * devicePixelRatio); ctx.lineTo(x, y - 3 * devicePixelRatio);
    ctx.moveTo(x, y + 3 * devicePixelRatio); ctx.lineTo(x, y + 9 * devicePixelRatio);
    ctx.stroke();
  }
}

function sizeCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width * devicePixelRatio));
  const h = Math.max(1, Math.round(rect.height * devicePixelRatio));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
}

function drawViewer() {
  const pair = state.pair;
  if (!pair) return;
  const ds = index.datasets.find((d) => d.id === state.dataset);
  const labelsFor = (key) => {
    if (!pair.meta.labels || !state.contours) return null;
    const vol = key === "fixed" ? pair.fixedSeg : key === "moving" ? pair.movingSeg : pair.methods[key]?.seg;
    return vol ? extract(vol, pair.shape, state.plane, state.slice) : null;
  };
  const fixedLabels = labelsFor("fixed");
  for (const p of PANELS) {
    sizeCanvas(p.base); sizeCanvas(p.overlay);
    const ctx = p.base.getContext("2d");
    ctx.clearRect(0, 0, p.base.width, p.base.height);
    p.node.querySelector(".empty")?.remove();
    const image = panelImage(pair, p.key, state.plane, state.slice, state.mode);
    if (!image) {
      p.view = null;
      p.node.querySelector(".frame").append(el("div", { className: "empty",
        textContent: `${NAME[p.key]} has no result for this pair yet.` }));
      p.metrics.replaceChildren();
      continue;
    }
    const view = fit(p.base, pair, state.plane, image.rows, image.cols);
    p.view = view;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(image.canvas, view.x0, view.y0, view.cols * view.px, view.rows * view.py);
    if (METHODS.includes(p.key)) {
      if (state.grid) drawGrid(ctx, pair, p.key, state.plane, state.slice, view);
      if (fixedLabels) drawContours(ctx, fixedLabels, view, "rgba(255,255,255,.75)", [3 * devicePixelRatio, 3 * devicePixelRatio]);
      const own = labelsFor(p.key);
      if (own) drawContours(ctx, own, view, COLOR[p.key]);
    } else {
      const own = labelsFor(p.key);
      if (own) drawContours(ctx, own, view, "rgba(255,255,255,.85)");
    }
    renderMetrics(p, pair, ds);
  }
  $("#jacobian-key").hidden = state.mode !== "jacobian";
  drawOverlays();
}

function renderMetrics(panel, pair, ds) {
  const rows = [];
  const anyMetrics = Object.values(pair.methods)[0]?.metrics;
  if (panel.key === "moving" && anyMetrics) {
    rows.push([ds.primary.label.replace(/ \(.*\)/, ""), fmtPrimary(anyMetrics.primary_before, ds.primary)]);
    rows.push(["NCC", anyMetrics.ncc_before?.toFixed(3) ?? "–"]);
  }
  const m = pair.methods[panel.key]?.metrics;
  if (m) {
    rows.push([ds.primary.label.replace(/ \(.*\)/, ""), fmtPrimary(m.primary_after, ds.primary)]);
    rows.push(["NCC", m.ncc_after?.toFixed(3) ?? "–"]);
    rows.push(["Folding", fmtPercent(m.folding)]);
    if (m.hausdorff != null) rows.push(["Hausdorff", `${m.hausdorff.toFixed(1)} mm`]);
    rows.push(["Time", fmtSeconds(m.seconds)]);
  }
  panel.metrics.replaceChildren(...rows.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", { textContent: v })]));
}

function updateSliceControl() {
  const pair = state.pair;
  const axis = PLANES[state.plane].fixed;
  const slider = $("#slice");
  const n = pair.shape[axis];
  slider.max = n - 1;
  slider.disabled = n <= 1;
  if (state.slice > n - 1) state.slice = Math.floor(n / 2);
  slider.value = state.slice;
  $("#slice-out").textContent = n > 1 ? `${state.slice + 1}/${n}` : "2D";
  for (const b of $("#plane-control").querySelectorAll("button")) b.disabled = pair.is2d;
}

function setPressed(group, attr, value) {
  for (const b of group.querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset[attr] === value));
}

function bestSlice(pair) {
  // The slice with the most labelled voxels, else the middle.
  const axis = PLANES[state.plane].fixed;
  const n = pair.shape[axis];
  if (!pair.fixedSeg) return Math.floor(n / 2);
  let best = Math.floor(n / 2), bestCount = -1;
  for (let i = 0; i < n; i++) {
    const s = extract(pair.fixedSeg, pair.shape, state.plane, i).data;
    let count = 0;
    for (const v of s) if (v) count++;
    if (count > bestCount) { bestCount = count; best = i; }
  }
  return best;
}

async function selectPair(folder) {
  state.folder = folder;
  $("#pair-select").value = folder;
  state.pair = await loadPair(state.dataset, folder);
  if (state.pair.is2d) state.plane = "axial";
  setPressed($("#plane-control"), "plane", state.plane);
  state.slice = bestSlice(state.pair);
  updateSliceControl();
  drawViewer();
}

async function selectDataset(id) {
  const ds = index.datasets.find((d) => d.id === id);
  if (!ds || !ds.viz.length) return;
  state.dataset = id;
  $("#dataset-select").value = id;
  for (const row of document.querySelectorAll(".row")) row.classList.toggle("active", row.dataset.id === id);
  $("#pair-select").replaceChildren(...ds.viz.map((v) => el("option", { value: v.folder, textContent: v.pair_id })));
  await selectPair(ds.viz[0].folder);
}

function setupViewer() {
  buildPanels();
  $("#dataset-select").replaceChildren(...index.datasets.map((d) =>
    el("option", { value: d.id, disabled: !d.viz.length,
                   textContent: d.viz.length ? d.title : `${d.title} (no results yet)` })));
  $("#dataset-select").addEventListener("change", (e) => selectDataset(e.target.value));
  $("#pair-select").addEventListener("change", (e) => selectPair(e.target.value));
  $("#plane-control").addEventListener("click", (e) => {
    const plane = e.target.closest("button")?.dataset.plane;
    if (!plane || !state.pair) return;
    state.plane = plane; setPressed($("#plane-control"), "plane", plane);
    state.slice = bestSlice(state.pair); updateSliceControl(); drawViewer();
  });
  $("#mode-control").addEventListener("click", (e) => {
    const mode = e.target.closest("button")?.dataset.mode;
    if (!mode) return;
    state.mode = mode; setPressed($("#mode-control"), "mode", mode); drawViewer();
  });
  $("#slice").addEventListener("input", (e) => { state.slice = Number(e.target.value); updateSliceControl(); drawViewer(); });
  $("#grid-toggle").addEventListener("change", (e) => { state.grid = e.target.checked; drawViewer(); });
  $("#contour-toggle").addEventListener("change", (e) => { state.contours = e.target.checked; drawViewer(); });
  new ResizeObserver(() => drawViewer()).observe($("#panels"));
  // Optional deep link: #dataset=acdc&mode=difference&plane=coronal
  const params = new URLSearchParams(location.hash.slice(1));
  if (["image", "difference", "checker", "jacobian"].includes(params.get("mode"))) {
    state.mode = params.get("mode"); setPressed($("#mode-control"), "mode", state.mode);
  }
  if (PLANES[params.get("plane")]) state.plane = params.get("plane");
  const first = index.datasets.find((d) => d.id === params.get("dataset") && d.viz.length)
    ?? index.datasets.find((d) => d.id === "oasis_2d" && d.viz.length) ?? index.datasets.find((d) => d.viz.length);
  if (first) selectDataset(first.id).then(() => {
    if (params.get("dataset")) $("#viewer").scrollIntoView();
  });
}

// ---------- hero ----------
async function setupHero() {
  const preference = ["oasis_2d", "sunnybrook_2d", "oasis_3d", "acdc"];
  const candidates = [...preference.map((id) => index.datasets.find((d) => d.id === id)),
                      ...index.datasets].filter((d) => d && d.viz.length);
  if (!candidates.length) return;
  const ds = candidates[0];
  const pair = await loadPair(ds.id, ds.viz[0].folder);
  const canvas = $("#hero-canvas");
  const slice = Math.floor(pair.shape[0] / 2);
  let method = METHODS.find((m) => pair.methods[m]) ?? "rueckert";
  let frame = 0, animating = false;

  const draw = (t) => {
    sizeCanvas(canvas);
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const moving = panelImage(pair, "moving", "axial", slice, "image");
    const warped = pair.methods[method] ? panelImage(pair, method, "axial", slice, "image") : moving;
    const view = fit(canvas, pair, "axial", moving.rows, moving.cols);
    const size = [view.cols * view.px, view.rows * view.py];
    ctx.imageSmoothingQuality = "high";
    ctx.globalAlpha = 1;
    ctx.drawImage(moving.canvas, view.x0, view.y0, ...size);
    ctx.globalAlpha = t;
    ctx.drawImage(warped.canvas, view.x0, view.y0, ...size);
    ctx.globalAlpha = 1;
    drawGrid(ctx, pair, method, "axial", slice, view, t, COLOR[method], 1.1, 18);
  };
  const play = () => {
    cancelAnimationFrame(frame);
    const m = pair.methods[method]?.metrics;
    $("#hero-caption").textContent = m
      ? `${ds.title}, pair ${ds.viz[0].pair_id}. ${ds.primary.label}: ${fmtPrimary(m.primary_before, ds.primary)} before, ${fmtPrimary(m.primary_after, ds.primary)} after ${NAME[method]}.`
      : `${NAME[method]} has no result for this pair yet.`;
    if (REDUCED_MOTION) { draw(1); return; }
    animating = true;
    const start = performance.now();
    const tick = (now) => {
      const u = Math.min(1, (now - start) / 2200);
      draw(u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2);
      if (u < 1) frame = requestAnimationFrame(tick); else animating = false;
    };
    frame = requestAnimationFrame(tick);
  };
  for (const button of document.querySelectorAll(".hero-switch button")) {
    button.disabled = !pair.methods[button.dataset.method];
    button.setAttribute("aria-pressed", String(button.dataset.method === method));
    button.addEventListener("click", () => {
      method = button.dataset.method;
      for (const b of document.querySelectorAll(".hero-switch button")) b.setAttribute("aria-pressed", String(b === button));
      play();
    });
  }
  new ResizeObserver(() => { if (!animating) draw(1); }).observe(canvas);
  play();
}

// ---------- start ----------
(async () => {
  try {
    index = await (await fetch("data/index.json")).json();
  } catch {
    document.querySelector("main").prepend(el("p", { textContent:
      "No results found. Run python -m demo.export from Image-Registration/, then reload." }));
    return;
  }
  renderBoard();
  setupViewer();
  setupHero();
})();
