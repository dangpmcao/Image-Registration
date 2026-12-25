// Rueckert vs DLIR demo. Reads data/ written by `python -m demo.export`.
import { DATASETS, PLANES, FLIP_FIRST_AXIS, METRICS, FOLDING_HELP, MODES } from "./content.js";

const METHODS = ["rueckert", "dlir"];
const NAME = { rueckert: "Rueckert", dlir: "DLIR" };
const REDUCED_MOTION = matchMedia("(prefers-reduced-motion: reduce)").matches;
const FIXED_LINE = "#5fb0ff", MOVING_LINE = "#ff9a3d";
// Lung first: it is the easiest dataset to read, and the opening figures use the same pair.
const ORDER = ["nlst2023", "lungct", "acdc", "sunnybrook", "sunnybrook_2d", "oasis_2d", "oasis_3d",
               "ixi", "abdomenctct", "tcia_breast_nact", "mnist"];

const $ = (selector) => document.querySelector(selector);
const el = (tag, props = {}, children = []) => {
  const node = Object.assign(document.createElement(tag), props);
  for (const child of [].concat(children)) node.append(child);
  return node;
};

let index;
const state = { dataset: null, pair: null, axis: 0, slice: 0, mode: "overlay", amount: 1,
                grid: false, contours: false, hover: null, request: 0 };

const textFor = (ds) => DATASETS[ds.id] ?? { name: ds.title, source: ds.modality, task: "", look: "" };
const metricFor = (ds) => METRICS[ds.primary.key];
const datasetById = (id) => index.datasets.find((d) => d.id === id);

// ---------- formatting ----------
function fmtScore(value, primary) {
  if (value == null || !Number.isFinite(value)) return "–";
  return primary.unit === "mm" ? `${value.toFixed(2)} mm` : value.toFixed(3);
}
function fmtSeconds(value) {
  if (value == null) return "–";
  if (value < 1) return `${Math.round(value * 1000)} ms`;
  return value < 120 ? `${value.toFixed(1)} s` : `${(value / 60).toFixed(1)} min`;
}
function fmtPercent(value) {
  if (value == null) return "–";
  return value === 0 ? "0%" : value < 0.01 ? "<0.01%" : `${value.toFixed(2)}%`;
}

// ---------- loading ----------
async function fetchArray(url, type) {
  const response = await fetch(url);
  if (!response.ok) return null;
  const buffer = await response.arrayBuffer();
  return type === "f32" ? new Float32Array(buffer) : new Uint8Array(buffer);
}

async function loadPair(dataset, folder) {
  const base = `data/${dataset}/${encodeURIComponent(folder)}/`;
  const response = await fetch(base + "pair.json");
  if (!response.ok) throw new Error(`Missing ${base}pair.json`);
  const meta = await response.json();
  // 2D data is handled as a volume with one slice.
  const lift = (values, length) => (values.length < length ? [1, ...values] : values);
  const pair = { dataset, folder, meta, shape: lift(meta.shape, 3), spacing: lift(meta.spacing, 3),
                 methods: {}, cache: new Map() };
  const volume = (name) => fetchArray(`${base}${name}.u8`);
  [pair.fixed, pair.moving, pair.fixedSeg, pair.movingSeg] = await Promise.all([
    volume("fixed"), volume("moving"),
    meta.labels ? volume("fixed_seg") : null, meta.labels ? volume("moving_seg") : null]);
  await Promise.all(Object.entries(meta.methods).map(async ([m, info]) => {
    const [warped, jac, seg, field] = await Promise.all([
      volume(`${m}_warped`), volume(`${m}_jac`), meta.labels ? volume(`${m}_seg`) : null,
      fetchArray(`${base}${m}_field.f32`, "f32")]);
    pair.methods[m] = { warped, jac, seg, field, metrics: info.metrics,
                        fshape: lift(info.field_shape, 4), fstep: lift(info.field_step, 3) };
  }));
  return pair;
}

// ---------- slicing and warping ----------
// Which array axes become image rows and columns, and whether rows run bottom to top.
function geometry(pair, axis) {
  const [rows, cols] = [[1, 2], [0, 2], [0, 1]][axis];
  return { axis, rows, cols, flip: axis === 0 ? FLIP_FIRST_AXIS.has(pair.dataset) : true,
           R: pair.shape[rows], C: pair.shape[cols] };
}

function extract(pair, volume, axis, slice) {
  const g = geometry(pair, axis), s = pair.shape;
  const stride = [s[1] * s[2], s[2], 1];
  const out = new Uint8Array(g.R * g.C);
  for (let r = 0; r < g.R; r++) {
    const start = slice * stride[axis] + (g.flip ? g.R - 1 - r : r) * stride[g.rows];
    for (let c = 0; c < g.C; c++) out[r * g.C + c] = volume[start + c * stride[g.cols]];
  }
  return out;
}

// Displacement (z, y, x) of every pixel in one slice, interpolated from the exported coarse field.
function sliceField(pair, method, axis, slice) {
  const key = `${method}/${axis}/${slice}`;
  if (pair.cache.has(key)) return pair.cache.get(key);
  const { field, fshape, fstep } = pair.methods[method];
  const [nz, ny, nx, comps] = fshape;
  const g = geometry(pair, axis);
  const out = new Float32Array(g.R * g.C * 3);
  const at = [0, 0, 0];
  const locate = (v, step, n) => {
    const p = Math.min(v / step, n - 1), lo = Math.min(Math.floor(p), Math.max(0, n - 2));
    return [lo, n > 1 ? lo + 1 : lo, p - lo];
  };
  at[axis] = slice;
  for (let r = 0; r < g.R; r++) {
    at[g.rows] = g.flip ? g.R - 1 - r : r;
    for (let c = 0; c < g.C; c++) {
      at[g.cols] = c;
      const Z = locate(at[0], fstep[0], nz), Y = locate(at[1], fstep[1], ny), X = locate(at[2], fstep[2], nx);
      for (let k = 0; k < 8; k++) {
        const w = (k & 4 ? Z[2] : 1 - Z[2]) * (k & 2 ? Y[2] : 1 - Y[2]) * (k & 1 ? X[2] : 1 - X[2]);
        if (!w) continue;
        const base = ((Z[k & 4 ? 1 : 0] * ny + Y[k & 2 ? 1 : 0]) * nx + X[k & 1]) * comps;
        // 2D fields store (y, x) only.
        for (let j = 0; j < comps; j++) out[(r * g.C + c) * 3 + j + 3 - comps] += w * field[base + j];
      }
    }
  }
  if (pair.cache.size > 24) pair.cache.clear();
  pair.cache.set(key, out);
  return out;
}

// The moving volume (or its labels) seen through a fraction t of the deformation.
function warpSlice(pair, method, axis, slice, t, labels = false) {
  const source = labels ? pair.movingSeg : pair.moving;
  const m = pair.methods[method];
  if (t <= 0) return extract(pair, source, axis, slice);
  if (t >= 1) return extract(pair, labels ? m.seg : m.warped, axis, slice);
  const u = sliceField(pair, method, axis, slice);
  const g = geometry(pair, axis), [nz, ny, nx] = pair.shape;
  const out = new Uint8Array(g.R * g.C);
  const at = [0, 0, 0];
  at[axis] = slice;
  for (let r = 0; r < g.R; r++) {
    at[g.rows] = g.flip ? g.R - 1 - r : r;
    for (let c = 0; c < g.C; c++) {
      at[g.cols] = c;
      const i = r * g.C + c;
      const z = at[0] + t * u[i * 3], y = at[1] + t * u[i * 3 + 1], x = at[2] + t * u[i * 3 + 2];
      if (z < -0.5 || y < -0.5 || x < -0.5 || z > nz - 0.5 || y > ny - 0.5 || x > nx - 0.5) continue;
      if (labels) {
        out[i] = source[(Math.min(nz - 1, Math.round(z)) * ny + Math.min(ny - 1, Math.round(y))) * nx
                        + Math.min(nx - 1, Math.round(x))];
        continue;
      }
      const z0 = Math.max(0, Math.floor(z)), y0 = Math.max(0, Math.floor(y)), x0 = Math.max(0, Math.floor(x));
      const z1 = Math.min(nz - 1, z0 + 1), y1 = Math.min(ny - 1, y0 + 1), x1 = Math.min(nx - 1, x0 + 1);
      const fz = Math.max(0, z - z0), fy = Math.max(0, y - y0), fx = Math.max(0, x - x0);
      const line = (a, b) => source[(a * ny + b) * nx + x0] * (1 - fx) + source[(a * ny + b) * nx + x1] * fx;
      out[i] = (line(z0, y0) * (1 - fy) + line(z0, y1) * fy) * (1 - fz)
             + (line(z1, y0) * (1 - fy) + line(z1, y1) * fy) * fz;
    }
  }
  return out;
}

function bestSlice(pair, axis) {
  // The slice with the most labeled pixels, else the middle one (same rule as demo/export.py).
  const n = pair.shape[axis];
  if (!pair.fixedSeg) return Math.floor(n / 2);
  let best = Math.floor(n / 2), most = 0;
  for (let i = 0; i < n; i++) {
    let count = 0;
    for (const v of extract(pair, pair.fixedSeg, axis, i)) if (v) count++;
    if (count > most) { most = count; best = i; }
  }
  return best;
}

// ---------- pixels to color ----------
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
const JAC_LUT = ramp([[0, [214, 60, 140]], [0.5, [244, 241, 244]], [1, [47, 173, 126]]]);

const PAINT = {
  gray: (image) => (i, px) => { px[0] = px[1] = px[2] = image[i]; },
  // Orange and blue are complementary, so equal brightness adds up to gray.
  overlay: (image, fixed) => (i, px) => {
    px[0] = image[i]; px[1] = (image[i] + fixed[i]) / 2; px[2] = fixed[i];
  },
  difference: (image, fixed) => (i, px) => {
    const d = Math.min(255, Math.round(Math.abs(fixed[i] - image[i]) * 2.5)) * 3;
    px[0] = DIFF_LUT[d]; px[1] = DIFF_LUT[d + 1]; px[2] = DIFF_LUT[d + 2];
  },
  checker: (image, fixed, g) => {
    const tile = Math.max(4, Math.round(Math.min(g.R, g.C) / 8));
    return (i, px) => {
      const odd = (Math.floor(i / g.C / tile) + Math.floor((i % g.C) / tile)) % 2;
      px[0] = px[1] = px[2] = odd ? image[i] : fixed[i];
    };
  },
  jacobian: (image, _fixed, _g, jac, t) => (i, px) => {
    const q = jac ? jac[i] : 127.5;
    if (q === 0 && t >= 1) { px[0] = 255; px[1] = 60; px[2] = 50; return; }
    // Color only where volume changes; unchanged tissue keeps its gray value.
    const alpha = Math.min(1, Math.abs(q - 127.5) / 127.5 * 3) * 0.85 * t, k = Math.round(q) * 3;
    for (let j = 0; j < 3; j++) px[j] = image[i] * 0.7 * (1 - alpha) + JAC_LUT[k + j] * alpha;
  },
};

function toBitmap(g, paint) {
  const rgba = new Uint8ClampedArray(g.R * g.C * 4), px = [0, 0, 0];
  for (let i = 0; i < g.R * g.C; i++) {
    paint(i, px);
    rgba[i * 4] = px[0]; rgba[i * 4 + 1] = px[1]; rgba[i * 4 + 2] = px[2]; rgba[i * 4 + 3] = 255;
  }
  const canvas = new OffscreenCanvas(g.C, g.R);
  canvas.getContext("2d").putImageData(new ImageData(rgba, g.C, g.R), 0, 0);
  return canvas;
}

// ---------- drawing ----------
function sizeCanvas(canvas) {
  const w = Math.max(1, Math.round(canvas.clientWidth * devicePixelRatio));
  const h = Math.max(1, Math.round(canvas.clientHeight * devicePixelRatio));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
}

const aspectOf = (pair, g) => (g.C * pair.spacing[g.cols]) / (g.R * pair.spacing[g.rows]);
// Frames follow the image shape, within limits that keep thin cardiac cuts usable.
const frameAspect = (pair, axis) => Math.min(2, Math.max(0.8, aspectOf(pair, geometry(pair, axis))));

function fit(canvas, pair, g) {
  const sr = pair.spacing[g.rows], sc = pair.spacing[g.cols];
  const scale = Math.min(canvas.width / (g.C * sc), canvas.height / (g.R * sr));
  const w = g.C * sc * scale, h = g.R * sr * scale;
  return { x0: (canvas.width - w) / 2, y0: (canvas.height - h) / 2, w, h, px: w / g.C, py: h / g.R, rows: g.R, cols: g.C };
}

function drawContours(ctx, labels, view, color) {
  const { rows, cols } = view;
  ctx.beginPath();
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = labels[r * cols + c];
      if (c + 1 < cols && v !== labels[r * cols + c + 1]) {
        const x = view.x0 + (c + 1) * view.px;
        ctx.moveTo(x, view.y0 + r * view.py); ctx.lineTo(x, view.y0 + (r + 1) * view.py);
      }
      if (r + 1 < rows && v !== labels[(r + 1) * cols + c]) {
        const y = view.y0 + (r + 1) * view.py;
        ctx.moveTo(view.x0 + c * view.px, y); ctx.lineTo(view.x0 + (c + 1) * view.px, y);
      }
    }
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.25 * devicePixelRatio;
  ctx.stroke();
}

// A straight grid drawn on the moving image, carried along by the deformation.
// The field points from fixed to moving (q = p + t u(p)), so each grid point q is
// placed at p by fixed-point iteration, using only the motion within the slice.
function drawGrid(ctx, pair, method, axis, slice, view, t, alpha) {
  const u = sliceField(pair, method, axis, slice);
  const g = geometry(pair, axis), { rows, cols } = view;
  const shift = (row, col, component) => {
    const r = Math.min(rows - 1, Math.max(0, row)), c = Math.min(cols - 1, Math.max(0, col));
    const r0 = Math.floor(r), c0 = Math.floor(c), r1 = Math.min(rows - 1, r0 + 1), c1 = Math.min(cols - 1, c0 + 1);
    const v = (a, b) => u[(a * cols + b) * 3 + component];
    return (v(r0, c0) * (1 - c + c0) + v(r0, c1) * (c - c0)) * (1 - r + r0)
         + (v(r1, c0) * (1 - c + c0) + v(r1, c1) * (c - c0)) * (r - r0);
  };
  const sign = g.flip ? -1 : 1;
  const place = (qr, qc) => {
    let r = qr, c = qc;
    for (let k = 0; k < 12 && t > 0; k++) {
      const nr = qr - t * sign * shift(r, c, g.rows), nc = qc - t * shift(r, c, g.cols);
      r += 0.7 * (nr - r); c += 0.7 * (nc - c);
    }
    return [view.x0 + (c + 0.5) * view.px, view.y0 + (r + 0.5) * view.py];
  };
  const gapR = view.h / 16 > view.w / 16 ? (view.w / 16) / view.py : (view.h / 16) / view.py;
  const gapC = gapR * view.py / view.px;
  const trace = (lines, length, at) => {
    for (const line of lines) {
      for (let s = 0; s <= 72; s++) {
        const [x, y] = at(line, (s / 72) * (length - 1));
        s ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
    }
  };
  const lines = (n, gap) => {
    const count = Math.floor((n - 1) / gap), start = (n - 1 - count * gap) / 2;
    return Array.from({ length: count + 1 }, (_, i) => start + i * gap);
  };
  ctx.save();
  ctx.beginPath(); ctx.rect(view.x0, view.y0, view.w, view.h); ctx.clip();
  ctx.beginPath();
  trace(lines(rows, gapR), cols, (r, s) => place(r, s));
  trace(lines(cols, gapC), rows, (c, s) => place(s, c));
  ctx.strokeStyle = `rgba(255,255,255,${alpha})`;
  ctx.lineWidth = devicePixelRatio;
  ctx.stroke();
  ctx.restore();
}

function drawBitmap(canvas, pair, g, bitmap) {
  const view = fit(canvas, pair, g), ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, view.x0, view.y0, view.w, view.h);
  return { ctx, view };
}

// ---------- opening figures ----------
async function setupHero(pair, ds) {
  const g0 = ds.view_axis ?? 0, slice = bestSlice(pair, g0), g = geometry(pair, g0);
  const fixed = extract(pair, pair.fixed, g0, slice);
  const progress = { rueckert: 1, dlir: 1 };
  for (const m of METHODS) $(`#hero-${m}`).parentElement.hidden = !pair.methods[m];
  let frame = 0;
  const draw = (m) => {
    const canvas = $(`#hero-${m}`);
    canvas.style.aspectRatio = Math.max(1.2, frameAspect(pair, g0));
    sizeCanvas(canvas);
    if (!pair.methods[m]) return;
    const t = progress[m];
    const { ctx, view } = drawBitmap(canvas, pair, g,
      toBitmap(g, PAINT.overlay(warpSlice(pair, m, g0, slice, t), fixed)));
    drawGrid(ctx, pair, m, g0, slice, view, t, 0.38);
  };
  const play = () => {
    cancelAnimationFrame(frame);
    if (REDUCED_MOTION) { METHODS.forEach(draw); return; }
    const start = performance.now();
    // Rueckert moves in many shrinking steps; DLIR waits, then moves once.
    const tick = (now) => {
      const s = (now - start) / 1000 - 0.9;
      const step = Math.min(26, Math.max(0, Math.floor(s / 0.18)));
      const next = { rueckert: step >= 26 ? 1 : 1 - Math.pow(0.86, step),
                     dlir: Math.min(1, Math.max(0, s / 0.35)) };
      for (const m of METHODS) if (next[m] !== progress[m]) { progress[m] = next[m]; draw(m); }
      if (step < 26) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
  };
  const time = (m) => fmtSeconds(ds.summary[m]?.seconds?.mean);
  $("#hero-caption").textContent = `${textFor(ds).name}. The animation is an illustration, not the real speed. `
    + `On this dataset, Rueckert took ${time("rueckert")} per pair on a CPU and DLIR ${time("dlir")} on a GPU, on average.`;
  $("#hero-replay").addEventListener("click", play);
  new ResizeObserver(() => METHODS.forEach(draw)).observe($(".duo"));
  play();
}

// ---------- dataset picker ----------
async function drawThumbnail(canvas, ds) {
  if (!ds.thumbnail) return;
  const data = await fetchArray(`data/${ds.id}/thumb.u8`);
  if (!data) return;
  const [R, C] = ds.thumbnail.shape, [sr, sc] = ds.thumbnail.spacing;
  const flip = (ds.view_axis ?? 0) !== 0 || FLIP_FIRST_AXIS.has(ds.id);
  const bitmap = toBitmap({ R, C }, (i, px) => {
    const r = Math.floor(i / C);
    px[0] = px[1] = px[2] = data[(flip ? R - 1 - r : r) * C + (i % C)];
  });
  canvas.width = canvas.height = 320;
  const scale = 320 / Math.max(R * sr, C * sc), w = C * sc * scale, h = R * sr * scale;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, (320 - w) / 2, (320 - h) / 2, w, h);
}

function renderTiles() {
  const rank = (d) => (ORDER.includes(d.id) ? ORDER.indexOf(d.id) : ORDER.length);
  for (const ds of [...index.datasets].sort((a, b) => rank(a) - rank(b))) {
    const text = textFor(ds), canvas = el("canvas");
    const input = el("input", { type: "radio", name: "dataset", value: ds.id, disabled: !ds.viz.length });
    input.addEventListener("change", () => selectDataset(ds.id));
    $("#tiles").append(el("label", { className: "tile" }, [input, canvas,
      el("span", { className: "tile-name", textContent: text.name }),
      el("span", { className: "tile-source", textContent: ds.viz.length ? text.source : `${text.source}, not scored yet` })]));
    drawThumbnail(canvas, ds);
  }
}

// ---------- image pair and results ----------
const PANELS = {};

function buildPanels() {
  for (const node of document.querySelectorAll("[data-panel]")) {
    const base = el("canvas"), cursor = el("canvas", { className: "cursor" });
    const message = el("p", { className: "message", hidden: true });
    node.prepend(el("div", { className: "frame" }, [base, cursor, message]));
    const panel = PANELS[node.dataset.panel] = { base, cursor, message, view: null };
    cursor.addEventListener("pointermove", (event) => {
      if (!panel.view) return;
      const box = cursor.getBoundingClientRect(), v = panel.view;
      const col = ((event.clientX - box.left) * cursor.width / box.width - v.x0) / v.px;
      const row = ((event.clientY - box.top) * cursor.height / box.height - v.y0) / v.py;
      state.hover = col >= 0 && row >= 0 && col < v.cols && row < v.rows ? { row, col } : null;
      drawCursors();
    });
    cursor.addEventListener("pointerleave", () => { state.hover = null; drawCursors(); });
  }
}

function drawCursors() {
  const d = devicePixelRatio;
  for (const { cursor, view } of Object.values(PANELS)) {
    const ctx = cursor.getContext("2d");
    ctx.clearRect(0, 0, cursor.width, cursor.height);
    if (!state.hover || !view) continue;
    const x = view.x0 + state.hover.col * view.px, y = view.y0 + state.hover.row * view.py;
    for (const [width, color] of [[3 * d, "rgba(0,0,0,.6)"], [1.5 * d, "#fff"]]) {
      ctx.beginPath();
      for (const s of [-1, 1]) {
        ctx.moveTo(x + s * 4 * d, y); ctx.lineTo(x + s * 11 * d, y);
        ctx.moveTo(x, y + s * 4 * d); ctx.lineTo(x, y + s * 11 * d);
      }
      ctx.lineWidth = width; ctx.strokeStyle = color; ctx.stroke();
    }
  }
}

function drawPanels() {
  const { pair, axis, slice, amount: t, mode } = state;
  if (!pair) return;
  const g = geometry(pair, axis);
  const outlines = state.contours && pair.fixedSeg;
  const fixed = extract(pair, pair.fixed, axis, slice), moving = extract(pair, pair.moving, axis, slice);
  const fixedSeg = outlines && extract(pair, pair.fixedSeg, axis, slice);
  $("#room").style.setProperty("--frame", frameAspect(pair, axis));

  const show = (key, paint, { method = null, movingSeg = null, target = false } = {}) => {
    const panel = PANELS[key];
    sizeCanvas(panel.base); sizeCanvas(panel.cursor);
    panel.message.hidden = true;
    const { ctx, view } = drawBitmap(panel.base, pair, g, toBitmap(g, paint));
    panel.view = view;
    if (method && state.grid) drawGrid(ctx, pair, method, axis, slice, view, t, 0.55);
    if (target && fixedSeg) drawContours(ctx, fixedSeg, view, FIXED_LINE);
    if (movingSeg) drawContours(ctx, movingSeg, view, MOVING_LINE);
  };
  const movingSeg = outlines && extract(pair, pair.movingSeg, axis, slice);
  show("fixed", PAINT.gray(fixed), { target: true });
  show("target", PAINT.gray(fixed), { target: true });
  show("moving", PAINT.gray(moving), { movingSeg });
  show("cmp-before", PAINT[mode](moving, fixed, g, null, 0), { movingSeg, target: true });
  for (const m of METHODS) {
    if (!pair.methods[m]) {
      for (const key of [m, `cmp-${m}`]) {
        const panel = PANELS[key];
        panel.view = null;
        panel.base.getContext("2d").clearRect(0, 0, panel.base.width, panel.base.height);
        panel.message.textContent = `${NAME[m]} has not been run on this pair.`;
        panel.message.hidden = false;
      }
      continue;
    }
    const image = warpSlice(pair, m, axis, slice, t);
    const seg = outlines && warpSlice(pair, m, axis, slice, t, true);
    const jac = mode === "jacobian" ? extract(pair, pair.methods[m].jac, axis, slice) : null;
    show(m, PAINT.gray(image), { method: m, movingSeg: seg });
    show(`cmp-${m}`, PAINT[mode](image, fixed, g, jac, t), { method: m, movingSeg: seg, target: true });
  }
  drawCursors();
}

// Many inputs can change within one frame; draw once.
let scheduled = false;
function redraw() {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => { scheduled = false; drawPanels(); });
}

function press(group, value) {
  for (const b of group.querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.value === String(value)));
}

function choices(group, items, onPick) {
  group.replaceChildren(...items.map(([value, label]) =>
    el("button", { type: "button", value, textContent: label, onclick: () => onPick(value) })));
}

function syncSlice() {
  const n = state.pair.shape[state.axis];
  $("#slice").max = n - 1;
  $("#slice").value = state.slice;
  $("#slice-out").textContent = `${state.slice + 1} of ${n}`;
}

function setAxis(axis) {
  state.axis = axis;
  state.slice = bestSlice(state.pair, axis);
  press($("#plane-control"), axis);
  syncSlice();
  redraw();
}

function setMode(mode) {
  state.mode = mode;
  for (const b of $("#mode-control").children) b.setAttribute("aria-pressed", String(b.dataset.mode === mode));
  $("#mode-note").textContent = MODES[mode];
  redraw();
}

function setAmount(t) {
  state.amount = t;
  $("#amount").value = Math.round(t * 100);
  redraw();
}

let playing = 0;
function playDeformation() {
  cancelAnimationFrame(playing);
  if (REDUCED_MOTION) { setAmount(state.amount < 1 ? 1 : 0); return; }
  const start = performance.now();
  const tick = (now) => {
    const u = Math.min(1, Math.max(0, (now - start - 500) / 2200));
    setAmount(u * u * (3 - 2 * u));
    if (u < 1) playing = requestAnimationFrame(tick);
  };
  playing = requestAnimationFrame(tick);
}

function showFailure(message) {
  for (const panel of Object.values(PANELS)) {
    panel.view = null;
    panel.message.textContent = message;
    panel.message.hidden = false;
  }
}

async function selectPair(ds, position, keepView = false) {
  const request = ++state.request, viz = ds.viz[position];
  press($("#pair-control"), position);
  $("#room").setAttribute("aria-busy", "true");
  let pair;
  try {
    pair = await loadPair(ds.id, viz.folder);
  } catch (error) {
    if (request === state.request) showFailure("This pair could not be loaded. Run python -m demo.export, then reload the page.");
    throw error;
  } finally {
    if (request === state.request) $("#room").removeAttribute("aria-busy");
  }
  if (request !== state.request) return;   // another choice was made while loading
  state.pair = pair;
  $("#pair-id").textContent = `File name: ${viz.pair_id}`;
  $("#contour-field").hidden = !pair.fixedSeg;
  $("#slice-field").hidden = pair.shape[0] === 1;
  $("#plane-field").hidden = pair.shape[0] === 1;
  setAxis(keepView ? state.axis : ds.view_axis ?? 0);
  renderPairScores(ds, pair, position);
  return pair;
}

async function selectDataset(id) {
  const ds = datasetById(id);
  if (!ds?.viz.length) return;
  state.dataset = id;
  cancelAnimationFrame(playing);
  setAmount(1);
  document.querySelector(`#tiles input[value="${id}"]`).checked = true;
  for (const row of document.querySelectorAll(".row")) row.classList.toggle("active", row.value === id);
  const text = textFor(ds);
  $("#about-title").textContent = `${text.name} (${text.source})`;
  $("#about-task").textContent = text.task;
  $("#about-look").textContent = text.look;
  choices($("#pair-control"), ds.viz.map((_, i) => [i, i + 1]), (i) => selectPair(ds, i, true));
  choices($("#plane-control"), (PLANES[id] ?? PLANES.default).map((label, i) => [i, label]), setAxis);
  // T1 and T2 differ in brightness, so the overlay cannot turn gray.
  setMode(id === "ixi" ? "checker" : state.mode === "checker" ? "overlay" : state.mode);
  return selectPair(ds, 0);
}

function setupViewer() {
  buildPanels();
  $("#mode-control").addEventListener("click", (e) => {
    const mode = e.target.closest("button")?.dataset.mode;
    if (mode) setMode(mode);
  });
  $("#slice").addEventListener("input", (e) => { state.slice = Number(e.target.value); syncSlice(); redraw(); });
  $("#amount").addEventListener("input", (e) => { cancelAnimationFrame(playing); setAmount(Number(e.target.value) / 100); });
  $("#play").addEventListener("click", playDeformation);
  $("#grid-toggle").addEventListener("change", (e) => { state.grid = e.target.checked; redraw(); });
  $("#contour-toggle").addEventListener("change", (e) => { state.contours = e.target.checked; redraw(); });
  new ResizeObserver(redraw).observe($("#result .trio"));
}

// ---------- metrics ----------
const cells = (tag, values) => values.map((v) => el(tag, { textContent: v }));
const methodHead = (m) => el("th", { scope: "col" }, [el("span", { className: `mark ${m}` }), NAME[m]]);

function renderPairScores(ds, pair, position) {
  const metric = metricFor(ds), text = textFor(ds);
  const scores = Object.fromEntries(METHODS.map((m) => [m, pair.methods[m]?.metrics ?? null]));
  const any = scores.rueckert ?? scores.dlir;
  $("#pair-scores-title").textContent = `Scores for the pair shown above: ${text.name}, pair ${position + 1}.`;
  const table = $("#pair-scores");
  table.replaceChildren(el("thead", {}, el("tr", {}, [
    el("th", { scope: "col", textContent: "Metric" }), el("th", { scope: "col", textContent: "Before" }),
    ...METHODS.map(methodHead)])));
  const body = el("tbody");
  const add = (name, help, before, value, better) => {
    const values = METHODS.map((m) => scores[m] && value(scores[m]));
    // Bold the better one, unless both print the same.
    const best = better && values.every((v) => v?.raw != null) && values[0].text !== values[1].text
      ? (better(values[0].raw, values[1].raw) ? 0 : 1) : -1;
    body.append(el("tr", {}, [
      el("th", { scope: "row" }, [name, el("span", { className: "help", textContent: help })]),
      el("td", { textContent: before }),
      ...values.map((v, i) => el("td", { textContent: v?.text ?? "–", className: i === best ? "best" : "" }))]));
  };
  const lower = (a, b) => a < b, higher = (a, b) => a > b;
  add(metric.name, metric.help, fmtScore(any?.primary_before, ds.primary),
      (s) => ({ raw: s.primary_after, text: fmtScore(s.primary_after, ds.primary) }),
      ds.primary.higher_is_better ? higher : lower);
  // NCC compares brightness directly, which means nothing between T1 and T2.
  if (ds.primary.key !== "ncc" && ds.id !== "ixi") {
    add(METRICS.ncc.name, METRICS.ncc.help, any?.ncc_before?.toFixed(3) ?? "–",
        (s) => ({ raw: s.ncc_after, text: s.ncc_after?.toFixed(3) ?? "–" }), higher);
  }
  add("Folding", FOLDING_HELP, "–", (s) => ({ raw: s.folding, text: fmtPercent(s.folding) }), lower);
  add("Run time", "Time to register this pair. Rueckert on a CPU, DLIR on a GPU, training not included."
      // The first pair of each run also pays for the GPU warm-up (about 0.3 s instead of 0.05 s).
      + (position === 0 ? " DLIR is slower on this first pair because the GPU was still warming up." : ""), "–",
      (s) => ({ raw: s.seconds, text: fmtSeconds(s.seconds) }), null);
  table.append(body);
  const s = ds.summary;
  $("#pair-scores-note").textContent = s.paired
    ? `One pair can mislead. Over all ${s.paired} scored pairs of this dataset, DLIR has the better ${metric.name} on ${s.dlir_wins}.`
    : "";
}

function removedShare(ds, method) {
  const before = ds.summary.before?.mean, after = ds.summary[method]?.primary?.mean;
  const perfect = metricFor(ds).perfect;
  return before == null || after == null || perfect == null ? null : 100 * (after - before) / (perfect - before);
}

function renderBoard() {
  const board = $("#board"), scored = index.datasets.filter((d) => d.summary.rueckert || d.summary.dlir);
  const share = new Map(scored.map((d) => [d.id, Object.fromEntries(METHODS.map((m) => [m, removedShare(d, m)]))]));
  const lowest = Math.min(0, ...[...share.values()].flatMap((s) => Object.values(s)).filter((v) => v != null));
  const from = lowest < 0 ? Math.floor(lowest / 10) * 10 : 0;
  const position = (v) => 100 * (v - from) / (100 - from);

  // Signed advantage of DLIR on the main metric, used only to group and sort.
  const advantage = (d) => {
    const s = share.get(d.id), a = d.summary.dlir?.primary?.mean, b = d.summary.rueckert?.primary?.mean;
    if (a == null || b == null) return null;
    return s.dlir != null ? s.dlir - s.rueckert : (d.primary.higher_is_better ? 1 : -1) * (a - b);
  };
  const groups = [
    ["DLIR scores better on average", scored.filter((d) => advantage(d) > 0).sort((a, b) => advantage(b) - advantage(a))],
    ["Rueckert scores better on average", scored.filter((d) => advantage(d) != null && advantage(d) <= 0).sort((a, b) => advantage(a) - advantage(b))],
    ["Only one method has been run", scored.filter((d) => advantage(d) == null)]];

  const axis = el("div", { className: "axis" }, [0, 25, 50, 75, 100].map((v) =>
    el("span", { textContent: `${v}%`, style: `left:${position(v)}%` })));
  board.append(el("div", { className: "board-head" }, [el("span"), axis,
    el("span", { textContent: "Average score" })]));

  for (const [title, members] of groups) {
    if (!members.length) continue;
    board.append(el("h4", { textContent: `${title}: ${members.length} ${members.length === 1 ? "dataset" : "datasets"}` }));
    for (const ds of members) {
      const s = share.get(ds.id), text = textFor(ds), values = METHODS.filter((m) => s[m] != null);
      const track = el("div", { className: "track" }, [0, 25, 50, 75, 100].map((v) =>
        el("i", { style: `left:${position(v)}%` })));
      if (values.length) {
        const ends = values.map((m) => position(s[m]));
        track.append(el("div", { className: "span", style: `left:${Math.min(...ends)}%;width:${Math.max(...ends) - Math.min(...ends)}%` }));
        for (const m of values) {
          track.append(el("span", { className: `mark ${m}`, style: `left:${position(s[m])}%`,
                                    title: `${NAME[m]} removes ${Math.round(s[m])}% of the mismatch` }));
        }
      } else {
        track.classList.add("empty");
        track.append(el("span", { textContent: "NMI has no perfect score to measure against" }));
      }
      const score = (m) => fmtScore(ds.summary[m]?.primary?.mean, ds.primary);
      const row = el("button", { type: "button", className: "row", value: ds.id, disabled: !ds.viz.length }, [
        el("span", { className: "row-name" }, [text.name, el("small", { textContent: text.source })]),
        track,
        el("span", { className: "row-scores" }, [
          el("span", {}, [el("span", { className: "mark rueckert" }), score("rueckert")]),
          el("span", {}, [el("span", { className: "mark dlir" }), score("dlir")]),
          el("small", { textContent: `${metricFor(ds).name}, before ${fmtScore(ds.summary.before?.mean, ds.primary)}.`
            + (ds.summary.paired ? ` DLIR better on ${ds.summary.dlir_wins} of ${ds.summary.paired} pairs.` : "") })])]);
      row.addEventListener("click", () => {
        selectDataset(ds.id);
        $("#room").scrollIntoView({ behavior: REDUCED_MOTION ? "auto" : "smooth" });
      });
      board.append(row);
    }
  }

  const table = $("#full-table");
  table.append(el("thead", {}, el("tr", {}, cells("th", ["Dataset", "Pairs", "Metric", "Before", "Rueckert", "DLIR",
    "Folding, Rueckert", "Folding, DLIR", "Time, Rueckert", "Time, DLIR"]))));
  table.append(el("tbody", {}, groups.flatMap(([, members]) => members).map((ds) => {
    const s = ds.summary, stat = (m, key) => s[m]?.[key]?.mean;
    return el("tr", {}, [el("th", { scope: "row", textContent: textFor(ds).source }),
      ...cells("td", [Math.max(...METHODS.map((m) => s[m]?.primary?.n ?? 0)), metricFor(ds).name,
        fmtScore(s.before?.mean, ds.primary), ...METHODS.map((m) => fmtScore(stat(m, "primary"), ds.primary)),
        ...METHODS.map((m) => fmtPercent(stat(m, "folding"))), ...METHODS.map((m) => fmtSeconds(stat(m, "seconds")))])]);
  })));

  const missing = index.datasets.filter((d) => !d.summary.rueckert || !d.summary.dlir).map((d) => textFor(d).source);
  $("#data-note").textContent = missing.length
    ? `Not complete yet: ${missing.join(", ")}. Run the benchmark for them, then python -m demo.export.` : "";
}

// ---------- navigation ----------
function setupNav() {
  const links = [...document.querySelectorAll("#nav a")];
  const targets = links.map((a) => $(a.getAttribute("href")));
  const update = () => {
    const line = innerHeight * 0.4;
    let current = 0;
    targets.forEach((t, i) => { if (t.getBoundingClientRect().top <= line) current = i; });
    links.forEach((a, i) => (i === current ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current")));
  };
  addEventListener("scroll", update, { passive: true });
  update();
}

// ---------- start ----------
async function start() {
  setupNav();
  try {
    const response = await fetch("data/index.json");
    if (!response.ok) throw new Error(response.statusText);
    index = await response.json();
  } catch {
    $("#dataset .sub").textContent = "There are no results to show yet. Run python -m demo.export from the repo folder, then reload this page.";
    for (const node of document.querySelectorAll("#room, #metrics, .hero-note, .paper figure")) node.hidden = true;
    return;
  }
  renderTiles();
  renderBoard();
  setupViewer();
  // Optional deep link: #dataset=acdc&mode=difference
  const params = new URLSearchParams(location.hash.slice(1));
  const available = [...ORDER.map(datasetById), ...index.datasets].filter((d) => d?.viz.length);
  if (!available.length) return;
  const wanted = available.find((d) => d.id === params.get("dataset"));
  // Open with a dataset both papers were run on, when there is one.
  const opening = available.find((d) => d.summary.rueckert && d.summary.dlir) ?? available[0];
  const pair = await selectDataset((wanted ?? opening).id);
  if (MODES[params.get("mode")]) setMode(params.get("mode"));
  if (wanted) $("#room").scrollIntoView({ behavior: "instant" });
  setupHero(pair && pair.dataset === opening.id ? pair : await loadPair(opening.id, opening.viz[0].folder), opening);
}
start();
