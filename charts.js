"use strict";
// Interactive charts on a 2D canvas, with no libraries: Surface3D (rotate, zoom,
// hover) and FanChart (hover).

const VIRIDIS = ["#440154", "#472d7b", "#3b528b", "#2c728e", "#21918c",
                 "#28ae80", "#5ec962", "#addc30", "#fde725"]
  .map(c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16)));

function viridis(t) {
  const u = Math.min(Math.max(t, 0), 1) * (VIRIDIS.length - 1);
  const i = Math.min(Math.floor(u), VIRIDIS.length - 2);
  const c = VIRIDIS[i].map((v, k) => Math.round(v + (u - i) * (VIRIDIS[i + 1][k] - v)));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

// Round tick positions inside [low, high].
function ticks(low, high, count) {
  const raw = (high - low) / count;
  if (!(raw > 0)) return [low];
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = power * [1, 2, 5, 10].find(m => m * power >= raw);
  const out = [];
  for (let v = Math.ceil(low / step) * step; v <= high + step * 1e-6; v += step) {
    out.push(Number(v.toFixed(10)));
  }
  return out;
}

// Match the canvas backing store to its displayed size. Returns null while hidden.
function prepare(canvas) {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return null;
  const ratio = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

function tooltip(ctx, width, height, x, y, lines) {
  ctx.font = "12px system-ui, sans-serif";
  const w = Math.max(...lines.map(l => ctx.measureText(l).width)) + 16;
  const h = lines.length * 17 + 10;
  const left = x + 14 + w > width ? Math.max(x - 14 - w, 0) : x + 14;
  const top = Math.min(Math.max(y - h / 2, 0), height - h);
  ctx.fillStyle = "rgba(255,255,255,0.96)";
  ctx.strokeStyle = "#999";
  ctx.lineWidth = 1;
  ctx.fillRect(left, top, w, h);
  ctx.strokeRect(left, top, w, h);
  ctx.fillStyle = "#1c1c1c";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  lines.forEach((l, i) => ctx.fillText(l, left + 8, top + 14 + i * 17));
}

const HOME = { azimuth: -40, elevation: 18, zoom: 1 };    // degrees

class Surface3D {
  // options.describe(x, y, z) returns the tooltip lines for one point.
  constructor(canvas, options) {
    this.canvas = canvas;
    this.options = options;
    this.view = { ...HOME };
    this.data = null;
    this.hover = null;
    this.pointers = new Map();
    canvas.tabIndex = 0;
    canvas.style.touchAction = "none";
    canvas.style.cursor = "grab";

    canvas.addEventListener("pointerdown", e => {
      canvas.focus({ preventScroll: true });
      canvas.setPointerCapture(e.pointerId);
      this.pointers.set(e.pointerId, [e.offsetX, e.offsetY]);
      canvas.style.cursor = "grabbing";
    });
    const release = e => {
      this.pointers.delete(e.pointerId);
      canvas.style.cursor = "grab";
    };
    canvas.addEventListener("pointerup", release);
    canvas.addEventListener("pointercancel", release);
    canvas.addEventListener("pointerleave", () => { this.hover = null; this.draw(); });
    canvas.addEventListener("pointermove", e => this.move(e));
    canvas.addEventListener("dblclick", () => this.setView(HOME));
    canvas.addEventListener("wheel", e => {
      if (document.activeElement !== canvas) return;       // let the page scroll until clicked
      e.preventDefault();
      this.scale(Math.exp(-e.deltaY * 0.0015));
    }, { passive: false });
    canvas.addEventListener("keydown", e => {
      const turn = { ArrowLeft: [-5, 0], ArrowRight: [5, 0], ArrowUp: [0, 5], ArrowDown: [0, -5] }[e.key];
      if (turn) this.rotate(...turn);
      else if (e.key === "+" || e.key === "=") this.scale(1.15);
      else if (e.key === "-") this.scale(1 / 1.15);
      else if (e.key === "0") this.setView(HOME);
      else return;
      e.preventDefault();
    });
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  // x: horizons, y: log returns, z[i][j]: density at x[i], y[j].
  setData(x, y, z) {
    this.data = { x, y, z, top: Math.max(...z.map(row => Math.max(...row))) || 1 };
    this.hover = null;
    this.draw();
  }

  setView(view) { Object.assign(this.view, view); this.draw(); }

  rotate(da, de) {
    this.setView({ azimuth: this.view.azimuth + da,
                   elevation: Math.min(Math.max(this.view.elevation + de, 0), 90) });
  }

  scale(factor) { this.setView({ zoom: Math.min(Math.max(this.view.zoom * factor, 0.4), 5) }); }

  move(e) {
    const last = this.pointers.get(e.pointerId);
    if (!last) {
      this.hover = [e.offsetX, e.offsetY];
      this.draw();
      return;
    }
    const now = [e.offsetX, e.offsetY];
    if (this.pointers.size === 2) {                        // pinch to zoom
      const other = [...this.pointers].find(([id]) => id !== e.pointerId)[1];
      const gap = p => Math.hypot(p[0] - other[0], p[1] - other[1]);
      if (gap(last) > 0) this.scale(gap(now) / gap(last));
    } else {
      this.hover = null;
      this.rotate(-(now[0] - last[0]) * 0.4, (now[1] - last[1]) * 0.4);
    }
    this.pointers.set(e.pointerId, now);
  }

  draw() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => { this.frame = null; this.render(); });
  }

  render() {
    const area = prepare(this.canvas);
    if (!area || !this.data) return;
    const { ctx, width, height } = area;
    const { x, y, z, top } = this.data;
    const a = this.view.azimuth * Math.PI / 180, e = this.view.elevation * Math.PI / 180;
    const ca = Math.cos(a), sa = Math.sin(a), ce = Math.cos(e), se = Math.sin(e);
    const size = Math.min(width / 3.4, height / 2.4) * this.view.zoom;
    const TALL = 1.0;

    // Box coordinates (u, v in [-1, 1], w in [0, TALL]) to screen x, y and depth.
    const project = (u, v, w) => {
      const h = w - TALL / 2;
      return [width / 2 + size * (-sa * u + ca * v),
              height / 2 - size * (-se * ca * u - se * sa * v + ce * h),
              ce * ca * u + ce * sa * v + se * h];
    };
    const unit = (value, list) => 2 * (value - list[0]) / (list[list.length - 1] - list[0]) - 1;
    const us = x.map(v => unit(v, x)), vs = y.map(v => unit(v, y));
    const points = z.map((row, i) => row.map((d, j) => project(us[i], vs[j], TALL * d / top)));

    const line = (p, q, color, w = 1) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = w;
      ctx.beginPath();
      ctx.moveTo(p[0], p[1]);
      ctx.lineTo(q[0], q[1]);
      ctx.stroke();
    };
    const text = (value, p, dx, dy, align = "center") => {
      ctx.fillStyle = "#333";
      ctx.textAlign = align;
      ctx.textBaseline = "middle";
      ctx.fillText(value, p[0] + dx, p[1] + dy);
    };

    // Floor, with grid lines at the ticks.
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
    corners.forEach(([u, v], i) => {
      const [u2, v2] = corners[(i + 1) % 4];
      line(project(u, v, 0), project(u2, v2, 0), "#999");
    });
    const xTicks = ticks(x[0], x[x.length - 1], 6), yTicks = ticks(y[0], y[y.length - 1], 5);
    for (const t of xTicks) line(project(unit(t, x), -1, 0), project(unit(t, x), 1, 0), "#e4e4e4");
    for (const t of yTicks) line(project(-1, unit(t, y), 0), project(1, unit(t, y), 0), "#e4e4e4");

    // The vertical axis stands on the leftmost corner.
    const [zu, zv] = corners.reduce((best, c) =>
      project(c[0], c[1], 0)[0] < project(best[0], best[1], 0)[0] ? c : best);
    line(project(zu, zv, 0), project(zu, zv, TALL), "#999");

    // Surface, far cells first.
    const cells = [];
    for (let i = 0; i < x.length - 1; i++) {
      for (let j = 0; j < y.length - 1; j++) {
        const q = [points[i][j], points[i + 1][j], points[i + 1][j + 1], points[i][j + 1]];
        cells.push({ q, depth: q[0][2] + q[1][2] + q[2][2] + q[3][2],
                     value: (z[i][j] + z[i + 1][j] + z[i + 1][j + 1] + z[i][j + 1]) / 4 });
      }
    }
    cells.sort((m, n) => m.depth - n.depth);
    ctx.lineJoin = "round";
    for (const cell of cells) {
      ctx.beginPath();
      cell.q.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
      ctx.closePath();
      ctx.fillStyle = viridis(cell.value / top);
      ctx.fill();
      ctx.strokeStyle = "rgba(0,0,0,0.22)";
      ctx.lineWidth = 0.5;
      ctx.stroke();
    }

    // Tick labels and titles, on whichever floor edge faces the viewer.
    ctx.font = "12px system-ui, sans-serif";
    const nearer = (p, q) => p[2] > q[2];
    const alongX = nearer(project(0, -1, 0), project(0, 1, 0)) ? -1 : 1;
    const alongY = nearer(project(-1, 0, 0), project(1, 0, 0)) ? -1 : 1;
    const outward = (p, q) => {
      const dx = p[0] - q[0], dy = p[1] - q[1], n = Math.hypot(dx, dy);
      return n > 1 ? [dx / n, dy / n] : [0, 1];
    };
    const ox = outward(project(0, alongX, 0), project(0, 0, 0));
    const oy = outward(project(alongY, 0, 0), project(0, 0, 0));
    const span = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
    if (span(project(-1, alongX, 0), project(1, alongX, 0)) > 110) {
      for (const t of xTicks) text(t, project(unit(t, x), alongX, 0), 14 * ox[0], 14 * ox[1]);
      text(this.options.xTitle, project(0, alongX, 0), 54 * ox[0], 54 * ox[1]);
    }
    if (span(project(alongY, -1, 0), project(alongY, 1, 0)) > 110) {
      for (const t of yTicks) text(t, project(alongY, unit(t, y), 0), 18 * oy[0], 18 * oy[1]);
      text(this.options.yTitle, project(alongY, 0, 0), 58 * oy[0], 58 * oy[1]);
    }
    if (this.view.elevation < 75) {
      for (const t of ticks(0, top, 4)) {
        const p = project(zu, zv, TALL * t / top);
        line(p, [p[0] - 4, p[1]], "#999");
        text(t, p, -8, 0, "right");
      }
      text("Density", project(zu, zv, TALL), 0, -14);
    }

    if (this.hover) this.readout(ctx, width, height, points);
  }

  // Highlight the two slices through the point under the pointer and describe it.
  readout(ctx, width, height, points) {
    const [mx, my] = this.hover;
    let best = null;
    points.forEach((row, i) => row.forEach((p, j) => {
      const d = Math.hypot(p[0] - mx, p[1] - my);
      if (d > 14) return;
      // Among points under the pointer, take the one nearest the viewer.
      if (!best || p[2] > best.depth) best = { i, j, depth: p[2], p };
    }));
    if (!best) return;
    const path = list => {
      ctx.beginPath();
      list.forEach((p, k) => k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
      ctx.strokeStyle = "#d1002c";
      ctx.lineWidth = 1.6;
      ctx.stroke();
    };
    path(points[best.i]);
    path(points.map(row => row[best.j]));
    ctx.beginPath();
    ctx.arc(best.p[0], best.p[1], 4.5, 0, 2 * Math.PI);
    ctx.fillStyle = "#d1002c";
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2;
    ctx.stroke();
    const { x, y, z } = this.data;
    tooltip(ctx, width, height, best.p[0], best.p[1],
            this.options.describe(x[best.i], y[best.j], z[best.i][best.j]));
  }
}

const BANDS = [[0, 6, 0.15, "98% range"], [1, 5, 0.25, "90% range"], [2, 4, 0.45, "50% range"]];

class FanChart {
  constructor(canvas, money) {
    this.canvas = canvas;
    this.money = money;
    this.data = null;
    this.hover = null;
    canvas.addEventListener("pointermove", e => { this.hover = e.offsetX; this.render(); });
    canvas.addEventListener("pointerdown", e => { this.hover = e.offsetX; this.render(); });
    canvas.addEventListener("pointerleave", () => { this.hover = null; this.render(); });
    new ResizeObserver(() => this.render()).observe(canvas);
  }

  // history: {dates, closes}; fan: prices[h - 1] = the seven percentiles h days ahead.
  setData(history, fan) {
    const last = history.closes[history.closes.length - 1];
    this.data = { history, ahead: [Array(7).fill(last), ...fan] };
    this.hover = null;
    this.render();
  }

  render() {
    const area = prepare(this.canvas);
    if (!area || !this.data) return;
    const { ctx, width, height } = area;
    const { history, ahead } = this.data;
    const past = history.closes.length - 1, future = ahead.length - 1;
    const values = history.closes.concat(ahead.flat());
    let low = Math.min(...values), high = Math.max(...values);
    const pad = 0.04 * (high - low) || 1;
    low -= pad;
    high += pad;
    const left = 62, right = width - 10, top = 30, bottom = height - 36;
    const px = day => left + (right - left) * (day + past) / (past + future);
    const py = v => bottom - (bottom - top) * (v - low) / (high - low);
    const path = list => list.forEach(([d, v], k) =>
      k ? ctx.lineTo(px(d), py(v)) : (ctx.moveTo(px(d), py(v))));

    ctx.font = "12px system-ui, sans-serif";
    ctx.lineWidth = 1;
    ctx.textBaseline = "middle";
    for (const t of ticks(low, high, 5)) {
      ctx.strokeStyle = "#eee";
      ctx.beginPath();
      ctx.moveTo(left, py(t));
      ctx.lineTo(right, py(t));
      ctx.stroke();
      ctx.fillStyle = "#555";
      ctx.textAlign = "right";
      ctx.fillText(t.toLocaleString("en-US"), left - 8, py(t));
    }
    ctx.textAlign = "center";
    for (const t of ticks(-past, future, width > 500 ? 8 : 4)) ctx.fillText(t, px(t), bottom + 12);
    ctx.fillText(`Trading days from ${history.dates[past]}`, (left + right) / 2, bottom + 28);

    for (const [lo, hi, alpha] of BANDS) {
      ctx.beginPath();
      path(ahead.map((q, d) => [d, q[hi]]));
      for (let d = future; d >= 0; d--) ctx.lineTo(px(d), py(ahead[d][lo]));
      ctx.closePath();
      ctx.fillStyle = `rgba(42,120,142,${alpha})`;
      ctx.fill();
    }
    const stroke = (list, color, w) => {
      ctx.beginPath();
      path(list);
      ctx.strokeStyle = color;
      ctx.lineWidth = w;
      ctx.stroke();
    };
    stroke(history.closes.map((v, i) => [i - past, v]), "#222", 1.2);
    stroke(ahead.map((q, d) => [d, q[3]]), "#2a788e", 1.6);

    let key = left;
    ctx.textAlign = "left";
    for (const [label, color] of [["close", "#222"], ["median", "#2a788e"],
                                  ["50%", "rgba(42,120,142,0.75)"], ["90%", "rgba(42,120,142,0.45)"],
                                  ["98%", "rgba(42,120,142,0.18)"]]) {
      ctx.fillStyle = color;
      ctx.fillRect(key, 8, 14, label === "close" || label === "median" ? 3 : 10);
      ctx.fillStyle = "#333";
      ctx.fillText(label, key + 19, 12);
      key += 19 + ctx.measureText(label).width + 16;
    }

    if (this.hover === null) return;
    const day = Math.min(Math.max(Math.round((this.hover - left) / (right - left) * (past + future)) - past,
                                  -past), future);
    ctx.strokeStyle = "#888";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(px(day), top);
    ctx.lineTo(px(day), bottom);
    ctx.stroke();
    const m = this.money;
    const q = ahead[Math.max(day, 0)];
    const lines = day <= 0
      ? [history.dates[past + day], `close ${m(history.closes[past + day])}`]
      : [`${day} trading day${day > 1 ? "s" : ""} ahead`, `median ${m(q[3])}`,
         `50%: ${m(q[2])} to ${m(q[4])}`, `90%: ${m(q[1])} to ${m(q[5])}`, `98%: ${m(q[0])} to ${m(q[6])}`];
    tooltip(ctx, width, height, px(day), (top + bottom) / 2, lines);
  }
}
