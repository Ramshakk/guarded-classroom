// Live whiteboard: draws verified commands from the server onto a canvas that is
// mapped onto the Blender "WhiteboardScreen" mesh. Every item is revealed
// progressively, like a marker writing, and plots/trajectories animate.
import * as THREE from "three";

const W = 2048, H = 1024;
const INK = "#1f2a44", BLUE = "#1d4ed8", RED = "#c0392b", GREEN = "#15803d";
const FONT = "'Patrick Hand', 'Comic Sans MS', cursive";
const TEXT_SCALE = 1.45;   // the board is seen from the back row: write big
const EQ_SCALE = 1.2;
const ATOM = { H: { c: "#f8fafc", r: 36 }, O: { c: "#e11d48", r: 56 }, Na: { c: "#8b5cf6", r: 68 },
               C: { c: "#334155", r: 52 }, Cl: { c: "#22c55e", r: 60 }, N: { c: "#3b82f6", r: 52 } };

async function latexImage(latex, color = INK) {
  if (!window.MathJax || !MathJax.tex2svgPromise) {
    await new Promise((r) => { const iv = setInterval(() => { if (window.MathJax?.tex2svgPromise) { clearInterval(iv); r(); } }, 100); });
  }
  const node = await MathJax.tex2svgPromise(latex, { display: true });
  const svg = node.querySelector("svg");
  let xml = new XMLSerializer().serializeToString(svg).replace(/currentColor/g, color);
  const exW = parseFloat(svg.getAttribute("width")), exH = parseFloat(svg.getAttribute("height"));
  const blob = new Blob([xml], { type: "image/svg+xml" });
  const url = URL.createObjectURL(blob);
  const img = new Image();
  await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = url; });
  return { img, aspect: exW / exH, exH };
}

export class Whiteboard {
  constructor(mesh, light = null) {
    this.canvas = document.createElement("canvas");
    this.canvas.width = W; this.canvas.height = H;
    this.ctx = this.canvas.getContext("2d");
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.flipY = false;                       // glTF UV convention
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.anisotropy = 8;
    if (mesh) {
      mesh.material = light && light.map
        ? new THREE.MeshBasicMaterial({ map: this.texture, lightMap: light.map, lightMapIntensity: light.intensity })
        : new THREE.MeshStandardMaterial({ map: this.texture, roughness: 0.32, metalness: 0.0 });
    }
    this.items = [];          // drawn items: {draw(ctx, progress), dur, start, bbox}
    this.queue = Promise.resolve();
    this.nextY = 0.2;
    document.fonts?.load(`64px ${FONT}`);
  }

  // ------------------------------------------------------------ commands
  apply(commands) {
    // build items in order; LaTeX needs async rendering so chain them
    for (const cmd of commands) this.queue = this.queue.then(() => this._add(cmd)).catch(console.error);
  }

  async _add(cmd) {
    const now = () => performance.now() / 1000;
    const startAfter = Math.max(now(), ...this.items.map((i) => i.start + i.dur));
    const push = (item) => { item.start = startAfter; this.items.push(item); return item; };
    switch (cmd.type) {
      case "clear":
        this.items = []; this.nextY = 0.2; break;
      case "title":
        this.items = this.items.filter((i) => i.kind !== "title");   // one title at a time
        push(Object.assign(this._textItem(cmd.text, 0.5, 0.1, 0.06, INK, "center", true), { kind: "title" })); break;
      case "text": {
        const y = cmd.y ?? this._flow(0.08);
        push(this._textItem(cmd.text, cmd.x ?? 0.05, y, cmd.size ?? 0.055, cmd.color || INK, "left"));
        break;
      }
      case "equation": {
        const y = cmd.y ?? this._flow(0.12);
        push(await this._latexItem(cmd.latex, cmd.x ?? 0.05, y, cmd.size ?? 0.085, INK));
        break;
      }
      case "steps": {
        let y = cmd.y ?? this._flow(0.1);
        for (let i = 0; i < cmd.steps.length; i++) {
          const item = await this._latexItem(cmd.steps[i], cmd.x ?? 0.05, y, 0.07, i === cmd.steps.length - 1 ? BLUE : INK);
          item.start = Math.max(now(), ...this.items.map((it) => it.start + it.dur));
          this.items.push(item);
          y += 0.07 * EQ_SCALE * 1.3;
        }
        if (cmd.verified) {
          const tick = this._textItem("✓ checked", (cmd.x ?? 0.05) + 0.42, y - 0.07 * EQ_SCALE * 1.3, 0.04, GREEN, "left");
          tick.start = Math.max(now(), ...this.items.map((it) => it.start + it.dur));
          this.items.push(tick);
        }
        this.nextY = y;
        break;
      }
      case "plot": push(this._plotItem(cmd)); break;
      case "projectile": push(this._projectileItem(cmd)); break;
      case "reaction": push(await this._reactionItem(cmd)); break;
      case "highlight": {
        const target = this.items[cmd.index];
        if (target?.bbox) push(this._highlightItem(target.bbox));
        break;
      }
    }
  }

  _flow(step) { const y = this.nextY; this.nextY += step; return y; }

  _textItem(text, x, y, size, color, align = "left", underline = false) {
    const px = size * H * TEXT_SCALE;
    const ctx = this.ctx;
    ctx.font = `${px}px ${FONT}`;
    const w = ctx.measureText(text).width;
    const X = align === "center" ? x * W - w / 2 : x * W;
    const Y = y * H;
    if (align !== "center") this.nextY = Math.max(this.nextY, y + size * TEXT_SCALE * 1.4);
    return {
      dur: Math.min(0.25 + text.length * 0.035, 2.2), bbox: [X, Y - px, w, px * 1.3],
      draw: (c, p) => {
        c.save();
        c.beginPath(); c.rect(X - 4, Y - px * 1.1, (w + 8) * p, px * 1.5); c.clip();
        c.font = `${px}px ${FONT}`; c.fillStyle = color; c.textBaseline = "alphabetic";
        c.strokeStyle = color; c.lineWidth = Math.max(1.5, px / 30); c.lineJoin = "round";
        c.strokeText(text, X, Y); c.fillText(text, X, Y);   // stroke thickens the marker line
        if (underline) { c.strokeStyle = color; c.lineWidth = 4; c.beginPath(); c.moveTo(X, Y + 12); c.lineTo(X + w, Y + 12); c.stroke(); }
        c.restore();
      },
    };
  }

  async _latexItem(latex, x, y, size, color) {
    const { img, aspect } = await latexImage(latex, color);
    const h = size * H * EQ_SCALE, w = h * aspect;
    const X = x * W, Y = y * H - h * 0.75;
    this.nextY = Math.max(this.nextY, y + size * EQ_SCALE * 1.3);
    return {
      dur: Math.min(0.4 + latex.length * 0.03, 2.4), bbox: [X, Y, w, h],
      draw: (c, p) => {
        c.save(); c.beginPath(); c.rect(X - 4, Y - 6, (w + 8) * p, h + 12); c.clip();
        c.drawImage(img, X, Y, w, h); c.restore();
      },
    };
  }

  _axes(c, box, xmin, xmax, ymin, ymax, labelX = "x", labelY = "y") {
    const [bx, by, bw, bh] = box;
    const X = (v) => bx + (v - xmin) / (xmax - xmin) * bw;
    const Y = (v) => by + bh - (v - ymin) / (ymax - ymin) * bh;
    c.strokeStyle = "#94a3b8"; c.lineWidth = 2;
    c.font = `42px ${FONT}`; c.fillStyle = "#475569";
    const stepX = niceStep(xmax - xmin), stepY = niceStep(ymax - ymin);
    for (let v = Math.ceil(xmin / stepX) * stepX; v <= xmax + 1e-9; v += stepX) {
      c.globalAlpha = 0.35; c.beginPath(); c.moveTo(X(v), by); c.lineTo(X(v), by + bh); c.stroke();
      c.globalAlpha = 1; c.fillText(fmt(v), X(v) - 8, Math.min(Math.max(Y(0) + 34, by + 30), by + bh + 34));
    }
    for (let v = Math.ceil(ymin / stepY) * stepY; v <= ymax + 1e-9; v += stepY) {
      c.globalAlpha = 0.35; c.beginPath(); c.moveTo(bx, Y(v)); c.lineTo(bx + bw, Y(v)); c.stroke();
      c.globalAlpha = 1; if (Math.abs(v) > 1e-9) c.fillText(fmt(v), Math.max(X(0), bx) - 50, Y(v) + 10);
    }
    c.strokeStyle = INK; c.lineWidth = 4;
    if (ymin <= 0 && ymax >= 0) { c.beginPath(); c.moveTo(bx, Y(0)); c.lineTo(bx + bw, Y(0)); c.stroke(); }
    if (xmin <= 0 && xmax >= 0) { c.beginPath(); c.moveTo(X(0), by); c.lineTo(X(0), by + bh); c.stroke(); }
    c.fillStyle = INK; c.font = `48px ${FONT}`;
    c.fillText(labelX, bx + bw + 12, Math.min(Math.max(Y(0), by), by + bh) + 10);
    c.fillText(labelY, Math.min(Math.max(X(0), bx), bx + bw) - 10, by - 14);
    return { X, Y };
  }

  _plotItem(cmd) {
    const pts = cmd.points;
    const ys = pts.map((p) => p[1]);
    let ymin = Math.min(0, ...ys), ymax = Math.max(0, ...ys);
    const pad = (ymax - ymin) * 0.1 || 1; ymin -= pad; ymax += pad;
    const alone = this.items.every((i) => i.kind === "title");   // nothing else on the board: draw it big
    const box = alone ? [W * 0.2, H * 0.2, W * 0.6, H * 0.68] : [W * 0.52, H * 0.2, W * 0.42, H * 0.66];
    return {
      kind: "plot", dur: 2.4, bbox: box,
      draw: (c, p) => {
        const { X, Y } = this._axes(c, box, cmd.xmin, cmd.xmax, ymin, ymax);
        const n = Math.max(2, Math.floor(pts.length * Math.min(1, p * 1.15)));
        c.save(); c.beginPath(); c.rect(...box); c.clip();
        c.strokeStyle = BLUE; c.lineWidth = 10; c.lineJoin = "round"; c.beginPath();
        pts.slice(0, n).forEach(([x, y], i) => (i ? c.lineTo(X(x), Y(y)) : c.moveTo(X(x), Y(y))));
        c.stroke(); c.restore();
        c.fillStyle = BLUE; c.font = `56px ${FONT}`; c.fillText(cmd.label, box[0] + 16, box[1] + 60);
        if (p >= 1) for (const r of cmd.roots || []) {
          c.fillStyle = RED; c.beginPath(); c.arc(X(r), Y(0), 17, 0, Math.PI * 2); c.fill();
          c.font = `50px ${FONT}`; c.fillText(`x = ${fmt(r)}`, X(r) - 60, Y(0) - 34);
        }
      },
    };
  }

  _projectileItem(cmd) {
    const pts = cmd.points;
    const xmax = Math.max(...pts.map((p) => p[0])) * 1.08, ymax = Math.max(...pts.map((p) => p[1])) * 1.35 || 1;
    const box = [W * 0.08, H * 0.2, W * 0.84, H * 0.62];
    const colors = [BLUE, RED, GREEN];
    const colour = colors[this.items.filter((i) => i.kind === "projectile").length % 3];
    return {
      kind: "projectile", dur: Math.max(2.2, cmd.flight_time * 0.9), bbox: box,
      draw: (c, p) => {
        const { X, Y } = this._axes(c, box, 0, xmax, 0, ymax, "distance (m)", "height (m)");
        const n = Math.max(2, Math.floor(pts.length * p));
        c.setLineDash([14, 12]); c.strokeStyle = colour; c.lineWidth = 6; c.beginPath();
        pts.slice(0, n).forEach(([x, y], i) => (i ? c.lineTo(X(x), Y(y)) : c.moveTo(X(x), Y(y))));
        c.stroke(); c.setLineDash([]);
        const [bx, byy] = pts[n - 1];
        c.fillStyle = colour; c.beginPath(); c.arc(X(bx), Y(byy), 18, 0, Math.PI * 2); c.fill();
        if (p >= 1) {
          c.font = `46px ${FONT}`; c.fillStyle = colour;
          const peak = pts.reduce((a, b) => (b[1] > a[1] ? b : a));
          c.fillText(`${cmd.angle}°, ${cmd.speed} m/s: range ${cmd.range} m, height ${cmd.max_height} m`,
                     X(peak[0]) - 260, Y(peak[1]) - 30);
        }
      },
    };
  }

  async _reactionItem(cmd) {
    const eq = await latexImage(cmd.equation, INK);
    const box = [W * 0.04, H * 0.18, W * 0.92, H * 0.62];
    const bubbles = Array.from({ length: 26 }, () => ({ x: 0.62 + Math.random() * 0.33, s: 0.5 + Math.random(), r: 6 + Math.random() * 12 }));
    return {
      dur: 4.5, bbox: box, animate: true,
      draw: (c, p, t) => {
        const ph = ease(Math.min(1, Math.max(0, (p - 0.15) / 0.6)));
        const P = (a) => [box[0] + a.x * box[2], box[1] + a.y * box[3]];
        // water surface
        c.fillStyle = "rgba(59,130,246,0.10)"; c.fillRect(box[0], box[1] + box[3] * 0.48, box[2], box[3] * 0.52);
        c.strokeStyle = "rgba(59,130,246,0.6)"; c.lineWidth = 3; c.beginPath();
        for (let x = 0; x <= box[2]; x += 20) c.lineTo(box[0] + x, box[1] + box[3] * 0.48 + Math.sin(x / 40 + t * 3) * 5);
        c.stroke();
        // arrow
        c.strokeStyle = INK; c.lineWidth = 5; c.beginPath();
        c.moveTo(box[0] + box[2] * 0.5, box[1] + box[3] * 0.25); c.lineTo(box[0] + box[2] * 0.56, box[1] + box[3] * 0.25); c.stroke();
        c.beginPath(); c.moveTo(box[0] + box[2] * 0.56, box[1] + box[3] * 0.25);
        c.lineTo(box[0] + box[2] * 0.545, box[1] + box[3] * 0.21); c.moveTo(box[0] + box[2] * 0.56, box[1] + box[3] * 0.25);
        c.lineTo(box[0] + box[2] * 0.545, box[1] + box[3] * 0.29); c.stroke();
        const drawMol = (atoms, bonds, alpha) => {
          c.globalAlpha = alpha;
          c.strokeStyle = "#475569"; c.lineWidth = 12;
          for (const [i, j] of bonds) { const [x1, y1] = P(atoms[i]); const [x2, y2] = P(atoms[j]); c.beginPath(); c.moveTo(x1, y1); c.lineTo(x2, y2); c.stroke(); }
          for (const a of atoms) {
            const [x, y] = P(a); const s = ATOM[a.el] || { c: "#94a3b8", r: 44 };
            c.fillStyle = s.c; c.strokeStyle = INK; c.lineWidth = 4;
            c.beginPath(); c.arc(x, y, s.r, 0, Math.PI * 2); c.fill(); c.stroke();
            c.fillStyle = a.el === "H" ? INK : "#fff"; c.font = `bold ${Math.round(s.r * 0.8)}px Inter, sans-serif`;
            c.textAlign = "center"; c.fillText(a.el, x, y + s.r * 0.28); c.textAlign = "left";
          }
          c.globalAlpha = 1;
        };
        // reactants stay on the left (fading a little), products build on the right
        drawMol(cmd.before, cmd.bonds_before, 1 - 0.45 * ph);
        if (ph > 0) drawMol(cmd.after, cmd.bonds_after, ph);
        c.fillStyle = "#475569"; c.font = `40px ${FONT}`;
        c.fillText("before", box[0] + box[2] * 0.20, box[1] + box[3] * 0.10);
        if (ph > 0.2) c.fillText("after", box[0] + box[2] * 0.72, box[1] + box[3] * 0.10);
        if (cmd.effects?.includes("bubbles") && ph > 0.4) {
          c.strokeStyle = "rgba(29,78,216,0.7)"; c.lineWidth = 3;
          for (const b of bubbles) {
            const yy = box[1] + box[3] * (0.95 - ((t * 0.25 * b.s) % 0.5));
            c.beginPath(); c.arc(box[0] + b.x * box[2], yy, b.r, 0, Math.PI * 2); c.stroke();
          }
        }
        if (cmd.effects?.includes("heat") && ph > 0.4) {
          c.fillStyle = `rgba(249,115,22,${0.12 + 0.08 * Math.sin(t * 6)})`;
          c.beginPath(); c.arc(box[0] + box[2] * 0.72, box[1] + box[3] * 0.55, 130, 0, Math.PI * 2); c.fill();
          c.fillStyle = "#ea580c"; c.font = `34px ${FONT}`; c.fillText("heat released", box[0] + box[2] * 0.66, box[1] + box[3] * 0.35);
        }
        // equation and caption
        const eh = H * 0.075, ew = eh * eq.aspect;
        c.drawImage(eq.img, W / 2 - ew / 2, H * 0.84, ew, eh);
        c.fillStyle = "#334155"; c.font = `34px ${FONT}`; c.textAlign = "center";
        c.fillText(cmd.caption, W / 2, H * 0.965); c.textAlign = "left";
      },
    };
  }

  _highlightItem([x, y, w, h]) {
    return {
      dur: 0.6,
      draw: (c, p) => {
        c.strokeStyle = "rgba(234,88,12,0.9)"; c.lineWidth = 6;
        c.beginPath(); c.ellipse(x + w / 2, y + h / 2, (w / 2 + 30) * p, h / 2 + 22, 0, 0, Math.PI * 2); c.stroke();
      },
    };
  }

  // ------------------------------------------------------------ render
  render() {
    const c = this.ctx, now = performance.now() / 1000;
    c.fillStyle = "#fbfbf8"; c.fillRect(0, 0, W, H);
    for (const it of this.items) {
      const p = Math.max(0, Math.min(1, (now - it.start) / it.dur));
      if (p > 0) it.draw(c, p, now);
    }
    this.texture.needsUpdate = true;
  }
}

function niceStep(range) {
  const raw = range / 6, mag = 10 ** Math.floor(Math.log10(raw)), n = raw / mag;
  return (n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10) * mag;
}
function fmt(v) { return Math.abs(v - Math.round(v)) < 1e-6 ? String(Math.round(v)) : v.toFixed(1); }
function ease(t) { return t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2; }
