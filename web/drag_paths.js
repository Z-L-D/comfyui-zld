// Drag Paths: draw motion paths on top of the first frame.
//
// The node's "drags" input (type ZLD_DRAGS) is drawn by this widget. Its value is JSON:
//   {"drags": [{"points": [[x, y, t], ...], "radius": 0.08, "start": 0, "end": 1, "scale": 1}], "hold": [[x, y], ...]}
// x, y are fractions of the picture, t is seconds since the stroke began, radius is a fraction of the width.
// The picture behind the paths is the one shown by the node wired into "image".

import { app } from "../../scripts/app.js";

const NODE = "DragPaths";
const BAR_H = 58;

const colour = (i, a = 1) => `hsla(${((i * 137.508 + 20) % 360).toFixed(1)}, 85%, 60%, ${a})`;
const num = (v, d) => (Number.isFinite(Number(v)) ? Number(v) : d);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

class DragEditor {
    constructor(node, name) {
        this.node = node;
        this.drags = [];
        this.hold = [];
        this.sel = -1;
        this.stroke = null;
        this.moving = null;
        this.playing = 0;
        const root = document.createElement("div");
        root.style.cssText = "display:flex;flex-direction:column;gap:4px;width:100%;height:100%;box-sizing:border-box;font:11px sans-serif;color:var(--input-text,#ddd)";
        const bar = document.createElement("div");
        bar.style.cssText = `display:flex;flex-wrap:wrap;gap:4px 8px;align-items:center;height:${BAR_H - 4}px;overflow:hidden`;
        const mk = (label, title, fn) => {
            const b = document.createElement("button");
            b.textContent = label; b.title = title;
            b.style.cssText = "font:11px sans-serif;padding:2px 8px;border-radius:4px;border:1px solid var(--border-color,#555);background:var(--comfy-input-bg,#222);color:inherit;cursor:pointer;white-space:nowrap";
            b.addEventListener("pointerdown", (e) => e.stopPropagation());
            b.addEventListener("click", (e) => { e.stopPropagation(); fn(); });
            bar.appendChild(b);
            return b;
        };
        const slider = (label, title, key, min, max, step, def) => {
            const wrap = document.createElement("label");
            wrap.title = title;
            wrap.style.cssText = "display:flex;gap:3px;align-items:center;white-space:nowrap";
            const s = document.createElement("input");
            s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = def;
            s.style.cssText = "width:62px";
            s.addEventListener("pointerdown", (e) => e.stopPropagation());
            s.addEventListener("input", () => { const d = this.drags[this.sel]; if (d) { d[key] = Number(s.value); this.changed(); } });
            wrap.append(label, s);
            bar.appendChild(wrap);
            this.sliders[key] = s;
        };
        this.sliders = {};
        mk("Undo", "Remove the last path", () => { this.drags.pop(); this.sel = this.drags.length - 1; this.changed(); });
        mk("Delete", "Remove the selected path", () => { if (this.sel >= 0) this.drags.splice(this.sel, 1); this.sel = Math.min(this.sel, this.drags.length - 1); this.changed(); });
        mk("Clear", "Remove every path and hold point", () => { this.drags = []; this.hold = []; this.sel = -1; this.changed(); });
        this.playBtn = mk("Play", "Preview the motion", () => this.play());
        slider("size", "Size of the moving patch (radius, share of the picture width)", "radius", 0.01, 0.4, 0.005, 0.08);
        slider("start", "When the motion starts (share of the clip)", "start", 0, 1, 0.01, 0);
        slider("end", "When the motion ends (share of the clip)", "end", 0, 1, 0.01, 1);
        slider("grow", "Size at the end compared with the start", "scale", 0.25, 4, 0.05, 1);
        this.canvas = document.createElement("canvas");
        this.canvas.tabIndex = 0;
        this.canvas.style.cssText = "width:100%;flex:1;min-height:80px;touch-action:none;cursor:crosshair;outline:none;border-radius:4px;background:#111";
        this.canvas.title = "Drag to draw a path. Click a start dot to select it, drag it to move the path. Shift + click pins a point that must stay still.";
        root.append(bar, this.canvas);
        this.canvas.addEventListener("pointerdown", (e) => this.down(e));
        this.canvas.addEventListener("pointermove", (e) => this.move(e));
        this.canvas.addEventListener("pointerup", (e) => this.up(e));
        this.canvas.addEventListener("pointercancel", (e) => this.up(e));
        this.canvas.addEventListener("keydown", (e) => {
            if (e.key !== "Delete" && e.key !== "Backspace") return;
            e.stopPropagation(); e.preventDefault();
            if (this.sel >= 0) { this.drags.splice(this.sel, 1); this.sel = -1; this.changed(); }
        });
        new ResizeObserver(() => this.draw()).observe(this.canvas);
        const self = this;
        this.widget = node.addDOMWidget(name, "ZLD_DRAGS", root, {
            getValue() { return self.value(); },
            setValue(v) { self.load(v); },
            getMinHeight() { return self.height(); },
            margin: 4,
        });
    }

    size() {
        const w = (this.node.widgets || []).find((x) => x.name === "width")?.value;
        const h = (this.node.widgets || []).find((x) => x.name === "height")?.value;
        return [num(w, 704), num(h, 384)];
    }

    height() { return BAR_H + 200; }

    value() { return JSON.stringify({ drags: this.drags, hold: this.hold }); }

    load(v) {
        let d = {};
        try { d = typeof v === "string" && v ? JSON.parse(v) : (v || {}); } catch { d = {}; }
        const pts = (p) => (Array.isArray(p) ? p : []).filter((q) => Array.isArray(q) && q.length >= 2).map((q) => q.slice(0, 3).map((a) => num(a, 0)));
        this.drags = (Array.isArray(d.drags) ? d.drags : []).filter((x) => x && Array.isArray(x.points)).map((x) => ({
            points: pts(x.points), radius: num(x.radius, 0.08), start: num(x.start, 0), end: num(x.end, 1), scale: num(x.scale, 1),
        })).filter((x) => x.points.length);
        this.hold = pts(d.hold);
        this.sel = this.drags.length - 1;
        this.syncSliders();
        this.draw();
    }

    syncSliders() {
        const d = this.drags[this.sel];
        for (const [k, s] of Object.entries(this.sliders)) { s.disabled = !d; if (d) s.value = d[k]; }
    }

    changed() { this.syncSliders(); this.draw(); this.node.graph?.change?.(); }

    // picture rectangle inside the canvas (letterboxed)
    rect() {
        const [w, h] = this.size(), cw = this.canvas.clientWidth, ch = this.canvas.clientHeight;
        const s = Math.min(cw / w, ch / h);
        return [(cw - w * s) / 2, (ch - h * s) / 2, w * s, h * s];
    }

    at(e) {
        const b = this.canvas.getBoundingClientRect(), [x, y, w, h] = this.rect();
        const k = this.canvas.clientWidth / Math.max(b.width, 1);      // the graph may be zoomed
        return [((e.clientX - b.left) * k - x) / w, ((e.clientY - b.top) * k - y) / h];
    }

    hit(p) {
        const [, , w, h] = this.rect();
        let best = -1, bd = 12;
        this.drags.forEach((d, i) => {
            const dd = Math.hypot((d.points[0][0] - p[0]) * w, (d.points[0][1] - p[1]) * h);
            if (dd < bd) { bd = dd; best = i; }
        });
        return best;
    }

    down(e) {
        if (e.button) return;
        e.stopPropagation(); e.preventDefault();
        this.canvas.focus({ preventScroll: true });
        const p = this.at(e);
        if (p[0] < 0 || p[0] > 1 || p[1] < 0 || p[1] > 1) return;
        if (e.shiftKey) {
            const [, , w, h] = this.rect();
            const i = this.hold.findIndex((q) => Math.hypot((q[0] - p[0]) * w, (q[1] - p[1]) * h) < 8);
            if (i >= 0) this.hold.splice(i, 1); else this.hold.push(p);
            this.changed();
            return;
        }
        this.canvas.setPointerCapture(e.pointerId);
        const i = this.hit(p);
        if (i >= 0) { this.sel = i; this.moving = p; this.syncSliders(); this.draw(); return; }
        const last = this.drags[this.sel];
        this.stroke = { points: [[...p, 0]], radius: last ? last.radius : 0.08, start: 0, end: 1, scale: 1 };
        this.t0 = performance.now();
        this.drags.push(this.stroke);
        this.sel = this.drags.length - 1;
        this.syncSliders();
        this.draw();
    }

    move(e) {
        if (!this.stroke && !this.moving) return;
        e.stopPropagation();
        const p = this.at(e);
        if (this.moving) {
            for (const q of this.drags[this.sel].points) { q[0] += p[0] - this.moving[0]; q[1] += p[1] - this.moving[1]; }
            this.moving = p;
        } else {
            const q = this.stroke.points[this.stroke.points.length - 1], [, , w, h] = this.rect();
            if (this.stroke.points.length < 2000 && Math.hypot((p[0] - q[0]) * w, (p[1] - q[1]) * h) >= 2) {
                this.stroke.points.push([p[0], p[1], (performance.now() - this.t0) / 1000]);
            }
        }
        this.draw();
    }

    up(e) {
        if (!this.stroke && !this.moving) return;
        e.stopPropagation();
        this.stroke = null; this.moving = null;
        this.changed();
    }

    picture() {
        const inp = (this.node.inputs || []).find((i) => i.name === "image");
        if (!inp || inp.link == null) return null;
        const g = this.node.graph, link = g?.links?.get ? g.links.get(inp.link) : g?.links?.[inp.link];
        const im = link && g.getNodeById(link.origin_id)?.imgs?.[0];
        return im && im.complete && im.naturalWidth ? im : null;
    }

    point(d, u) {      // even speed along the path
        const [w, h] = this.size(), P = d.points;
        const len = [0];
        for (let i = 1; i < P.length; i++) len.push(len[i - 1] + Math.hypot((P[i][0] - P[i - 1][0]) * w, (P[i][1] - P[i - 1][1]) * h));
        const s = u * len[len.length - 1];
        let i = 1;
        while (i < P.length - 1 && len[i] < s) i++;
        if (P.length < 2 || len[i] === len[i - 1]) return P[Math.min(i, P.length - 1)];
        const f = clamp((s - len[i - 1]) / (len[i] - len[i - 1]), 0, 1);
        return [P[i - 1][0] + f * (P[i][0] - P[i - 1][0]), P[i - 1][1] + f * (P[i][1] - P[i - 1][1])];
    }

    play() {
        if (this.playing) { this.playing = 0; this.draw(); return; }
        const t0 = this.playing = performance.now();
        this.playBtn.textContent = "Stop";
        const tick = (t) => {
            if (this.playing !== t0 || !this.canvas.isConnected || t - t0 > 3000) { if (this.playing === t0) this.playing = 0; this.playBtn.textContent = "Play"; this.draw(); return; }
            this.draw(clamp((t - t0) / 2500, 0, 1));
            requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
    }

    draw(time = null) {
        const c = this.canvas, dpr = Math.min(2, window.devicePixelRatio || 1), cw = c.clientWidth, ch = c.clientHeight;
        if (!cw || !ch) return;
        if (c.width !== Math.round(cw * dpr) || c.height !== Math.round(ch * dpr)) { c.width = Math.round(cw * dpr); c.height = Math.round(ch * dpr); }
        const g = c.getContext("2d"), [x, y, w, h] = this.rect();
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        g.clearRect(0, 0, cw, ch);
        g.fillStyle = "#2a2a2e"; g.fillRect(x, y, w, h);
        const im = this.picture();
        if (im) { g.drawImage(im, x, y, w, h); g.fillStyle = "rgba(0,0,0,.25)"; g.fillRect(x, y, w, h); }
        g.save(); g.beginPath(); g.rect(x, y, w, h); g.clip();
        this.drags.forEach((d, i) => {
            const P = d.points.map((p) => [x + p[0] * w, y + p[1] * h]), on = i === this.sel, r = d.radius * w;
            g.strokeStyle = colour(i); g.lineWidth = on ? 3 : 1.5; g.lineJoin = g.lineCap = "round";
            g.beginPath(); P.forEach((p, k) => (k ? g.lineTo(...p) : g.moveTo(...p))); g.stroke();
            g.fillStyle = colour(i, 0.18); g.beginPath(); g.arc(...P[0], r, 0, 7); g.fill();
            if (on) { g.setLineDash([4, 3]); g.lineWidth = 1; g.stroke(); g.setLineDash([]); }
            g.fillStyle = colour(i); g.beginPath(); g.arc(...P[0], 5, 0, 7); g.fill();
            if (P.length > 1) {      // arrow head
                const e = P[P.length - 1], q = P[Math.max(0, P.length - 4)], a = Math.atan2(e[1] - q[1], e[0] - q[0]);
                g.beginPath(); g.moveTo(e[0] + 7 * Math.cos(a), e[1] + 7 * Math.sin(a));
                for (const s of [2.5, -2.5]) g.lineTo(e[0] + 8 * Math.cos(a + s), e[1] + 8 * Math.sin(a + s));
                g.fill();
            }
            if (time !== null) {
                const u = clamp((time - d.start) / Math.max(d.end - d.start, 1e-6), 0, 1), p = this.point(d, u);
                g.fillStyle = colour(i, 0.65); g.beginPath(); g.arc(x + p[0] * w, y + p[1] * h, r * (1 + (d.scale - 1) * u), 0, 7); g.fill();
            }
        });
        g.strokeStyle = "#fff"; g.lineWidth = 2;
        for (const p of this.hold) { const a = x + p[0] * w, b = y + p[1] * h; g.beginPath(); g.moveTo(a - 5, b); g.lineTo(a + 5, b); g.moveTo(a, b - 5); g.lineTo(a, b + 5); g.stroke(); }
        g.restore();
        if (!this.drags.length && !this.hold.length) {
            g.fillStyle = "rgba(255,255,255,.75)"; g.font = "12px sans-serif"; g.textAlign = "center";
            g.fillText("Drag here to draw a path", x + w / 2, y + h / 2 - 8);
            g.fillText("Shift + click pins a still point", x + w / 2, y + h / 2 + 10);
        }
    }
}

app.registerExtension({
    name: "zld.dragPaths",
    getCustomWidgets() {
        return {
            ZLD_DRAGS(node, inputName) {
                const ed = new DragEditor(node, inputName);
                node._zldDrags = ed;
                return { widget: ed.widget, minWidth: 380, minHeight: ed.height() };
            },
        };
    },
    async nodeCreated(node) {
        if (node.comfyClass !== NODE || !node._zldDrags) return;
        const ed = node._zldDrags;
        const conn = node.onConnectionsChange;
        node.onConnectionsChange = function () { const r = conn?.apply(this, arguments); setTimeout(() => ed.draw(), 50); return r; };
        for (const w of node.widgets || []) {
            if (w.name !== "width" && w.name !== "height") continue;
            const cb = w.callback;
            w.callback = function () { const r = cb?.apply(this, arguments); ed.draw(); return r; };
        }
        const over = node.onMouseEnter;      // pick up a newly loaded picture
        node.onMouseEnter = function () { const r = over?.apply(this, arguments); if (!ed.playing) ed.draw(); return r; };
        ed.canvas.addEventListener("pointerenter", () => { if (!ed.playing) ed.draw(); });
    },
});
