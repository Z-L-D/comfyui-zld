// Drag Paths: draw motion paths on top of the first frame.
//
// The node's "drags" input (type ZLD_DRAGS) is drawn by this widget. Its value is JSON:
//   {"drags": [{"points": [[x, y, t], ...], "radius": 0.08, "start": 0, "end": 1, "scale": 1, "turn": 0}],
//    "limbs": [{"joints": [[x, y], ...], "radius": 0.05, "keys": [{"t": 1, "joints": [[x, y], ...]}]}], "hold": [[x, y], ...]}
// A limb is a chain of joints (hip, knee, foot). "joints" is where it is in the first frame; each key is its pose at clip time t.
// x, y are fractions of the picture, t is seconds since the stroke began, radius is a fraction of the width.
// The picture behind the paths is the one shown by the node wired into "image", or the one the last run received.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE = "DragPaths";
const BAR_H = 84;

const colour = (i, a = 1) => `hsla(${((i * 137.508 + 20) % 360).toFixed(1)}, 85%, 60%, ${a})`;
const num = (v, d) => (Number.isFinite(Number(v)) ? Number(v) : d);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

class DragEditor {
    constructor(node, name) {
        this.node = node;
        this.drags = [];
        this.hold = [];
        this.sel = -1;
        this.limbs = [];
        this.limb = -1;            // selected limb (sel is then -1)
        this.build = null;         // joints of a limb being clicked in
        this.joint = null;         // joint being dragged
        this.mode = "path";
        this.time = 1;             // clip time the joints are shown and posed at
        this.made = [];            // order of creation, for Undo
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
            s.addEventListener("input", () => { const d = this.item(); if (d) { d[key] = Number(s.value); this.changed(); } });
            wrap.append(label, s);
            bar.appendChild(wrap);
            this.sliders[key] = s;
        };
        this.sliders = {};
        this.modeBtn = {
            path: mk("Path", "Drag on the picture: a patch slides along the line you draw", () => this.setMode("path")),
            limb: mk("Limb", "Click the joints in order (hip, knee, foot), then press Enter. Drag a joint to pose it: the parts pivot around their joints", () => this.setMode("limb")),
        };
        mk("Undo", "Remove the last path or limb", () => {
            if (this.build) { this.build.pop(); if (!this.build.length) this.build = null; this.draw(); return; }
            const k = this.made.pop() || (this.drags.length ? "drags" : "limbs");
            this[k].pop(); this.select(k, this[k].length - 1); this.changed();
        });
        mk("Delete", "Remove the selected path or limb", () => this.remove());
        mk("Clear", "Remove every path, limb and still point", () => { this.drags = []; this.limbs = []; this.hold = []; this.made = []; this.build = null; this.sel = this.limb = -1; this.changed(); });
        this.playBtn = mk("Play", "Preview the motion", () => this.play());
        slider("size", "Size of the moving patch (radius, share of the picture width)", "radius", 0.01, 0.4, 0.005, 0.08);
        slider("start", "When the motion starts (share of the clip)", "start", 0, 1, 0.01, 0);
        slider("end", "When the motion ends (share of the clip)", "end", 0, 1, 0.01, 1);
        slider("grow", "Size at the end compared with the start", "scale", 0.25, 4, 0.05, 1);
        slider("turn", "How far the patch turns around its centre along the path, in degrees", "turn", -360, 360, 5, 0);
        slider("pose time", "Limbs: the moment (share of the clip) you are posing. Move it, then drag a joint to add a pose there", "time", 0, 1, 0.01, 1);
        this.dropBtn = mk("Delete pose", "Remove the selected limb's pose at this time", () => {
            const l = this.limbs[this.limb];
            if (l) { l.keys = l.keys.filter((k) => Math.abs(k.t - this.time) > 1e-6); this.changed(); }
        });
        this.sliders.time.oninput = () => { this.time = Number(this.sliders.time.value); this.syncSliders(); this.draw(); };
        this.setMode("path");
        this.canvas = document.createElement("canvas");
        this.canvas.tabIndex = 0;
        this.canvas.style.cssText = "width:100%;flex:1;min-height:80px;touch-action:none;cursor:crosshair;outline:none;border-radius:4px;background:#111";
        this.canvas.title = "Path: drag to draw. Limb: click the joints, press Enter, then drag a joint to pose it (Alt + drag also changes the length). Click a dot to select. Shift + click pins a point that must stay still.";
        root.append(bar, this.canvas);
        this.canvas.addEventListener("pointerdown", (e) => this.down(e));
        this.canvas.addEventListener("pointermove", (e) => this.move(e));
        this.canvas.addEventListener("pointerup", (e) => this.up(e));
        this.canvas.addEventListener("pointercancel", (e) => this.up(e));
        this.canvas.addEventListener("dblclick", (e) => { e.stopPropagation(); e.preventDefault(); this.finish(); });
        this.canvas.addEventListener("keydown", (e) => {
            if (!["Delete", "Backspace", "Enter", "Escape"].includes(e.key)) return;
            e.stopPropagation(); e.preventDefault();
            if (e.key === "Enter") this.finish();
            else if (e.key === "Escape") { this.build = null; this.draw(); }
            else this.remove();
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

    // same rule as _drag_canvas in node.py: a side that is set wins, then the size of the last run, then the picture's shape
    size() {
        const val = (k) => num((this.node.widgets || []).find((x) => x.name === k)?.value, 0);
        const w = val("width"), h = val("height"), im = this.picture();
        const fromLatent = (this.node.inputs || []).some((i) => i.name === "latent" && i.link != null);
        const [aw, ah] = (this.ran && (fromLatent || !im)) ? this.ran : im ? [im.naturalWidth, im.naturalHeight] : [704, 384];
        if (w > 0 && h > 0) return [w, h];
        if (w > 0) return [w, w * ah / aw];
        if (h > 0) return [h * aw / ah, h];
        return [aw, ah];
    }

    // a tall picture gets a taller board
    fit() {
        const [w, h] = this.size(), key = (w / h).toFixed(3), c = this.canvas;
        if (key === this.shape || !c?.clientWidth || !c.clientHeight) return;
        this.shape = key;
        const more = clamp(c.clientWidth * h / w, 220, 640) - c.clientHeight;
        if (more > 4) { const n = this.node; n.setSize([n.size[0], n.size[1] + more]); n.setDirtyCanvas?.(true, true); }
    }

    executed(out) {
        const z = out?.zld_drag_size, f = out?.zld_drag_picture?.[0];
        this.ran = Array.isArray(z) && z[0] > 0 && z[1] > 0 ? [z[0], z[1]] : null;
        if (f) { const im = new Image(); im.onload = () => { this.sent = im; this.draw(); }; im.src = api.apiURL(`/view?type=temp&filename=${encodeURIComponent(f)}`); }
        this.draw();
    }

    height() { return BAR_H + 220; }

    value() { return JSON.stringify({ drags: this.drags, limbs: this.limbs, hold: this.hold }); }

    load(v) {
        let d = {};
        try { d = typeof v === "string" && v ? JSON.parse(v) : (v || {}); } catch { d = {}; }
        const pts = (p) => (Array.isArray(p) ? p : []).filter((q) => Array.isArray(q) && q.length >= 2).map((q) => q.slice(0, 3).map((a) => num(a, 0)));
        this.drags = (Array.isArray(d.drags) ? d.drags : []).filter((x) => x && Array.isArray(x.points)).map((x) => ({
            points: pts(x.points), radius: num(x.radius, 0.08), start: num(x.start, 0), end: num(x.end, 1), scale: num(x.scale, 1), turn: num(x.turn, 0),
        })).filter((x) => x.points.length);
        this.limbs = (Array.isArray(d.limbs) ? d.limbs : []).filter((x) => x && Array.isArray(x.joints)).map((x) => {
            const joints = pts(x.joints).map((q) => q.slice(0, 2));
            const keys = (Array.isArray(x.keys) ? x.keys : []).map((k) => ({ t: num(k?.t, 0), joints: pts(k?.joints).map((q) => q.slice(0, 2)) }))
                .filter((k) => k.t > 0 && k.t <= 1 && k.joints.length === joints.length).sort((a, b) => a.t - b.t);
            return { joints, radius: num(x.radius, 0.05), keys };
        }).filter((x) => x.joints.length > 1);
        this.hold = pts(d.hold);
        this.made = []; this.build = null; this.joint = null;
        this.sel = this.drags.length - 1;
        this.limb = this.sel < 0 ? this.limbs.length - 1 : -1;
        this.syncSliders();
        this.draw();
    }

    item() { return this.limb >= 0 ? this.limbs[this.limb] : this.drags[this.sel]; }

    select(kind, i) { this.sel = kind === "drags" ? i : -1; this.limb = kind === "limbs" ? i : -1; }

    setMode(m) {
        this.mode = m;
        if (m === "path") this.finish();
        for (const [k, b] of Object.entries(this.modeBtn)) { b.style.background = k === m ? "#2b6cb0" : "var(--comfy-input-bg,#222)"; b.style.color = k === m ? "#fff" : "inherit"; }
        this.draw();
    }

    remove() {
        const [k, i] = this.limb >= 0 ? ["limbs", this.limb] : ["drags", this.sel];
        if (i < 0 || !this[k].length) return;
        this[k].splice(i, 1);
        const m = this.made.lastIndexOf(k);
        if (m >= 0) this.made.splice(m, 1);
        this.select(k, Math.min(i, this[k].length - 1));
        this.changed();
    }

    // the clicked joints become a limb
    finish() {
        const J = this.build;
        this.build = null;
        if (!J || J.length < 2) { this.draw(); return; }
        this.limbs.push({ joints: J, radius: 0.05, keys: [] });
        this.made.push("limbs");
        this.select("limbs", this.limbs.length - 1);
        this.changed();
    }

    // joints of a limb at clip time t: every bone turns and keeps its length between poses (same as limb_pose in dragav.py)
    pose(l, t) {
        const K = [{ t: 0, joints: l.joints }, ...l.keys];
        let i = K.length - 1;
        while (i > 0 && K[i].t > t) i--;
        if (i === K.length - 1 || K[i].t === t) return K[i].joints.map((q) => [...q]);
        const [W, H] = this.size(), A = K[i].joints, B = K[i + 1].joints, w = (t - K[i].t) / (K[i + 1].t - K[i].t);
        const out = [[A[0][0] + w * (B[0][0] - A[0][0]), A[0][1] + w * (B[0][1] - A[0][1])]];
        for (let j = 1; j < A.length; j++) {
            const ax = (A[j][0] - A[j - 1][0]) * W, ay = (A[j][1] - A[j - 1][1]) * H, bx = (B[j][0] - B[j - 1][0]) * W, by = (B[j][1] - B[j - 1][1]) * H;
            const a = Math.atan2(ay, ax), d = Math.atan2(by, bx) - a, turn = Math.atan2(Math.sin(d), Math.cos(d));
            const n = (1 - w) * Math.hypot(ax, ay) + w * Math.hypot(bx, by), o = out[j - 1];
            out.push([o[0] + n * Math.cos(a + w * turn) / W, o[1] + n * Math.sin(a + w * turn) / H]);
        }
        return out;
    }

    // drag joint j of the selected limb to p at the pose time
    poseJoint(p, stretch) {
        const l = this.limbs[this.limb], j = this.joint, [W, H] = this.size(), t = this.time;
        const J = this.pose(l, t);
        if (j === 0) {
            const dx = p[0] - J[0][0], dy = p[1] - J[0][1];
            for (const q of J) { q[0] += dx; q[1] += dy; }
        } else if (t === 0) {
            J[j] = [...p];                               // the first frame: put the joint where it is in the picture
        } else {
            const o = J[j - 1], ax = (J[j][0] - o[0]) * W, ay = (J[j][1] - o[1]) * H, bx = (p[0] - o[0]) * W, by = (p[1] - o[1]) * H;
            const la = Math.hypot(ax, ay), lb = Math.hypot(bx, by);
            if (la < 1e-6 || lb < 1e-6) return;
            const turn = Math.atan2(by, bx) - Math.atan2(ay, ax), c = Math.cos(turn), s = Math.sin(turn), grow = stretch ? lb - la : 0;
            for (let k = j; k < J.length; k++) {
                const x = (J[k][0] - o[0]) * W, y = (J[k][1] - o[1]) * H;
                J[k] = [o[0] + (x * c - y * s + grow * bx / lb) / W, o[1] + (x * s + y * c + grow * by / lb) / H];
            }
        }
        if (t === 0) { l.joints = J; return; }
        const k = l.keys.find((x) => Math.abs(x.t - t) < 1e-6);
        if (k) k.joints = J; else { l.keys.push({ t, joints: J }); l.keys.sort((a, b) => a.t - b.t); }
    }

    hitJoint(p) {
        const [, , w, h] = this.rect();
        let best = null, bd = 12;
        this.limbs.forEach((l, i) => this.pose(l, this.time).forEach((q, j) => {
            const dd = Math.hypot((q[0] - p[0]) * w, (q[1] - p[1]) * h);
            if (dd < bd) { bd = dd; best = [i, j]; }
        }));
        return best;
    }

    syncSliders() {
        const d = this.item();
        for (const [k, s] of Object.entries(this.sliders)) {
            if (k === "time") { s.disabled = !this.limbs.length; s.value = this.time; continue; }
            s.disabled = !d || d[k] === undefined;
            if (!s.disabled) s.value = d[k];
        }
        this.dropBtn.disabled = !this.limbs[this.limb]?.keys.some((k) => Math.abs(k.t - this.time) < 1e-6);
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
        if (this.build) { this.addJoint(p); return; }
        this.canvas.setPointerCapture(e.pointerId);
        const hj = this.hitJoint(p);
        if (hj) { this.select("limbs", hj[0]); this.joint = hj[1]; this.from = p; this.syncSliders(); this.draw(); return; }
        const i = this.hit(p);
        if (i >= 0) { this.select("drags", i); this.moving = p; this.syncSliders(); this.draw(); return; }
        if (this.mode === "limb") { this.addJoint(p); return; }
        const last = this.drags[this.sel];
        this.stroke = { points: [[...p, 0]], radius: last ? last.radius : 0.08, start: 0, end: 1, scale: 1, turn: 0 };
        this.t0 = performance.now();
        this.drags.push(this.stroke);
        this.made.push("drags");
        this.select("drags", this.drags.length - 1);
        this.syncSliders();
        this.draw();
    }

    addJoint(p) {
        const J = this.build || (this.build = []), q = J[J.length - 1], [, , w, h] = this.rect();
        if (!q || Math.hypot((q[0] - p[0]) * w, (q[1] - p[1]) * h) >= 6) { if (J.length < 32) J.push([p[0], p[1]]); }
        this.draw();
    }

    move(e) {
        if (!this.stroke && !this.moving && this.joint === null) return;
        e.stopPropagation();
        const p = this.at(e);
        if (this.joint !== null) {
            const [, , w, h] = this.rect();
            if (this.from && Math.hypot((p[0] - this.from[0]) * w, (p[1] - this.from[1]) * h) < 3) return;      // a click only selects
            this.from = null;
            this.poseJoint(p, e.altKey);
            this.draw();
            return;
        }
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
        if (!this.stroke && !this.moving && this.joint === null) return;
        e.stopPropagation();
        this.stroke = null; this.moving = null; this.joint = null;
        this.changed();
    }

    picture() {
        const inp = (this.node.inputs || []).find((i) => i.name === "image");
        if (!inp || inp.link == null) return null;
        const g = this.node.graph, link = g?.links?.get ? g.links.get(inp.link) : g?.links?.[inp.link];
        const im = link && g.getNodeById(link.origin_id)?.imgs?.[0];
        return im && im.complete && im.naturalWidth ? im : (link && this.sent) || null;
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
        const c = this.canvas;
        if (!c) return;
        const dpr = Math.min(2, window.devicePixelRatio || 1), cw = c.clientWidth, ch = c.clientHeight;
        if (!cw || !ch) return;
        if (c.width !== Math.round(cw * dpr) || c.height !== Math.round(ch * dpr)) { c.width = Math.round(cw * dpr); c.height = Math.round(ch * dpr); }
        this.fit();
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
                if (d.turn) {      // a spoke shows the turn
                    const a = d.turn * u * Math.PI / 180, R = r * (1 + (d.scale - 1) * u);
                    g.strokeStyle = "#fff"; g.lineWidth = 2; g.beginPath(); g.moveTo(x + p[0] * w, y + p[1] * h); g.lineTo(x + p[0] * w + R * Math.sin(a), y + p[1] * h - R * Math.cos(a)); g.stroke();
                }
            }
        });
        const chain = (J, col, width, dots) => {
            const P = J.map((q) => [x + q[0] * w, y + q[1] * h]);
            g.strokeStyle = col; g.lineWidth = width; g.lineJoin = g.lineCap = "round";
            g.beginPath(); P.forEach((q, k) => (k ? g.lineTo(...q) : g.moveTo(...q))); g.stroke();
            if (dots) P.forEach((q, k) => { g.fillStyle = k ? "#fff" : "#111"; g.strokeStyle = dots; g.lineWidth = 2; g.beginPath(); g.arc(...q, 5, 0, 7); g.fill(); g.stroke(); });
        };
        this.limbs.forEach((l, i) => {
            const id = i + 5, on = i === this.limb, J = this.pose(l, time ?? this.time);
            if (time === null) { g.setLineDash([4, 4]); chain(l.joints, colour(id, 0.9), 2); g.setLineDash([]); }
            chain(J, colour(id, on ? 0.35 : 0.2), 2 * l.radius * w);
            chain(J, colour(id), on ? 3 : 2, colour(id));
        });
        if (this.build) chain(this.build, "#fff", 2, "#2b6cb0");
        g.strokeStyle = "#fff"; g.lineWidth = 2;
        for (const p of this.hold) { const a = x + p[0] * w, b = y + p[1] * h; g.beginPath(); g.moveTo(a - 5, b); g.lineTo(a + 5, b); g.moveTo(a, b - 5); g.lineTo(a, b + 5); g.stroke(); }
        g.restore();
        const help = this.build ? "Click the next joint. Enter or double-click finishes"
            : this.limb >= 0 && time === null ? (this.time === 0 ? "First frame: put the joints on the picture" : `Drag a joint to pose it at ${Math.round(this.time * 100)}% of the clip` + (this.limbs[this.limb].keys.length ? `  (poses: ${this.limbs[this.limb].keys.map((k) => Math.round(k.t * 100) + "%").join(", ")})` : "")) : "";
        if (help) {
            g.font = "11px sans-serif"; g.textAlign = "left";
            g.fillStyle = "rgba(0,0,0,.6)"; g.fillRect(x, y, g.measureText(help).width + 12, 18);
            g.fillStyle = "#fff"; g.fillText(help, x + 6, y + 13);
        }
        if (!this.drags.length && !this.hold.length && !this.limbs.length && !this.build) {
            g.fillStyle = "rgba(255,255,255,.75)"; g.font = "12px sans-serif"; g.textAlign = "center";
            g.fillText(this.mode === "limb" ? "Click the joints in order: hip, knee, foot" : "Drag here to draw a path", x + w / 2, y + h / 2 - 8);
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
        node.onConnectionsChange = function () { const r = conn?.apply(this, arguments); ed.ran = ed.sent = null; setTimeout(() => ed.draw(), 50); return r; };
        const ran = node.onExecuted;
        node.onExecuted = function (out) { const r = ran?.apply(this, arguments); ed.executed(out); return r; };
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
