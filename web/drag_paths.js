// Drag Paths: draw motion paths on top of the first frame.
//
// The node's "drags" input (type ZLD_DRAGS) is drawn by this widget. Its value is JSON:
//   {"drags": [{"points": [[x, y, t], ...], "radius": 0.08, "start": 0, "end": 1, "scale": 1,
//     "keys": [{"t": 1, "turn": 90, "move": [dx, dy]}]}],
//    "limbs": [{"joints": [[x, y], ...], "radius": 0.05, "keys": [{"t": 1, "joints": [[x, y], ...]}]}], "hold": [[x, y], ...]}
// A path's keys turn its patch around the centre (degrees) and push it off the drawn line; both start at 0 in the first frame.
// A limb is a chain of joints (hip, knee, foot). "joints" is where it is in the first frame; each key is its pose at clip time t.
// x, y are fractions of the picture, t is seconds since the stroke began, radius is a fraction of the width.
// The picture behind the paths is the one shown by the node wired into "image", or the one the last run received.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODES = ["DragPaths", "DragEdges", "OGFlowWarp"];
const BAR_H = 84;
const RULER = 18, ROW = 20, ROWS = 8, LABEL = 62;      // timeline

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
        this.time = 1;             // playhead, 0..1: everything is shown and keyed at this time
        this.key = null;           // selected keyframe (an object of the selected item's keys)
        this.spin = null;          // rotation ring being turned
        this.scrub = null;         // what is being dragged on the timeline
        this.top = 0;              // first visible track
        this.past = [];            // values for Undo
        this.future = [];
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
            s.addEventListener("input", () => { const d = this.item(); if (d) { d[key] = Number(s.value); this.changed("slider " + key); } });
            wrap.append(label, s);
            bar.appendChild(wrap);
            this.sliders[key] = s;
        };
        this.sliders = {};
        this.modeBtn = {
            path: mk("Path", "Drag on the picture: a patch slides along the line you draw", () => this.setMode("path")),
            limb: mk("Limb", "Click the joints in order (hip, knee, foot), then press Enter. Drag a joint to pose it: the parts pivot around their joints", () => this.setMode("limb")),
        };
        mk("Undo", "Take back the last change (Ctrl + Z; Ctrl + Shift + Z repeats it)", () => this.undo());
        mk("Delete", "Remove the selected path or limb", () => this.remove());
        this.dropBtn = mk("Delete key", "Remove the selected track's keyframe at the playhead", () => this.dropKey());
        mk("Clear", "Remove every path, limb and still point", () => { this.drags = []; this.limbs = []; this.hold = []; this.build = null; this.sel = this.limb = -1; this.changed(); });
        this.playBtn = mk("Play", "Preview the motion at the speed of the clip (space bar)", () => this.play());
        slider("size", "Size of the moving patch (radius, share of the picture width)", "radius", 0.01, 0.4, 0.005, 0.08);
        slider("start", "When the motion starts (share of the clip)", "start", 0, 1, 0.01, 0);
        slider("end", "When the motion ends (share of the clip)", "end", 0, 1, 0.01, 1);
        slider("grow", "Size at the end compared with the start", "scale", 0.25, 4, 0.05, 1);
        this.setMode("path");
        this.canvas = document.createElement("canvas");
        this.canvas.tabIndex = 0;
        this.canvas.style.cssText = "width:100%;flex:1;min-height:80px;touch-action:none;cursor:crosshair;outline:none;border-radius:4px;background:#111";
        this.canvas.title = "Path: drag to draw. Limb: click the joints, press Enter, then drag a joint to pose it (Alt + drag also changes the length). Turn the ring to rotate a patch, drag its centre to move it at the playhead. Click a dot to select. Shift + click pins a point that must stay still.";
        this.line = document.createElement("canvas");
        this.line.tabIndex = 0;
        this.line.style.cssText = "width:100%;flex:none;touch-action:none;outline:none;border-radius:4px;background:#1b1b1f";
        this.line.title = "Drag the ruler to move the playhead. Click a track to select it. Drag a diamond to retime a keyframe, right-click it to remove it.";
        root.append(bar, this.canvas, this.line);
        this.line.addEventListener("pointerdown", (e) => this.lineDown(e));
        this.line.addEventListener("pointermove", (e) => this.lineMove(e));
        for (const n of ["pointerup", "pointercancel"]) this.line.addEventListener(n, (e) => this.lineUp(e));
        this.line.addEventListener("contextmenu", (e) => { e.stopPropagation(); e.preventDefault(); });
        this.line.addEventListener("wheel", (e) => {
            if (this.items().length <= ROWS) return;
            e.stopPropagation(); e.preventDefault();
            this.top = clamp(this.top + Math.sign(e.deltaY), 0, this.items().length - ROWS);
            this.draw();
        }, { passive: false });
        this.canvas.addEventListener("pointerdown", (e) => this.down(e));
        this.canvas.addEventListener("pointermove", (e) => this.move(e));
        this.canvas.addEventListener("pointerup", (e) => this.up(e));
        this.canvas.addEventListener("pointercancel", (e) => this.up(e));
        this.canvas.addEventListener("dblclick", (e) => { e.stopPropagation(); e.preventDefault(); this.finish(); });
        for (const c of [this.canvas, this.line]) {
            c.addEventListener("keydown", (e) => this.keydown(e));
            // ComfyUI takes Ctrl + Z on the window and reloads the whole graph, except while something editable has the focus
            c.contentEditable = "true"; c.style.caretColor = "transparent";
            for (const n of ["beforeinput", "paste", "drop"]) c.addEventListener(n, (e) => e.preventDefault());
        }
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
        this.ranFrames = num(out?.zld_drag_frames?.[0], 0) || null;
        this.ran = Array.isArray(z) && z[0] > 0 && z[1] > 0 ? [z[0], z[1]] : null;
        if (f) { const im = new Image(); im.onload = () => { this.sent = im; this.draw(); }; im.src = api.apiURL(`/view?type=temp&filename=${encodeURIComponent(f)}`); }
        this.draw();
    }

    height() { return BAR_H + 220 + (this.lineH || this.lineHeight()); }       // steady while a line is being drawn

    // ---- timeline: one track per path and limb
    items() { return [...this.drags.map((d, i) => ["drags", i, d]), ...this.limbs.map((l, i) => ["limbs", i, l])]; }

    lineHeight() { return RULER + ROW * clamp(this.items().length, 1, ROWS) + 4; }

    frames() {
        const w = num((this.node.widgets || []).find((x) => x.name === "frames")?.value, 124);
        const fromLatent = (this.node.inputs || []).some((i) => i.name === "latent" && i.link != null);
        return Math.max(2, (fromLatent && this.ranFrames) || w);
    }

    snap(t) { const n = this.frames() - 1; return clamp(Math.round(t * n) / n, 0, 1); }

    near(a, b) { return Math.abs(a - b) < 0.5 / (this.frames() - 1); }

    keyAt(d, t) { return d?.keys.find((k) => this.near(k.t, t)); }

    // the item's keyframe at the playhead, made if there is none
    needKey(d) {
        let k = this.keyAt(d, this.time);
        if (!k) { k = { t: this.time }; d.keys.push(k); d.keys.sort((a, b) => a.t - b.t); }
        return k;
    }

    dropKey() {
        const d = this.item(), k = d && (d.keys.includes(this.key) ? this.key : this.keyAt(d, this.time));
        if (!k) return;
        d.keys.splice(d.keys.indexOf(k), 1);
        this.key = null;
        this.changed();
    }

    goTo(t) { this.time = this.snap(t); const k = this.keyAt(this.item(), this.time); this.key = k || null; if (k) this.time = k.t; this.syncSliders(); this.draw(); }

    lineAt(e) {
        const b = this.line.getBoundingClientRect(), k = this.line.clientWidth / Math.max(b.width, 1);
        const x = (e.clientX - b.left) * k, y = (e.clientY - b.top) * k;
        return { x, y, t: (x - LABEL) / this.lineSpan(), row: y < RULER ? -1 : Math.floor((y - RULER) / ROW) + this.top };
    }

    lineSpan() { return Math.max(10, this.line.clientWidth - LABEL - 12); }

    lineDown(e) {
        e.stopPropagation(); e.preventDefault();
        this.line.focus({ preventScroll: true });
        this.stop();
        const p = this.lineAt(e), it = this.items()[p.row];
        if (p.row < 0) {
            if (e.button) return;
            this.line.setPointerCapture(e.pointerId);
            this.scrub = { head: true };
            this.goTo(p.t);
            return;
        }
        if (!it) return;
        const [kind, i, d] = it;
        this.select(kind, i);                         // the same as clicking it on the picture
        let k = null, best = 8;
        for (const q of d.keys) { const dx = Math.abs(q.t - p.t) * this.lineSpan(); if (dx < best) { best = dx; k = q; } }
        this.key = k;
        if (k) this.time = k.t;
        if (k && e.button === 2) { this.dropKey(); return; }
        if (k && !e.button) { this.line.setPointerCapture(e.pointerId); this.scrub = { key: k, item: d, x: p.x }; }
        this.syncSliders();
        this.draw();
    }

    lineMove(e) {
        const s = this.scrub, p = this.lineAt(e);
        if (!s) { this.line.style.cursor = p.row < 0 ? "ew-resize" : "pointer"; return; }
        e.stopPropagation();
        if (s.head) { this.goTo(p.t); return; }
        if (!s.moved && Math.abs(p.x - s.x) < 3) return;
        s.moved = true;                               // a key stays between its neighbours
        const K = s.item.keys, i = K.indexOf(s.key), f = 1 / (this.frames() - 1);
        const lo = (i > 0 ? K[i - 1].t : 0) + f, hi = i < K.length - 1 ? K[i + 1].t - f : 1;
        if (lo > hi + 1e-9) return;
        this.time = s.key.t = clamp(this.snap(p.t), lo, hi);
        this.draw();
    }

    lineUp(e) {
        if (!this.scrub) return;
        e.stopPropagation();
        const moved = this.scrub.moved;
        this.scrub = null;
        if (moved) this.changed();
    }

    keydown(e) {
        const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key], z = (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z";
        if (!step && !z && !["Delete", "Backspace", "Enter", "Escape", " "].includes(e.key)) return;
        e.stopPropagation(); e.preventDefault();
        if (z) { if (e.shiftKey) this.redo(); else this.undo(); }
        else if (step) { this.stop(); this.goTo(this.time + step / (this.frames() - 1)); }
        else if (e.key === " ") this.play();
        else if (e.key === "Enter") this.finish();
        else if (e.key === "Escape") { this.build = null; this.draw(); }
        else if (this.key && this.item()?.keys.includes(this.key)) this.dropKey();
        else this.remove();
    }

    // ---- undo
    undo() {
        if (this.build) { this.build.pop(); if (!this.build.length) this.build = null; this.draw(); return; }
        if (this.past.length < 2) return;
        this.future.push(this.past.pop());
        this.restore(this.past[this.past.length - 1]);
    }

    redo() {
        const v = this.future.pop();
        if (v) { this.past.push(v); this.restore(v); }
    }

    restore(v) {
        const sel = this.sel, limb = this.limb;
        this.read(v);
        if (sel >= 0 && sel < this.drags.length) this.select("drags", sel);
        else if (limb >= 0 && limb < this.limbs.length) this.select("limbs", limb);
        this.resizeLine(); this.syncSliders(); this.draw(); this.node.graph?.change?.();
    }

    // more tracks make the node taller instead of the picture smaller
    resizeLine() {
        const h = this.lineHeight(), old = this.lineH || h;
        this.lineH = h;
        this.top = clamp(this.top, 0, Math.max(0, this.items().length - ROWS));
        this.line.style.height = h + "px";
        if (h !== old) { const n = this.node; n.setSize([n.size[0], n.size[1] + h - old]); n.setDirtyCanvas?.(true, true); }
    }

    value() { return JSON.stringify({ drags: this.drags, limbs: this.limbs, hold: this.hold }); }

    load(v) {
        this.lineH = 0;                                // a saved node already has the right height
        this.read(v);
        this.past = [this.value()]; this.future = [];
        this.resizeLine();
        this.syncSliders();
        this.draw();
    }

    read(v) {
        let d = {};
        try { d = typeof v === "string" && v ? JSON.parse(v) : (v || {}); } catch { d = {}; }
        const pts = (p) => (Array.isArray(p) ? p : []).filter((q) => Array.isArray(q) && q.length >= 2).map((q) => q.slice(0, 3).map((a) => num(a, 0)));
        const xy = (q) => (Array.isArray(q) && q.length >= 2 ? [num(q[0], 0), num(q[1], 0)] : undefined);
        this.drags = (Array.isArray(d.drags) ? d.drags : []).filter((x) => x && Array.isArray(x.points)).map((x) => ({
            points: pts(x.points), radius: num(x.radius, 0.08), start: num(x.start, 0), end: num(x.end, 1), scale: num(x.scale, 1),
            keys: (Array.isArray(x.keys) ? x.keys : num(x.turn, 0) ? [{ t: num(x.start, 0), turn: 0 }, { t: num(x.end, 1), turn: num(x.turn, 0) }] : [])
                .map((k) => ({ t: num(k?.t, 0), turn: k?.turn == null ? undefined : num(k.turn, 0), move: xy(k?.move) }))
                .filter((k) => k.t > 0 && k.t <= 1 && (k.turn !== undefined || k.move)).sort((a, b) => a.t - b.t),
        })).filter((x) => x.points.length);
        this.limbs = (Array.isArray(d.limbs) ? d.limbs : []).filter((x) => x && Array.isArray(x.joints)).map((x) => {
            const joints = pts(x.joints).map((q) => q.slice(0, 2));
            const keys = (Array.isArray(x.keys) ? x.keys : []).map((k) => ({ t: num(k?.t, 0), joints: pts(k?.joints).map((q) => q.slice(0, 2)) }))
                .filter((k) => k.t > 0 && k.t <= 1 && k.joints.length === joints.length).sort((a, b) => a.t - b.t);
            return { joints, radius: num(x.radius, 0.05), keys };
        }).filter((x) => x.joints.length > 1);
        this.hold = pts(d.hold);
        this.build = null; this.joint = null; this.key = null;
        this.sel = this.drags.length - 1;
        this.limb = this.sel < 0 ? this.limbs.length - 1 : -1;
    }

    item() { return this.limb >= 0 ? this.limbs[this.limb] : this.drags[this.sel]; }

    select(kind, i) { this.key = null; this.sel = kind === "drags" ? i : -1; this.limb = kind === "limbs" ? i : -1; }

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
        this.select(k, Math.min(i, this[k].length - 1));
        this.changed();
    }

    // the clicked joints become a limb
    finish() {
        const J = this.build;
        this.build = null;
        if (!J || J.length < 2) { this.draw(); return; }
        this.limbs.push({ joints: J, radius: 0.05, keys: [] });
        this.select("limbs", this.limbs.length - 1);
        if (this.time === 0) this.time = 1;            // ready to pose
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
        this.key = this.needKey(l);
        this.key.joints = J;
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
            s.disabled = !d || d[k] === undefined;
            if (!s.disabled) s.value = d[k];
        }
        this.dropBtn.disabled = !this.keyAt(d, this.time);
    }

    changed(tag = "") {
        const v = this.value(), now = performance.now();
        if (v !== this.past[this.past.length - 1]) {
            if (tag && tag === this.tag && now - this.tagged < 1000 && this.past.length > 1) this.past.pop();      // one slider move is one step
            this.past.push(v); this.future = [];
            if (this.past.length > 100) this.past.shift();
            this.tag = tag; this.tagged = now;
        }
        this.resizeLine(); this.syncSliders(); this.draw(); this.node.graph?.change?.();
    }

    // ---- where a path's patch is at clip time t, as in _path_keys / paths_to_tracks
    channel(d, name, t) {
        const zero = name === "turn" ? [0] : [0, 0], K = [[0, zero], ...d.keys.filter((k) => k[name] !== undefined).map((k) => [k.t, [].concat(k[name])])];
        let i = K.length - 1;
        while (i > 0 && K[i][0] > t) i--;
        if (i === K.length - 1) return K[i][1];
        const w = (t - K[i][0]) / (K[i + 1][0] - K[i][0]);
        return K[i][1].map((a, j) => a + w * (K[i + 1][1][j] - a));
    }

    state(d, t) {
        const u = clamp((t - d.start) / Math.max(d.end - d.start, 1e-6), 0, 1), p = this.point(d, u), [dx, dy] = this.channel(d, "move", t);
        return { x: p[0] + dx, y: p[1] + dy, turn: this.channel(d, "turn", t)[0], r: d.radius * (1 + (d.scale - 1) * u) };
    }

    // rotation ring of the selected path, in canvas pixels
    ring() {
        const d = this.drags[this.sel];
        if (!d || this.stroke || this.build) return null;
        const [x, y, w, h] = this.rect(), s = this.state(d, this.time);
        return { x: x + s.x * w, y: y + s.y * h, r: Math.max(s.r * w, 12) + 10, turn: s.turn };
    }

    angleAt(e, g) {
        const [x, y, w, h] = this.rect(), p = this.at(e);
        return Math.atan2(y + p[1] * h - g.y, x + p[0] * w - g.x) * 180 / Math.PI;
    }

    onRing(e) {
        const g = this.ring(), [x, y, w, h] = this.rect(), p = this.at(e);
        return g && Math.abs(Math.hypot(x + p[0] * w - g.x, y + p[1] * h - g.y) - g.r) < 7 ? g : null;
    }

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

    // [path, "now"] for the centre of a patch at the playhead, [path, "line"] for the start dot of a drawn line
    hit(p) {
        const [, , w, h] = this.rect();
        let best = null, bd = 12;
        const probe = (q, i, what) => {
            const dd = Math.hypot((q[0] - p[0]) * w, (q[1] - p[1]) * h) - (i === this.sel ? 0.5 : 0);
            if (dd < bd) { bd = dd; best = [i, what]; }
        };
        this.drags.forEach((d, i) => {
            const s = this.state(d, this.time);
            if (this.time > 0) probe([s.x, s.y], i, "now");
            probe(d.points[0], i, "line");
        });
        return best;
    }

    // the patch or limb whose body covers p at the playhead (or where a patch starts), not counting the stroke being drawn
    under(p) {
        const [, , w, h] = this.rect(), D = (a, b) => Math.hypot((a[0] - b[0]) * w, (a[1] - b[1]) * h);
        for (let i = this.limbs.length - 1; i >= 0; i--) {
            const J = this.pose(this.limbs[i], this.time), r = this.limbs[i].radius * w;
            for (let j = 1; j < J.length; j++) {
                const a = J[j - 1], b = J[j], ax = (b[0] - a[0]) * w, ay = (b[1] - a[1]) * h;
                const u = clamp(((p[0] - a[0]) * w * ax + (p[1] - a[1]) * h * ay) / Math.max(ax * ax + ay * ay, 1e-9), 0, 1);
                if (D(p, [a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])]) <= r) return ["limbs", i];
            }
        }
        const S = this.drags.map((d, i) => [d, i]).filter(([d]) => d !== this.stroke).reverse();
        for (const [d, i] of S) { const s = this.state(d, this.time); if (D(p, [s.x, s.y]) <= s.r * w) return ["drags", i]; }
        for (const [d, i] of S) if (D(p, d.points[0]) <= d.radius * w) return ["drags", i];
        return null;
    }

    down(e) {
        if (e.button) return;
        e.stopPropagation(); e.preventDefault();
        this.canvas.focus({ preventScroll: true });
        this.stop();
        const p = this.at(e), g = this.build ? null : this.onRing(e);
        if (g) {
            this.canvas.setPointerCapture(e.pointerId);
            this.spin = { last: this.angleAt(e, g), turn: g.turn, from: g.turn };
            this.draw();
            return;
        }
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
        if (i) { this.select("drags", i[0]); this.moving = p; this.from = p; this.what = i[1]; this.syncSliders(); this.draw(); return; }
        if (this.mode === "limb") { this.addJoint(p); return; }
        const last = this.drags[this.sel];
        this.stroke = { points: [[...p, 0]], radius: last ? last.radius : 0.08, start: 0, end: 1, scale: 1, keys: [] };
        this.t0 = performance.now();
        this.drags.push(this.stroke);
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
        if (!this.stroke && !this.moving && !this.spin && this.joint === null) {
            this.canvas.style.cursor = !this.build && this.onRing(e) ? "grab" : "crosshair";
            return;
        }
        e.stopPropagation();
        const p = this.at(e);
        if (this.spin) {
            const s = this.spin, g = this.ring(), a = this.angleAt(e, g);
            let da = a - s.last;
            da -= 360 * Math.round(da / 360);          // full turns add up
            s.last = a; s.turn += da;
            if (this.time === 0) return;               // the first frame is the picture itself
            if (Math.abs(da) > 0 || s.moved) {
                s.moved = true;
                this.key = this.needKey(this.drags[this.sel]);
                this.key.turn = Math.round((e.shiftKey ? Math.round(s.turn / 15) * 15 : s.turn) * 10) / 10;
            }
            this.draw();
            return;
        }
        if (this.joint !== null) {
            const [, , w, h] = this.rect();
            if (this.from && Math.hypot((p[0] - this.from[0]) * w, (p[1] - this.from[1]) * h) < 3) return;      // a click only selects
            this.from = null;
            this.poseJoint(p, e.altKey);
            this.draw();
            return;
        }
        if (this.moving) {
            const [, , w, h] = this.rect(), d = this.drags[this.sel];
            if (this.from && Math.hypot((p[0] - this.from[0]) * w, (p[1] - this.from[1]) * h) < 3) return;      // a click only selects
            this.from = null;
            if (this.what === "now") {
                const was = this.channel(d, "move", this.time);
                this.key = this.needKey(d);
                this.key.move = [was[0] + p[0] - this.moving[0], was[1] + p[1] - this.moving[1]];
            } else for (const q of d.points) { q[0] += p[0] - this.moving[0]; q[1] += p[1] - this.moving[1]; }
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
        if (!this.stroke && !this.moving && !this.spin && this.joint === null) return;
        e.stopPropagation();
        if (this.stroke && this.stroke.points.length === 1) {      // a click on a patch or limb selects it; on empty ground it places a patch
            const q = this.stroke.points[0], o = this.under(q);
            if (o) { this.drags.pop(); this.stroke = null; this.select(...o); this.syncSliders(); this.draw(); return; }
        }
        this.stroke = null; this.moving = null; this.joint = null; this.spin = null;
        this.changed();
    }

    picture() {
        const inp = (this.node.inputs || []).find((i) => i.name === "image");
        if (!inp || inp.link == null) return null;
        const g = this.node.graph, link = g?.links?.get ? g.links.get(inp.link) : g?.links?.[inp.link];
        const im = link && g.getNodeById(link.origin_id)?.imgs?.[0];
        return im && im.complete && im.naturalWidth ? im : (link && this.sent) || null;
    }

    point(d, u) {      // on the drawn line at progress u
        const [w, h] = this.size(), P = d.points;
        const timed = (this.node.widgets || []).find((x) => x.name === "timing")?.value === "as drawn" && P.every((q) => q.length > 2);
        const len = [0];
        for (let i = 1; i < P.length; i++) len.push(timed ? Math.max(len[i - 1], P[i][2] - P[0][2]) : len[i - 1] + Math.hypot((P[i][0] - P[i - 1][0]) * w, (P[i][1] - P[i - 1][1]) * h));
        const s = u * len[len.length - 1];
        let i = 1;
        while (i < P.length - 1 && len[i] < s) i++;
        if (P.length < 2 || len[i] === len[i - 1]) return P[Math.min(i, P.length - 1)];
        const f = clamp((s - len[i - 1]) / (len[i] - len[i - 1]), 0, 1);
        return [P[i - 1][0] + f * (P[i][0] - P[i - 1][0]), P[i - 1][1] + f * (P[i][1] - P[i - 1][1])];
    }

    stop() { if (this.playing) { this.playing = 0; this.playBtn.textContent = "Play"; this.draw(); } }

    play() {
        if (this.playing) { this.stop(); return; }
        const back = this.time, from = back < 0.999 ? back : 0, ms = this.frames() / 24 * 1000, t0 = this.playing = performance.now();
        this.playBtn.textContent = "Stop";
        const tick = () => {
            if (this.playing !== t0) return;
            const t = from + (performance.now() - t0) / ms;
            if (t >= 1 || !this.canvas.isConnected) { this.time = back; this.stop(); return; }
            this.time = t;
            this.draw();
            requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
    }

    drawLine() {
        const c = this.line, dpr = Math.min(2, window.devicePixelRatio || 1), cw = c.clientWidth, ch = this.lineH || this.lineHeight();
        if (!cw) return;
        if (c.style.height !== ch + "px") c.style.height = ch + "px";
        if (c.width !== Math.round(cw * dpr) || c.height !== Math.round(ch * dpr)) { c.width = Math.round(cw * dpr); c.height = Math.round(ch * dpr); }
        const g = c.getContext("2d"), span = this.lineSpan(), X = (t) => LABEL + t * span, n = this.frames(), items = this.items();
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        g.fillStyle = "#1b1b1f"; g.fillRect(0, 0, cw, ch);
        g.fillStyle = "#26262b"; g.fillRect(0, 0, cw, RULER);
        g.font = "10px sans-serif"; g.textBaseline = "middle"; g.textAlign = "center";
        const step = [1, 2, 6, 12, 24, 48, 120, 240].find((k) => k * span / (n - 1) >= 34) || 480;
        for (let f = 0; f < n; f += step) {
            const x = X(f / (n - 1));
            g.fillStyle = "#555"; g.fillRect(x, RULER - 5, 1, 5);
            g.fillStyle = "#999"; g.fillText(f, x, 7);
        }
        const diamond = (x, y, fill, edge) => { g.beginPath(); g.moveTo(x, y - 5); g.lineTo(x + 5, y); g.lineTo(x, y + 5); g.lineTo(x - 5, y); g.closePath(); if (fill) { g.fillStyle = fill; g.fill(); } g.strokeStyle = edge; g.lineWidth = 1.5; g.stroke(); };
        items.slice(this.top, this.top + ROWS).forEach(([kind, i, d], r) => {
            const y = RULER + r * ROW, limb = kind === "limbs", col = (a) => colour(limb ? i + 5 : i, a), on = limb ? i === this.limb : i === this.sel;
            if (on) { g.fillStyle = "#34405a"; g.fillRect(0, y, cw, ROW - 1); }
            g.fillStyle = "#000"; g.globalAlpha = 0.25; g.fillRect(0, y + ROW - 1, cw, 1); g.globalAlpha = 1;
            g.fillStyle = col(1); g.fillRect(0, y + 1, 3, ROW - 3);
            g.fillStyle = on ? "#fff" : "#bbb"; g.textAlign = "left"; g.fillText(`${limb ? "Limb" : "Path"} ${i + 1}`, 8, y + ROW / 2);
            const last = d.keys.length ? d.keys[d.keys.length - 1].t : 0, a = limb ? 0 : d.start, b = limb ? last : d.end;
            g.fillStyle = col(0.35); if (b > a && (limb || d.points.length > 1)) g.fillRect(X(a), y + ROW / 2 - 3, (b - a) * span, 6);
            diamond(X(0), y + ROW / 2, null, col(0.8));
            for (const k of d.keys) diamond(X(k.t), y + ROW / 2, k === this.key ? "#fff" : col(1), k === this.key ? col(1) : "#111");
        });
        if (!items.length) { g.fillStyle = "#777"; g.textAlign = "left"; g.fillText("Each path or limb gets a track here", LABEL, RULER + ROW / 2); }
        if (items.length > ROWS) { const H = ROW * ROWS, k = ROWS / items.length; g.fillStyle = "#666"; g.fillRect(cw - 4, RULER + H * this.top / items.length, 3, H * k); }
        const x = X(this.time);
        g.fillStyle = "#ffb000"; g.fillRect(x - 0.75, 0, 1.5, ch);
        g.beginPath(); g.moveTo(x - 5, 0); g.lineTo(x + 5, 0); g.lineTo(x + 5, 7); g.lineTo(x, 13); g.lineTo(x - 5, 7); g.fill();
        g.fillStyle = "#ffb000"; g.textAlign = "left"; g.fillText(`${Math.round(this.time * (n - 1))} / ${n - 1}`, 6, 9);
    }

    draw() {
        const c = this.canvas;
        if (!c || !this.line) return;
        this.drawLine();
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
            const s = this.state(d, this.time), cx = x + s.x * w, cy = y + s.y * h, R = s.r * w, a = s.turn * Math.PI / 180;
            if (d.keys.some((k) => k.move)) {      // the way it really goes
                g.setLineDash([2, 4]); g.lineWidth = 1.5; g.beginPath();
                for (let k = 0; k <= 60; k++) { const q = this.state(d, k / 60); g.lineTo(x + q.x * w, y + q.y * h); }
                g.stroke(); g.setLineDash([]);
            }
            g.fillStyle = colour(i, on ? 0.5 : 0.35); g.beginPath(); g.arc(cx, cy, R, 0, 7); g.fill();
            if (s.turn) { g.strokeStyle = "rgba(255,255,255,.8)"; g.lineWidth = 1.5; g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + R * Math.sin(a), cy - R * Math.cos(a)); g.stroke(); }
            g.fillStyle = "#fff"; g.strokeStyle = colour(i); g.lineWidth = 2; g.beginPath(); g.arc(cx, cy, 4, 0, 7); g.fill(); g.stroke();
        });
        const chain = (J, col, width, dots) => {
            const P = J.map((q) => [x + q[0] * w, y + q[1] * h]);
            g.strokeStyle = col; g.lineWidth = width; g.lineJoin = g.lineCap = "round";
            g.beginPath(); P.forEach((q, k) => (k ? g.lineTo(...q) : g.moveTo(...q))); g.stroke();
            if (dots) P.forEach((q, k) => { g.fillStyle = k ? "#fff" : "#111"; g.strokeStyle = dots; g.lineWidth = 2; g.beginPath(); g.arc(...q, 5, 0, 7); g.fill(); g.stroke(); });
        };
        this.limbs.forEach((l, i) => {
            const id = i + 5, on = i === this.limb, J = this.pose(l, this.time);
            if (!this.playing) { g.setLineDash([4, 4]); chain(l.joints, colour(id, 0.9), 2); g.setLineDash([]); }
            chain(J, colour(id, on ? 0.35 : 0.2), 2 * l.radius * w);
            chain(J, colour(id), on ? 3 : 2, colour(id));
        });
        g.restore(); g.save();                              // the ring may reach past the picture
        const ring = this.playing ? null : this.ring();
        if (ring) {
            const hot = !!this.spin, a = ring.turn * Math.PI / 180, top = -Math.PI / 2;
            if (ring.turn) {      // swept angle
                g.fillStyle = "rgba(255,176,0,.22)"; g.beginPath(); g.moveTo(ring.x, ring.y);
                g.arc(ring.x, ring.y, ring.r, top, top + clamp(a, -2 * Math.PI, 2 * Math.PI), a < 0); g.fill();
            }
            g.strokeStyle = "rgba(0,0,0,.5)"; g.lineWidth = 6; g.beginPath(); g.arc(ring.x, ring.y, ring.r, 0, 7); g.stroke();
            g.strokeStyle = this.time === 0 ? "#888" : hot ? "#ffd84d" : "#ffb000"; g.lineWidth = 3; g.stroke();
            g.fillStyle = "#fff"; g.beginPath(); g.arc(ring.x + ring.r * Math.sin(a), ring.y - ring.r * Math.cos(a), 5, 0, 7); g.fill(); g.stroke();
            if (hot || ring.turn) {
                const label = `${ring.turn > 0 ? "+" : ""}${Math.round(ring.turn)}\u00b0`;
                g.font = "bold 12px sans-serif"; g.textAlign = "center";
                const tw = g.measureText(label).width + 8, ty = ring.y + ring.r + 20 < y + h ? ring.y + ring.r + 18 : ring.y - ring.r - 12;
                g.fillStyle = "rgba(0,0,0,.7)"; g.fillRect(ring.x - tw / 2, ty - 11, tw, 15);
                g.fillStyle = "#ffd84d"; g.fillText(label, ring.x, ty);
            }
        }
        if (this.build) chain(this.build, "#fff", 2, "#2b6cb0");
        g.strokeStyle = "#fff"; g.lineWidth = 2;
        for (const p of this.hold) { const a = x + p[0] * w, b = y + p[1] * h; g.beginPath(); g.moveTo(a - 5, b); g.lineTo(a + 5, b); g.moveTo(a, b - 5); g.lineTo(a, b + 5); g.stroke(); }
        g.restore();
        const help = this.build ? "Click the next joint. Enter or double-click finishes"
            : this.playing ? ""
            : this.limb >= 0 ? (this.time === 0 ? "First frame: put the joints on the picture" : "Drag a joint to set a keyframe at the playhead")
            : this.spin && this.time === 0 ? "This is the first frame: move the playhead, then turn the ring"
            : this.sel >= 0 && !this.stroke && this.time > 0 ? "Turn the ring or drag the centre to set a keyframe at the playhead" : "";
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
        if (!NODES.includes(node.comfyClass) || !node._zldDrags) return;
        const ed = node._zldDrags;
        const conn = node.onConnectionsChange;
        node.onConnectionsChange = function () { const r = conn?.apply(this, arguments); ed.ran = ed.sent = null; setTimeout(() => ed.draw(), 50); return r; };
        const ran = node.onExecuted;
        node.onExecuted = function (out) { const r = ran?.apply(this, arguments); ed.executed(out); return r; };
        for (const w of node.widgets || []) {
            if (!["width", "height", "frames", "timing"].includes(w.name)) continue;
            const cb = w.callback;
            w.callback = function () { const r = cb?.apply(this, arguments); ed.draw(); return r; };
        }
        const over = node.onMouseEnter;      // pick up a newly loaded picture
        node.onMouseEnter = function () { const r = over?.apply(this, arguments); if (!ed.playing) ed.draw(); return r; };
        ed.canvas.addEventListener("pointerenter", () => { if (!ed.playing) ed.draw(); });
    },
});
