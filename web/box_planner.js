// Box World Planner: a small SketchUp-style 3D box editor for JiT-World scenes and SurfShot camera moves.
//
// The node's "scene" input (type ZLD_BOXWORLD) holds the world as JSON (schema zld-boxworld-v1, z up, metres):
//   {frames, fps, boxes:[{id, label, color, center:[x,y,z], size:[w,d,h], yaw, keys:[{f, center, size, yaw}]}],
//    camera:{keys:[{f, position, yaw, pitch, fov}]}}
// yaw 0 looks along +y; positive yaw turns toward +x (same convention as JiT-World's world renderer).
// The node shows a preview through the shot camera; "Open planner" opens the full editor.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE = "BoxWorldPlanner";
const PREVIEW_H = 190;
let THREE = null;
async function loadThree() {
    if (!THREE) THREE = await import(new URL("./lib/three/three.module.mjs", import.meta.url).href);
    return THREE;
}

// ------------------------------------------------------------------ scene model (mirrors jit_world.py)
const DEG = Math.PI / 180;
const clone = (o) => JSON.parse(JSON.stringify(o));
function defaultScene() {
    return { schema: "zld-boxworld-v1", fps: 24, frames: 85, boxes: [],
             camera: { keys: [{ f: 0, position: [0, -6, 1.6], yaw: 0, pitch: -5, fov: 75 }] } };
}
function parseScene(v) {
    let s;
    try { s = typeof v === "string" ? JSON.parse(v || "{}") : clone(v || {}); } catch { s = {}; }
    const d = defaultScene();
    s.schema = d.schema; s.fps = s.fps || 24; s.frames = Math.max(1, s.frames | 0 || 85);
    s.boxes = Array.isArray(s.boxes) ? s.boxes : [];
    if (!s.camera || !Array.isArray(s.camera.keys) || !s.camera.keys.length) s.camera = d.camera;
    for (const b of s.boxes) { b.yaw = b.yaw || 0; b.keys = b.keys || []; b.color = b.color || "#d8d2c4"; }
    return s;
}
function lerp(a, b, u) { return a + (b - a) * u; }
function sampleKeys(keys, f, fields, ease) {
    const k = [...keys].sort((a, b) => a.f - b.f);
    if (f <= k[0].f) return pick(k[0], fields);
    if (f >= k[k.length - 1].f) return pick(k[k.length - 1], fields);
    for (let i = 0; i < k.length - 1; i++) {
        const a = k[i], b = k[i + 1];
        if (a.f <= f && f <= b.f) {
            let u = (f - a.f) / Math.max(b.f - a.f, 1e-9);
            if (ease === "ease") u = 0.5 - 0.5 * Math.cos(Math.PI * u);
            const o = {};
            for (const n of fields) {
                const va = a[n], vb = b[n];
                if (Array.isArray(va)) o[n] = va.map((x, j) => lerp(x, vb[j], u));
                else if (n === "yaw") { const d = ((vb - va + 180) % 360 + 360) % 360 - 180; o[n] = va + d * u; }
                else o[n] = lerp(va, vb, u);
            }
            return o;
        }
    }
    return pick(k[k.length - 1], fields);
}
function pick(o, fields) { const r = {}; for (const n of fields) r[n] = clone(o[n]); return r; }
function boxState(b, f) {
    // pitch / roll are optional (articulated actors): R = Rz(yaw) Rx(pitch) Ry(roll), three.js order "ZXY"
    const base = { center: b.center, size: b.size, yaw: b.yaw || 0, pitch: b.pitch || 0, roll: b.roll || 0 };
    if (!b.keys || !b.keys.length) return clone(base);
    return sampleKeys(b.keys.map((k) => ({ ...base, ...k })), f, ["center", "size", "yaw", "pitch", "roll"], b.ease);
}
function camAt(s, f) { return sampleKeys(s.camera.keys, f, ["position", "yaw", "pitch", "fov"], s.camera.ease); }
function camBasis(yaw, pitch) {
    const y = yaw * DEG, p = pitch * DEG;
    const fwd = [Math.sin(y) * Math.cos(p), Math.cos(y) * Math.cos(p), Math.sin(p)];
    let r = [fwd[1], -fwd[0], 0];
    const n = Math.hypot(r[0], r[1]);
    r = n < 1e-8 ? [Math.cos(y), -Math.sin(y), 0] : [r[0] / n, r[1] / n, 0];
    const up = [r[1] * fwd[2] - r[2] * fwd[1], r[2] * fwd[0] - r[0] * fwd[2], r[0] * fwd[1] - r[1] * fwd[0]];
    return { right: r, up, fwd };
}
function corners(st) {
    const [cx, cy, cz] = st.center, [sx, sy, sz] = st.size.map((v) => Math.abs(v) / 2);
    const a = (st.yaw || 0) * DEG, c = Math.cos(a), s = Math.sin(a), out = [];
    const p = (st.pitch || 0) * DEG, r = (st.roll || 0) * DEG, cp = Math.cos(p), sp = Math.sin(p), cr = Math.cos(r), sr = Math.sin(r);
    for (const z of [-sz, sz]) for (const [x, y] of [[-sx, -sy], [sx, -sy], [sx, sy], [-sx, sy]]) {
        const x1 = cr * x + sr * z, z1 = -sr * x + cr * z;          // Ry(roll)
        const y2 = cp * y - sp * z1, z2 = sp * y + cp * z1;         // Rx(pitch)
        out.push([cx + c * x1 - s * y2, cy + s * x1 + c * y2, cz + z2]);   // Rz(yaw)
    }
    return out;
}
const EDGES = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
function uniqueId(s, base) {
    base = (base || "box").replace(/[^A-Za-z0-9_-]+/g, "_") || "box";
    const ids = new Set(s.boxes.map((b) => b.id));
    if (!ids.has(base)) return base;
    for (let i = 2; ; i++) if (!ids.has(`${base}_${i}`)) return `${base}_${i}`;
}
const PALETTE = ["#d8d2c4", "#c9b79c", "#9fb4c7", "#a7c4a0", "#d9a6a1", "#c4b0d6", "#e3c98f", "#9ec9c3"];

// 2D projection of box edges for the node preview (near-plane clipped, no occlusion)
function projectEdges(s, f, W, H) {
    const cam = camAt(s, f), { right, up, fwd } = camBasis(cam.yaw, cam.pitch);
    const fx = 0.5 * W / Math.tan(cam.fov * DEG / 2);
    const toCam = (p) => { const d = [p[0] - cam.position[0], p[1] - cam.position[1], p[2] - cam.position[2]];
        return [dot(d, right), dot(d, up), dot(d, fwd)]; };
    const proj = (q) => [fx * q[0] / q[2] + W / 2, H / 2 - fx * q[1] / q[2]];
    const out = [];
    for (const b of s.boxes) {
        if (b.hidden) continue;
        const c = corners(boxState(b, f)).map(toCam), segs = [];
        for (const [i, j] of EDGES) {
            let a = c[i], e = c[j];
            const n = 0.05;
            if (a[2] < n && e[2] < n) continue;
            if (a[2] < n) a = mix3(a, e, (n - a[2]) / (e[2] - a[2]));
            if (e[2] < n) e = mix3(e, a, (n - e[2]) / (a[2] - e[2]));
            segs.push([proj(a), proj(e)]);
        }
        out.push({ color: b.color, segs, id: b.id });
    }
    return out;
}
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const mix3 = (a, b, u) => [lerp(a[0], b[0], u), lerp(a[1], b[1], u), lerp(a[2], b[2], u)];

// ------------------------------------------------------------------ node widget
class PlannerWidget {
    constructor(node, inputName) {
        this.node = node;
        this.scene = defaultScene();
        this.frame = 0;
        this.cloud = null;
        const root = document.createElement("div");
        root.style.cssText = "display:flex;flex-direction:column;gap:4px;width:100%;font:12px sans-serif;color:var(--input-text,#ddd)";
        const bar = document.createElement("div");
        bar.style.cssText = "display:flex;gap:6px;align-items:center";
        const open = document.createElement("button");
        open.textContent = "Open planner";
        open.style.cssText = "padding:3px 10px;cursor:pointer;border-radius:4px;border:1px solid #666;background:#2d6cdf;color:#fff";
        open.onclick = () => this.openEditor();
        this.info = document.createElement("span");
        this.info.style.cssText = "opacity:.75;flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis";
        bar.append(open, this.info);
        this.canvas = document.createElement("canvas");
        this.canvas.style.cssText = `width:100%;height:${PREVIEW_H}px;background:#111;border-radius:4px`;
        this.slider = document.createElement("input");
        this.slider.type = "range"; this.slider.min = 0; this.slider.value = 0; this.slider.style.width = "100%";
        this.slider.oninput = () => { this.frame = +this.slider.value; this.draw(); };
        root.append(bar, this.canvas, this.slider);
        new ResizeObserver(() => this.draw()).observe(this.canvas);
        const self = this;
        this.widget = node.addDOMWidget(inputName, "ZLD_BOXWORLD", root, {
            getValue() { return JSON.stringify(self.scene); },
            setValue(v) { self.scene = parseScene(v); self.refresh(); },
            getMinHeight() { return PREVIEW_H + 60; },
            margin: 4,
        });
        this.refresh();
    }
    size() {
        const w = this.node.widgets?.find((x) => x.name === "width")?.value || 832;
        const h = this.node.widgets?.find((x) => x.name === "height")?.value || 480;
        return [w, h];
    }
    refresh() {
        this.slider.max = Math.max(0, this.scene.frames - 1);
        this.frame = Math.min(this.frame, this.scene.frames - 1);
        const blocks = Math.ceil(this.scene.frames / 17);
        this.info.textContent = `${this.scene.boxes.length} boxes · ${this.scene.frames} frames (${blocks} blocks of 17) · ${this.scene.camera.keys.length} camera keys`;
        this.draw();
    }
    draw() {
        const c = this.canvas, r = c.getBoundingClientRect();
        if (!r.width) return;
        c.width = Math.round(r.width * devicePixelRatio); c.height = Math.round(r.height * devicePixelRatio);
        const g = c.getContext("2d");
        g.fillStyle = "#111"; g.fillRect(0, 0, c.width, c.height);
        const [W, H] = this.size();
        const sc = Math.min(c.width / W, c.height / H), ox = (c.width - W * sc) / 2, oy = (c.height - H * sc) / 2;
        g.fillStyle = "#000"; g.fillRect(ox, oy, W * sc, H * sc);
        g.save(); g.beginPath(); g.rect(ox, oy, W * sc, H * sc); g.clip();
        for (const b of projectEdges(this.scene, this.frame, W, H)) {
            g.strokeStyle = b.color; g.lineWidth = 1.5 * devicePixelRatio; g.beginPath();
            for (const [[x0, y0], [x1, y1]] of b.segs) { g.moveTo(ox + x0 * sc, oy + y0 * sc); g.lineTo(ox + x1 * sc, oy + y1 * sc); }
            g.stroke();
        }
        g.restore();
        g.fillStyle = "#aaa"; g.font = `${11 * devicePixelRatio}px sans-serif`;
        g.fillText(`frame ${this.frame}`, ox + 4, oy + 14 * devicePixelRatio);
    }
    commit(scene) {
        this.scene = parseScene(scene);
        this.refresh();
        this.node.setDirtyCanvas?.(true, true);
        app.graph?.setDirtyCanvas?.(true, true);
    }
    async openEditor() {
        await loadThree();
        new PlannerEditor(this).open();
    }
}

// ------------------------------------------------------------------ full editor
const TOOLS = [
    ["select", "Select", "Space"], ["rect", "Rectangle", "R"], ["push", "Push/Pull", "P"], ["move", "Move", "M"],
    ["rotate", "Rotate", "Q"], ["erase", "Eraser", "E"], ["orbit", "Orbit", "O"], ["pan", "Pan", "H"],
];

class PlannerEditor {
    constructor(owner) {
        this.owner = owner;
        this.s = parseScene(JSON.stringify(owner.scene));
        this.frame = owner.frame || 0;
        this.tool = "select";
        this.sel = new Set();
        this.undo = []; this.redo = [];
        this.op = null;           // current tool operation
        this.vcb = "";
        this.snap = true; this.grid = 0.1;
        this.shotView = false;
        this.autoKey = true;
        this.playing = false;
        this.nav = { target: new THREE.Vector3(0, 4, 1), radius: 14, az: -0.6, el: 0.45 };
        this.meshes = new Map();
    }

    // ---------------------------------------------------------- DOM
    open() {
        const css = `
.zbw{position:fixed;inset:0;z-index:10000;display:grid;grid-template-columns:230px 1fr 270px;grid-template-rows:42px 1fr 70px;
 background:#1b1d22;color:#ddd;font:12px/1.35 system-ui,sans-serif;user-select:none}
.zbw button{background:#2a2e36;color:#ddd;border:1px solid #444;border-radius:4px;padding:3px 7px;cursor:pointer}
.zbw button.on{background:#2d6cdf;border-color:#2d6cdf;color:#fff}
.zbw input,.zbw textarea,.zbw select{background:#111;color:#eee;border:1px solid #444;border-radius:3px;padding:2px 4px;font:12px system-ui}
.zbw .tb{grid-column:1/4;display:flex;gap:4px;align-items:center;padding:6px;border-bottom:1px solid #333;overflow-x:auto}
.zbw .tb .sep{width:1px;height:22px;background:#444;margin:0 4px}
.zbw .ol{border-right:1px solid #333;overflow:auto;padding:6px}
.zbw .ol .it{padding:3px 6px;border-radius:3px;display:flex;gap:6px;align-items:center;cursor:pointer}
.zbw .ol .it:hover{background:#2a2e36}.zbw .ol .it.sel{background:#2d6cdf;color:#fff}
.zbw .ol .sw{width:10px;height:10px;border-radius:2px;border:1px solid #0006;flex:none}
.zbw .ol .nm{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.zbw .vp{position:relative;overflow:hidden}
.zbw .ei{border-left:1px solid #333;overflow:auto;padding:8px}
.zbw .ei label{display:block;margin-top:6px;opacity:.8}
.zbw .ei .row{display:flex;gap:4px}.zbw .ei .row input{width:100%;min-width:0}
.zbw .bt{grid-column:1/4;border-top:1px solid #333;display:flex;gap:8px;align-items:center;padding:6px 8px}
.zbw .tl{flex:1;position:relative;height:40px}
.zbw .tl input[type=range]{width:100%;position:absolute;top:12px}
.zbw .tl .tick{position:absolute;top:2px;width:3px;height:9px;border-radius:1px;transform:translateX(-1px)}
.zbw .vcb{display:flex;gap:6px;align-items:center}.zbw .vcb input{width:130px}
.zbw .menu{position:fixed;z-index:10001;background:#22252c;border:1px solid #444;border-radius:5px;padding:4px;min-width:190px;box-shadow:0 6px 20px #0008}
.zbw .menu div{padding:4px 10px;border-radius:3px;cursor:pointer}.zbw .menu div:hover{background:#2d6cdf;color:#fff}
.zbw .menu hr{border:none;border-top:1px solid #444;margin:3px 0}
.zbw .hud{position:absolute;left:8px;bottom:6px;pointer-events:none;opacity:.85;text-shadow:0 1px 2px #000}
.zbw .frame{position:absolute;border:2px solid #ffd24a;pointer-events:none;box-shadow:0 0 0 2000px #0006}
.zbw .tip{position:absolute;pointer-events:none;background:#000a;padding:1px 5px;border-radius:3px;color:#7f7;font-size:11px}`;
        const root = this.root = document.createElement("div");
        root.className = "zbw";
        root.innerHTML = `<style>${css}</style>
<div class="tb"></div><div class="ol"></div><div class="vp"><div class="hud"></div><div class="tip" style="display:none"></div></div>
<div class="ei"></div><div class="bt"></div>`;
        document.body.appendChild(root);
        this.tb = root.querySelector(".tb"); this.ol = root.querySelector(".ol"); this.vp = root.querySelector(".vp");
        this.ei = root.querySelector(".ei"); this.bt = root.querySelector(".bt"); this.hud = root.querySelector(".hud");
        this.tip = root.querySelector(".tip");
        this.buildToolbar(); this.buildBottom(); this.initThree();
        this.onKey = (e) => this.key(e);
        window.addEventListener("keydown", this.onKey, true);
        this.rebuild();
        this.zoomExtents();
    }
    close(save = true) {
        if (save) this.owner.commit(this.s);
        this.playing = false;
        window.removeEventListener("keydown", this.onKey, true);
        cancelAnimationFrame(this.raf);
        this.ro?.disconnect();
        this.renderer.dispose();
        this.root.remove();
    }
    btn(parent, text, title, fn) {
        const b = document.createElement("button");
        b.textContent = text; b.title = title || ""; b.onclick = fn; parent.appendChild(b); return b;
    }
    sep(p) { const d = document.createElement("div"); d.className = "sep"; p.appendChild(d); }
    buildToolbar() {
        const t = this.tb;
        this.toolBtns = {};
        for (const [id, name, key] of TOOLS) this.toolBtns[id] = this.btn(t, name, `${name} (${key})`, () => this.setTool(id));
        this.sep(t);
        this.btn(t, "Undo", "Ctrl+Z", () => this.doUndo());
        this.btn(t, "Redo", "Ctrl+Y", () => this.doRedo());
        this.sep(t);
        this.btn(t, "Zoom extents", "Shift+Z", () => this.zoomExtents());
        this.btn(t, "Top", "Top view", () => this.view("top"));
        this.btn(t, "Front", "Front view (looking +y)", () => this.view("front"));
        this.btn(t, "Right", "Right view (looking -x)", () => this.view("right"));
        this.btn(t, "Iso", "Iso view", () => this.view("iso"));
        this.shotBtn = this.btn(t, "Shot camera", "Look through the shot camera (C)", () => this.toggleShot());
        this.sep(t);
        this.snapBtn = this.btn(t, "Snap 0.1 m", "Snap to a 0.1 m grid and to box corners", () => { this.snap = !this.snap; this.updateButtons(); });
        this.cloudBtn = this.btn(t, "Point cloud", "Show the geometry point cloud (run the node with da3_geometry connected)", () => { if (this.cloudObj) this.cloudObj.visible = !this.cloudObj.visible; this.updateButtons(); });
        const sp = document.createElement("div"); sp.style.flex = "1"; t.appendChild(sp);
        this.btn(t, "Cancel", "Close without saving", () => this.close(false));
        const done = this.btn(t, "Done", "Save to the node and close", () => this.close(true));
        done.classList.add("on");
        this.updateButtons();
    }
    buildBottom() {
        const b = this.bt;
        this.playBtn = this.btn(b, "▶", "Play / pause", () => this.togglePlay());
        const fl = document.createElement("span"); fl.textContent = "Frame"; b.appendChild(fl);
        this.frameIn = document.createElement("input"); this.frameIn.type = "number"; this.frameIn.style.width = "56px";
        this.frameIn.onchange = () => this.setFrame(+this.frameIn.value);
        b.appendChild(this.frameIn);
        const tl = this.tlEl = document.createElement("div"); tl.className = "tl";
        this.range = document.createElement("input"); this.range.type = "range"; this.range.min = 0;
        this.range.oninput = () => this.setFrame(+this.range.value);
        tl.appendChild(this.range); b.appendChild(tl);
        const of = document.createElement("span"); of.textContent = "of"; b.appendChild(of);
        this.framesIn = document.createElement("input"); this.framesIn.type = "number"; this.framesIn.min = 1; this.framesIn.style.width = "60px";
        this.framesIn.title = "Clip length in frames at 24 fps. JiT-World renders blocks of 17; the last block is padded.";
        this.framesIn.onchange = () => { this.push(); this.s.frames = Math.max(1, +this.framesIn.value | 0); this.setFrame(Math.min(this.frame, this.s.frames - 1)); this.changed(); };
        b.appendChild(this.framesIn);
        this.btn(b, "Key box", "Keyframe the selected boxes at this frame (K)", () => this.keySelected());
        this.btn(b, "Key camera", "Keyframe the shot camera from the current view (Shift+K)", () => this.keyCamera());
        const ak = document.createElement("label"); ak.innerHTML = `<input type="checkbox" checked> Auto-key`;
        ak.title = "Edits to an animated box write a key at the current frame";
        ak.querySelector("input").onchange = (e) => { this.autoKey = e.target.checked; };
        b.appendChild(ak);
        const v = document.createElement("div"); v.className = "vcb";
        this.vcbLabel = document.createElement("span"); this.vcbLabel.textContent = "Measurements";
        this.vcbIn = document.createElement("input"); this.vcbIn.placeholder = "type a value, Enter";
        this.vcbIn.onkeydown = (e) => { e.stopPropagation(); if (e.key === "Enter") { this.vcb = this.vcbIn.value; this.applyVcb(); } };
        v.append(this.vcbLabel, this.vcbIn); b.appendChild(v);
    }
    updateButtons() {
        for (const [id] of TOOLS) this.toolBtns[id].classList.toggle("on", this.tool === id);
        this.shotBtn.classList.toggle("on", this.shotView);
        this.snapBtn.classList.toggle("on", this.snap);
        this.cloudBtn.classList.toggle("on", !!(this.cloudObj && this.cloudObj.visible));
        this.cloudBtn.disabled = !this.cloudObj;
        const hints = {
            select: "Click a box to select, Shift+click to add. Right-click for the menu. Delete removes.",
            rect: "Click two corners on the ground or on a box top. Type w,d and Enter for exact size. Then pull up the height.",
            push: "Drag a face (or click, move, click). Type a distance and Enter.",
            move: "Drag a box. Arrow keys lock an axis (→ x red, ← y green, ↑ z blue). Hold Ctrl to copy. Type a distance.",
            rotate: "Drag around a box to turn it about its vertical axis. Snaps near 15°. Type degrees.",
            erase: "Click a box to delete it.", orbit: "Drag to orbit (middle mouse orbits in every tool).", pan: "Drag to pan (Shift+middle mouse pans in every tool).",
        };
        this.hud.textContent = hints[this.tool] + "  ·  wheel zoom · middle orbit · Shift+middle pan";
    }
    setTool(t) { this.cancelOp(); this.tool = t; this.updateButtons(); }

    // ---------------------------------------------------------- three
    initThree() {
        const T = THREE;
        this.renderer = new T.WebGLRenderer({ antialias: true });
        this.renderer.setPixelRatio(devicePixelRatio);
        this.vp.prepend(this.renderer.domElement);
        this.scene3 = new T.Scene();
        this.scene3.background = new T.Color("#cfd8e3");
        this.cam = new T.PerspectiveCamera(45, 1, 0.02, 2000);
        this.cam.up.set(0, 0, 1);
        this.scene3.add(new T.HemisphereLight(0xffffff, 0x8a8a7a, 1.6));
        const dl = new T.DirectionalLight(0xffffff, 1.2); dl.position.set(4, -6, 10); this.scene3.add(dl);
        const grid = new T.GridHelper(100, 100, 0x8d97a3, 0xb3bcc7); grid.rotation.x = Math.PI / 2; this.scene3.add(grid);
        const ground = new T.Mesh(new T.PlaneGeometry(400, 400), new T.MeshBasicMaterial({ color: 0xbcc8b4, transparent: true, opacity: 0.35, depthWrite: false }));
        ground.position.z = -0.001; this.scene3.add(ground);
        const axis = (a, b, c) => { const g = new T.BufferGeometry().setFromPoints([new T.Vector3(...a), new T.Vector3(...b)]);
            this.scene3.add(new T.Line(g, new T.LineBasicMaterial({ color: c }))); };
        axis([0, 0, 0], [50, 0, 0], 0xd03030); axis([0, 0, 0], [0, 50, 0], 0x30a030); axis([0, 0, 0], [0, 0, 50], 0x3050d0);
        axis([0, 0, 0], [-50, 0, 0], 0xe8a0a0); axis([0, 0, 0], [0, -50, 0], 0xa0d0a0);
        this.boxGroup = new T.Group(); this.scene3.add(this.boxGroup);
        this.camGroup = new T.Group(); this.scene3.add(this.camGroup);
        this.preview = new T.Group(); this.scene3.add(this.preview);
        this.snapDot = new T.Mesh(new T.SphereGeometry(0.06, 10, 8), new T.MeshBasicMaterial({ color: 0x00c000, depthTest: false }));
        this.snapDot.renderOrder = 10; this.snapDot.visible = false; this.scene3.add(this.snapDot);
        this.ray = new T.Raycaster();
        const el = this.renderer.domElement;
        el.addEventListener("pointerdown", (e) => this.down(e));
        el.addEventListener("pointermove", (e) => this.move(e));
        el.addEventListener("pointerup", (e) => this.up(e));
        el.addEventListener("wheel", (e) => { e.preventDefault(); this.wheel(e); }, { passive: false });
        el.addEventListener("contextmenu", (e) => { e.preventDefault(); const h = this.pickBox(e); if (h) this.menu(e, h.id); });
        el.addEventListener("dblclick", (e) => { const h = this.pickBox(e); if (h) this.centerOn(h.id); });
        this.ro = new ResizeObserver(() => this.resize()); this.ro.observe(this.vp);
        this.loadCloud();
        const loop = () => { this.raf = requestAnimationFrame(loop); this.tick(); this.renderer.render(this.scene3, this.cam); };
        this.resize(); loop();
    }
    resize() {
        const r = this.vp.getBoundingClientRect();
        this.renderer.setSize(r.width, r.height);
        this.cam.aspect = r.width / Math.max(r.height, 1);
        this.cam.updateProjectionMatrix();
        this.applyNav();
    }
    applyNav() {
        if (this.shotView) return this.applyShot();
        const n = this.nav, T = THREE;
        n.el = Math.max(-1.55, Math.min(1.55, n.el));
        const off = new T.Vector3(Math.cos(n.el) * Math.sin(n.az), -Math.cos(n.el) * Math.cos(n.az), Math.sin(n.el)).multiplyScalar(n.radius);
        this.cam.position.copy(n.target).add(off);
        this.cam.fov = 45; this.cam.updateProjectionMatrix();
        this.cam.lookAt(n.target);
        this.frameEl?.remove(); this.frameEl = null;
    }
    plannerSize() { return this.owner.size(); }
    applyShot() {
        const c = camAt(this.s, this.frame), { fwd } = camBasis(c.yaw, c.pitch), [W, H] = this.plannerSize();
        this.cam.position.set(...c.position);
        this.cam.lookAt(c.position[0] + fwd[0], c.position[1] + fwd[1], c.position[2] + fwd[2]);
        const r = this.vp.getBoundingClientRect(), fa = W / H, va = r.width / Math.max(r.height, 1);
        const vfov = 2 * Math.atan(Math.tan(c.fov * DEG / 2) / fa);
        // fit the W:H frame inside the viewport, then size the vertical FOV to the viewport
        let fw, fh;
        if (va > fa) { fh = r.height * 0.92; fw = fh * fa; } else { fw = r.width * 0.92; fh = fw / fa; }
        this.cam.fov = 2 * Math.atan(Math.tan(vfov / 2) * r.height / fh) / DEG;
        this.cam.updateProjectionMatrix();
        if (!this.frameEl) { this.frameEl = document.createElement("div"); this.frameEl.className = "frame"; this.vp.appendChild(this.frameEl); }
        Object.assign(this.frameEl.style, { left: `${(r.width - fw) / 2}px`, top: `${(r.height - fh) / 2}px`, width: `${fw}px`, height: `${fh}px` });
    }
    toggleShot() {
        this.shotView = !this.shotView;
        if (!this.shotView) {
            // continue orbiting from where the shot camera looks
            const c = camAt(this.s, this.frame), { fwd } = camBasis(c.yaw, c.pitch);
            this.nav.radius = 6;
            this.nav.target.set(c.position[0] + fwd[0] * 6, c.position[1] + fwd[1] * 6, c.position[2] + fwd[2] * 6);
            this.nav.az = -c.yaw * DEG; this.nav.el = -c.pitch * DEG;
        }
        this.updateButtons(); this.applyNav(); this.syncCamera();
    }

    // ---------------------------------------------------------- scene sync
    rebuild() {
        const T = THREE;
        for (const [, m] of this.meshes) { this.boxGroup.remove(m.group); m.group.traverse((o) => { o.geometry?.dispose(); }); }
        this.meshes.clear();
        for (const b of this.s.boxes) {
            const group = new T.Group();
            const mats = Array.from({ length: 6 }, () => new T.MeshLambertMaterial({ color: b.color, transparent: true, opacity: 0.92 }));
            const mesh = new T.Mesh(new T.BoxGeometry(1, 1, 1), mats);
            mesh.userData.id = b.id;
            const edges = new T.LineSegments(new T.EdgesGeometry(new T.BoxGeometry(1, 1, 1)), new T.LineBasicMaterial({ color: 0x111111 }));
            group.add(mesh, edges);
            this.boxGroup.add(group);
            this.meshes.set(b.id, { group, mesh, edges, mats });
        }
        this.syncMeshes(); this.buildOutliner(); this.buildInfo(); this.syncTimeline(); this.syncCamera();
    }
    syncMeshes() {
        for (const b of this.s.boxes) {
            const m = this.meshes.get(b.id);
            if (!m) continue;
            const st = boxState(b, this.frame);
            m.group.position.set(...st.center);
            m.group.rotation.order = "ZXY";
            m.group.rotation.set((st.pitch || 0) * DEG, (st.roll || 0) * DEG, (st.yaw || 0) * DEG);
            m.group.scale.set(...st.size.map((v) => Math.max(Math.abs(v), 1e-3)));
            m.group.visible = !b.hidden;
            const sel = this.sel.has(b.id);
            m.edges.material.color.set(sel ? 0x1f6fff : 0x111111);
            m.mats.forEach((mt, i) => {
                mt.color.set(b.color);
                mt.emissive?.set(this.hoverFace && this.hoverFace.id === b.id && this.hoverFace.face === i ? 0x335577 : (sel ? 0x0a1a33 : 0x000000));
            });
        }
    }
    syncCamera() {
        const T = THREE;
        this.camGroup.clear();
        const pts = [];
        for (let f = 0; f < this.s.frames; f += Math.max(1, Math.floor(this.s.frames / 120))) pts.push(new T.Vector3(...camAt(this.s, f).position));
        pts.push(new T.Vector3(...camAt(this.s, this.s.frames - 1).position));
        this.camGroup.add(new T.Line(new T.BufferGeometry().setFromPoints(pts), new T.LineBasicMaterial({ color: 0xff8c1a })));
        for (const k of this.s.camera.keys) {
            const s = new T.Mesh(new T.SphereGeometry(0.07, 10, 8), new T.MeshBasicMaterial({ color: k.f === this.frame ? 0xffe14d : 0xff8c1a }));
            s.position.set(...k.position); this.camGroup.add(s);
        }
        if (this.shotView) return;
        // frustum at the current frame
        const c = camAt(this.s, this.frame), { right, up, fwd } = camBasis(c.yaw, c.pitch), [W, H] = this.plannerSize();
        const d = 1.2, hx = Math.tan(c.fov * DEG / 2) * d, hy = hx * H / W, P = c.position;
        const at = (sx, sy) => new T.Vector3(P[0] + fwd[0] * d + right[0] * sx + up[0] * sy, P[1] + fwd[1] * d + right[1] * sx + up[1] * sy, P[2] + fwd[2] * d + right[2] * sx + up[2] * sy);
        const o = new T.Vector3(...P), a = at(-hx, hy), b = at(hx, hy), cc = at(hx, -hy), e = at(-hx, -hy), tp = at(0, hy * 1.5);
        const seg = [o, a, o, b, o, cc, o, e, a, b, b, cc, cc, e, e, a, a, tp, tp, b];
        this.camGroup.add(new T.LineSegments(new T.BufferGeometry().setFromPoints(seg), new T.LineBasicMaterial({ color: 0xff8c1a })));
    }
    changed() {
        this.syncMeshes(); this.syncCamera(); this.syncTimeline(); this.buildInfo(); this.buildOutliner();
        if (this.shotView) this.applyShot();
    }

    // ---------------------------------------------------------- outliner
    buildOutliner() {
        const ol = this.ol; ol.innerHTML = "";
        const h = document.createElement("div"); h.style.cssText = "font-weight:600;margin:2px 4px 6px;display:flex;justify-content:space-between";
        h.innerHTML = `<span>Outliner</span><span style="opacity:.6">${this.s.boxes.length}</span>`; ol.appendChild(h);
        const camIt = document.createElement("div"); camIt.className = "it" + (this.sel.has("@camera") ? " sel" : "");
        camIt.innerHTML = `<span class="sw" style="background:#ff8c1a"></span><span class="nm">Shot camera</span><span style="opacity:.6">${this.s.camera.keys.length} keys</span>`;
        camIt.onclick = () => { this.sel = new Set(["@camera"]); this.changed(); };
        camIt.oncontextmenu = (e) => { e.preventDefault(); this.menu(e, "@camera"); };
        ol.appendChild(camIt);
        for (const b of this.s.boxes) {
            const it = document.createElement("div"); it.className = "it" + (this.sel.has(b.id) ? " sel" : "");
            it.title = b.label || "";
            it.innerHTML = `<span class="sw" style="background:${b.color}"></span><span class="nm"></span>${b.keys?.length ? '<span title="animated">◆</span>' : ""}<span class="eye" title="Hide / show" style="opacity:${b.hidden ? .35 : .8}">${b.hidden ? "◌" : "●"}</span>`;
            it.querySelector(".nm").textContent = b.id + (b.label ? ` · ${b.label}` : "");
            it.onclick = (e) => {
                if (e.target.classList.contains("eye")) { this.push(); b.hidden = !b.hidden; this.changed(); return; }
                if (e.shiftKey) { this.sel.has(b.id) ? this.sel.delete(b.id) : this.sel.add(b.id); this.sel.delete("@camera"); }
                else this.sel = new Set([b.id]);
                this.changed();
            };
            it.ondblclick = () => this.centerOn(b.id);
            it.oncontextmenu = (e) => { e.preventDefault(); if (!this.sel.has(b.id)) { this.sel = new Set([b.id]); this.changed(); } this.menu(e, b.id); };
            ol.appendChild(it);
        }
        const add = document.createElement("button"); add.textContent = "+ Box"; add.style.marginTop = "8px";
        add.title = "Add a 1 m box in front of the view"; add.onclick = () => this.addBox(); ol.appendChild(add);
    }
    menu(e, id) {
        this.closeMenu();
        const m = this.menuEl = document.createElement("div"); m.className = "menu";
        const items = id === "@camera" ? [
            ["Center view on camera", () => this.centerOnCamera()],
            [this.shotView ? "Leave shot camera" : "Look through shot camera", () => this.toggleShot()],
            ["Key camera from current view", () => this.keyCamera()],
            ["Delete camera key at this frame", () => this.unkeyCamera()],
            ["Ease camera moves: " + (this.s.camera.ease === "ease" ? "on" : "off"), () => { this.push(); this.s.camera.ease = this.s.camera.ease === "ease" ? "linear" : "ease"; this.changed(); }],
        ] : [
            ["Center view on box", () => this.centerOn(id)],
            ["Aim shot camera at box", () => this.aimCamera(id)],
            null,
            ["Rename…", () => this.rename(id)],
            ["Edit description", () => { this.sel = new Set([id]); this.changed(); this.ei.querySelector("textarea")?.focus(); }],
            ["Duplicate", () => this.duplicate(id)],
            [this.box(id).hidden ? "Show" : "Hide", () => { this.push(); this.box(id).hidden = !this.box(id).hidden; this.changed(); }],
            null,
            ["Keyframe at this frame", () => { this.sel = new Set([id]); this.keySelected(); }],
            ["Delete keyframe at this frame", () => this.unkey(id)],
            ["Clear animation", () => this.clearAnim(id)],
            null,
            ["Delete", () => { this.sel = new Set([id]); this.deleteSel(); }],
        ];
        for (const it of items) {
            if (!it) { m.appendChild(document.createElement("hr")); continue; }
            const d = document.createElement("div"); d.textContent = it[0];
            d.onclick = () => { this.closeMenu(); it[1](); }; m.appendChild(d);
        }
        m.style.left = `${e.clientX}px`; m.style.top = `${e.clientY}px`;
        this.root.appendChild(m);
        const r = m.getBoundingClientRect();
        if (r.bottom > innerHeight) m.style.top = `${innerHeight - r.height - 4}px`;
        setTimeout(() => { this.menuClose = () => this.closeMenu(); window.addEventListener("pointerdown", this.menuClose, { once: true, capture: false }); }, 0);
        m.addEventListener("pointerdown", (ev) => ev.stopPropagation());
    }
    closeMenu() { this.menuEl?.remove(); this.menuEl = null; }

    // ---------------------------------------------------------- entity info
    buildInfo() {
        const ei = this.ei; ei.innerHTML = "";
        const title = (t) => { const h = document.createElement("div"); h.style.cssText = "font-weight:600;margin-bottom:4px"; h.textContent = t; ei.appendChild(h); };
        const ids = [...this.sel];
        if (ids.length === 1 && ids[0] === "@camera") {
            title("Shot camera");
            const c = camAt(this.s, this.frame);
            this.vecRow("Position (m)", c.position, (v) => this.editCamera({ position: v }));
            this.numRow("Yaw / pitch (°)", [c.yaw, c.pitch], (v) => this.editCamera({ yaw: v[0], pitch: v[1] }));
            this.numRow("Horizontal FOV (°)", [c.fov], (v) => this.editCamera({ fov: Math.max(5, Math.min(170, v[0])) }));
            const p = document.createElement("div"); p.style.cssText = "margin-top:8px;opacity:.75";
            p.textContent = `Keys at frames ${this.s.camera.keys.map((k) => k.f).sort((a, b) => a - b).join(", ")}. Edits write a key at frame ${this.frame}.`;
            ei.appendChild(p);
            return;
        }
        if (ids.length !== 1) {
            title(ids.length ? `${ids.length} boxes selected` : "Scene");
            const p = document.createElement("div"); p.style.opacity = ".75";
            p.innerHTML = `Boxes are the world for JiT-World: each one's description is bound to the pixels its box covers.<br><br>
Units are metres, z is up, the camera looks along +y at yaw 0.<br><br>${this.s.frames} frames = ${Math.ceil(this.s.frames / 17)} blocks of 17.`;
            ei.appendChild(p); return;
        }
        const b = this.box(ids[0]); if (!b) return;
        const st = boxState(b, this.frame);
        title(b.keys?.length ? `Box (animated, ${b.keys.length} keys)` : "Box");
        const lab = (t) => { const l = document.createElement("label"); l.textContent = t; ei.appendChild(l); };
        lab("ID");
        const idIn = document.createElement("input"); idIn.value = b.id; idIn.style.width = "100%";
        idIn.onchange = () => this.rename(b.id, idIn.value); ei.appendChild(idIn);
        lab("Description (what the model draws in this box)");
        const ta = document.createElement("textarea"); ta.rows = 3; ta.style.width = "100%"; ta.value = b.label || "";
        ta.onchange = () => { this.push(); b.label = ta.value; this.buildOutliner(); };
        ta.onkeydown = (e) => e.stopPropagation(); ei.appendChild(ta);
        lab("Colour");
        const col = document.createElement("input"); col.type = "color"; col.value = b.color;
        col.oninput = () => { b.color = col.value; this.syncMeshes(); }; col.onchange = () => { this.push(); this.buildOutliner(); }; ei.appendChild(col);
        this.vecRow("Centre (m)", st.center, (v) => this.editBox(b, (s) => { s.center = v; }));
        this.vecRow("Size w × d × h (m)", st.size, (v) => this.editBox(b, (s) => { s.size = v.map((x) => Math.max(0.01, Math.abs(x))); }));
        this.numRow("Yaw (°)", [st.yaw || 0], (v) => this.editBox(b, (s) => { s.yaw = v[0]; }));
        if (b.keys?.length) {
            lab("Keys");
            const kl = document.createElement("div"); kl.style.cssText = "display:flex;flex-wrap:wrap;gap:3px";
            for (const k of [...b.keys].sort((x, y) => x.f - y.f)) {
                const kb = document.createElement("button"); kb.textContent = k.f; kb.onclick = () => this.setFrame(k.f);
                if (k.f === this.frame) kb.classList.add("on"); kl.appendChild(kb);
            }
            ei.appendChild(kl);
        }
    }
    vecRow(label, v, fn) { this.numRow(label, v, fn); }
    numRow(label, vals, fn) {
        const l = document.createElement("label"); l.textContent = label; this.ei.appendChild(l);
        const row = document.createElement("div"); row.className = "row";
        const ins = vals.map((x) => { const i = document.createElement("input"); i.type = "number"; i.step = "0.05"; i.value = (+x).toFixed(3); row.appendChild(i); return i; });
        ins.forEach((i) => { i.onkeydown = (e) => e.stopPropagation(); i.onchange = () => { this.push(); fn(ins.map((j) => +j.value)); this.changed(); }; });
        this.ei.appendChild(row);
    }

    // ---------------------------------------------------------- timeline
    syncTimeline() {
        this.range.max = Math.max(0, this.s.frames - 1); this.range.value = this.frame;
        this.frameIn.value = this.frame; this.framesIn.value = this.s.frames;
        this.tlEl.querySelectorAll(".tick").forEach((t) => t.remove());
        const n = Math.max(1, this.s.frames - 1);
        const tick = (f, c) => { const d = document.createElement("div"); d.className = "tick"; d.style.left = `calc(${(f / n) * 100}% )`; d.style.background = c; this.tlEl.appendChild(d); };
        for (let f = 17; f < this.s.frames; f += 17) tick(f, "#555");
        for (const k of this.s.camera.keys) tick(k.f, "#ff8c1a");
        for (const id of this.sel) { const b = this.box(id); if (b?.keys) for (const k of b.keys) tick(k.f, "#4da3ff"); }
    }
    setFrame(f) {
        this.frame = Math.max(0, Math.min(this.s.frames - 1, f | 0));
        this.syncMeshes(); this.syncCamera(); this.syncTimeline(); this.buildInfo();
        if (this.shotView) this.applyShot();
    }
    togglePlay() { this.playing = !this.playing; this.playBtn.textContent = this.playing ? "❚❚" : "▶"; this.lastT = performance.now(); }
    tick() {
        if (!this.playing) return;
        const now = performance.now();
        if (now - this.lastT >= 1000 / (this.s.fps || 24)) { this.lastT = now; this.setFrame((this.frame + 1) % this.s.frames); }
    }

    // ---------------------------------------------------------- edits
    box(id) { return this.s.boxes.find((b) => b.id === id); }
    push() { this.undo.push(JSON.stringify(this.s)); if (this.undo.length > 200) this.undo.shift(); this.redo = []; }
    doUndo() { if (!this.undo.length) return; this.redo.push(JSON.stringify(this.s)); this.s = parseScene(this.undo.pop()); this.sel = new Set([...this.sel].filter((i) => i === "@camera" || this.box(i))); this.rebuild(); }
    doRedo() { if (!this.redo.length) return; this.undo.push(JSON.stringify(this.s)); this.s = parseScene(this.redo.pop()); this.rebuild(); }
    // apply a change to the box at the current frame: animated boxes get a key (auto-key), static ones change everywhere
    editBox(b, fn, from) {
        const st = from ? clone(from) : boxState(b, this.frame);
        fn(st);
        if (b.keys?.length && this.autoKey) {
            const k = b.keys.find((x) => x.f === this.frame);
            if (k) Object.assign(k, st); else b.keys.push({ f: this.frame, ...st });
        } else if (b.keys?.length) {
            // shift every key by the same change (moves the whole animation)
            const base = boxState(b, this.frame);
            const dc = st.center.map((x, i) => x - base.center[i]), dyaw = st.yaw - base.yaw;
            for (const k of b.keys) { if (k.center) k.center = k.center.map((x, i) => x + dc[i]); if (k.yaw != null) k.yaw += dyaw; if (k.size) k.size = st.size; }
            b.center = b.center.map((x, i) => x + dc[i]); b.yaw = (b.yaw || 0) + dyaw; b.size = st.size;
        } else { b.center = st.center; b.size = st.size; b.yaw = st.yaw; }
    }
    editCamera(ch) {
        const c = { ...camAt(this.s, this.frame), ...ch };
        const k = this.s.camera.keys.find((x) => x.f === this.frame);
        if (k) Object.assign(k, c); else this.s.camera.keys.push({ f: this.frame, ...c });
    }
    keySelected() {
        this.push();
        for (const id of this.sel) {
            const b = this.box(id); if (!b) continue;
            const st = boxState(b, this.frame);
            b.keys = b.keys || [];
            if (!b.keys.length && this.frame !== 0) b.keys.push({ f: 0, ...boxState(b, 0) });
            const k = b.keys.find((x) => x.f === this.frame);
            if (k) Object.assign(k, st); else b.keys.push({ f: this.frame, ...st });
        }
        this.changed();
    }
    unkey(id) { const b = this.box(id); if (!b?.keys) return; this.push(); const st = boxState(b, this.frame); b.keys = b.keys.filter((k) => k.f !== this.frame); if (!b.keys.length) Object.assign(b, st); this.changed(); }
    clearAnim(id) { const b = this.box(id); if (!b) return; this.push(); Object.assign(b, boxState(b, this.frame)); b.keys = []; this.changed(); }
    keyCamera() {
        this.push();
        let c;
        if (this.shotView) c = camAt(this.s, this.frame);
        else {
            const d = new THREE.Vector3(); this.cam.getWorldDirection(d);
            const [W, H] = this.plannerSize();
            const hfov = 2 * Math.atan(Math.tan(this.cam.fov * DEG / 2) * W / H) / DEG;
            c = { position: this.cam.position.toArray(), yaw: Math.atan2(d.x, d.y) / DEG, pitch: Math.asin(Math.max(-1, Math.min(1, d.z))) / DEG, fov: Math.min(120, hfov) };
        }
        const k = this.s.camera.keys.find((x) => x.f === this.frame);
        if (k) Object.assign(k, c); else this.s.camera.keys.push({ f: this.frame, ...c });
        this.changed();
    }
    unkeyCamera() { if (this.s.camera.keys.length < 2) return; this.push(); this.s.camera.keys = this.s.camera.keys.filter((k) => k.f !== this.frame); this.changed(); }
    aimCamera(id) {
        const b = this.box(id), st = boxState(b, this.frame), c = camAt(this.s, this.frame);
        const d = st.center.map((x, i) => x - c.position[i]);
        this.push();
        this.editCamera({ yaw: Math.atan2(d[0], d[1]) / DEG, pitch: Math.atan2(d[2], Math.hypot(d[0], d[1])) / DEG });
        this.changed();
    }
    rename(id, name) {
        const b = this.box(id); if (!b) return;
        if (name == null) name = prompt("Box ID", b.id);
        if (!name || name === b.id) return;
        this.push();
        const nid = uniqueId(this.s, name);
        const m = this.meshes.get(b.id); this.meshes.delete(b.id); b.id = nid; if (m) { m.mesh.userData.id = nid; this.meshes.set(nid, m); }
        if (this.sel.delete(id)) this.sel.add(nid);
        this.changed();
    }
    duplicate(id) {
        const b = this.box(id); if (!b) return;
        this.push();
        const n = clone(b); n.id = uniqueId(this.s, b.id);
        const dx = b.size[0] + 0.2;
        n.center = [n.center[0] + dx, n.center[1], n.center[2]];
        for (const k of n.keys || []) if (k.center) k.center = [k.center[0] + dx, k.center[1], k.center[2]];
        this.s.boxes.push(n); this.sel = new Set([n.id]); this.rebuild();
    }
    deleteSel() {
        const ids = [...this.sel].filter((i) => i !== "@camera"); if (!ids.length) return;
        this.push(); this.s.boxes = this.s.boxes.filter((b) => !ids.includes(b.id)); this.sel.clear(); this.rebuild();
    }
    addBox(center, size) {
        this.push();
        if (!center) { const t = this.nav.target; center = [t.x, t.y, 0.5]; }
        const b = { id: uniqueId(this.s, "box"), label: "", color: PALETTE[this.s.boxes.length % PALETTE.length],
                    center, size: size || [1, 1, 1], yaw: 0, keys: [] };
        this.s.boxes.push(b); this.sel = new Set([b.id]); this.rebuild();
        return b;
    }

    // ---------------------------------------------------------- camera navigation
    centerOn(id) {
        const st = boxState(this.box(id), this.frame);
        if (this.shotView) this.toggleShot();
        this.nav.target.set(...st.center);
        this.nav.radius = Math.max(1.5, 2.6 * Math.hypot(...st.size));
        this.applyNav();
    }
    centerOnCamera() { const c = camAt(this.s, this.frame); if (this.shotView) this.toggleShot(); this.nav.target.set(...c.position); this.nav.radius = 4; this.applyNav(); }
    zoomExtents() {
        if (this.shotView) this.toggleShot();
        const pts = [];
        for (const b of this.s.boxes) if (!b.hidden) pts.push(...corners(boxState(b, this.frame)));
        for (const k of this.s.camera.keys) pts.push(k.position);
        if (!pts.length) pts.push([0, 0, 0], [4, 4, 2]);
        const lo = [0, 1, 2].map((i) => Math.min(...pts.map((p) => p[i]))), hi = [0, 1, 2].map((i) => Math.max(...pts.map((p) => p[i])));
        this.nav.target.set((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
        this.nav.radius = Math.max(3, 1.4 * Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / (2 * Math.tan(22.5 * DEG)));
        this.applyNav();
    }
    view(v) {
        if (this.shotView) this.toggleShot();
        const set = { top: [0, 1.55], front: [0, 0.02], right: [Math.PI / 2, 0.02], iso: [-0.75, 0.6] }[v];
        this.nav.az = set[0]; this.nav.el = set[1]; this.applyNav();
    }
    wheel(e) {
        if (this.shotView) {   // dolly the shot camera's FOV in shot view
            this.push(); const c = camAt(this.s, this.frame);
            this.editCamera({ fov: Math.max(5, Math.min(150, c.fov * (e.deltaY > 0 ? 1.06 : 1 / 1.06))) }); this.changed(); return;
        }
        const f = e.deltaY > 0 ? 1.15 : 1 / 1.15;
        // zoom toward the point under the cursor
        const hit = this.groundPoint(e, this.nav.target.z) || this.nav.target.clone();
        this.nav.target.lerp(hit, 1 - f);
        this.nav.radius = Math.max(0.3, Math.min(800, this.nav.radius * f));
        this.applyNav();
    }
    orbitDrag(dx, dy) { this.nav.az -= dx * 0.006; this.nav.el += dy * 0.006; this.applyNav(); }
    panDrag(dx, dy) {
        const T = THREE, r = this.vp.getBoundingClientRect();
        const scale = 2 * this.nav.radius * Math.tan(this.cam.fov * DEG / 2) / r.height;
        const right = new T.Vector3().setFromMatrixColumn(this.cam.matrixWorld, 0), up = new T.Vector3().setFromMatrixColumn(this.cam.matrixWorld, 1);
        this.nav.target.addScaledVector(right, -dx * scale).addScaledVector(up, dy * scale);
        this.applyNav();
    }

    // ---------------------------------------------------------- picking
    ndc(e) { const r = this.renderer.domElement.getBoundingClientRect(); return new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1); }
    pickBox(e) {
        this.ray.setFromCamera(this.ndc(e), this.cam);
        const hits = this.ray.intersectObjects([...this.meshes.values()].filter((m) => m.group.visible).map((m) => m.mesh), false);
        if (!hits.length) return null;
        const h = hits[0];
        return { id: h.object.userData.id, face: h.face.materialIndex, point: h.point.clone(), normal: h.face.normal.clone().transformDirection(h.object.matrixWorld) };
    }
    planePoint(e, normal, point) {
        this.ray.setFromCamera(this.ndc(e), this.cam);
        const pl = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, point), out = new THREE.Vector3();
        return this.ray.ray.intersectPlane(pl, out) ? out : null;
    }
    groundPoint(e, z = 0) { return this.planePoint(e, new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 0, z)); }
    // distance along a world line (origin, dir) closest to the mouse ray
    lineParam(e, origin, dir) {
        this.ray.setFromCamera(this.ndc(e), this.cam);
        const r0 = this.ray.ray.origin, rd = this.ray.ray.direction, w = origin.clone().sub(r0);
        const a = dir.dot(dir), b = dir.dot(rd), c = rd.dot(rd), d = dir.dot(w), ee = rd.dot(w);
        const den = a * c - b * b; if (Math.abs(den) < 1e-9) return 0;
        return (b * ee - c * d) / den;
    }
    snapPoint(e, p) {
        // box corners within 12 px win (SketchUp endpoint inference), else the grid
        this.snapDot.visible = false; this.tip.style.display = "none";
        if (!this.snap || !p) return p;
        const r = this.renderer.domElement.getBoundingClientRect();
        let best = null, bd = 12;
        for (const b of this.s.boxes) {
            if (b.hidden || (this.op && this.op.ids && this.op.ids.includes(b.id))) continue;
            for (const c of corners(boxState(b, this.frame))) {
                const v = new THREE.Vector3(...c).project(this.cam);
                if (v.z > 1) continue;
                const d = Math.hypot((v.x + 1) / 2 * r.width + r.left - e.clientX, (1 - v.y) / 2 * r.height + r.top - e.clientY);
                if (d < bd) { bd = d; best = c; }
            }
        }
        if (best) {
            this.snapDot.position.set(...best); this.snapDot.visible = true;
            this.tip.style.display = "block"; this.tip.textContent = "Endpoint";
            this.tip.style.left = `${e.clientX - r.left + 12}px`; this.tip.style.top = `${e.clientY - r.top + 12}px`;
            return new THREE.Vector3(...best);
        }
        const g = this.grid, q = p.clone();
        q.x = Math.round(q.x / g) * g; q.y = Math.round(q.y / g) * g;
        return q;
    }
    setVcb(label, value) { this.vcbLabel.textContent = label; this.vcbIn.value = value; }

    // ---------------------------------------------------------- pointer
    down(e) {
        this.closeMenu();
        this.renderer.domElement.setPointerCapture(e.pointerId);
        this.ptr = { x: e.clientX, y: e.clientY, button: e.button, moved: false, shift: e.shiftKey };
        if (e.button === 1 || (e.button === 0 && (this.tool === "orbit" || this.tool === "pan"))) {
            this.ptr.nav = (e.button === 1 && e.shiftKey) || this.tool === "pan" ? "pan" : "orbit";
            if (this.shotView) this.ptr.before = JSON.stringify(this.s);
            e.preventDefault(); return;
        }
        if (e.button !== 0) return;
        if (this.op && this.op.armed) { this.finishOp(); return; }   // click-move-click second click
        this.startOp(e);
    }
    move(e) {
        if (this.ptr && this.ptr.nav) {
            const dx = e.clientX - this.ptr.x, dy = e.clientY - this.ptr.y; this.ptr.x = e.clientX; this.ptr.y = e.clientY;
            if (this.shotView) {   // look around / move the shot camera from inside it
                const c = camAt(this.s, this.frame);
                if (this.ptr.nav === "orbit") this.editCamera({ yaw: c.yaw + dx * 0.15, pitch: Math.max(-89, Math.min(89, c.pitch - dy * 0.15)) });
                else { const { right, up } = camBasis(c.yaw, c.pitch), s = 0.01; this.editCamera({ position: c.position.map((v, i) => v - right[i] * dx * s + up[i] * dy * s) }); }
                this.syncCamera(); this.applyShot(); return;
            }
            this.ptr.nav === "pan" ? this.panDrag(dx, dy) : this.orbitDrag(dx, dy); return;
        }
        if (this.ptr && Math.hypot(e.clientX - this.ptr.x, e.clientY - this.ptr.y) > 4) this.ptr.moved = true;
        if (this.op) { this.updateOp(e); return; }
        // hover feedback
        const prev = this.hoverFace;
        const h = (this.tool === "push" || this.tool === "select" || this.tool === "move" || this.tool === "erase" || this.tool === "rotate") ? this.pickBox(e) : null;
        this.hoverFace = h && this.tool === "push" ? { id: h.id, face: h.face } : null;
        if (this.tool === "rect") this.snapPoint(e, this.rectPlanePoint(e));
        if (JSON.stringify(prev) !== JSON.stringify(this.hoverFace)) this.syncMeshes();
        this.renderer.domElement.style.cursor = h ? "pointer" : (this.tool === "rect" ? "crosshair" : "default");
    }
    up(e) {
        const p = this.ptr; this.ptr = null;
        if (!p) return;
        if (p.nav) { if (this.shotView && p.before) { this.undo.push(p.before); this.redo = []; this.changed(); } return; }
        if (this.op) {
            if (p.moved || this.op.kind === "rect2") this.finishOp();
            else this.op.armed = true;    // click without drag: follow the mouse until the next click
        }
    }
    rectPlanePoint(e) {
        const h = this.pickBox(e);
        if (h && h.normal.z > 0.9) return this.planePoint(e, new THREE.Vector3(0, 0, 1), h.point);   // draw on a box top
        return this.groundPoint(e, 0);
    }

    // ---------------------------------------------------------- tool operations
    startOp(e) {
        const t = this.tool;
        if (t === "select" || t === "erase") {
            const h = this.pickBox(e);
            if (t === "erase") { if (h) { this.sel = new Set([h.id]); this.deleteSel(); } return; }
            if (!h) { if (!e.shiftKey) this.sel.clear(); }
            else if (e.shiftKey) { this.sel.has(h.id) ? this.sel.delete(h.id) : this.sel.add(h.id); }
            else this.sel = new Set([h.id]);
            this.sel.delete("@camera"); this.changed(); return;
        }
        if (t === "rect") {
            const p = this.snapPoint(e, this.rectPlanePoint(e)); if (!p) return;
            this.op = { kind: "rect", a: p.clone(), b: p.clone(), armed: true };
            this.setVcb("Dimensions", ""); return;
        }
        if (t === "push") {
            const h = this.pickBox(e); if (!h) return;
            const b = this.box(h.id), st = boxState(b, this.frame);
            this.sel = new Set([h.id]);
            this.op = { kind: "push", id: h.id, ids: [h.id], axis: Math.floor(h.face / 2), sign: h.face % 2 === 0 ? 1 : -1,
                        origin: h.point.clone(), normal: h.normal.clone().normalize(), st0: st, before: JSON.stringify(this.s), dist: 0 };
            this.setVcb("Distance", "0"); return;
        }
        if (t === "move" || t === "rotate") {
            const h = this.pickBox(e); if (!h) return;
            if (!this.sel.has(h.id)) this.sel = new Set([h.id]);
            const ids = [...this.sel].filter((i) => i !== "@camera");
            const st0 = Object.fromEntries(ids.map((i) => [i, boxState(this.box(i), this.frame)]));
            if (t === "move") {
                this.op = { kind: "move", ids, st0, base: h.point.clone(), planeZ: h.point.z, lock: null, before: JSON.stringify(this.s), copy: e.ctrlKey, delta: new THREE.Vector3() };
                this.setVcb("Distance", "0");
            } else {
                const c = st0[h.id].center;
                const p = this.groundPoint(e, c[2]);
                this.op = { kind: "rotate", ids, st0, pivot: new THREE.Vector3(...c), a0: Math.atan2(p.y - c[1], p.x - c[0]), before: JSON.stringify(this.s), angle: 0 };
                this.setVcb("Angle", "0");
            }
            this.changed();
        }
    }
    updateOp(e) {
        const o = this.op, T = THREE;
        if (o.kind === "rect") {
            const p = this.snapPoint(e, this.planePoint(e, new T.Vector3(0, 0, 1), o.a)); if (!p) return;
            o.b = p; this.drawRect(o.a, o.b);
            this.setVcb("Dimensions", `${Math.abs(o.b.x - o.a.x).toFixed(2)}, ${Math.abs(o.b.y - o.a.y).toFixed(2)}`); return;
        }
        if (o.kind === "pull" || o.kind === "push") {
            let d = this.lineParam(e, o.origin, o.normal);
            if (this.snap) d = Math.round(d / this.grid) * this.grid;
            this.applyPush(o, d); return;
        }
        if (o.kind === "move") {
            let p = this.planePoint(e, new T.Vector3(0, 0, 1), new T.Vector3(0, 0, o.planeZ));
            let delta;
            if (o.lock === 2) { delta = new T.Vector3(0, 0, this.lineParam(e, o.base, new T.Vector3(0, 0, 1))); }
            else {
                if (!p) return;
                p = this.snapPoint(e, p) || p;
                delta = p.clone().sub(o.base); delta.z = 0;
                if (o.lock === 0) delta.y = 0; if (o.lock === 1) delta.x = 0;
            }
            if (this.snap && o.lock !== null) delta.set(Math.round(delta.x / this.grid) * this.grid, Math.round(delta.y / this.grid) * this.grid, Math.round(delta.z / this.grid) * this.grid);
            this.applyMove(o, delta); return;
        }
        if (o.kind === "rotate") {
            const p = this.groundPoint(e, o.pivot.z); if (!p) return;
            let a = (Math.atan2(p.y - o.pivot.y, p.x - o.pivot.x) - o.a0) / DEG;
            const sn = Math.round(a / 15) * 15; if (Math.abs(a - sn) < 3) a = sn;
            this.applyRotate(o, a);
        }
    }
    applyPush(o, d) {
        this.s = parseScene(o.before);
        const b = this.box(o.id);
        this.editBox(b, (st) => {
            const s0 = o.st0.size[o.axis];
            const ns = Math.max(0.01, s0 + d);
            const real = ns - s0;
            st.size = [...o.st0.size]; st.size[o.axis] = ns;
            // the opposite face stays put: centre moves half the change along the face normal
            st.center = o.st0.center.map((x, i) => x + o.normal.getComponent(i) * real / 2);
        }, o.st0);
        o.dist = d;
        this.setVcb("Distance", d.toFixed(3));
        this.syncMeshes();
    }
    applyMove(o, delta) {
        this.s = parseScene(o.before);
        const ids = o.copy ? o.ids.map((id) => { const n = clone(this.box(id)); n.id = uniqueId(this.s, id); this.s.boxes.push(n); return n.id; }) : o.ids;
        ids.forEach((id, j) => {
            const st0 = o.st0[o.ids[j]];
            this.editBox(this.box(id), (st) => { st.center = st0.center.map((x, i) => x + delta.getComponent(i)); }, st0);
        });
        o.delta = delta; o.newIds = ids;
        if (o.copy) { this.rebuildMeshesOnly(); }
        this.setVcb("Distance", delta.length().toFixed(3));
        this.syncMeshes();
    }
    applyRotate(o, a) {
        this.s = parseScene(o.before);
        for (const id of o.ids) {
            const st0 = o.st0[id];
            this.editBox(this.box(id), (st) => {
                st.yaw = (st0.yaw || 0) + a;
                const r = a * DEG, dx = st0.center[0] - o.pivot.x, dy = st0.center[1] - o.pivot.y;
                st.center = [o.pivot.x + Math.cos(r) * dx - Math.sin(r) * dy, o.pivot.y + Math.sin(r) * dx + Math.cos(r) * dy, st0.center[2]];
            }, st0);
        }
        o.angle = a; this.setVcb("Angle", a.toFixed(1)); this.syncMeshes();
    }
    rebuildMeshesOnly() {
        const T = THREE;
        for (const b of this.s.boxes) if (!this.meshes.has(b.id)) {
            const group = new T.Group();
            const mats = Array.from({ length: 6 }, () => new T.MeshLambertMaterial({ color: b.color, transparent: true, opacity: 0.92 }));
            const mesh = new T.Mesh(new T.BoxGeometry(1, 1, 1), mats); mesh.userData.id = b.id;
            const edges = new T.LineSegments(new T.EdgesGeometry(new T.BoxGeometry(1, 1, 1)), new T.LineBasicMaterial({ color: 0x111111 }));
            group.add(mesh, edges); this.boxGroup.add(group); this.meshes.set(b.id, { group, mesh, edges, mats });
        }
        for (const [id, m] of [...this.meshes]) if (!this.box(id)) { this.boxGroup.remove(m.group); this.meshes.delete(id); }
    }
    drawRect(a, b) {
        const T = THREE;
        this.preview.clear();
        const z = a.z + 0.002;
        const pts = [[a.x, a.y], [b.x, a.y], [b.x, b.y], [a.x, b.y], [a.x, a.y]].map(([x, y]) => new T.Vector3(x, y, z));
        this.preview.add(new T.Line(new T.BufferGeometry().setFromPoints(pts), new T.LineBasicMaterial({ color: 0x1f6fff })));
        const w = Math.abs(b.x - a.x), d = Math.abs(b.y - a.y);
        if (w > 1e-4 && d > 1e-4) {
            const m = new T.Mesh(new T.PlaneGeometry(w, d), new T.MeshBasicMaterial({ color: 0x1f6fff, transparent: true, opacity: 0.18, side: T.DoubleSide }));
            m.position.set((a.x + b.x) / 2, (a.y + b.y) / 2, z); this.preview.add(m);
        }
    }
    finishOp() {
        const o = this.op; if (!o) return;
        if (o.kind === "rect") {
            this.preview.clear();
            const w = Math.abs(o.b.x - o.a.x), d = Math.abs(o.b.y - o.a.y);
            if (w < 0.01 || d < 0.01) { this.op = null; return; }
            // create a flat box and go straight into pulling its top up (SketchUp: rectangle, then push/pull)
            this.op = null;
            const b = this.addBox([(o.a.x + o.b.x) / 2, (o.a.y + o.b.y) / 2, o.a.z + 0.005], [w, d, 0.01]);
            const st = boxState(b, this.frame);
            this.op = { kind: "pull", id: b.id, ids: [b.id], axis: 2, sign: 1, origin: new THREE.Vector3(st.center[0], st.center[1], o.a.z + 0.01),
                        normal: new THREE.Vector3(0, 0, 1), st0: st, before: JSON.stringify(this.s), dist: 0, armed: true };
            this.setVcb("Height", "");
            return;
        }
        if (o.before && o.kind !== "rect") { this.undo.push(o.before); this.redo = []; }
        this.op = null;
        this.snapDot.visible = false; this.tip.style.display = "none";
        this.rebuild();
    }
    cancelOp() {
        const o = this.op; if (!o) return;
        this.preview.clear();
        if (o.before) this.s = parseScene(o.before);
        this.op = null; this.rebuild();
    }
    applyVcb() {
        const o = this.op, txt = (this.vcb || "").trim();
        const nums = txt.split(/[,;x ]+/).filter(Boolean).map(Number).filter((v) => isFinite(v));
        if (!nums.length) return;
        if (o && o.kind === "rect") {
            const w = nums[0], d = nums.length > 1 ? nums[1] : nums[0];
            o.b = new THREE.Vector3(o.a.x + Math.sign(o.b.x - o.a.x || 1) * w, o.a.y + Math.sign(o.b.y - o.a.y || 1) * d, o.a.z);
            this.finishOp();
        } else if (o && (o.kind === "push" || o.kind === "pull")) { this.applyPush(o, nums[0]); this.finishOp(); }
        else if (o && o.kind === "move") {
            const dir = o.delta.length() > 1e-6 ? o.delta.clone().normalize() : new THREE.Vector3(...[[1, 0, 0], [0, 1, 0], [0, 0, 1]][o.lock ?? 0]);
            this.applyMove(o, dir.multiplyScalar(nums[0])); this.finishOp();
        } else if (o && o.kind === "rotate") { this.applyRotate(o, nums[0]); this.finishOp(); }
        this.vcb = ""; this.vcbIn.value = "";
    }

    // ---------------------------------------------------------- keys
    key(e) {
        if (!this.root.isConnected) return;
        const tag = (e.target.tagName || "").toLowerCase();
        if ((tag === "input" || tag === "textarea") && e.target !== document.body) return;
        e.stopPropagation();
        const k = e.key;
        if ((e.ctrlKey || e.metaKey) && k.toLowerCase() === "z") { e.preventDefault(); this.doUndo(); return; }
        if ((e.ctrlKey || e.metaKey) && k.toLowerCase() === "y") { e.preventDefault(); this.doRedo(); return; }
        if (this.op && this.op.kind === "move" && k.startsWith("Arrow")) {
            e.preventDefault();
            const l = { ArrowRight: 0, ArrowLeft: 1, ArrowUp: 2, ArrowDown: null }[k];
            this.op.lock = this.op.lock === l ? null : l; return;
        }
        if (this.op && this.op.kind === "move" && k === "Control") { this.op.copy = !this.op.copy; return; }
        if (/^[0-9.,\-]$/.test(k)) { e.preventDefault(); this.vcb += k; this.vcbIn.value = this.vcb; return; }
        if (k === "Backspace") { this.vcb = this.vcb.slice(0, -1); this.vcbIn.value = this.vcb; e.preventDefault(); return; }
        if (k === "Enter") { this.applyVcb(); e.preventDefault(); return; }
        if (k === "Escape") { if (this.op) this.cancelOp(); else this.setTool("select"); e.preventDefault(); return; }
        if (k === "Delete") { this.deleteSel(); e.preventDefault(); return; }
        if (k === "Z" && e.shiftKey) { this.zoomExtents(); return; }
        if (k === "K" && e.shiftKey) { this.keyCamera(); return; }
        const map = { " ": "select", r: "rect", p: "push", m: "move", q: "rotate", e: "erase", o: "orbit", h: "pan" };
        if (map[k.toLowerCase()] && !e.ctrlKey && !e.metaKey) { e.preventDefault(); this.setTool(map[k.toLowerCase()]); return; }
        if (k.toLowerCase() === "c") { this.toggleShot(); return; }
        if (k.toLowerCase() === "k") { this.keySelected(); return; }
    }

    // ---------------------------------------------------------- point cloud
    async loadCloud() {
        const c = this.owner.cloud; if (!c) return;
        try {
            const url = api.apiURL(`/view?filename=${encodeURIComponent(c.filename)}&subfolder=${encodeURIComponent(c.subfolder)}&type=${c.type}`);
            const buf = await (await fetch(url)).arrayBuffer();
            const n = new Uint32Array(buf, 0, 1)[0];
            const xyz = new Float32Array(buf, 4, n * 3), rgb = new Uint8Array(buf, 4 + n * 12, n * 3);
            const T = THREE, g = new T.BufferGeometry();
            g.setAttribute("position", new T.BufferAttribute(new Float32Array(xyz), 3));
            g.setAttribute("color", new T.BufferAttribute(new Float32Array(rgb).map((v) => v / 255), 3));
            this.cloudObj = new T.Points(g, new T.PointsMaterial({ size: 2, sizeAttenuation: false, vertexColors: true }));
            this.cloudObj.matrixAutoUpdate = false;
            this.placeCloud();
            this.scene3.add(this.cloudObj);
            this.updateButtons();
        } catch (err) { console.warn("[BoxWorld] point cloud", err); }
    }
    placeCloud() {
        // points are in the frame-0 camera's OpenCV frame (x right, y down, z forward): world = C0 * p
        if (!this.cloudObj) return;
        const c = camAt(this.s, 0), { right, up, fwd } = camBasis(c.yaw, c.pitch), P = c.position;
        const m = new THREE.Matrix4().set(right[0], -up[0], fwd[0], P[0], right[1], -up[1], fwd[1], P[1], right[2], -up[2], fwd[2], P[2], 0, 0, 0, 1);
        this.cloudObj.matrix.copy(m); this.cloudObj.matrixWorldNeedsUpdate = true;
    }
}

app.registerExtension({
    name: "ZLD.BoxWorldPlanner",
    getCustomWidgets() {
        return {
            ZLD_BOXWORLD(node, inputName, inputData) {
                const w = new PlannerWidget(node, inputName);
                const def = inputData?.[1]?.default;
                if (def) { w.scene = parseScene(def); w.refresh(); }
                node.__zldPlanner = w;
                return { widget: w.widget };
            },
        };
    },
    nodeCreated(node) {
        if (node.comfyClass !== NODE) return;
        const orig = node.onExecuted;
        node.onExecuted = function (msg) {
            orig?.apply(this, arguments);
            const c = msg?.zld_cloud?.[0];
            if (c && node.__zldPlanner) node.__zldPlanner.cloud = c;
        };
        // DOM widget values are not always pushed through setValue when a saved workflow loads: read them back here
        const origConf = node.onConfigure;
        node.onConfigure = function (info) {
            const r = origConf?.apply(this, arguments);
            const i = (this.widgets || []).findIndex((w) => w.name === "scene");
            const v = info?.widgets_values?.[i];
            if (i >= 0 && v != null && this.__zldPlanner) { this.__zldPlanner.scene = parseScene(v); this.__zldPlanner.refresh(); }
            return r;
        };
        const sizes = node.widgets?.filter((w) => w.name === "width" || w.name === "height") || [];
        for (const w of sizes) { const cb = w.callback; w.callback = function () { const r = cb?.apply(this, arguments); node.__zldPlanner?.draw(); return r; }; }
        const sz = node.computeSize?.(); if (sz) node.setSize([Math.max(node.size[0], 380), Math.max(node.size[1], sz[1])]);
    },
});

export { parseScene, boxState, camAt, camBasis, projectEdges, corners };
