// Box World Planner: a small SketchUp-style 3D box editor for JiT-World scenes and SurfShot camera moves.
//
// The node's "scene" input (type ZLD_BOXWORLD) holds the world as JSON (schema zld-boxworld-v1, z up, metres):
//   {frames, fps, boxes:[{id, label, color, center:[x,y,z], size:[w,d,h], yaw, [pitch, roll], keys:[{f, center, size, yaw}],
//                         [plane, backdrop, image:{filename, subfolder, type}, kind, loras:[{name, strength}]]}],
//    camera:{keys:[{f, position, yaw, pitch, fov}]},
//    [sun:{keys:[{f, azimuth, elevation, strength}], ease, ambient, softness}]}
// sun (optional): azimuth = where it shines from (0 = +y, 90 = +x), elevation above the horizon, softness = half-angle in degrees.
// A box with casts_shadow:false lets the sun through. Box World Guide Render draws the same sun and shadows.
// plane: a flat camera-facing card drawn in the 2D view (size d = 0.01). backdrop: a plane carrying an uploaded image.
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
const SUN_FIELDS = ["azimuth", "elevation", "strength"];
const SUN_DEF = { azimuth: -150, elevation: 50, strength: 1 };
function sunAt(s, f) { return s.sun?.keys?.length ? sampleKeys(s.sun.keys.map((k) => ({ ...SUN_DEF, ...k })), f, SUN_FIELDS, s.sun.ease) : null; }
function sunDir(o) { const a = o.azimuth * DEG, e = o.elevation * DEG; return [Math.sin(a) * Math.cos(e), Math.cos(a) * Math.cos(e), Math.sin(e)]; }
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
const GIZMO_MODES = [["translate", "Move", "W"], ["rotate", "Turn", "E"], ["scale", "Scale", "R"]];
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
    ["select", "Select", "Space"], ["rect", "Rectangle", "B"], ["push", "Push/Pull", "P"], ["move", "Move", "M"],
    ["rotate", "Rotate", "Q"], ["erase", "Eraser", "X"], ["orbit", "Orbit", "O"], ["pan", "Pan", "H"],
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
        this.gizmoMode = "translate";   // Unreal-style gizmo on the selection (W / E / R, Space cycles)
        this.gizmoLocal = false;        // translate along world or box axes (scale is always box axes)
        this.mode2d = false;            // 2D view: draw rectangles through the shot camera, they become planes
        this.drawDepth = 5; this.backDepth = 10;
        this.texCache = new Map();
    }

    // ---------------------------------------------------------- DOM
    open() {
        const css = `
.zbw{position:fixed;inset:0;z-index:10000;display:grid;grid-template-columns:230px 1fr 270px;grid-template-rows:auto 1fr 70px;
 background:#1b1d22;color:#ddd;font:12px/1.35 system-ui,sans-serif;user-select:none}
.zbw button{background:#2a2e36;color:#ddd;border:1px solid #444;border-radius:4px;padding:3px 7px;cursor:pointer}
.zbw button.on{background:#2d6cdf;border-color:#2d6cdf;color:#fff}
.zbw input,.zbw textarea,.zbw select{background:#111;color:#eee;border:1px solid #444;border-radius:3px;padding:2px 4px;font:12px system-ui}
.zbw .tb{grid-column:1/4;display:flex;flex-wrap:wrap;gap:4px;align-items:center;padding:6px;border-bottom:1px solid #333}
.zbw .tb button,.zbw .tb label{white-space:nowrap}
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
        // ComfyUI also takes Ctrl+Z on the window and would reload the whole graph under the planner, which loses the edits.
        // It leaves the key alone while something editable has the focus, so a hidden editable element keeps it.
        const sink = this.sink = document.createElement("div");
        sink.contentEditable = "true"; sink.tabIndex = -1;
        sink.style.cssText = "position:absolute;left:0;top:0;width:1px;height:1px;opacity:0;overflow:hidden;pointer-events:none";
        for (const n of ["beforeinput", "paste", "drop"]) sink.addEventListener(n, (e) => e.preventDefault());
        root.appendChild(sink);
        const editing = (el) => el && root.contains(el) && (el === sink || (/^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName) && !/^(range|checkbox)$/.test(el.type)));
        const keep = () => { if (root.isConnected && !editing(document.activeElement)) sink.focus({ preventScroll: true }); };
        root.addEventListener("focusin", keep);
        root.addEventListener("focusout", (e) => { if (!e.relatedTarget) queueMicrotask(keep); });
        root.addEventListener("pointerup", () => setTimeout(keep, 0));
        this.keepFocus = () => queueMicrotask(keep);   // rebuilding a panel can remove the focused field without a focusout event
        keep();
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
        this.btn2d = this.btn(t, "2D", "2D planner (V): draw rectangles through the shot camera; each becomes a flat plane you can move in 3D", () => this.toggle2d());
        this.sep(t);
        this.gizBtns = {};
        for (const [id, name, key] of GIZMO_MODES) this.gizBtns[id] = this.btn(t, name, `${name} gizmo (${key}); Space cycles`, () => this.setGizmo(id));
        this.localBtn = this.btn(t, "World", "Move along world axes or the box's own axes", () => { this.gizmoLocal = !this.gizmoLocal; this.updateButtons(); });
        this.sep(t);
        const num = (label, title, val, fn, parent = t) => {
            const l = document.createElement("label"); l.title = title; l.style.cssText = "display:flex;gap:3px;align-items:center";
            const i = document.createElement("input"); i.type = "number"; i.step = "0.5"; i.min = "0.1"; i.value = val; i.style.width = "48px";
            i.onkeydown = (e) => e.stopPropagation(); i.onchange = () => fn(Math.max(0.1, +i.value || val));
            l.append(label, i); parent.appendChild(l);
        };
        num("Draw m", "Distance from the shot camera for rectangles drawn in 2D", this.drawDepth, (v) => { this.drawDepth = v; });
        const bg = document.createElement("span"); bg.style.cssText = "display:flex;gap:4px;align-items:center"; t.appendChild(bg);
        this.btn(bg, "Backdrop image", "Load an image as a textured card in front of the shot camera; it stays put in 3D", () => this.pickBackdrop());
        num("at m", "Backdrop distance from the shot camera", this.backDepth, (v) => { this.backDepth = v; }, bg);
        this.fileIn = document.createElement("input"); this.fileIn.type = "file"; this.fileIn.accept = "image/*"; this.fileIn.style.display = "none";
        this.fileIn.onchange = () => { const f = this.fileIn.files?.[0]; this.fileIn.value = ""; if (f) this.uploadBackdrop(f); };
        t.appendChild(this.fileIn);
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
        this.btn(b, "Key sun", "Keyframe the sun at this frame (L); adds a sun if there is none", () => this.keySun());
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
        this.btn2d.classList.toggle("on", this.mode2d);
        for (const [id] of GIZMO_MODES) this.gizBtns[id].classList.toggle("on", this.gizmoMode === id);
        this.localBtn.textContent = this.gizmoLocal ? "Local" : "World"; this.localBtn.classList.toggle("on", this.gizmoLocal);
        this.snapBtn.classList.toggle("on", this.snap);
        this.cloudBtn.classList.toggle("on", !!(this.cloudObj && this.cloudObj.visible));
        this.cloudBtn.disabled = !this.cloudObj;
        const hints = {
            select: "Click a box to select, Shift+click to add. Drag the gizmo (W move, E turn, R scale; Alt+drag copies). F focus, End drops to the floor.",
            rect: this.mode2d ? "2D: drag a rectangle inside the yellow frame. It becomes a flat plane facing the camera at the 'Draw m' distance."
                              : "Click two corners on the ground or on a box top. Type w,d and Enter for exact size. Then pull up the height.",
            push: "Drag a face (or click, move, click). Type a distance and Enter.",
            move: "Drag a box. Arrow keys lock an axis (→ x red, ← y green, ↑ z blue). Hold Ctrl to copy. Type a distance.",
            rotate: "Drag around a box to turn it about its vertical axis. Snaps near 15°. Type degrees.",
            erase: "Click a box to delete it.", orbit: "Drag to orbit (middle mouse orbits in every tool).", pan: "Drag to pan (Shift+middle mouse pans in every tool).",
        };
        this.hud.textContent = hints[this.tool] + "  ·  wheel zoom · middle orbit · Shift+middle pan";
    }
    setTool(t) { this.cancelOp(); this.tool = t; this.updateButtons(); }
    setGizmo(m) { this.gizmoMode = m; if (this.tool !== "select") this.setTool("select"); this.updateButtons(); }
    toggle2d() {
        this.cancelOp();
        this.mode2d = !this.mode2d;
        if (this.mode2d) { if (!this.shotView) this.toggleShot(); this.tool = "rect"; }
        else if (this.shotView) this.toggleShot();
        this.updateButtons();
    }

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
        this.hemi = new T.HemisphereLight(0xffffff, 0x8a8a7a, 1.6); this.scene3.add(this.hemi);
        this.dl = new T.DirectionalLight(0xffffff, 1.2); this.dl.position.set(4, -6, 10); this.scene3.add(this.dl);
        this.renderer.shadowMap.enabled = true;
        this.amb = new T.AmbientLight(0xffffff, 0); this.scene3.add(this.amb);
        this.sunLight = new T.DirectionalLight(0xffffff, 0); this.sunLight.castShadow = true;
        this.sunLight.shadow.mapSize.set(4096, 4096); this.sunLight.shadow.normalBias = 0.02;
        this.scene3.add(this.sunLight, this.sunLight.target);
        // ground that only shows the shadow; the tinted ground below stays as it was
        this.sunGround = new T.Mesh(new T.PlaneGeometry(400, 400), new T.ShadowMaterial({ opacity: 0.45 }));
        this.sunGround.position.z = 0.002; this.sunGround.receiveShadow = true; this.sunGround.visible = false; this.scene3.add(this.sunGround);
        this.sunGroup = new T.Group(); this.scene3.add(this.sunGroup);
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
        this.buildGizmo();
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
        const loop = () => { this.raf = requestAnimationFrame(loop); this.tick(); this.updateGizmo(); this.renderer.render(this.scene3, this.cam); };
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
        if (!this.shotView && this.mode2d) { this.mode2d = false; if (this.tool === "rect") this.tool = "select"; }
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
        for (const b of this.s.boxes) this.makeMeshes(b);
        this.syncMeshes(); this.buildOutliner(); this.buildInfo(); this.syncTimeline(); this.syncCamera();
    }
    makeMeshes(b) {
        const T = THREE, group = new T.Group();
        const mats = Array.from({ length: 6 }, () => new T.MeshLambertMaterial({ color: b.color, transparent: true, opacity: b.image ? 0.2 : (b.plane ? 0.75 : 0.92) }));
        const mesh = new T.Mesh(new T.BoxGeometry(1, 1, 1), mats);
        mesh.userData.id = b.id; mesh.receiveShadow = true;
        const edges = new T.LineSegments(new T.EdgesGeometry(new T.BoxGeometry(1, 1, 1)), new T.LineBasicMaterial({ color: 0x111111 }));
        group.add(mesh, edges);
        let card = null;
        if (b.image) {
            // unit card on the box's -y side (the side the shot camera saw when it was placed); group scale sizes it
            card = new T.Mesh(new T.PlaneGeometry(1, 1), new T.MeshBasicMaterial({ color: 0xffffff, side: T.DoubleSide }));
            card.rotation.x = Math.PI / 2; card.position.y = -0.51;
            group.add(card);
            this.loadTex(b.image).then((tex) => { if (tex) { card.material.map = tex; card.material.needsUpdate = true; } });
        }
        this.boxGroup.add(group);
        this.meshes.set(b.id, { group, mesh, edges, mats, card });
    }
    async loadTex(img) {
        const key = `${img.type || "input"}/${img.subfolder || ""}/${img.filename}`;
        if (!this.texCache.has(key)) {
            const url = api.apiURL(`/view?filename=${encodeURIComponent(img.filename)}&subfolder=${encodeURIComponent(img.subfolder || "")}&type=${encodeURIComponent(img.type || "input")}`);
            this.texCache.set(key, new THREE.TextureLoader().loadAsync(url).then((t) => { t.colorSpace = THREE.SRGBColorSpace; return t; })
                .catch((err) => { console.warn("[BoxWorld] backdrop", err); return null; }));
        }
        return this.texCache.get(key);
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
            m.mesh.castShadow = b.casts_shadow !== false && (!b.image || b.casts_shadow === true);
            const sel = this.sel.has(b.id);
            m.edges.material.color.set(sel ? 0x1f6fff : 0x111111);
            m.mats.forEach((mt, i) => {
                mt.color.set(b.color);
                mt.emissive?.set(this.hoverFace && this.hoverFace.id === b.id && this.hoverFace.face === i ? 0x335577 : (sel ? 0x0a1a33 : 0x000000));
            });
        }
    }
    // the planner's own sun: replaces the fixed work light while the scene has one
    syncSun() {
        const T = THREE, o = sunAt(this.s, this.frame), on = !!o;
        this.sunGroup.clear();
        this.hemi.intensity = on ? 0 : 1.6; this.dl.intensity = on ? 0 : 1.2;
        this.sunGround.visible = on && o.elevation > 0 && o.strength > 0;
        if (!on) { this.amb.intensity = 0; this.sunLight.intensity = 0; this.scene3.background.set("#cfd8e3"); return; }
        const amb = Math.max(0, Math.min(1, this.s.sun.ambient ?? 0.25)), str = o.elevation > 0 ? Math.max(0, o.strength) : 0;
        this.amb.intensity = Math.PI * amb; this.sunLight.intensity = Math.PI * (1 - amb) * str;
        const dim = 0.2 + 0.8 * Math.min(1, Math.max(0, (o.elevation + 6) / 20));
        this.scene3.background.set("#cfd8e3").multiplyScalar(dim);
        // fit the shadow map around the boxes
        const box = new T.Box3();
        for (const b of this.s.boxes) if (!b.hidden && !b.backdrop) for (const c of corners(boxState(b, this.frame))) box.expandByPoint(new T.Vector3(...c));
        if (box.isEmpty()) box.set(new T.Vector3(-2, -2, 0), new T.Vector3(2, 2, 2));
        const c = box.getCenter(new T.Vector3()), rad = Math.max(1, box.getSize(new T.Vector3()).length() / 2), d = new T.Vector3(...sunDir(o));
        const L = this.sunLight; L.target.position.copy(c); L.position.copy(c).addScaledVector(d, rad * 2); L.up.set(0, 0, 1);
        if (Math.abs(d.z) > 0.999) L.up.set(0, 1, 0);
        // low suns throw long shadows: the camera looks along the light, so the box radius is wide enough at any height
        Object.assign(L.shadow.camera, { left: -rad, right: rad, top: rad, bottom: -rad, near: 0.01, far: rad * 2 + rad * 2 + 400 });
        L.shadow.camera.up.copy(L.up); L.shadow.camera.updateProjectionMatrix();
        if (this.shotView) return;
        // a drawn sun with its path over the clip
        const R = rad * 1.6, at = (q) => new T.Vector3(...sunDir(q)).multiplyScalar(R).add(c), pts = [];
        for (let i = 0; i <= 48; i++) pts.push(at(sunAt(this.s, i / 48 * (this.s.frames - 1))));
        this.sunGroup.add(new T.Line(new T.BufferGeometry().setFromPoints(pts), new T.LineBasicMaterial({ color: 0xe0a800 })));
        const ball = new T.Mesh(new T.SphereGeometry(R * 0.05, 16, 12), new T.MeshBasicMaterial({ color: o.elevation > 0 ? 0xffc400 : 0x8a7a40 }));
        ball.position.copy(at(o)); this.sunGroup.add(ball);
        this.sunGroup.add(new T.Line(new T.BufferGeometry().setFromPoints([ball.position.clone(), c]), new T.LineBasicMaterial({ color: 0xffc400, transparent: true, opacity: 0.5 })));
    }
    syncCamera() {
        this.syncSun();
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
        const sunIt = document.createElement("div"); sunIt.className = "it" + (this.sel.has("@sun") ? " sel" : "");
        const hasSun = !!this.s.sun?.keys?.length;
        sunIt.title = hasSun ? "The sun: direction, height and strength over the clip" : "Add a sun that casts shadows and can move over the clip";
        sunIt.innerHTML = `<span class="sw" style="background:${hasSun ? "#ffc400" : "transparent"}"></span><span class="nm">${hasSun ? "Sun" : "+ Sun"}</span><span style="opacity:.6">${hasSun ? this.s.sun.keys.length + " keys" : ""}</span>`;
        sunIt.onclick = () => { if (!hasSun) this.addSun(); this.sel = new Set(["@sun"]); this.changed(); };
        sunIt.oncontextmenu = (e) => { e.preventDefault(); if (hasSun) this.menu(e, "@sun"); };
        ol.appendChild(sunIt);
        for (const b of this.s.boxes) {
            const it = document.createElement("div"); it.className = "it" + (this.sel.has(b.id) ? " sel" : "");
            it.title = b.label || "";
            it.innerHTML = `<span class="sw" style="background:${b.color}"></span><span class="nm"></span>${b.keys?.length ? '<span title="animated">◆</span>' : ""}<span class="eye" title="Hide / show" style="opacity:${b.hidden ? .35 : .8}">${b.hidden ? "◌" : "●"}</span>`;
            it.querySelector(".nm").textContent = b.id + (b.label ? ` · ${b.label}` : "");
            it.onclick = (e) => {
                if (e.target.classList.contains("eye")) { this.push(); b.hidden = !b.hidden; this.changed(); return; }
                if (e.shiftKey) { this.sel.has(b.id) ? this.sel.delete(b.id) : this.sel.add(b.id); this.sel.delete("@camera"); this.sel.delete("@sun"); }
                else this.sel = new Set([b.id]);
                this.changed();
            };
            it.ondblclick = () => this.centerOn(b.id);
            it.oncontextmenu = (e) => { e.preventDefault(); if (!this.sel.has(b.id)) { this.sel = new Set([b.id]); this.changed(); } this.menu(e, b.id); };
            ol.appendChild(it);
        }
        const add = document.createElement("button"); add.textContent = "+ Box"; add.style.marginTop = "8px";
        add.title = "Add a 1 m box in front of the view"; add.onclick = () => this.addBox(); ol.appendChild(add);
        const room = document.createElement("button"); room.textContent = "+ Room"; room.style.cssText = "margin:8px 0 0 6px";
        room.title = "Add a 5 x 5 m room of plain grey boxes with a window opening in the right wall, for blocking sunlight"; room.onclick = () => this.addRoom(); ol.appendChild(room);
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
        ] : id === "@sun" ? [
            ["Keyframe at this frame", () => this.keySun()],
            ["Delete keyframe at this frame", () => this.unkeySun()],
            ["Sun crosses the sky (morning to evening)", () => this.sunSweep()],
            ["Ease sun moves: " + (this.s.sun.ease === "ease" ? "on" : "off"), () => { this.push(); this.s.sun.ease = this.s.sun.ease === "ease" ? "linear" : "ease"; this.changed(); }],
            null,
            ["Remove the sun", () => this.removeSun()],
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
        const ei = this.ei; ei.innerHTML = ""; this.keepFocus?.();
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
        if (ids.length === 1 && ids[0] === "@sun" && this.s.sun?.keys?.length) {
            const o = sunAt(this.s, this.frame), n = this.s.sun.keys.length;
            title(n > 1 ? `Sun (animated, ${n} keys)` : "Sun");
            this.numRow("Shines from (°): 0 = +y, 90 = +x", [o.azimuth], (v) => this.editSun({ azimuth: v[0] }));
            this.numRow("Height above the horizon (°)", [o.elevation], (v) => this.editSun({ elevation: Math.max(-90, Math.min(90, v[0])) }));
            this.numRow("Strength", [o.strength], (v) => this.editSun({ strength: Math.max(0, v[0]) }));
            this.numRow("Light in the shade (0 to 1)", [this.s.sun.ambient ?? 0.25], (v) => { this.s.sun.ambient = Math.max(0, Math.min(1, v[0])); });
            this.numRow("Shadow softness (°)", [this.s.sun.softness ?? 0.5], (v) => { this.s.sun.softness = Math.max(0, Math.min(20, v[0])); });
            const sw = this.btn(ei, "Sun crosses the sky", "Two keys: low from the left at the first frame, low from the right at the last, high between them", () => this.sunSweep());
            sw.style.marginTop = "8px";
            const p = document.createElement("div"); p.style.cssText = "margin-top:8px;opacity:.75";
            p.textContent = (n > 1 ? `Keys at frames ${this.s.sun.keys.map((k) => k.f).sort((a, b) => a - b).join(", ")}. Edits write a key at frame ${this.frame}. ` : "With one key the sun stands still. Press Key sun (L) at another frame to move it. ")
                + "Box World Guide Render draws this light with soft shadows; the planner shows hard ones. Plain grey boxes work best, because box colours leak into the result.";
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
        this.numRow("Yaw / pitch / roll (°)", [st.yaw || 0, st.pitch || 0, st.roll || 0], (v) => this.editBox(b, (s) => { s.yaw = v[0]; s.pitch = v[1]; s.roll = v[2]; }));
        const cl = document.createElement("label"); cl.style.cssText = "display:flex;gap:5px;align-items:center;margin-top:6px";
        cl.title = "Off: the sun shines through this box, for window glass";
        const cb = document.createElement("input"); cb.type = "checkbox"; cb.checked = b.casts_shadow !== false && (!b.image || b.casts_shadow === true);
        cb.onchange = () => { this.push(); if (cb.checked && !b.image) delete b.casts_shadow; else b.casts_shadow = cb.checked; this.changed(); };
        cl.append(cb, "Casts a shadow"); ei.appendChild(cl);
        lab("Kind (for Box World Regions)");
        const kind = document.createElement("select"); kind.style.width = "100%";
        for (const [v, n] of [["", "auto (from the description)"], ["character", "character"], ["object", "object"]]) {
            const o = document.createElement("option"); o.value = v; o.textContent = n; kind.appendChild(o);
        }
        kind.value = b.kind || ""; kind.onchange = () => { this.push(); if (kind.value) b.kind = kind.value; else delete b.kind; };
        ei.appendChild(kind);
        lab("LoRAs, one per line: name.safetensors:0.8");
        const lt = document.createElement("textarea"); lt.rows = 2; lt.style.width = "100%";
        lt.value = (b.loras || []).map((d) => `${d.name}:${d.strength ?? 1}`).join("\n");
        lt.onkeydown = (e) => e.stopPropagation();
        lt.onchange = () => {
            this.push();
            const out = [];
            for (const line of lt.value.split(/[\n,]+/)) {
                const t = line.trim(); if (!t) continue;
                const m = t.match(/^(.*?)(?::\s*(-?[0-9.]+))?$/);
                out.push({ name: m[1].trim(), strength: m[2] != null ? +m[2] : 1 });
            }
            if (out.length) b.loras = out; else delete b.loras;
        };
        ei.appendChild(lt);
        if (b.plane || b.image) {
            const p = document.createElement("div"); p.style.cssText = "margin-top:8px;opacity:.75";
            p.textContent = b.image ? `Backdrop image: ${b.image.filename}. Box World Guide Render paints it on the camera-facing side. With no description it is left out of JiT-World and Box World Regions.`
                                    : "Plane drawn in the 2D view. Scale it with the gizmo (R) or push/pull its face.";
            ei.appendChild(p);
            if (b.image) { const rb = this.btn(ei, "Replace image", "Load another image into this backdrop", () => this.pickBackdrop(b.id)); rb.style.marginTop = "6px"; }
        }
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
        for (const k of (this.s.sun?.keys?.length > 1 ? this.s.sun.keys : [])) tick(k.f, "#ffc400");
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
    doUndo() { if (!this.undo.length) return; this.redo.push(JSON.stringify(this.s)); this.s = parseScene(this.undo.pop()); this.sel = new Set([...this.sel].filter((i) => i === "@camera" || i === "@sun" || this.box(i))); this.rebuild(); }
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
            const dp = (st.pitch || 0) - (base.pitch || 0), dr = (st.roll || 0) - (base.roll || 0);
            for (const k of b.keys) {
                if (k.center) k.center = k.center.map((x, i) => x + dc[i]); if (k.yaw != null) k.yaw += dyaw; if (k.size) k.size = st.size;
                if (k.pitch != null) k.pitch += dp; if (k.roll != null) k.roll += dr;
            }
            b.center = b.center.map((x, i) => x + dc[i]); b.yaw = (b.yaw || 0) + dyaw; b.size = st.size;
            if (dp || b.pitch) b.pitch = (b.pitch || 0) + dp; if (dr || b.roll) b.roll = (b.roll || 0) + dr;
        } else {
            b.center = st.center; b.size = st.size; b.yaw = st.yaw;
            if (st.pitch || b.pitch) b.pitch = st.pitch || 0; if (st.roll || b.roll) b.roll = st.roll || 0;
        }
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
    addSun() { this.push(); this.s.sun = { keys: [{ f: 0, ...SUN_DEF }], ambient: 0.25, softness: 0.5 }; }
    removeSun() { this.push(); delete this.s.sun; this.sel.delete("@sun"); this.changed(); }
    // one key = a still sun that edits change everywhere; more keys = edits write a key at this frame, like the camera
    editSun(ch) {
        const ks = this.s.sun.keys;
        if (ks.length === 1) { Object.assign(ks[0], ch); return; }
        const o = { ...sunAt(this.s, this.frame), ...ch }, k = ks.find((x) => x.f === this.frame);
        if (k) Object.assign(k, o); else ks.push({ f: this.frame, ...o });
    }
    keySun() {
        if (!this.s.sun?.keys?.length) this.addSun(); else this.push();
        const o = sunAt(this.s, this.frame), k = this.s.sun.keys.find((x) => x.f === this.frame);
        if (k) Object.assign(k, o); else this.s.sun.keys.push({ f: this.frame, ...o });
        this.sel = new Set(["@sun"]); this.changed();
    }
    unkeySun() { if (this.s.sun.keys.length < 2) return; this.push(); this.s.sun.keys = this.s.sun.keys.filter((k) => k.f !== this.frame); this.changed(); }
    sunSweep() {
        this.push();
        const n = this.s.frames - 1, mid = Math.round(n / 2), str = sunAt(this.s, this.frame).strength;
        this.s.sun.keys = [[0, 100, 12], [mid, 180, 55], [n, 260, 12]].filter(([f], i, a) => !i || f > a[i - 1][0]).map(([f, azimuth, elevation]) => ({ f, azimuth, elevation, strength: str }));
        this.changed();
    }
    addRoom() {
        this.push();
        const g = "#cfcfcf", W = 5, H = 2.7, t = 0.15, x = W / 2 + t / 2, parts = [
            ["floor", [0, 0, -t / 2], [W + 2 * t, W + 2 * t, t]], ["ceiling", [0, 0, H + t / 2], [W + 2 * t, W + 2 * t, t]],
            ["wall_back", [0, x, H / 2], [W + 2 * t, t, H]], ["wall_left", [-x, 0, H / 2], [t, W, H]],
            // right wall: 2.4 x 1.5 m opening, 0.8 m above the floor
            ["wall_right_below", [x, 0, 0.4], [t, W, 0.8]], ["wall_right_above", [x, 0, 2.5], [t, W, 0.4]],
            ["wall_right_near", [x, -1.85, 1.55], [t, 1.3, 1.5]], ["wall_right_far", [x, 1.85, 1.55], [t, 1.3, 1.5]]];
        for (const [id, center, size] of parts) this.s.boxes.push({ id: uniqueId(this.s, id), label: id.split("_")[0], color: g, center, size, yaw: 0, keys: [] });
        if (!this.s.sun?.keys?.length) this.s.sun = { keys: [{ f: 0, azimuth: 80, elevation: 35, strength: 1 }], ambient: 0.25, softness: 0.5 };
        this.rebuild(); this.zoomExtents();
    }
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
        const ids = [...this.sel].filter((i) => this.box(i)); if (!ids.length) return;
        this.push(); this.s.boxes = this.s.boxes.filter((b) => !ids.includes(b.id)); this.sel.clear(); this.rebuild();
    }
    addBox(center, size, extra) {
        this.push();
        if (!center) { const t = this.nav.target; center = [t.x, t.y, 0.5]; }
        const b = { id: uniqueId(this.s, extra?.id || "box"), label: "", color: PALETTE[this.s.boxes.length % PALETTE.length],
                    center, size: size || [1, 1, 1], yaw: 0, keys: [], ...(extra || {}) };
        b.id = uniqueId(this.s, b.id);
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
        if (this.tool === "select" && this.giz.visible) { const g = this.pickGizmo(e); if (g) { this.startGizmo(e, g); return; } }
        if (this.mode2d && this.tool === "rect") { this.start2d(e); return; }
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
        if (this.tool === "select" && this.giz.visible) {
            const g = this.pickGizmo(e), hk = g ? g.userData.giz : null;
            if (hk !== this.gizHover) { this.gizHover = hk; this.colorGizmo(); }
            if (g) { this.renderer.domElement.style.cursor = "grab"; return; }
        }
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
            if (p.moved || this.op.kind === "rect2" || this.op.kind === "gizmo" || this.op.kind === "rect2d") this.finishOp();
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
            this.sel.delete("@camera"); this.sel.delete("@sun"); this.changed(); return;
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
            const ids = [...this.sel].filter((i) => this.box(i));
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
        if (o.kind === "gizmo") { this.dragGizmo(e); return; }
        if (o.kind === "rect2d") { o.b = this.frameNdc(e); this.draw2d(o); return; }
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
        for (const b of this.s.boxes) if (!this.meshes.has(b.id)) this.makeMeshes(b);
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
        if (o.kind === "rect2d") { this.finish2d(o); return; }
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
        this.preview.clear(); this.rect2dEl?.remove(); this.rect2dEl = null;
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
        if (!e.ctrlKey && !e.metaKey && !e.altKey) {
            const gz = { w: "translate", e: "rotate", r: "scale" }[k.toLowerCase()];
            if (gz) { e.preventDefault(); this.setGizmo(gz); return; }
            if (k === " " && this.tool === "select") {   // Unreal: Space cycles the gizmo
                e.preventDefault(); const ids = GIZMO_MODES.map((m) => m[0]);
                this.setGizmo(ids[(ids.indexOf(this.gizmoMode) + 1) % ids.length]); return;
            }
            if (k.toLowerCase() === "v") { e.preventDefault(); this.toggle2d(); return; }
            if (k.toLowerCase() === "f") { const id = [...this.sel].find((i) => this.box(i)); if (id) this.centerOn(id); return; }
            if (k === "End") { e.preventDefault(); this.dropToFloor(); return; }
        }
        const map = { " ": "select", b: "rect", p: "push", m: "move", q: "rotate", x: "erase", o: "orbit", h: "pan" };
        if (map[k.toLowerCase()] && !e.ctrlKey && !e.metaKey) { e.preventDefault(); this.setTool(map[k.toLowerCase()]); return; }
        if (k.toLowerCase() === "c") { this.toggleShot(); return; }
        if (k.toLowerCase() === "k") { this.keySelected(); return; }
        if (k.toLowerCase() === "l") { this.keySun(); return; }
    }


    // ---------------------------------------------------------- 2D planner (front / shot camera view)
    frameNdc(e) {
        const r = (this.frameEl || this.vp).getBoundingClientRect();
        return [Math.max(-1, Math.min(1, ((e.clientX - r.left) / r.width) * 2 - 1)), Math.max(-1, Math.min(1, 1 - ((e.clientY - r.top) / r.height) * 2))];
    }
    start2d(e) {
        if (!this.frameEl) return;
        const a = this.frameNdc(e);
        this.op = { kind: "rect2d", a, b: a };
        this.rect2dEl = document.createElement("div");
        this.rect2dEl.style.cssText = "position:absolute;border:2px solid #1f6fff;background:#1f6fff2e;pointer-events:none";
        this.vp.appendChild(this.rect2dEl); this.draw2d(this.op);
    }
    draw2d(o) {
        const f = this.frameEl, el = this.rect2dEl; if (!f || !el) return;
        const fl = f.offsetLeft, ft = f.offsetTop, fw = f.offsetWidth, fh = f.offsetHeight;
        const x0 = Math.min(o.a[0], o.b[0]), x1 = Math.max(o.a[0], o.b[0]), y0 = Math.min(o.a[1], o.b[1]), y1 = Math.max(o.a[1], o.b[1]);
        Object.assign(el.style, { left: `${fl + (x0 + 1) / 2 * fw}px`, top: `${ft + (1 - y1) / 2 * fh}px`, width: `${(x1 - x0) / 2 * fw}px`, height: `${(y1 - y0) / 2 * fh}px` });
        const pl = this.planeFromFrame(o.a, o.b, this.drawDepth);
        this.setVcb("Plane w, h (m)", `${pl.size[0].toFixed(2)}, ${pl.size[2].toFixed(2)}`);
    }
    planeFromFrame(a, b, depth) {
        // frame NDC corners -> a camera-facing card at `depth` metres along the shot camera's forward axis
        const c = camAt(this.s, this.frame), { right, up, fwd } = camBasis(c.yaw, c.pitch), [W, H] = this.plannerSize();
        const tx = Math.tan(c.fov * DEG / 2), ty = tx * H / W;
        const x0 = Math.min(a[0], b[0]), x1 = Math.max(a[0], b[0]), y0 = Math.min(a[1], b[1]), y1 = Math.max(a[1], b[1]);
        const cx = (x0 + x1) / 2 * tx * depth, cy = (y0 + y1) / 2 * ty * depth;
        const center = [0, 1, 2].map((i) => c.position[i] + fwd[i] * depth + right[i] * cx + up[i] * cy);
        // box yaw turns counter-clockwise, camera yaw clockwise: a box with yaw = -camera yaw and the camera's pitch
        // has its x axis on the camera's right, z on its up, and shows its -y face to the camera
        return { center, size: [Math.max(0.01, (x1 - x0) * tx * depth), 0.01, Math.max(0.01, (y1 - y0) * ty * depth)], yaw: -c.yaw, pitch: c.pitch };
    }
    finish2d(o) {
        this.rect2dEl?.remove(); this.rect2dEl = null; this.op = null;
        if (Math.abs(o.b[0] - o.a[0]) < 0.01 || Math.abs(o.b[1] - o.a[1]) < 0.01) return;
        const pl = this.planeFromFrame(o.a, o.b, this.drawDepth);
        this.addBox(pl.center, pl.size, { id: "plane", yaw: pl.yaw, pitch: pl.pitch, plane: true });
    }

    // ---------------------------------------------------------- backdrop images
    pickBackdrop(replaceId) { this.backdropTarget = replaceId || null; this.fileIn.click(); }
    async uploadBackdrop(file) {
        let img;
        try {
            const fd = new FormData();
            fd.append("image", file); fd.append("subfolder", "zld_backdrops"); fd.append("type", "input");
            const r = await api.fetchApi("/upload/image", { method: "POST", body: fd });
            if (r.status !== 200) throw new Error(`upload failed (${r.status})`);
            const j = await r.json();
            img = { filename: j.name, subfolder: j.subfolder || "", type: j.type || "input" };
        } catch (err) { console.warn("[BoxWorld] backdrop upload", err); this.hud.textContent = `Backdrop upload failed: ${err.message || err}`; return; }
        const tex = await this.loadTex(img);
        const aspect = tex ? tex.image.width / Math.max(1, tex.image.height) : 16 / 9;
        const tgt = this.backdropTarget && this.box(this.backdropTarget);
        if (tgt) {   // keep the card where it is, keep its width, follow the new image's aspect
            this.push(); tgt.image = img;
            this.editBox(tgt, (st) => { st.size = [st.size[0], st.size[1], st.size[0] / aspect]; });
            this.rebuild(); return;
        }
        const c = camAt(this.s, this.frame), { fwd } = camBasis(c.yaw, c.pitch), [W, H] = this.plannerSize();
        const d = this.backDepth, fw = 2 * d * Math.tan(c.fov * DEG / 2), fh = fw * H / W;
        // cover the whole frame at that distance, keeping the image's aspect
        const w = fw / fh > aspect ? fw : fh * aspect, h = w / aspect;
        const center = [0, 1, 2].map((i) => c.position[i] + fwd[i] * d);
        this.addBox(center, [w, 0.01, h], { id: "backdrop", yaw: -c.yaw, pitch: c.pitch, plane: true, backdrop: true, image: img, color: "#ffffff" });
    }

    // ---------------------------------------------------------- Unreal-style gizmo (translate / rotate / scale)
    buildGizmo() {
        const T = THREE, g = this.giz = new T.Group(); g.visible = false; this.scene3.add(g);
        const COL = [0xe03b3b, 0x3bb84a, 0x3b6fe0];
        const mat = (c) => new T.MeshBasicMaterial({ color: c, depthTest: false, depthWrite: false, transparent: true, opacity: 0.95, side: T.DoubleSide });
        const hidden = new T.MeshBasicMaterial({ visible: false });
        // unit geometry points along +y; these rotations point it along x / y / z
        const along = [(o) => { o.rotation.z = -Math.PI / 2; }, () => {}, (o) => { o.rotation.x = Math.PI / 2; }];
        this.gizModes = {}; this.gizHandles = [];
        const handle = (parent, data, color, parts, pick) => {
            const h = new T.Group(); h.userData.giz = data; h.userData.color = color;
            // parts already inside an arm group stay there (the arm's rotation points them along the axis)
            for (const p of parts) { p.renderOrder = 40; if (!p.parent) h.add(p); }
            pick.material = hidden; if (!pick.parent) h.add(pick); h.userData.pick = pick; pick.userData.handle = h;
            parent.add(h); this.gizHandles.push(h); return h;
        };
        for (const [mode] of GIZMO_MODES) { const m = new T.Group(); m.userData.mode = mode; g.add(m); this.gizModes[mode] = m; }
        for (let a = 0; a < 3; a++) {
            // translate: arrow per axis
            const shaft = new T.Mesh(new T.CylinderGeometry(0.018, 0.018, 0.8, 8), mat(COL[a])); shaft.position.y = 0.4;
            const cone = new T.Mesh(new T.ConeGeometry(0.065, 0.2, 14), mat(COL[a])); cone.position.y = 0.9;
            const pk = new T.Mesh(new T.CylinderGeometry(0.09, 0.09, 1.05, 6)); pk.position.y = 0.52;
            const arm = new T.Group(); arm.add(shaft, cone, pk); along[a](arm);
            const hT = handle(this.gizModes.translate, { mode: "translate", kind: "axis", axis: a }, COL[a], [shaft, cone], pk);
            hT.add(arm);
            // translate: plane square spanned by the two other axes
            const sq = new T.Mesh(new T.PlaneGeometry(0.2, 0.2), mat(COL[a])); sq.material.opacity = 0.55;
            const b1 = (a + 1) % 3, b2 = (a + 2) % 3, pos = [0, 0, 0]; pos[b1] = 0.3; pos[b2] = 0.3; sq.position.set(...pos);
            if (a === 0) sq.rotation.y = Math.PI / 2; if (a === 1) sq.rotation.x = Math.PI / 2;
            const sqp = sq.clone(); sqp.material = hidden;
            handle(this.gizModes.translate, { mode: "translate", kind: "plane", axis: a }, COL[a], [sq], sqp);
            // rotate: ring around each axis (torus lies in xy, normal z)
            const ring = new T.Mesh(new T.TorusGeometry(0.85, 0.014, 6, 64), mat(COL[a]));
            const rpk = new T.Mesh(new T.TorusGeometry(0.85, 0.07, 6, 48));
            const hR = handle(this.gizModes.rotate, { mode: "rotate", kind: "ring", axis: a }, COL[a], [ring], rpk);
            hR.userData.ring = true;
            // scale: line with a cube tip per axis
            const sl = new T.Mesh(new T.CylinderGeometry(0.016, 0.016, 0.85, 8), mat(COL[a])); sl.position.y = 0.425;
            const cube = new T.Mesh(new T.BoxGeometry(0.11, 0.11, 0.11), mat(COL[a])); cube.position.y = 0.9;
            const spk = new T.Mesh(new T.CylinderGeometry(0.09, 0.09, 1.0, 6)); spk.position.y = 0.5;
            const sarm = new T.Group(); sarm.add(sl, cube, spk); along[a](sarm);
            handle(this.gizModes.scale, { mode: "scale", kind: "axis", axis: a }, COL[a], [sl, cube], spk).add(sarm);
        }
        const ball = new T.Mesh(new T.SphereGeometry(0.07, 14, 10), mat(0xf2f2f2));
        handle(this.gizModes.translate, { mode: "translate", kind: "screen" }, 0xf2f2f2, [ball], new T.Mesh(new T.SphereGeometry(0.1, 8, 6)));
        const cc = new T.Mesh(new T.BoxGeometry(0.14, 0.14, 0.14), mat(0xf2f2f2));
        handle(this.gizModes.scale, { mode: "scale", kind: "uniform" }, 0xf2f2f2, [cc], new T.Mesh(new T.BoxGeometry(0.2, 0.2, 0.2)));
    }
    selIds() { return [...this.sel].filter((i) => i !== "@camera" && this.box(i)); }
    gizFrame() {
        // pivot = mean centre of the selection; orientation from the first selected box
        const ids = this.selIds(); if (!ids.length) return null;
        const sts = ids.map((i) => boxState(this.box(i), this.frame));
        const piv = new THREE.Vector3(); for (const st of sts) piv.add(new THREE.Vector3(...st.center)); piv.multiplyScalar(1 / sts.length);
        const st = sts[0];
        const q = new THREE.Quaternion().setFromEuler(new THREE.Euler((st.pitch || 0) * DEG, (st.roll || 0) * DEG, (st.yaw || 0) * DEG, "ZXY"));
        return { piv, st, q };
    }
    axisDir(d, fr) {
        const T = THREE, v = new T.Vector3(...[[1, 0, 0], [0, 1, 0], [0, 0, 1]][d.axis]);
        if (d.mode === "rotate") return v.set(...this.ringNormal(d.axis, fr.st)).normalize();
        if (d.mode === "scale" || this.gizmoLocal) v.applyQuaternion(fr.q);
        return v.normalize();
    }
    // ring normals follow the Euler order R = Rz(yaw) Rx(pitch) Ry(roll): yaw about world z, pitch about the yawed x,
    // roll about the yawed-and-pitched y, so each ring edits exactly one of yaw / pitch / roll
    ringNormal(a, st) {
        const y = (st.yaw || 0) * DEG, p = (st.pitch || 0) * DEG;
        if (a === 2) return [0, 0, 1];
        if (a === 0) return [Math.cos(y), Math.sin(y), 0];
        return [-Math.sin(y) * Math.cos(p), Math.cos(y) * Math.cos(p), Math.sin(p)];
    }
    ringQuat(a, st) {
        const T = THREE, z = new T.Vector3(0, 0, 1), n = new T.Vector3(...this.ringNormal(a, st));
        return new T.Quaternion().setFromUnitVectors(z, n);
    }
    updateGizmo() {
        const g = this.giz; if (!g) return;
        const fr = this.tool === "select" ? this.gizFrame() : null;
        g.visible = !!fr; if (!fr) return;
        g.position.copy(fr.piv);
        for (const [m, grp] of Object.entries(this.gizModes)) grp.visible = m === this.gizmoMode;
        const local = this.gizmoMode === "scale" || (this.gizmoMode === "translate" && this.gizmoLocal);
        g.quaternion.identity();
        for (const h of this.gizHandles) {
            if (h.userData.ring) h.quaternion.copy(this.ringQuat(h.userData.giz.axis, fr.st));
            else h.quaternion.copy(local ? fr.q : new THREE.Quaternion());
        }
        // constant size on screen
        const dist = this.cam.position.distanceTo(fr.piv);
        const s = Math.max(1e-3, dist * Math.tan(this.cam.fov * DEG / 2) * 0.26);
        g.scale.setScalar(s); this.gizScale = s;
    }
    pickGizmo(e) {
        this.updateGizmo(); this.giz.updateMatrixWorld(true);
        this.ray.setFromCamera(this.ndc(e), this.cam);
        const picks = this.gizHandles.filter((h) => this.gizModes[h.userData.giz.mode].visible).map((h) => h.userData.pick);
        const hit = this.ray.intersectObjects(picks, false)[0];
        return hit ? hit.object.userData.handle : null;
    }
    colorGizmo() {
        const act = this.op?.kind === "gizmo" ? this.op.g : this.gizHover;
        for (const h of this.gizHandles) {
            const on = act && act === h.userData.giz;
            h.traverse((o) => { if (o.material && o.material.visible !== false && o !== h.userData.pick) o.material.color.set(on ? 0xffd84a : h.userData.color); });
        }
    }
    startGizmo(e, h) {
        const fr = this.gizFrame(); if (!fr) return;
        const d = h.userData.giz, ids = this.selIds();
        const o = { kind: "gizmo", g: d, ids, st0: Object.fromEntries(ids.map((i) => [i, boxState(this.box(i), this.frame)])),
                    pivot: fr.piv.clone(), before: JSON.stringify(this.s), copy: e.altKey && d.mode === "translate",
                    delta: new THREE.Vector3(), sy: e.clientY, armLen: this.gizScale || 1 };
        if (d.kind === "axis") { o.dir = this.axisDir(d, fr); o.t0 = this.lineParam(e, o.pivot, o.dir); }
        else if (d.kind === "plane" || d.kind === "ring") { o.n = this.axisDir(d, fr); o.p0 = this.planePoint(e, o.n, o.pivot); }
        else if (d.kind === "screen") { o.n = this.cam.getWorldDirection(new THREE.Vector3()); o.p0 = this.planePoint(e, o.n, o.pivot); }
        if ((d.kind === "plane" || d.kind === "ring" || d.kind === "screen") && !o.p0) return;
        this.op = o; this.colorGizmo();
    }
    dragGizmo(e) {
        const o = this.op, d = o.g, T = THREE, g = this.grid;
        if (d.mode === "translate") {
            let delta;
            if (d.kind === "axis") {
                let t = this.lineParam(e, o.pivot, o.dir) - o.t0; if (this.snap) t = Math.round(t / g) * g;
                delta = o.dir.clone().multiplyScalar(t);
            } else {
                const p = this.planePoint(e, o.n, o.pivot); if (!p) return;
                delta = p.sub(o.p0);
                if (this.snap && !this.gizmoLocal) delta.set(Math.round(delta.x / g) * g, Math.round(delta.y / g) * g, Math.round(delta.z / g) * g);
                if (d.kind === "plane") delta.addScaledVector(o.n, -delta.dot(o.n));
            }
            this.applyMove(o, delta); return;
        }
        if (d.mode === "rotate") {
            const p = this.planePoint(e, o.n, o.pivot); if (!p) return;
            const v0 = o.p0.clone().sub(o.pivot), v1 = p.sub(o.pivot);
            let a = Math.atan2(o.n.dot(v0.clone().cross(v1)), v0.dot(v1)) / DEG;
            if (this.snap) a = Math.round(a / 15) * 15;
            if (d.axis === 2) { this.applyRotate(o, a); return; }
            this.s = parseScene(o.before);
            const key = d.axis === 0 ? "pitch" : "roll";
            for (const id of o.ids) this.editBox(this.box(id), (st) => { st[key] = (o.st0[id][key] || 0) + a; }, o.st0[id]);
            o.angle = a; this.setVcb(d.axis === 0 ? "Pitch" : "Roll", a.toFixed(1)); this.syncMeshes(); return;
        }
        // scale about each box's centre
        let f;
        if (d.kind === "uniform") f = Math.exp(-(e.clientY - o.sy) / 150);
        else f = 1 + (this.lineParam(e, o.pivot, o.dir) - o.t0) / Math.max(o.armLen, 1e-6);
        f = Math.max(0.01, f);
        this.s = parseScene(o.before);
        for (const id of o.ids) {
            this.editBox(this.box(id), (st) => {
                st.size = o.st0[id].size.map((v, i) => {
                    if (d.kind !== "uniform" && i !== d.axis) return v;
                    let n = Math.abs(v) * f; if (this.snap) n = Math.round(n / g) * g;
                    return Math.max(0.01, n);
                });
            }, o.st0[id]);
        }
        this.setVcb("Scale", f.toFixed(3)); this.syncMeshes();
    }
    dropToFloor() {
        // Unreal's End key: rest each selected box on the ground (z = 0) by its lowest corner
        const ids = this.selIds(); if (!ids.length) return;
        this.push();
        for (const id of ids) {
            const b = this.box(id), st = boxState(b, this.frame);
            const lo = Math.min(...corners(st).map((c) => c[2]));
            this.editBox(b, (s) => { s.center = [s.center[0], s.center[1], s.center[2] - lo]; });
        }
        this.changed();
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
