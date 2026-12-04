// Ranged Guider: sigma graph with one coloured range per connected guider.
//
// The node's "ranges" input (type ZLD_RANGES) is drawn by this widget. Its value is JSON:
//   {"ranges": {"guider_1": [start, end], ...}, "snap": true, "sigmas": [...]}
// with start / end as fractions of the run (0 = first step, 1 = end of the last step).
// Ranges follow the wire, not the slot: when a guider is disconnected and the inputs below
// move up, each range stays with its guider.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE = "RangedGuider";
const PROBE = "ZLDSigmasPreview";
const GROUP = "guiders.";
const PAD_L = 34, PAD_R = 10, PLOT_H = 120, AXIS_H = 16, STRIP_H = 8, LANE_H = 16, TOOLBAR_H = 30;
const DEFAULT_STEPS = 20;

function colour(i, a = 1) {
    const h = (i * 137.508 + 200) % 360;
    return `hsla(${h.toFixed(1)}, 72%, 56%, ${a})`;
}

function guiderInputs(node) {
    return (node.inputs || []).filter((inp) => inp.name.startsWith(GROUP));
}

function connected(node) {
    const out = [];
    for (const inp of guiderInputs(node)) {
        if (inp.link == null) continue;
        const link = node.graph?.links?.get ? node.graph.links.get(inp.link) : node.graph?.links?.[inp.link];
        if (!link || (link.type && link.type !== "GUIDER" && link.type !== "*")) continue;
        const src = node.graph.getNodeById(link.origin_id);
        out.push({
            name: inp.name.slice(GROUP.length),
            key: `${link.origin_id}:${link.origin_slot}`,
            title: src?.title || src?.type || "guider",
        });
    }
    return out;
}

// Same rule as ranged_guider.assign_steps (Python): see that docstring.
function assignSteps(ranges, n) {
    const owners = [];
    for (let k = 0; k < n; k++) {
        const lo = k / n, hi = (k + 1) / n, c = (lo + hi) / 2;
        let best = -1, bestKey = null;
        ranges.forEach(([s, e], i) => {
            const ov = Math.max(0, Math.min(hi, e) - Math.max(lo, s));
            const width = e - s;
            const dist = s <= c && c <= e ? 0 : Math.min(Math.abs(c - s), Math.abs(c - e));
            const mid = Math.abs((s + e) / 2 - c);
            const r = (v) => Math.round(v * 1e9) / 1e9;
            let key;
            if (ov >= hi - lo - 1e-9) key = [2, -r(width), 0, -r(mid), -i];
            else if (ov > 1e-9) key = [1, r(ov), r(width), -r(mid), -i];
            else key = [0, -r(dist), r(width), -r(mid), -i];
            if (bestKey === null || cmp(key, bestKey) > 0) { best = i; bestKey = key; }
        });
        owners.push(best);
    }
    return owners;
}
function cmp(a, b) {
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] > b[i] ? 1 : -1;
    return 0;
}

class RangeEditor {
    constructor(node, inputName) {
        this.node = node;
        this.byName = {};     // name -> [s, e] (as saved)
        this.byKey = {};      // wire origin -> [s, e] (live)
        this.snap = true;
        this.edited = false;
        this.sigmas = null;
        this.status = "";
        this.drag = null;
        this.list = [];

        const root = document.createElement("div");
        root.style.cssText = "display:flex;flex-direction:column;gap:4px;width:100%;height:100%;box-sizing:border-box;font:11px sans-serif;color:var(--input-text,#ddd)";
        const bar = document.createElement("div");
        bar.style.cssText = `display:flex;gap:4px;align-items:center;height:${TOOLBAR_H - 4}px;flex-wrap:nowrap;overflow:hidden`;
        const mk = (label, title, fn) => {
            const b = document.createElement("button");
            b.textContent = label; b.title = title;
            b.style.cssText = "font:11px sans-serif;padding:2px 8px;border-radius:4px;border:1px solid var(--border-color,#555);background:var(--comfy-input-bg,#222);color:inherit;cursor:pointer;white-space:nowrap";
            b.addEventListener("pointerdown", (e) => e.stopPropagation());
            b.addEventListener("click", (e) => { e.stopPropagation(); fn(); });
            bar.appendChild(b);
            return b;
        };
        this.pullBtn = mk("Pull sigmas", "Run only the connected scheduler and draw its sigmas (the rest of the graph does not run)", () => this.pull());
        this.snapBtn = mk("Snap: on", "Snap range edges to the steps", () => { this.snap = !this.snap; this.redraw(); });
        mk("Even split", "Give every guider an equal, consecutive part of the run", () => { this.evenSplit(); this.edited = false; this.redraw(); });
        this.statusEl = document.createElement("span");
        this.statusEl.style.cssText = "opacity:.75;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1";
        bar.appendChild(this.statusEl);
        this.canvas = document.createElement("canvas");
        this.canvas.style.cssText = "width:100%;flex:1;min-height:60px;touch-action:none;cursor:default";
        root.append(bar, this.canvas);
        this.root = root;

        this.canvas.addEventListener("pointerdown", (e) => this.onDown(e));
        this.canvas.addEventListener("pointermove", (e) => this.onMove(e));
        this.canvas.addEventListener("pointerup", (e) => this.onUp(e));
        this.canvas.addEventListener("pointercancel", (e) => this.onUp(e));
        this.canvas.addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });
        new ResizeObserver(() => this.redraw()).observe(this.canvas);

        const self = this;
        this.widget = node.addDOMWidget(inputName, "ZLD_RANGES", root, {
            getValue() { return self.value(); },
            setValue(v) { self.load(v); },
            getMinHeight() { return self.height(); },
            getMaxHeight() { return self.height(); },
            margin: 4,
        });
    }

    // ---------------------------------------------------------------- state
    steps() { return this.sigmas && this.sigmas.length > 1 ? this.sigmas.length - 1 : DEFAULT_STEPS; }

    height() { return TOOLBAR_H + PLOT_H + AXIS_H + STRIP_H + 8 + Math.max(1, this.list.length) * LANE_H + 10; }

    value() {
        this.sync(false);
        const ranges = {};
        for (const g of this.list) ranges[g.name] = this.byKey[g.key];
        return JSON.stringify({ ranges, snap: this.snap, sigmas: this.sigmas || undefined });
    }

    load(v) {
        let d = {};
        try { d = typeof v === "string" && v ? JSON.parse(v) : (v || {}); } catch { d = {}; }
        this.byName = d.ranges && typeof d.ranges === "object" ? { ...d.ranges } : {};
        this.byKey = {};
        this.snap = d.snap !== false;
        this.sigmas = Array.isArray(d.sigmas) ? d.sigmas : null;
        this.edited = Object.keys(this.byName).length > 0;
        this.redraw();
    }

    sync(resize = true) {
        const list = connected(this.node);
        const before = this.list.length;
        const fresh = [];
        for (const g of list) {
            if (this.byKey[g.key]) continue;
            const saved = this.byName[g.name];
            if (Array.isArray(saved) && saved.length === 2) {
                // keep byName until the graph has settled: while a workflow loads, links can briefly
                // resolve to the wrong origin
                this.byKey[g.key] = [Number(saved[0]), Number(saved[1])];
            } else {
                fresh.push(g);
            }
        }
        this.list = list;
        if (fresh.length) {
            if (!this.edited) this.evenSplit();
            else for (const g of fresh) this.byKey[g.key] = [1 - 1 / Math.max(1, list.length), 1];
        }
        if (resize && before !== list.length) this.resize();
        return list;
    }

    evenSplit() {
        const n = this.list.length, steps = this.steps();
        // with snap on (and at least one step per guider) the split lands on steps
        const q = (f) => (this.snap && n <= steps ? Math.round(f * steps) / steps : f);
        this.list.forEach((g, i) => { this.byKey[g.key] = [q(i / n), q((i + 1) / n)]; });
    }

    resize() {
        const node = this.node;
        requestAnimationFrame(() => {
            const sz = node.computeSize ? node.computeSize() : node.size;
            node.setSize([Math.max(node.size[0], sz[0]), sz[1]]);
            node.setDirtyCanvas?.(true, true);
        });
    }

    // ---------------------------------------------------------------- sigmas
    async pull() {
        const node = this.node;
        const inp = (node.inputs || []).find((i) => i.name === "sigmas");
        if (!inp || inp.link == null) { this.setStatus("Connect the SIGMAS you sample with first."); return; }
        this.setStatus("Pulling sigmas...");
        try {
            const { output } = await app.graphToPrompt();
            let me = output[String(node.id)];
            if (!me) {
                const hit = Object.entries(output).find(([k, v]) => v.class_type === NODE && k.split(":").pop() === String(node.id));
                me = hit && hit[1];
            }
            const src = me && me.inputs && me.inputs.sigmas;
            if (!Array.isArray(src)) { this.setStatus("Could not find the sigmas wire in the prompt."); return; }
            const keep = {};
            const stack = [String(src[0])];
            while (stack.length) {
                const id = stack.pop();
                if (keep[id] || !output[id]) continue;
                keep[id] = output[id];
                for (const v of Object.values(output[id].inputs || {})) {
                    if (Array.isArray(v) && v.length === 2 && typeof v[1] === "number") stack.push(String(v[0]));
                }
            }
            const pid = `zld_sigmas_probe_${String(node.id).replace(/[^\w]/g, "_")}`;
            keep[pid] = { class_type: PROBE, inputs: { sigmas: src } };
            const result = new Promise((resolve, reject) => {
                const timer = setTimeout(() => { done(); reject(new Error("timed out after 5 minutes")); }, 300000);
                const onExec = (e) => {
                    const d = e.detail || {};
                    if (d.node === pid || d.display_node === pid) { done(); resolve(d.output || {}); }
                };
                const onErr = (e) => {
                    const d = e.detail || {};
                    if (d.prompt_id && d.prompt_id === this._pid) { done(); reject(new Error(d.exception_message || "execution error")); }
                };
                const done = () => { clearTimeout(timer); api.removeEventListener("executed", onExec); api.removeEventListener("execution_error", onErr); };
                api.addEventListener("executed", onExec);
                api.addEventListener("execution_error", onErr);
            });
            const res = await api.fetchApi("/prompt", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ client_id: api.clientId ?? api.initialClientId ?? "", prompt: keep, partial_execution_targets: [pid], extra_data: {} }),
            });
            if (res.status !== 200) {
                let msg = `${res.status}`;
                try { const j = await res.json(); msg = j.error?.message || JSON.stringify(j.node_errors || j).slice(0, 200); } catch { /* keep status */ }
                this.setStatus(`Could not run the scheduler: ${msg}`);
                return;
            }
            this._pid = (await res.json()).prompt_id;
            const out = await result;
            const vals = out.zld_sigmas;
            if (!Array.isArray(vals) || vals.length < 2) { this.setStatus("The scheduler returned no steps."); return; }
            this.sigmas = vals.map(Number);
            if (!this.edited) this.evenSplit();
            this.setStatus(`${vals.length - 1} steps, sigma ${this.sigmas[0].toFixed(3)} to ${this.sigmas[this.sigmas.length - 1].toFixed(3)}`);
            this.redraw();
            node.graph?.change?.();
        } catch (err) {
            this.setStatus(`Pull failed: ${err.message || err}`);
        }
    }

    setStatus(t) { this.status = t; this.statusEl.textContent = t; this.statusEl.title = t; }

    // ---------------------------------------------------------------- geometry
    geom() {
        const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
        const x0 = PAD_L, x1 = Math.max(PAD_L + 10, w - PAD_R);
        const plotTop = 4, plotBot = plotTop + PLOT_H;
        const stripTop = plotBot + AXIS_H, laneTop = stripTop + STRIP_H + 8;
        return { w, h, x0, x1, plotTop, plotBot, stripTop, laneTop };
    }
    fx(g, f) { return g.x0 + f * (g.x1 - g.x0); }
    xf(g, x) { return Math.min(1, Math.max(0, (x - g.x0) / (g.x1 - g.x0))); }
    snapF(f) { if (!this.snap) return f; const n = this.steps(); return Math.round(f * n) / n; }

    // ---------------------------------------------------------------- drawing
    redraw() {
        const list = this.sync();
        this.snapBtn.textContent = `Snap: ${this.snap ? "on" : "off"}`;
        if (!this.status) this.statusEl.textContent = this.sigmas ? `${this.steps()} steps` : `No sigmas pulled (showing ${DEFAULT_STEPS} steps)`;
        const c = this.canvas, dpr = window.devicePixelRatio || 1;
        const W = Math.max(1, c.clientWidth), H = Math.max(1, c.clientHeight);
        if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
        const ctx = c.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, W, H);
        const g = this.geom();
        const n = this.steps();
        const fg = getComputedStyle(this.root).color || "#ddd";

        // plot frame and grid
        ctx.fillStyle = "rgba(127,127,127,0.08)";
        ctx.fillRect(g.x0, g.plotTop, g.x1 - g.x0, PLOT_H);
        const ranges = list.map((it) => this.byKey[it.key] || [0, 0]);
        // regions
        ranges.forEach(([s, e], i) => {
            ctx.fillStyle = colour(i, 0.22);
            ctx.fillRect(this.fx(g, s), g.plotTop, Math.max(1, this.fx(g, e) - this.fx(g, s)), PLOT_H);
            ctx.strokeStyle = colour(i, 0.7);
            ctx.lineWidth = 1;
            ctx.strokeRect(this.fx(g, s) + 0.5, g.plotTop + 0.5, Math.max(1, this.fx(g, e) - this.fx(g, s)) - 1, PLOT_H - 1);
        });
        // step grid + labels
        ctx.strokeStyle = "rgba(127,127,127,0.25)";
        ctx.fillStyle = fg;
        ctx.font = "10px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        const every = Math.max(1, Math.ceil(n / Math.max(1, (g.x1 - g.x0) / 22)));
        for (let k = 0; k <= n; k++) {
            const x = this.fx(g, k / n);
            ctx.beginPath(); ctx.moveTo(x + 0.5, g.plotTop); ctx.lineTo(x + 0.5, g.plotBot); ctx.stroke();
            if (k % every === 0 || k === n) ctx.fillText(String(k), x, g.plotBot + 3);
        }
        // sigma curve
        const sig = this.sigmas;
        const smax = sig ? Math.max(...sig, 1e-6) : 1;
        ctx.textAlign = "right"; ctx.textBaseline = "middle";
        ctx.fillText(smax.toFixed(2), g.x0 - 4, g.plotTop + 6);
        ctx.fillText("0", g.x0 - 4, g.plotBot - 4);
        ctx.save();
        ctx.translate(9, g.plotTop + PLOT_H / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center";
        ctx.fillText("sigma", 0, 0); ctx.restore();
        ctx.strokeStyle = fg; ctx.lineWidth = 1.6;
        ctx.beginPath();
        for (let k = 0; k <= n; k++) {
            const s = sig ? sig[k] : 1 - k / n;
            const x = this.fx(g, k / n), y = g.plotBot - (s / smax) * (PLOT_H - 8);
            if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.fillStyle = fg;
        for (let k = 0; k <= n; k++) {
            const s = sig ? sig[k] : 1 - k / n;
            ctx.beginPath(); ctx.arc(this.fx(g, k / n), g.plotBot - (s / smax) * (PLOT_H - 8), 2, 0, Math.PI * 2); ctx.fill();
        }
        // effective owner per step (what the sampler will do)
        if (ranges.length) {
            const owners = assignSteps(ranges, n);
            owners.forEach((o, k) => {
                ctx.fillStyle = colour(o, 0.9);
                const xa = this.fx(g, k / n), xb = this.fx(g, (k + 1) / n);
                ctx.fillRect(xa + 0.5, g.stripTop, Math.max(1, xb - xa - 1), STRIP_H);
            });
        }
        // lanes
        ctx.textBaseline = "middle";
        list.forEach((it, i) => {
            const [s, e] = ranges[i];
            const y = g.laneTop + i * LANE_H;
            ctx.fillStyle = "rgba(127,127,127,0.10)";
            ctx.fillRect(g.x0, y + 1, g.x1 - g.x0, LANE_H - 2);
            ctx.fillStyle = colour(i, 0.85);
            const xa = this.fx(g, s), xb = this.fx(g, e);
            ctx.fillRect(xa, y + 2, Math.max(3, xb - xa), LANE_H - 4);
            ctx.fillStyle = "rgba(255,255,255,0.9)";
            ctx.fillRect(xa, y + 2, 2, LANE_H - 4); ctx.fillRect(Math.max(xa, xb - 2), y + 2, 2, LANE_H - 4);
            ctx.fillStyle = fg; ctx.textAlign = "right";
            ctx.fillText(String(i + 1), g.x0 - 6, y + LANE_H / 2);
            ctx.textAlign = "left";
            const label = it.title;
            if (xb - xa > 40) {
                ctx.save(); ctx.beginPath(); ctx.rect(xa + 4, y, xb - xa - 8, LANE_H); ctx.clip();
                ctx.lineWidth = 3; ctx.strokeStyle = "rgba(0,0,0,0.55)"; ctx.strokeText(label, xa + 5, y + LANE_H / 2);
                ctx.fillStyle = "#fff"; ctx.fillText(label, xa + 5, y + LANE_H / 2); ctx.restore();
            }
        });
        if (!list.length) {
            ctx.fillStyle = fg; ctx.textAlign = "left";
            ctx.fillText("Connect a guider to guider_1", g.x0, g.laneTop + LANE_H / 2);
        }
    }

    // ---------------------------------------------------------------- mouse
    hit(e) {
        const r = this.canvas.getBoundingClientRect();
        const sx = this.canvas.clientWidth / (r.width || 1), sy = this.canvas.clientHeight / (r.height || 1);
        const x = (e.clientX - r.left) * sx, y = (e.clientY - r.top) * sy;
        const g = this.geom();
        const lane = Math.floor((y - g.laneTop) / LANE_H);
        if (lane < 0 || lane >= this.list.length) return { g, x, y, lane: -1 };
        const [s, e2] = this.byKey[this.list[lane].key];
        const xa = this.fx(g, s), xb = this.fx(g, e2);
        let part = null;
        if (Math.abs(x - xa) <= 6 && Math.abs(x - xa) <= Math.abs(x - xb)) part = "s";
        else if (Math.abs(x - xb) <= 6) part = "e";
        else if (x > xa && x < xb) part = "move";
        return { g, x, y, lane, part };
    }

    onDown(e) {
        e.stopPropagation();
        const h = this.hit(e);
        if (h.lane < 0) return;
        const key = this.list[h.lane].key;
        const [s, en] = this.byKey[key];
        const f = this.xf(h.g, h.x);
        this.drag = h.part ? { key, part: h.part, f0: f, s0: s, e0: en } : { key, part: "e", f0: f, s0: this.snapF(f), e0: this.snapF(f) };
        if (!h.part) this.byKey[key] = [this.drag.s0, this.drag.e0];
        this.canvas.setPointerCapture(e.pointerId);
        this.edited = true;
        this.redraw();
    }

    onMove(e) {
        if (!this.drag) {
            const h = this.hit(e);
            this.canvas.style.cursor = h.lane < 0 ? "default" : h.part === "move" ? "grab" : h.part ? "ew-resize" : "crosshair";
            return;
        }
        e.stopPropagation();
        const h = this.hit(e);
        const f = this.xf(h.g, h.x);
        const d = this.drag;
        let s = d.s0, en = d.e0;
        if (d.part === "move") {
            const w = d.e0 - d.s0;
            s = Math.min(1 - w, Math.max(0, this.snapF(d.s0 + (f - d.f0))));
            en = s + w;
        } else if (d.part === "s") {
            s = this.snapF(f);
        } else {
            en = this.snapF(f);
        }
        this.byKey[d.key] = [Math.min(s, en), Math.max(s, en)];
        this.redraw();
    }

    onUp(e) {
        if (!this.drag) return;
        e.stopPropagation();
        this.drag = null;
        try { this.canvas.releasePointerCapture(e.pointerId); } catch { /* already released */ }
        this.node.graph?.change?.();
        this.redraw();
    }
}

app.registerExtension({
    name: "ZLD.RangedGuider",
    getCustomWidgets() {
        return {
            ZLD_RANGES(node, inputName) {
                const ed = new RangeEditor(node, inputName);
                node.__zldRanges = ed;
                return { widget: ed.widget };
            },
        };
    },
    nodeCreated(node) {
        if (node.comfyClass !== NODE) return;
        const ed = node.__zldRanges;
        if (!ed) return;
        const orig = node.onConnectionsChange;
        node.onConnectionsChange = function (...args) {
            const r = orig?.apply(this, args);
            // a real edit by the user: from now on ranges follow the wires only
            if (!app.configuringGraph) requestAnimationFrame(() => { ed.sync(false); ed.byName = {}; });
            // autogrow adds / compacts inputs in the same frame; read the result after it
            requestAnimationFrame(() => ed.redraw());
            return r;
        };
        const origCfg = node.onConfigure;
        node.onConfigure = function (...args) {
            const r = origCfg?.apply(this, args);
            requestAnimationFrame(() => ed.redraw());
            return r;
        };
        requestAnimationFrame(() => {
            if (node.size[0] < 480) node.setSize([480, node.size[1]]);
            ed.redraw();
            ed.resize();
        });
    },
});

export { assignSteps };
