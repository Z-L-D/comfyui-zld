# input_layer.py
#
# InL (arXiv 2612.44509, MIT): guidance quality at half the cost, from one small trained layer.
#
# A frozen FLUX.2 Klein base model gets its own deep features back as an extra input. The picture tokens after sequential
# block 20 (of 25), layer-normalised, are kept from one step and added to the picture tokens in front of block 1 on the
# next, through one learned matrix with time-dependent scales:
#     x <- x + alpha * (1 + s(t)) * W((1 + g(t)) * h)          [g, s] = MLP(SiLU(time embedding))
# Sampling runs at cfg 1. The first step has no features yet and runs as usual. alpha: 0.35 on photographs (COCO), 0.5 at
# 16 steps or fewer, 0.65 for prompt following (GenEval, DPG).
#
# The authors publish code but (2026-12-29) no weights, so there is a trainer too. Per step, as in their train.py: a
# noisy latent at a logit-normal time (mean 0.8, sd 1); one pass without gradients to get h; a second pass with W and two
# temporary shortcuts D1 (after block 14) and D2 (after block 20) that feed h in deeper and are thrown away afterwards;
# loss = mean squared error of the velocity. AdamW 3e-4, gradient clip 1, moving average up to 0.999. They used 6,000
# steps of 64 pictures at 512 px (2.1 hours on four H100s). Checkpoints are read and written in their format
# (config + ema_inl); reading uses torch.load(weights_only=True), writing uses safetensors with the config as metadata.
#
# Ours: batch 1 with gradient accumulation; only the target picture's tokens get the input, not reference pictures'.

import functools
import json
import os

import torch
import torch.nn.functional as F

from .block_hooks import StepClock, hook_blocks, read_out, read_state, wrap_calls, write_state
from .loop_blocks import find_blocks
from .runlog import safe_tag

LOG = "[ZLD][InL]"
FOLDER = "inl"


class InputLayer(torch.nn.Module):
    def __init__(self, dim, bottleneck=256, shortcuts=False):
        super().__init__()
        self.W = torch.nn.Linear(dim, dim, bias=False)
        self.w_tmod = torch.nn.Sequential(torch.nn.Linear(dim, bottleneck), torch.nn.SiLU(), torch.nn.Linear(bottleneck, 2 * dim))
        zero = [self.W.weight, self.w_tmod[2].weight, self.w_tmod[2].bias]
        if shortcuts:
            self.D1, self.D2 = torch.nn.Linear(dim, dim, bias=False), torch.nn.Linear(dim, dim, bias=False)
            zero += [self.D1.weight, self.D2.weight]
        for p in zero:
            torch.nn.init.zeros_(p)

    def forward(self, h, temb):
        g, s = self.w_tmod(F.silu(temb.to(self.W.weight.dtype))).chunk(2, -1)
        return (1 + s[:, None]) * self.W((1 + g[:, None]) * h.to(self.W.weight.dtype))


def normed(h):
    return F.layer_norm(h.float(), (h.shape[-1],), eps=1e-6)


def load_layer(path):
    """(InputLayer, config) from the authors' .pt or from a file trained here."""
    if path.endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(path, framework="pt") as f:
            cfg = json.loads((f.metadata() or {}).get("inl_config", "{}"))
            sd = {k: f.get_tensor(k) for k in f.keys()}
    else:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ck.get("config") or {}
        sd = ck.get("ema_inl") or ck.get("inl") or {}
    if cfg.get("backbone_family") != "FLUX2" or "W.weight" not in sd:
        raise ValueError(f"{LOG} {os.path.basename(path)} is not an InL layer for FLUX.2 (found backbone '{cfg.get('backbone_family')}').")
    layer = InputLayer(sd["W.weight"].shape[0], sd["w_tmod.0.weight"].shape[0])
    layer.load_state_dict({k: v.float() for k, v in sd.items() if k.startswith(("W.", "w_tmod."))})
    return layer.requires_grad_(False), cfg


def save_layer(layer, cfg, name):
    import folder_paths
    from safetensors.torch import save_file
    root = os.path.join(folder_paths.models_dir, FOLDER)
    os.makedirs(root, exist_ok=True)
    p = os.path.join(root, (safe_tag(name) or "inl") + ".safetensors")
    sd = {k: v.detach().cpu().contiguous().clone() for k, v in layer.items() if k.startswith(("W.", "w_tmod."))}
    save_file(sd, p + ".tmp", metadata={"inl_config": json.dumps(cfg)})
    os.replace(p + ".tmp", p)
    return p


class State:
    def __init__(self, layer, alpha, feature_block, shortcut_block, start=0.0, end=1.0):
        self.layer, self.alpha = layer, float(alpha)
        self.fb, self.sb, self.start, self.end = int(feature_block), int(shortcut_block), start, end
        self.clock = StepClock(self.reset)
        self.train = None            # None = sampling; "probe" = keep h; "fit" = use h with shortcuts
        self.cur = self.temb = None
        self.reset()

    def reset(self):
        self.h, self.used = {}, 0


def attach(m, st):
    dm = m.model.diffusion_model
    if type(dm).__name__ != "Flux" or not getattr(dm.params, "global_modulation", False):
        raise ValueError(f"{LOG} this layer is for FLUX.2 Klein base models, not {type(dm).__name__}.")
    n = len(find_blocks(dm))
    nd = len(dm.double_blocks)
    if not nd < st.sb < st.fb <= n:
        raise ValueError(f"{LOG} the layer reads block {st.fb} of a model with {n} blocks; wrong model size.")

    def time_in(*a, **k):
        st.temb = type(dm.time_in).forward(dm.time_in, *a, **k)
        return st.temb
    m.add_object_patch("diffusion_model.time_in.forward", time_in)

    def before(x, t, to):
        p = dm.patch_size
        st.n = ((x.shape[-2] + p // 2) // p) * ((x.shape[-1] + p // 2) // p)
        if st.train is not None:
            st.cur = {"key": 0, "in": True}
            return
        cur = st.clock.tick(to, t, x.shape)
        if cur is not None:
            f = cur["step"] / cur["n"]
            cur["in"] = st.start <= f < st.end or st.end >= 1.0 and f >= st.start
        st.cur = cur

    def after():
        st.cur = None

    def make(j, block, path, i, total):
        def forward(call, args, kwargs):
            cur = st.cur
            if cur is None or j not in (0, st.sb - 1, st.fb - 1):
                return call(*args, **kwargs)
            h = st.h.get(cur["key"])
            fit = st.train == "fit"
            if j == 0:
                ts, where = read_state(args, kwargs)
                if h is not None and h.shape[1] == st.n and h.shape[0] == ts[0].shape[0] and cur["in"] and st.train != "probe":
                    if next(st.layer.parameters()).device != ts[0].device:
                        st.layer.to(ts[0].device)
                    add = st.layer(h.to(ts[0].device), st.temb) * (1.0 if fit else st.alpha)
                    img = ts[0]
                    ts = [torch.cat((img[:, :st.n] + add.to(img.dtype), img[:, st.n:]), 1), ts[1]]
                    args, kwargs = write_state(args, kwargs, where, ts)
                    st.used += 1
                return call(*args, **kwargs)
            out = call(*args, **kwargs)
            o, _ = read_out(out, 1)
            x = o[0]
            a = x.shape[1] - st.img_len(kwargs, args)
            if j == st.fb - 1 and st.train != "fit":
                st.h[cur["key"]] = normed(x[:, a:a + st.n].detach())
            if fit and h is not None:
                D = st.layer.D1 if j == st.sb - 1 else st.layer.D2
                x = torch.cat((x[:, :a], x[:, a:a + st.n] + D(h).to(x.dtype), x[:, a + st.n:]), 1)
            return x
        return forward

    def img_len(kwargs, args):
        s = (kwargs.get("transformer_options") or {}).get("img_slice")
        return s[1] - s[0]
    st.img_len = img_len
    hook_blocks(m, make, LOG)
    wrap_calls(m, before, after)


def apply_inl(model, path, alpha=0.5, start=0.0, end=1.0):
    layer, cfg = load_layer(path)
    m = model.clone()
    st = State(layer, alpha, cfg.get("feature_block", 20), cfg.get("shortcut_block", 14), start, end)
    attach(m, st)
    from .runlog import attach_flush

    def report():
        print(f"{LOG} the input layer was used in {st.used} model calls (alpha {st.alpha})")
        st.clock.clear()
        st.reset()
    attach_flush(m, "zld_inl", None, report)
    return m


def train_inl(model, latents, positive, name="my_inl", steps=6000, accumulate=4, lr=3e-4, mu=0.8, sd=1.0, seed=0, checkpointing=True):
    """latents [N, C, h, w] or a list of them, positive: one entry for all or one per picture."""
    import comfy.model_management as mm
    import comfy.samplers
    import comfy.utils
    from comfy_extras.nodes_train import TrainGuider
    lats = [l[i:i + 1] for l in (latents if isinstance(latents, list) else [latents]) for i in range(l.shape[0])]
    conds = list(positive)
    if len(conds) not in (1, len(lats)):
        raise ValueError(f"{LOG} {len(lats)} pictures need one prompt each (or one for all); got {len(conds)}.")
    losses = []
    with torch.inference_mode(False), torch.enable_grad():
        mp = model.clone(force_deepcopy=True)
        dm = mp.model.diffusion_model
        mp.model.requires_grad_(False)
        dim = dm.hidden_size
        n, nd = len(find_blocks(dm)), len(dm.double_blocks)
        fb = max(nd + 2, min(n, round(n * 0.8)))
        sb = max(nd + 1, min(fb - 1, round(n * 0.56)))
        layer = InputLayer(dim, shortcuts=True)
        st = State(layer, 1.0, fb, sb)
        if checkpointing:                # under the hooks, so that recomputing a block never repeats what they add
            from torch.utils.checkpoint import checkpoint

            def ck(*a, _b, **k):
                f = type(_b).forward
                return checkpoint(f, _b, *a, use_reentrant=False, **k) if torch.is_grad_enabled() else f(_b, *a, **k)
            for path, i, b in find_blocks(dm):
                mp.add_object_patch(f"diffusion_model.{path}.{i}.forward", functools.partial(ck, _b=b))
        attach(mp, st)
        params = list(layer.parameters())
        opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
        ema = {k: v.detach().clone() for k, v in layer.state_dict().items()}
        gen = torch.Generator().manual_seed(seed)

        class Fit(comfy.samplers.Sampler):
            def sample(self, wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
                dev = noise.device
                layer.to(dev)
                for k in ema:
                    ema[k] = ema[k].to(dev)
                ms = wrap.inner_model.model_sampling
                bar = comfy.utils.ProgressBar(steps)
                for step in range(steps):
                    tot = 0.0
                    for _ in range(accumulate):
                        i = int(torch.randint(len(lats), (1,), generator=gen))
                        x0 = wrap.inner_model.process_latent_in(lats[i].to(noise).clone())
                        s = torch.sigmoid(torch.randn(1, generator=gen) * sd + mu).clamp(1e-4, 1 - 1e-4).to(dev)
                        e = torch.randn(x0.shape, generator=gen).to(x0)
                        xt = ms.noise_scaling(s, e, x0, False)
                        wrap.conds["positive"] = [all_conds[i if len(all_conds) > 1 else 0]]
                        st.train = "probe"
                        with torch.no_grad():
                            wrap(xt, s, **extra_args)
                        st.train = "fit"
                        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type != "cpu"):
                            x0_hat = wrap(xt, s, **extra_args)
                        v = (xt.float() - x0_hat.float()) / s
                        loss = (v - (e - x0).float()).square().mean() / accumulate
                        loss.backward()
                        tot += float(loss.detach())
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    d = min(0.999, (1.0 + step) / (10.0 + step))
                    with torch.no_grad():
                        for k, v in layer.state_dict().items():
                            ema[k].lerp_(v.detach(), 1 - d)
                    losses.append(tot)
                    bar.update(1)
                    if step % 100 == 99:
                        print(f"{LOG} step {step + 1} of {steps}: loss {sum(losses[-100:]) / len(losses[-100:]):.4f}")
                    mm.throw_exception_if_processing_interrupted()
                return torch.zeros_like(noise)
        guider = TrainGuider(mp)
        guider.set_conds(conds)
        fit = Fit()
        all_conds = []

        def catch(wrap):
            all_conds.extend(wrap.conds["positive"])
        run = fit.sample

        def sample(wrap, *a, **k):
            catch(wrap)
            return run(wrap, *a, **k)
        fit.sample = sample
        z = lats[0].clone()
        was = mm.in_training
        try:
            mm.in_training = True
            guider.sample(torch.zeros_like(z), z, fit, torch.tensor([1.0, 0.5, 0.0]), seed=seed)
        finally:
            mm.in_training = was
            st.train = None
        cfg = {"format_version": 1, "backbone_family": "FLUX2", "image_size": int(max(z.shape[-2:]) * 16), "feature_block": fb,
               "shortcut_block": sb, "bottleneck_dim": 256, "steps": steps, "trained_with": "comfyui-zld"}
        return save_layer(ema, cfg, name), losses
