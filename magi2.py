"""
MAGI-2 support (SandAI, video with sound).

ComfyUI has no native MAGI-2 loader yet, so community packs run it with their own model types. alisson-anjos/MAGI-2-ComfyUI has a
"sampler" and a "sigmas" input on its MAGI2Sampler node and hands a ComfyUI sampler one flat latent that holds picture and sound
together. This file is the adapter for that kind of input, written against the interface (no code taken from any MAGI-2 pack):

  * Bridge: gives the samplers of this pack what they expect from a ComfyUI model (the two latent shapes, sound as
    [channels, time], a model_options dict), so the ones that treat space, time and sound separately know what is what. It can also
    swap in the noise of any NOISE node, for the picture part.
  * sigmas(): MAGI-2's own schedule, s = shift * u / (1 + (shift - 1) * u), 16 steps, shift 7 for the picture (3 for sound, which
    the loader derives itself).
  * reference_video(): any frames, for example a box-world guide, in the form MAGI-2 reads references: 12.5 fps, at most 896x512
    pixels in area on a 16-pixel grid, 1 + 4k frames, 2 to 30 seconds.

MAGI-2 was trained to run without classifier-free guidance, so there is no negative prompt to guide with. Guiders, and samplers
that call the model with and without the prompt, do not apply; the bridge says so instead of failing deep inside. MODEL patches
(caches, sparse attention) cannot reach a model that is not a ComfyUI MODEL either.

Licence: MAGI Model Community License v1.0. Commercial use of the model or its output needs a separate agreement with SandAI.
"""
import math
import re

import torch

from .sampler_wrappers import WrappedSampler

LOG = "[ZLD][MAGI2]"
REF_FPS, REF_AREA, GRID = 12.5, 896 * 512, 16
SIZES = ((1280, 720), (720, 1280), (1120, 832), (832, 1120), (960, 960), (1472, 640))


class _NoConds(dict):
    def _no(self):
        raise RuntimeError(f"{LOG} this sampler compares the model with and without the prompt. MAGI-2 runs without classifier-free "
                           "guidance and has no negative prompt, so pick another sampler for it.")

    def get(self, *a):
        self._no()

    def __getitem__(self, k):
        self._no()


def _flow(shift=7.0):
    """ComfyUI's own flow sampling object, so samplers that test for a flow model recognise it."""
    import comfy.model_sampling as ms

    class Flow(ms.ModelSamplingDiscreteFlow, ms.CONST):
        pass
    f = Flow()
    f.set_parameters(shift=shift)
    return f


class _Inner:
    """What samplers look for on guider.inner_model."""

    def __init__(self, base, shapes, sampling):
        self.__dict__.update(_base=base, latent_shapes=shapes, model_sampling=sampling)

    def process_latent_in(self, x):
        return x

    def process_latent_out(self, x):
        return x

    def __getattr__(self, n):
        return getattr(self.__dict__["_base"], n)


class _View:
    """The loader's model with the sound part turned from [time, channels] to [channels, time] on the sampler's side."""

    def __init__(self, wrap):
        v, a = getattr(wrap, "vid_shape", None), getattr(wrap, "aud_shape", None)
        if v is None or a is None:
            raise RuntimeError(f"{LOG} the model behind this sampler does not say how picture and sound are packed (vid_shape / aud_shape). "
                               "The bridge works with the sampler input of alisson-anjos/MAGI-2-ComfyUI.")
        self.v, self.a = tuple(int(i) for i in v), tuple(int(i) for i in a)
        self.nv, self.na, self.wrap = math.prod(self.v), math.prod(self.a), wrap
        self.shapes = [torch.Size((1, *self.v)), torch.Size((1, self.a[1], self.a[0]))]
        self.inner_model = _Inner(wrap.inner_model, self.shapes, _flow())
        self.model_patcher, self.model_options, self.cfg, self.conds = getattr(wrap, "model_patcher", None), {"transformer_options": {}}, 1.0, _NoConds(magi2=1)

    def _turn(self, x, a, b):
        f = x.reshape(x.shape[0], -1)
        s = f[:, self.nv:].reshape(-1, a, b).transpose(1, 2).reshape(x.shape[0], -1)
        return torch.cat([f[:, :self.nv], s], 1)

    def view(self, x):
        """Loader layout [B,1,1,N] to ComfyUI's packed [B,1,N]."""
        return self._turn(x, *self.a).unsqueeze(1)

    def back(self, x, like):
        return self._turn(x, self.a[1], self.a[0]).reshape(x.shape[0], *like[1:])

    def __call__(self, x, sigma, model_options=None, seed=None, **kw):
        s = sigma if isinstance(sigma, torch.Tensor) else torch.tensor([float(sigma)])
        y = self.back(x, self.like)
        return self.view(self.wrap(y, s.reshape(-1).expand(x.shape[0]) if s.numel() == 1 else s, seed=seed)).to(x.dtype)


class Bridge(WrappedSampler):
    def __init__(self, inner, noise=None):
        super().__init__(inner)
        self.noise = noise

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        m = _View(model_wrap)
        m.like = tuple(noise.shape)
        n = m.view(noise)
        li = m.view(latent_image) if latent_image is not None else torch.zeros_like(n)
        if self.noise is not None:
            n = self._own_noise(m, n)
        ea = dict(extra_args or {})
        mo = dict(ea.get("model_options") or {})
        mo["transformer_options"] = dict(mo.get("transformer_options") or {}, sample_sigmas=sigmas)
        ea["model_options"] = m.model_options = mo
        dm = None if denoise_mask is None else (m.view(denoise_mask) if denoise_mask.shape == noise.shape else denoise_mask)
        print(f"{LOG} {type(self.inner).__name__}: picture {m.v}, sound {m.a}, {len(sigmas) - 1} steps")
        out = self.inner.sample(m, sigmas.clone(), ea, callback, n, li, dm, disable_pbar)
        return m.back(out, m.like)

    def _own_noise(self, m, n):
        z = self.noise.generate_noise({"samples": torch.zeros(m.shapes[0]), "batch_index": None})
        if getattr(z, "is_nested", False):
            z = z.unbind()[0]
        if tuple(z.shape[1:]) != m.v:
            raise RuntimeError(f"{LOG} the noise node made {tuple(z.shape)}, MAGI-2 needs {(1, *m.v)}")
        n = n.clone()
        n[:, :, :m.nv] = z.to(n).reshape(z.shape[0], 1, -1)
        return n


def sigmas(steps, shift):
    u = torch.linspace(1.0, 0.0, int(steps) + 1, dtype=torch.float32)
    return shift * u / (1 + (shift - 1) * u)


def fit_size(w, h, area=REF_AREA, grid=GRID):
    """The size on the grid closest in shape, no larger in area than the limit or the source."""
    lim = min(w * h, area)
    k = math.sqrt(lim / (w * h))
    best = None
    for a in range(max(1, int(w * k / grid) - 1), int(w * k / grid) + 3):
        for b in range(max(1, int(h * k / grid) - 1), int(h * k / grid) + 3):
            if a * b * grid * grid > lim:
                continue
            key = (round(abs(math.log(a * h / (b * w))), 3) - 0.05 * math.log(a * b))
            if best is None or key < best[0]:
                best = (key, a * grid, b * grid)
    return (best[1], best[2]) if best else (grid, grid)


def reference_video(images, fps):
    """images [T,H,W,3] at fps -> (frames, info) at 12.5 fps on MAGI-2's grid, 1 + 4k frames, 2 to 30 s."""
    T, H, W = images.shape[:3]
    sec, notes = T / fps, []
    n = max(1, int(round(sec * REF_FPS)))
    if sec > 30:
        n, _ = int(30 * REF_FPS), notes.append("only the first 30 s are used")
    idx = [min(T - 1, int(round(i * fps / REF_FPS))) for i in range(n)]
    if n < 2 * REF_FPS:
        idx += [idx[-1]] * (int(math.ceil(2 * REF_FPS)) - n)
        notes.append(f"{sec:.1f} s is shorter than MAGI-2's 2 s minimum, so the last frame is held")
    idx += [idx[-1]] * ((1 - len(idx)) % 4)
    w, h = fit_size(W, H)
    x = images[idx].movedim(-1, 1)
    if (w, h) != (W, H):
        x = torch.nn.functional.interpolate(x, (h, w), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    out = min(SIZES, key=lambda s: abs(math.log(s[0] / s[1] * H / W)))
    return x.movedim(1, -1), dict(width=w, height=h, frames=len(idx), seconds=round(sec, 2), output=out, notes=notes)


def ref_names(text, video, picture=0):
    """H3 style <Video 1> / <Picture 2> to MAGI-2's ref_N. The numbers are the places in MAGI-2's list of references."""
    text = re.sub(r"<Video \d+>", f"ref_{video}", text)
    return re.sub(r"<(?:Picture|Image) \d+>", f"ref_{picture}" if picture else "the reference picture", text)
