"""Applies each LoRA only to the tokens that belong to its box.

MOSS-Image and Krea 2 run one sequence of tokens: the image, row by row, and the prompt. A LoRA is a small
addition to the output of linear layers, and a linear layer handles every token on its own. So the
addition can be computed for, and added to, just the image tokens under a box and the prompt tokens of
that box's caption. One model pass serves any number of boxes, and the model's weights stay untouched.

Attention is where tokens do look at each other. `separation` lowers how much the tokens of one box
read the caption of another, which is what mixes faces and clothes up. `placement` is for models that cannot
read boxes: for the first part of the steps a caption and the picture outside its box do not see each other,
so what it describes can only appear inside the box. `plan_steps` comes before both: every token reads the whole
prompt while the picture is laid out, so the model knows who else is in it and does not draw them twice.
"""
import logging
import math

import torch

import comfy.conds
import comfy.ops
import comfy.patcher_extension

from . import bodies
from . import layout as L
from .families import Moss

KEY = "moss_canvas"


class Source:
    """One LoRA on one region; box None is the scene."""

    def __init__(self, box, patcher, strength):
        self.box, self.patcher, self.strength = box, patcher, strength


class Patch:
    """A rectangle of image tokens, or a run of prompt tokens, with the LoRA's weight for each."""

    def __init__(self, weight, start, grid=None, rect=None, stack=None):
        self.weight, self.start, self.grid, self.rect, self.stack = weight, start, grid, rect, stack

    def of(self, x):
        """A view of these tokens in x [batch, tokens, channels]; writing to it writes to x."""
        if self.stack is not None:  # [batch * tokens, ...]
            x = x.unflatten(0, (-1, self.stack))
        if self.grid is None:
            return x[:, self.start:self.start + self.weight.shape[1]]
        y0, y1, x0, x1 = self.rect
        rows, cols = self.grid
        return x[:, self.start:self.start + rows * cols].unflatten(1, (rows, cols))[:, y0:y1, x0:x1]

    def weight_for(self, target):
        return self.weight.reshape(self.weight.shape + (1,) * (target.ndim - self.weight.ndim))


class Regions:
    def __init__(self, layout, width, height, sources, separation, softness, scan_step=0, on_scan=None, family=Moss, placement=0.0, plan_steps=0, detect=bodies.yolo, draft=False):
        self.layout, self.width, self.height = layout, width, height
        self.sources, self.separation, self.softness = sources, separation, softness
        self.scan_step, self.on_scan = scan_step, on_scan  # 0: follow the boxes all the way
        self.detect = detect  # finds the people in a preview
        self.draft = draft  # render up to the first scan, then begin again with what it found
        self.family, self.placement = family, placement  # placement: share of the steps that hold captions in their boxes
        self.plan_steps = plan_steps  # so many steps read all captions; LoRAs stay in their boxes
        self.restart()

    # following bodies

    def restart(self, outlines=None):
        self.outlines, self.scanned, self._plans = outlines, set(), {}

    def sample(self, executor, guider, sigmas, *args, **kwargs):
        """Wraps the whole sampling. With a draft, the bodies are known before the first step that counts."""
        self.restart()
        # only from pure noise: later parts of a split render and image to image have their layout already
        fresh = float(sigmas[0]) >= 0.99 * float(guider.inner_model.model_sampling.sigma_max)
        if self.draft and fresh and 0 < self.scan_step < len(sigmas) - 1:
            # steps are counted on the full schedule, which the model gets separately
            executor(guider, sigmas[:self.scan_step + 1], *args, **kwargs)
            logging.info("[%s canvas] draft done, starting the picture", self.family.title)
            self.restart(self.outlines)
        return executor(guider, sigmas, *args, **kwargs)

    @staticmethod
    def _step(sigma, schedule):
        """Number of the step that runs at this noise level, counted from 1."""
        return int((schedule.float().cpu() - float(sigma.max())).abs().argmin()) + 1

    def after_step(self, args):
        """Called with the model's guess of the finished image; now and then, look where the people are in it."""
        schedule = args["model_options"]["transformer_options"].get("sample_sigmas")
        if schedule is None:
            return
        step, total = self._step(args["sigma"], schedule), len(schedule) - 1
        # poses still settle a little after the first look, so look again at twice and four times the step
        if step in self.scanned or step >= total or step not in (self.scan_step, 2 * self.scan_step, 4 * self.scan_step):
            return
        if step > self.scan_step and step > total * 0.6:
            return
        self.scanned.add(step)
        found = bodies.scan(args["denoised"], args["model"].latent_format, self.layout, self.family.grid(args["denoised"]), self.detect)
        before = self.outlines or [{}] * len(found)
        # someone who was seen before and not this time keeps the earlier outline
        self.outlines = [{**old, **new} for old, (new, _) in zip(before, found)]
        self._plans = {}
        logging.info("[%s canvas] step %d of %d: %s", self.family.title, step, total, "; ".join(
            "following the body in box " + ", ".join(str(self.layout.boxes[i].number) for i in sorted(o)) if o else "no bodies found, keeping the boxes"
            for o in self.outlines))
        if self.on_scan is not None:
            self.on_scan({self.layout.boxes[i].id: points for i, points in found[-1][1].items()})

    # planning: which tokens, how strongly

    def _maps(self, rows, cols, batch):
        """Weights [images, box, rows, cols] and unclaimed area [images, rows, cols]; images is 1 when they are all alike."""
        outlines = self.outlines or [None]
        if any(o and next(iter(o.values())).shape != (rows, cols) for o in outlines):
            outlines = [None]  # another picture size than the one that was scanned
        maps = [L.region_weights(self.layout, self.width, self.height, rows, cols, self.softness, o) for o in outlines]
        weights, free = (torch.stack(m) for m in zip(*maps))
        if len(maps) > 1 and batch != len(maps):
            repeat = batch // len(maps)
            weights, free = weights.repeat(repeat, 1, 1, 1), free.repeat(repeat, 1, 1)
        return weights, free

    def _plan(self, batch, rows, cols, text_len, spans, device, dtype, placing=False, together=False):
        key = (batch, rows, cols, text_len, spans, device, dtype, placing, together)
        if key in self._plans:
            return self._plans[key]
        weights, free = self._maps(rows, cols, batch)
        boxes, scene = spans if spans is not None else ((), None)
        selections = []
        for source in self.sources:
            text = torch.zeros(text_len)
            if source.box is not None:
                image = weights[:, source.box]
                if source.box < len(boxes):
                    text[boxes[source.box][0]:boxes[source.box][1]] = 1
            elif self.layout.scene_scope == "outside":
                image = free
                if scene is not None:
                    text[scene[0]:scene[1]] = 1
            else:
                image = torch.ones_like(free)
                text[:] = 1
            image = self._image_patch(image * source.strength, device, dtype)
            text = self._text_patch(text * source.strength, device, dtype)
            image_at, text_at = (text_len, 0) if self.family.text_first else (0, rows * cols)
            selections.append({
                "image": [Patch(*p) for p in image],
                "text": [Patch(w, s) for w, s in text],
                "stack": [Patch(w, s, stack=text_len) for w, s in text],
                "all": [Patch(w, image_at, grid, rect) for w, _, grid, rect in image] + [Patch(w, text_at + s) for w, s in text],
            })
        plan = (selections, None if together else self._separate(weights, boxes, text_len, device, placing))
        if len(self._plans) >= 4:
            self._plans.clear()
        self._plans[key] = plan
        return plan

    @staticmethod
    def _image_patch(weight, device, dtype):
        """The smallest rectangle around the weights, parts of it given to other boxes are zero."""
        used = weight.abs().amax(0) > 1e-4
        ys, xs = torch.nonzero(used.any(1)).flatten().tolist(), torch.nonzero(used.any(0)).flatten().tolist()
        if not ys:
            return []
        rect, grid = (ys[0], ys[-1] + 1, xs[0], xs[-1] + 1), tuple(weight.shape[1:])
        weight = weight[:, rect[0]:rect[1], rect[2]:rect[3]].to(device=device, dtype=dtype)[..., None]
        return [(weight, 0, grid, rect)]

    @staticmethod
    def _text_patch(weight, device, dtype):
        index = torch.nonzero(weight).flatten().tolist()
        if not index:
            return []
        weight = weight[index[0]:index[-1] + 1].to(device=device, dtype=dtype)[None, :, None]
        return [(weight, index[0])]

    def _separate(self, weights, spans, text_len, device, placing):
        """Which tokens must not read each other, or None when there is nothing to separate."""
        boxes = range(min(len(self.layout.boxes), len(spans)))
        owners = [i for i in boxes if self.layout.is_active(i)]
        held = [i for i in boxes if placing or i in owners]
        if not held or not (placing or (self.separation > 0 and len(owners) > 1)):
            return None
        rows, cols = weights.shape[2:]
        text = torch.zeros(text_len, dtype=torch.long)
        own = {}
        for n, i in enumerate(held, 1):
            text[spans[i][0]:spans[i][1]] = n
            if i in owners:
                own[n] = weights[:, i].flatten(1) > 0.5
            else:  # a plain object or text: it does not take the area from the person it is on
                cover = L.box_coverage(self.layout.boxes[i], self.width, self.height, rows, cols)
                own[n] = (cover.flatten() > 0.5).expand(weights.shape[0], -1)
        image = torch.zeros(weights.shape[0], rows * cols, len(held) + 1, dtype=torch.uint8)
        back = torch.zeros_like(image)
        taken = {n: mask for n, mask in own.items() if held[n - 1] in owners}
        for n, mask in own.items():
            if placing:
                image[..., n][~mask] = HIDDEN
                back[..., n][~mask] = HIDDEN
            if n in taken:
                for m, other in taken.items():
                    if m != n:
                        image[..., n][other] = FOREIGN
        return Separation(image, back, text, self.separation, device, self.family.text_first, placing)

    def _together(self, sigma, schedule):
        return self.plan_steps > 0 and sigma is not None and schedule is not None and self._step(sigma, schedule) <= self.plan_steps

    def _placing(self, sigma, schedule):
        if self.placement <= 0:
            return False
        if self.placement >= 1 or sigma is None or schedule is None:
            return True
        return self._step(sigma, schedule) <= math.ceil(self.placement * (len(schedule) - 1) - 1e-6)

    # running

    def run(self, executor, x, timestep, context, *args, **kwargs):
        spans = kwargs.pop(KEY, None)
        args = list(args)
        at = self.family.options_at
        transformer_options = args[at] if len(args) > at else kwargs.get("transformer_options", {})
        sigma, schedule = transformer_options.get("sigmas"), transformer_options.get("sample_sigmas")
        if self.scanned and sigma is not None and schedule is not None and self._step(sigma, schedule) == 1:
            self.restart()  # a new image begins, what was seen in the last one is void
        selections, separation = self._plan(x.shape[0], *self.family.grid(x), context.shape[1], spans, x.device, x.dtype,
                                            self._placing(sigma, schedule), self._together(sigma, schedule))
        modules = list({id(s.patcher.model): s.patcher.model for s in self.sources}.values())
        if separation is not None:
            transformer_options = transformer_options.copy()
            transformer_options["optimized_attention_override"] = _attention(
                separation, transformer_options.get("optimized_attention_override"))
            if len(args) > at:
                args[at] = transformer_options
            else:
                kwargs["transformer_options"] = transformer_options
        per_layer = {}
        for source, selection in zip(self.sources, selections):
            for path, parts in source.patcher.model.parts.items():
                patches = selection[self.family.token_scope(path)]
                if patches:
                    per_layer.setdefault(path, []).extend((part, patches) for part in parts)
        restore = []
        try:
            for module in modules:
                module.bind(x.device)
            for path, additions in per_layer.items():
                parent, _, name = path.rpartition(".")
                parent = executor.class_obj.get_submodule(parent)
                layer = parent._modules[name]
                restore.append((parent, name, layer))
                parent._modules[name] = RegionalLinear(layer, additions)
            return executor(x, timestep, context, *args, **kwargs)
        finally:
            for parent, name, layer in reversed(restore):
                parent._modules[name] = layer
            for module in modules:
                module.release()


class RegionalLinear(torch.nn.Module, comfy.ops.CombinedLinear):
    """Stands in for a linear layer during a model pass and adds the LoRAs to their tokens.

    ComfyUI runs some layers fused with the activation in front of them, which is much faster than one after
    the other. It hands that job to anything that is a CombinedLinear, so the layer keeps its fused path and only
    the LoRA's own tokens go through the activation separately.
    """

    def __init__(self, layer, additions):
        torch.nn.Module.__init__(self)
        self.layer, self.additions = layer, additions

    def forward(self, x, *args, **kwargs):
        return self._add(self.layer(x, *args, **kwargs), x, lambda tokens: tokens.contiguous())

    def linear_input_act(self, x, input_act, act_weight=None, act_eps=0.0, residual=None, residual_scale=None):
        out = comfy.ops.linear_input_act(self.layer, x, input_act, act_weight, act_eps)
        out = self._add(out, x, lambda tokens: comfy.ops._eager_input_act(tokens, input_act, act_weight, act_eps))
        return comfy.ops._linear_residual(out, residual, residual_scale)

    def _add(self, out, x, prepare):
        ready = {}
        for part, patches in self.additions:
            target = out if part.offset is None else out.narrow(-1, part.offset, part.length)
            for patch in patches:
                if id(patch) not in ready:
                    ready[id(patch)] = prepare(patch.of(x))
                view = patch.of(target)
                view.addcmul_(part.adapter.h(ready[id(patch)], None).to(out.dtype), patch.weight_for(view))
        return out


FOREIGN, HIDDEN = 1, 2  # the caption of another box, hidden as far as `separation` says; out of place, always hidden


class Separation:
    """Keeps the tokens of a box from reading the captions of other boxes."""

    def __init__(self, image, back, text, amount, device, text_first=False, closed=False):
        """text [tokens] holds the number of the caption each token belongs to, 0 for none.

        image [images, tokens, captions]: 0 when an image token may read that caption, else FOREIGN or HIDDEN.
        back, the same shape: whether the caption may read the image token.
        closed: the scene's own words may not read the captions, so they cannot pass them on to the whole picture.
        """
        self.image, self.back, self.text, self.amount, self.device, self.text_first = image, back, text, amount, device, text_first
        self.closed = closed
        self.size = image.shape[1] + text.shape[0]
        self._levels = self._bias = self._groups = None
        self.prompt = None  # the same for layers that only see the prompt

    def for_prompt(self):
        if self.prompt is None:
            self.prompt = Separation(self.image[:1, :0], self.back[:1, :0], self.text, self.amount, self.device, self.text_first, self.closed)
        return self.prompt

    @property
    def exact(self):
        """Everything is either fully visible or fully hidden."""
        return self.amount >= 1

    def levels(self, key_len):
        """[images, reading token, read token]"""
        if self._levels is None or self._levels.shape[-1] != key_len:
            tokens, text = self.image.shape[1], self.text
            image_at, text_at = (len(text), 0) if self.text_first else (0, tokens)
            image_at, text_at = slice(image_at, image_at + tokens), slice(text_at, text_at + len(text))
            out = torch.zeros(len(self.image), self.size, key_len, dtype=torch.uint8)
            out[:, image_at, text_at] = self.image[..., text]
            out[:, text_at, image_at] = self.back[..., text].transpose(1, 2)
            out[:, text_at, text_at] = ((text[:, None] > 0) & (text > 0) & (text[:, None] != text)).to(torch.uint8) * FOREIGN
            if self.closed:
                out[:, text_at, text_at] += ((text[:, None] == 0) & (text > 0)).to(torch.uint8) * HIDDEN
            self._levels = out
        return self._levels

    def groups(self, key_len):
        """Per image: pairs of (tokens that read, tokens they may read)."""
        if self._groups is None or self._groups[0] != key_len:
            tokens, count = self.image.shape[1:]
            groups = []
            for image, back in zip(self.image, self.back):
                # readers with the same kind have the same view: image tokens by what they may read, captions by number
                kind = ((image > 0).long() * 2 ** torch.arange(count)).sum(-1)
                kind = torch.cat([-1 - self.text, kind] if self.text_first else [kind, -1 - self.text])
                keys_text = torch.cat([self.text, self.text.new_full((tokens,), -1)] if self.text_first else [self.text.new_full((tokens,), -1), self.text])
                pairs = []
                for k in kind.unique().tolist():
                    visible = torch.ones(key_len, dtype=torch.bool)
                    if k >= 0:
                        for n in range(count):
                            if k >> n & 1:
                                visible[:self.size][keys_text == n] = False
                    elif k == -1:
                        if self.closed:
                            visible[:self.size][keys_text > 0] = False
                    else:
                        n = -1 - k
                        visible[:self.size][(keys_text > 0) & (keys_text != n)] = False
                        visible[:self.size][keys_text < 0] = back[:, n] == 0
                    pairs.append((torch.nonzero(kind == k).flatten().to(self.device), torch.nonzero(visible).flatten().to(self.device)))
                groups.append(pairs)
            self._groups = key_len, groups
        return self._groups[1]

    def bias(self, key_len, dtype):
        """The same as an additive mask, also for partial separation."""
        if self._bias is None or self._bias.shape[-1] != key_len or self._bias.dtype != dtype:
            # 1.0 hides foreign captions completely, below that their share of attention shrinks
            foreign = -1e4 if self.amount >= 1 else 2 * math.log(1 - max(self.amount, 0))
            levels = self.levels(key_len).to(self.device)
            self._bias = torch.zeros(levels.shape, device=self.device, dtype=dtype)
            self._bias.masked_fill_(levels == FOREIGN, foreign).masked_fill_(levels == HIDDEN, -1e4)
            self._bias, self._levels = self._bias[:, None], None
        return self._bias


def _attention(separation, previous):
    def override(func, q, k, v, *args, **kwargs):
        def attend(q, k, v, **kw):
            return func(q, k, v, *args, **kw) if previous is None else previous(func, q, k, v, *args, **kw)

        axis = 1 if q.ndim == 3 else 2  # [batch, tokens, channels] or [batch, heads, tokens, channels]
        key_len = k.shape[axis]
        rules = separation
        if separation.text_first and q.shape[axis] == len(separation.text) == key_len and q.shape[0] <= 64:
            rules = separation.for_prompt()
        # other attention, like that of the text embedder, stays as it is
        elif q.shape[axis] != separation.size or key_len < separation.size:
            return attend(q, k, v, **kwargs)
        mask = kwargs.get("mask", args[1] if len(args) > 1 else None)
        if not rules.exact or mask is not None:
            bias = rules.bias(key_len, q.dtype)
            if len(args) > 1:
                return func(q, k, v, args[0], bias if mask is None else mask + bias, *args[2:], **kwargs)
            kwargs["mask"] = bias if mask is None else mask + bias
            return attend(q, k, v, **kwargs)
        # Any mask makes attention much slower. Leaving out what a token may not read gives the same result without one.
        groups = rules.groups(key_len)
        out = None
        for n, pairs in enumerate(groups):
            rows = slice(None) if len(groups) == 1 else slice(n, n + 1)
            for reads, keys in pairs:
                every = len(keys) == key_len
                part = attend(q[rows].index_select(axis, reads), k[rows] if every else k[rows].index_select(axis, keys),
                              v[rows] if every else v[rows].index_select(axis, keys), **kwargs)
                if out is None:
                    out = part.new_empty(q.shape[0], q.shape[axis], part.shape[-1])
                out[rows].index_copy_(1, reads, part)
        return out
    return override


def patch(model, regions):
    """Returns a clone of the model that runs the regions."""
    kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    model = model.clone()
    sampling = comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE
    model.remove_wrappers_with_key(kind, KEY)
    model.remove_wrappers_with_key(sampling, KEY)

    def wrapper(executor, *args, **kwargs):
        return regions.run(executor, *args, **kwargs)

    model.add_wrapper_with_key(kind, KEY, wrapper)
    if regions.scan_step > 0:
        def sample(executor, *args, **kwargs):
            return regions.sample(executor, *args, **kwargs)

        model.add_wrapper_with_key(sampling, KEY, sample)

        def after_step(args):
            regions.after_step(args)
            return args["denoised"]

        model.set_model_sampler_post_cfg_function(after_step)
    model.set_additional_models(KEY, list({id(s.patcher): s.patcher for s in regions.sources}.values()))

    original = model.get_model_object("extra_conds")

    def extra_conds(**kwargs):
        out = original(**kwargs)
        if kwargs.get(KEY) is not None:
            out[KEY] = comfy.conds.CONDConstant(kwargs[KEY])
        return out

    model.add_object_patch("extra_conds", extra_conds)
    return model
