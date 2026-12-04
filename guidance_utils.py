# guidance_utils.py
#
# Small helpers shared by the TrajCFG, MotionCFG and Trajectory Probe nodes:
#   * where the sampler is in its sigma schedule (step index, step boundary)
#   * NestedTensor-aware split/join (LTX-2 and H3 AV latents)
#   * running ComfyUI's sampler_post_cfg_function hooks after a custom combine

import torch


def _sigma_value(timestep):
    if isinstance(timestep, torch.Tensor):
        return float(timestep.detach().float().flatten()[0].cpu())
    return float(timestep)


def schedule_position(timestep, model_options, tol=1e-5):
    """
    Locate the current model call in the sampler's sigma schedule.

    Returns (step, total, on_boundary):
      step         index k of the step whose interval contains this sigma
                   (0 = first step). Intermediate evaluations of multi-call
                   samplers (Heun, RF-Solver-2, DPM++ 2S...) map to their step.
      total        number of steps in the schedule (len(sigmas) - 1)
      on_boundary  True when sigma equals sigmas[step], i.e. this is the
                   first model call of the step.
    Returns (None, None, True) when ComfyUI did not provide sample_sigmas.
    """
    sigmas = (model_options or {}).get("transformer_options", {}).get("sample_sigmas", None)
    if sigmas is None:
        return None, None, True
    sig = sigmas.detach().float().flatten().cpu()
    total = sig.numel() - 1
    if total <= 0:
        return None, None, True
    s = _sigma_value(timestep)
    step = 0
    for k in range(total):
        if float(sig[k]) >= s - tol:
            step = k
        else:
            break
    on_boundary = abs(float(sig[step]) - s) <= max(tol, 1e-4 * abs(s))
    return step, total, on_boundary


def step_fraction(timestep, model_options):
    """Fraction of steps already completed at this call (0.0 = first step). None if unknown."""
    step, total, _ = schedule_position(timestep, model_options)
    if step is None:
        return None
    return step / total


def is_nested(x):
    return getattr(x, "is_nested", False) and hasattr(x, "tensors")


def _packed(x, shapes):
    return (shapes is not None and len(shapes) > 1 and isinstance(x, torch.Tensor)
            and x.ndim == 3 and x.shape[1] == 1)


def split(x, shapes=None):
    """
    Return a list of plain per-modality tensors [B, C, *sites].

    Handles NestedTensor AV latents and the packed [B, 1, N] form ComfyUI uses
    inside the sampler for multi-latent models (LTX-2 AV, MiniMax H3); pass the
    guider's inner_model.latent_shapes as `shapes` for the latter.
    """
    if is_nested(x):
        return list(x.tensors)
    if _packed(x, shapes):
        import comfy.utils
        return comfy.utils.unpack_latents(x, shapes)
    return [x]


def join(parts, like, shapes=None):
    """Inverse of split."""
    if is_nested(like):
        import comfy.nested_tensor
        return comfy.nested_tensor.NestedTensor(list(parts))
    if _packed(like, shapes):
        import comfy.utils
        return comfy.utils.pack_latents(parts)[0]
    return parts[0]


def latent_shapes_of(guider):
    return getattr(getattr(guider, "inner_model", None), "latent_shapes", None)


def apply_post_cfg(model, denoised, cond_pred, uncond_pred, cond, uncond, cond_scale, x, timestep, model_options):
    """Run sampler_post_cfg_function hooks exactly as comfy.samplers.cfg_function does."""
    for fn in model_options.get("sampler_post_cfg_function", []):
        args = {"denoised": denoised, "cond": cond, "uncond": uncond, "cond_scale": cond_scale, "model": model,
                "uncond_denoised": uncond_pred, "cond_denoised": cond_pred,
                "sigma": timestep, "model_options": model_options, "input": x}
        denoised = fn(args)
    return denoised


def velocity_from_denoised(x, denoised, sigma):
    """Flow-matching velocity (x - x0) / sigma, per tensor. Sigma is broadcast over the batch."""
    s = sigma.detach().float().reshape(-1) if isinstance(sigma, torch.Tensor) else torch.tensor([float(sigma)])
    s = s.to(x.device).clamp_min(1e-8)
    s = s.view([s.shape[0]] + [1] * (x.ndim - 1)) if s.shape[0] == x.shape[0] else s.view([1] * x.ndim)
    return (x.float() - denoised.float()) / s


def flatten_sites(t):
    """[B, C, *sites] -> [B, sites, C] float32 (one channel vector per latent site)."""
    b, c = t.shape[0], t.shape[1]
    return t.detach().float().reshape(b, c, -1).transpose(1, 2)


def site_cosine(a, b, floor=1e-8):
    """Token-wise stabilised cosine (TrajCFG Eq. 7). a, b: [B, P, C] -> [B, P]."""
    num = (a * b).sum(-1)
    den = a.norm(dim=-1).clamp_min(floor) * b.norm(dim=-1).clamp_min(floor)
    return (num / den).clamp(-1.0, 1.0)


def no_prefix_cache(model_options):
    """
    Copy of model_options with Qwen-Image 2.1's prefix K/V cache switched off.

    Guiders that evaluate more than one distinct condition per step trip a
    ComfyUI bug in PoseBranchCache.select (list.remove compares slot dicts
    holding tensors, which raises once two slots exist). The cache only skips
    the text-prefix rows, so turning it off costs speed, not quality. Other
    models ignore the key.
    """
    mo = dict(model_options or {})
    to = dict(mo.get("transformer_options", {}))
    q = dict(to.get("qwen_image21_cache", {}))
    q["device"] = "off"
    to["qwen_image21_cache"] = q
    mo["transformer_options"] = to
    return mo


RANGED_KEY = "zld_ranged"


def ranged(model_options):
    """
    True while this model call runs inside a Ranged Guider segment. The Ranged Guider decides
    which steps a guider owns, so guiders ignore their own start / end windows then.
    """
    return bool((model_options or {}).get("transformer_options", {}).get(RANGED_KEY, False))
