# moss_split_detail.py
#
# MOSS-Image -> FLUX.2 Klein split detailer and the SAM3-tagged reference loader
# for the ZLD node pack. Node classes live in node.py (ReferenceLoaderSAM3,
# MOSSSplitDetailSampler); this module holds the implementation they call.
#
# Why this works without a VAE round trip: in ComfyUI, MOSS-Image and FLUX.2
# (Klein) both use latent_formats.Flux2 (128 channels at 1/16 scale) and both are
# CONST (rectified-flow) models, so a latent at sigma s means the same thing to
# both. A sampling run that ends at sigma s returns x_s / (1 - s), and a run that
# starts at s with zero noise multiplies its input by (1 - s), so runs of the two
# models chain and blend exactly like SplitSigmas.
#
# MOSS Split Detail Sampler
#   Stage 1  MOSS alone, sigma_max -> split_sigma.
#   Detect   x0 at the split -> VAE decode -> SAM3, one text concept per reference
#            (the concept travels with the reference from the loader).
#   Stage 2  mode "masked_joint": MOSS and Klein both run on the full frame from the
#            same state; every `sync_every` steps the two results are blended in
#            latent space, Klein inside the feathered mask, MOSS outside. With
#            sync_every = 1 and Euler this is exactly a per-step velocity blend
#            v = m * v_klein + (1 - m) * v_moss.
#            mode "crop_zoom": the primary reference's region is cropped from the
#            split x0, upscaled to the canvas, re-noised to the split sigma and
#            denoised by Klein; its x0 is warped back into MOSS's full frame every
#            `sync_every` steps; the two are composited in pixel space at the end.
#   Klein's conditioning gets every reference as a reference latent, which is
#   where the likeness comes from. SAM3 only says where Klein works.

import copy
import json
import math

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.sample
import comfy.sampler_helpers
import comfy.utils
import latent_preview

LOG = "[MOSSSplitDetail]"
LOG_REF = "[ReferenceLoaderSAM3]"
LATENT_CHANNELS = 128
VAE_STRIDE = 16

# The hard-coded concept IDs: dropdown entry -> SAM3 noun phrase.
CONCEPTS = {
    "face": "face",
    "head": "head",
    "hair": "hair",
    "top / shirt": "shirt",
    "jacket / coat": "jacket",
    "dress": "dress",
    "trousers / pants": "pants",
    "skirt": "skirt",
    "shoes": "shoes",
    "hat": "hat",
    "glasses": "glasses",
    "bag": "bag",
    "full outfit": "clothing",
    "person": "person",
}
# candidates for auto, most specific first; ties within AUTO_TIE go to the earlier entry
AUTO_ORDER = ["face", "glasses", "hat", "shoes", "bag", "dress", "skirt", "trousers / pants",
              "jacket / coat", "top / shirt", "hair", "full outfit", "head", "person"]
AUTO_TIE = 0.03
CONCEPT_CHOICES = ["auto"] + list(CONCEPTS.keys()) + ["custom"]


# ----------------------------------------------------------------------------
# SAM3 on a single image
# ----------------------------------------------------------------------------

def encode_sam3_text(sam3_clip, phrase):
    tokens = sam3_clip.tokenize(phrase)
    return sam3_clip.encode_from_tokens_scheduled(tokens)


def _text_prompt(cond, device, dtype):
    try:
        from comfy_extras.nodes_sam3 import _extract_text_prompts
        emb, mask, _ = _extract_text_prompts(cond, device, dtype)[0]
        return emb, mask
    except ImportError:
        emb = cond[0][0].to(device=device, dtype=dtype)
        mask = cond[0][1].get("attention_mask")
        mask = mask.to(device) if mask is not None else torch.ones(emb.shape[0], emb.shape[1], dtype=torch.int64, device=device)
        return emb, mask


def sam3_detect(sam3_model, sam3_clip, image, phrase, threshold=0.4, refine_iterations=2, max_objects=4):
    """
    image [1,H,W,C] -> (mask [H,W] union of the kept detections, best score, n_kept).
    Same detector call and mask refinement as ComfyUI's SAM3 Detect node.
    """
    _, H, W, _ = image.shape
    comfy.model_management.load_model_gpu(sam3_model)
    device = comfy.model_management.get_torch_device()
    dtype = sam3_model.model.get_dtype()
    net = sam3_model.model.diffusion_model
    cond = encode_sam3_text(sam3_clip, phrase)
    emb, tmask = _text_prompt(cond, device, dtype)
    frame = comfy.utils.common_upscale(image[..., :3].movedim(-1, 1), 1008, 1008, "bilinear", crop="disabled")
    frame = frame.to(device=device, dtype=dtype)
    res = net(frame, text_embeddings=emb, text_mask=tmask, threshold=threshold, orig_size=(H, W))
    probs = res["scores"][0].float().sigmoid()
    inter = comfy.model_management.intermediate_device()
    if probs.numel() == 0:
        return torch.zeros(H, W, device=inter), 0.0, 0
    best = float(probs.max())
    keep = torch.nonzero(probs > threshold).flatten()
    if keep.numel() == 0:
        return torch.zeros(H, W, device=inter), best, 0
    keep = keep[probs[keep].argsort(descending=True)][:max(1, max_objects)]
    try:
        from comfy_extras.nodes_sam3 import _refine_mask
    except ImportError:
        _refine_mask = None
    masks = []
    for j in keep.tolist():
        coarse = res["masks"][0][j]
        if _refine_mask is not None and refine_iterations > 0:
            m = _refine_mask(net, image[0], coarse, res["boxes"][0][j], H, W, device, dtype, refine_iterations)[0]
        else:
            m = (F.interpolate(coarse[None, None].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0] > 0).float()
        masks.append(m.float())
    union = torch.stack(masks).amax(0)
    return union.to(inter), best, len(masks)


# ----------------------------------------------------------------------------
# Reference Loader (SAM3-tagged)
# ----------------------------------------------------------------------------

def resolve_phrase(concept, custom_concept):
    if concept == "custom":
        p = (custom_concept or "").strip()
        if not p:
            raise ValueError(f"{LOG_REF} concept is 'custom' but custom_concept is empty.")
        return p
    return CONCEPTS[concept]


def build_reference(image, alpha_mask, concept, custom_concept, cutout, background, sam3_model=None,
                    sam3_clip=None, threshold=0.4):
    """
    image [B,H,W,C] (first frame used), alpha_mask [H,W] or None (1 = keep).
    Returns (reference dict, prepared image [1,H,W,3], mask [1,H,W], concept phrase).
    """
    img = image[:1, ..., :3].float()
    _, H, W, _ = img.shape
    have_sam = sam3_model is not None and sam3_clip is not None
    scores = {}

    if concept == "auto":
        if not have_sam:
            raise ValueError(f"{LOG_REF} concept 'auto' needs sam3_model and sam3_clip connected.")
        best_key, best_score = None, -1.0
        for key in AUTO_ORDER:
            _, s, _ = sam3_detect(sam3_model, sam3_clip, img, CONCEPTS[key], threshold, refine_iterations=0)
            scores[key] = round(s, 4)
            if s > best_score + AUTO_TIE:
                best_key, best_score = key, s
        if best_key is None or best_score < threshold:
            print(f"{LOG_REF} auto: no concept scored above {threshold:.2f} (best {best_key} {best_score:.3f}); using it anyway.")
        print(f"{LOG_REF} auto picked '{best_key}' ({best_score:.3f}); scores {scores}")
        phrase, label = CONCEPTS[best_key], best_key
    else:
        phrase = resolve_phrase(concept, custom_concept)
        label = concept if concept != "custom" else phrase

    mask = None
    if cutout:
        if have_sam:
            m, s, n = sam3_detect(sam3_model, sam3_clip, img, phrase, threshold)
            if n > 0:
                mask = m
                print(f"{LOG_REF} cutout '{phrase}': {n} region(s), score {s:.3f}")
            else:
                print(f"{LOG_REF} cutout: SAM3 found no '{phrase}' in the reference (best {s:.3f}); keeping the whole image.")
        if mask is None and alpha_mask is not None and float(alpha_mask.min()) < 0.999:
            mask = alpha_mask.float()
            print(f"{LOG_REF} cutout from the image's alpha channel.")
        if mask is None and not have_sam:
            print(f"{LOG_REF} cutout is on but no SAM3 and no alpha; keeping the whole image.")
    if mask is None:
        mask = torch.ones(H, W)
    mask = mask.to(img.device).float()
    if mask.shape != (H, W):
        mask = F.interpolate(mask[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]

    prepared = img
    if cutout and float(mask.min()) < 0.999:
        bg = {"white": 1.0, "grey": 0.5, "black": 0.0}.get(background, 1.0)
        m = mask[None, ..., None]
        prepared = img * m + bg * (1 - m)
        # tight crop around the object (+8%) so Klein's reference is mostly the object
        ys = torch.nonzero(mask.amax(1) > 0.5).flatten()
        xs = torch.nonzero(mask.amax(0) > 0.5).flatten()
        if ys.numel() and xs.numel():
            py, px = int(0.08 * H), int(0.08 * W)
            y0, y1 = max(0, int(ys[0]) - py), min(H, int(ys[-1]) + 1 + py)
            x0, x1 = max(0, int(xs[0]) - px), min(W, int(xs[-1]) + 1 + px)
            prepared = prepared[:, y0:y1, x0:x1]
            mask = mask[y0:y1, x0:x1]

    ref = {"image": prepared.clamp(0, 1), "mask": mask, "concept": phrase, "label": label,
           "auto_scores": scores}
    return ref, prepared.clamp(0, 1), mask.unsqueeze(0), phrase


# ----------------------------------------------------------------------------
# Klein reference latents
# ----------------------------------------------------------------------------

def scale_to_megapixels(image, megapixels):
    """image [1,H,W,C] -> resized so H*W <= megapixels * 1e6, sides multiples of 16."""
    _, h, w, _ = image.shape
    scale = min(1.0, math.sqrt(megapixels * 1e6 / float(h * w))) if megapixels > 0 else 1.0
    nw = max(VAE_STRIDE, int(round(w * scale / VAE_STRIDE)) * VAE_STRIDE)
    nh = max(VAE_STRIDE, int(round(h * scale / VAE_STRIDE)) * VAE_STRIDE)
    if (nw, nh) == (w, h):
        return image
    return comfy.utils.common_upscale(image.movedim(-1, 1), nw, nh, "lanczos", "disabled").movedim(1, -1).clamp(0, 1)


def encode_reference_latents(vae, refs, megapixels):
    out = []
    for r in refs:
        img = scale_to_megapixels(r["image"], megapixels)
        out.append(vae.encode(img[..., :3]))
    return out


def _with_refs(conds, ref_latents):
    if not conds:
        return conds
    out = []
    for c in conds:
        c = c.copy()
        c["reference_latents"] = list(c.get("reference_latents") or []) + list(ref_latents)
        out.append(c)
    return out


def make_klein_guider(guider, ref_latents):
    g = copy.copy(guider)
    g.original_conds = dict(guider.original_conds)
    if ref_latents:
        for k in ("positive", "negative"):
            if k in g.original_conds:
                g.original_conds[k] = _with_refs(g.original_conds[k], ref_latents)
    return g


# ----------------------------------------------------------------------------
# sampling helpers
# ----------------------------------------------------------------------------

def run_segment(guider, latent, noise, sampler, sigmas, seed, store):
    """One sampling run. latent / result are out-space (y = x_s / (1 - s)); store['x0'] = last x0."""
    model = guider.model_patcher.model
    preview = latent_preview.prepare_callback(guider.model_patcher, sigmas.shape[-1] - 1, None)

    def callback(step, x0, x, total):
        store["x0_raw"] = x0
        preview(step, x0, x, total)

    out = guider.sample(noise, latent, sampler, sigmas, denoise_mask=None, callback=callback,
                        disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed)
    inter = comfy.model_management.intermediate_device()
    out = out.to(inter)
    if "x0_raw" in store:
        store["x0"] = model.process_latent_out(store.pop("x0_raw").to(torch.float32)).to(inter)
    return out


def empty_noise(y):
    return comfy.sample.prepare_empty_noise(y)


def pixel_mask_to_latent(mask_px, lh, lw):
    """[H,W] pixel mask -> [1,1,lh,lw] (area average)."""
    return F.adaptive_avg_pool2d(mask_px[None, None].float(), (lh, lw))


def split_index(sig, split_sigma):
    # small tolerance so 0.83 picks MOSS's 0.833 step (4 of 8 on simple / shift 5)
    idx = next((i for i in range(1, sig.numel()) if float(sig[i]) <= split_sigma + 0.005), None)
    if idx is None or idx >= sig.numel() - 1:
        idx = sig.numel() - 2
        print(f"{LOG} no sigma between {split_sigma} and 0 in this schedule; splitting at the last "
              f"nonzero sigma {float(sig[idx]):.4f} instead (stage 2 gets 1 step).")
    return idx


def tail_sigmas(klein_sigmas, s_split):
    """Klein's own schedule below the split, starting exactly at the split sigma."""
    ks = klein_sigmas.detach().float().cpu()
    below = [float(v) for v in ks if float(v) < s_split - 1e-6]
    if not below or below[-1] > 0:
        below.append(0.0)
    return torch.tensor([s_split] + below, dtype=klein_sigmas.dtype)


def latent_crop_delta(x0_full, x0_crop, box, mask_px, edge_margin=0.08):
    """
    x0_full [1,C,h,w], x0_crop [1,C,h,w] (crop canvas), box (x0,y0,cw,ch) in pixels,
    mask_px [H,W] composite mask. Returns delta with x0_full + delta = crop prediction inside the mask.
    """
    from .h3_split_detail import edge_window, _paste_grid
    _, c, h, w = x0_full.shape
    dev = x0_full.device
    lb = tuple(float(v) / VAE_STRIDE for v in box)
    bw, bh = max(1, int(round(lb[2]))), max(1, int(round(lb[3])))
    src = F.interpolate(x0_crop.to(dev, torch.float32), size=(bh, bw), mode="area")
    win = edge_window(bh, bw, edge_margin, dev)
    warped = F.grid_sample(torch.cat([src, win], 1), _paste_grid(lb, h, w, dev), mode="bilinear",
                           padding_mode="zeros", align_corners=False)
    wsrc, wwin = warped[:, :c], warped[:, c:]
    mk = pixel_mask_to_latent(mask_px.to(dev), h, w)
    weight = (mk * wwin).clamp(0, 1)
    return weight * (wsrc - x0_full.float())


def detect_all(vae, sam3_model, sam3_clip, x0, refs, threshold):
    """decode x0, SAM3 each reference's concept -> (image [1,H,W,3], list of masks [H,W], per-ref info)."""
    inter = comfy.model_management.intermediate_device()
    img = vae.decode(x0.to(inter))[..., :3].to(inter)
    if img.ndim == 5:
        img = img.reshape(-1, *img.shape[-3:])
    masks, info = [], []
    for r in refs:
        m, s, n = sam3_detect(sam3_model, sam3_clip, img[:1], r["concept"], threshold)
        masks.append(m)
        info.append({"concept": r["concept"], "found": n, "score": round(s, 4)})
    return img, masks, info


# ----------------------------------------------------------------------------
# MOSS Split Detail Sampler
# ----------------------------------------------------------------------------

def moss_split_detail_sample(noise, moss_guider, klein_guider, sampler, sigmas, latent_image, vae,
                             sam3_model, sam3_clip, references, mode, split_sigma, klein_weight, sync_every,
                             mask_grow, mask_feather, redetect_sigma, crop_padding, min_crop_frac, color_match,
                             sam3_threshold, on_miss, ref_megapixels, add_references,
                             klein_sigmas=None, detail_mask=None, crop_noise="fresh", noise_share=1.0,
                             crop_source="vae"):
    """Returns (latent, detail_latent, image, detail_image, mask, info)."""
    crop_noise_mode = crop_noise
    from .h3_split_detail import (compute_crop_track, crop_frames, paste_frames, color_match_stats,
                                  prepare_composite_mask)

    samples = latent_image["samples"]
    if getattr(samples, "is_nested", False) or samples.ndim != 4 or samples.shape[1] != LATENT_CHANNELS:
        raise ValueError(f"{LOG} expects a MOSS / FLUX.2 image latent [B,128,H/16,W/16], got {tuple(getattr(samples, 'shape', ()))}.")
    if samples.shape[0] != 1:
        raise ValueError(f"{LOG} batch size 1 only (got {samples.shape[0]}).")
    references = [r for r in references if r is not None]
    if not references and detail_mask is None:
        raise ValueError(f"{LOG} connect at least one reference (or a detail_mask).")

    inter = comfy.model_management.intermediate_device()
    sig = sigmas.detach().float().cpu()
    if sig.numel() < 3:
        raise ValueError(f"{LOG} need at least 2 steps.")
    idx = split_index(sig, split_sigma)
    s_split = float(sig[idx])
    stage1, stage2 = sigmas[: idx + 1], sigmas[idx:]
    independent = klein_sigmas is not None
    k_stage2 = tail_sigmas(klein_sigmas, s_split) if independent else stage2
    seed = int(getattr(noise, "seed", 0))
    _, _, lh, lw = samples.shape
    H, W = lh * VAE_STRIDE, lw * VAE_STRIDE

    # Klein conditioning with the references
    ref_latents = encode_reference_latents(vae, references, ref_megapixels) if (add_references and references) else []
    kg = make_klein_guider(klein_guider, ref_latents)

    # ---------------- stage 1: MOSS ----------------
    print(f"{LOG} stage 1: MOSS {idx} steps to sigma {s_split:.4f}; stage 2 ({mode}): "
          f"{stage2.numel() - 1} MOSS steps, {k_stage2.numel() - 1} Klein steps"
          + (" (Klein on its own schedule, merged at the end)" if independent else ""))
    store = {}
    y = run_segment(moss_guider, samples, noise.generate_noise(latent_image), sampler, stage1, seed, store)
    x0_split = store.get("x0", y)

    # ---------------- detect ----------------
    det_info = []
    if detail_mask is not None:
        m = detail_mask[0] if detail_mask.ndim == 3 else detail_mask
        m = F.interpolate(m[None, None].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        masks = [m.to(inter)]
        img_split = None
    else:
        img_split, masks, det_info = detect_all(vae, sam3_model, sam3_clip, x0_split, references, sam3_threshold)
        H, W = img_split.shape[1], img_split.shape[2]
    for d in det_info:
        print(f"{LOG} SAM3 '{d['concept']}': {d['found']} region(s), best score {d['score']:.3f}")

    found = [m for m in masks if float(m.sum()) > 0]
    if not found:
        if on_miss == "moss_only":
            print(f"{LOG} nothing detected at the split; finishing with MOSS only.")
            y = run_segment(moss_guider, y, empty_noise(y), sampler, stage2, seed + 1, {})
            img = vae.decode(y.to(inter))[..., :3]
            out = latent_image.copy(); out.pop("noise_mask", None); out["samples"] = y
            zeros = torch.zeros(1, img.shape[1], img.shape[2], device=inter)
            return (out, out, img, img, zeros, json.dumps({"detected": False, "detections": det_info}))
        print(f"{LOG} nothing detected at the split; Klein takes the whole frame.")
        found = [torch.ones(H, W, device=inter)]
        if mode == "crop_zoom":
            mode = "masked_joint"
    union = torch.stack(found).amax(0)
    comp_mask = prepare_composite_mask(union[None], mask_grow, mask_feather, temporal=0)[0]

    if mode == "masked_joint":
        return _masked_joint(y, kg, moss_guider, sampler, stage2, k_stage2, independent, seed, comp_mask,
                             klein_weight, sync_every, redetect_sigma, vae, sam3_model, sam3_clip, references,
                             sam3_threshold, mask_grow, mask_feather, latent_image, det_info, s_split, detail_mask)

    # ---------------- crop_zoom ----------------
    primary = found[0]
    boxes, valid = compute_crop_track(primary[None], W, H, padding=crop_padding, min_frac=min_crop_frac, smooth_sigma=0)
    box = boxes[0]
    zoom = W / float(box[2])
    print(f"{LOG} crop {float(box[2]):.0f}x{float(box[3]):.0f}px -> {W}x{H} ({zoom:.2f}x zoom)")
    if zoom < 1.4:
        print(f"{LOG} warning: the region already fills much of the frame; masked_joint may suit it better.")
    lh0, lw0 = y.shape[-2], y.shape[-1]
    lbox = (float(box[0]) * lw0 / W, float(box[1]) * lh0 / H, float(box[2]) * lw0 / W, float(box[3]) * lh0 / H)
    if crop_source == "latent_ewa":
        from .splat_resample import resample_clean
        crop_x0 = resample_clean(x0_split.to(inter, torch.float32), lbox, (lh0, lw0), "ewa")
    else:
        if img_split is None:
            img_split = vae.decode(x0_split.to(inter))[..., :3].to(inter)
        crop_img = crop_frames(img_split[:1], boxes, W, H)
        crop_x0 = vae.encode(crop_img[..., :3]).to(inter, torch.float32)
    if crop_noise_mode == "splat":
        from .splat_resample import noise_from_state, splat_crop_noise
        eps = noise_from_state(y.to(inter), x0_split.to(inter), sigma=s_split, model=moss_guider.model_patcher.model)
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7)
        crop_noise = splat_crop_noise(eps, lbox, (lh0, lw0), noise_share, gen).to(crop_x0.dtype)
        print(f"{LOG} crop noise: splat-resampled from the full frame (share {noise_share:.2f})")
    else:
        crop_noise = comfy.sample.prepare_noise(crop_x0, seed + 7)
    sync_mask = prepare_composite_mask(primary[None], mask_grow, mask_feather, temporal=0)[0]

    y_crop = None
    if independent:
        y = run_segment(moss_guider, y, empty_noise(y), sampler, stage2, seed + 1000, {})
        y_crop = run_segment(kg, crop_x0, crop_noise, sampler, k_stage2, seed + 1001, {})
    else:
        steps2 = stage2.numel() - 1
        chunk = steps2 if sync_every <= 0 else max(1, sync_every)
        pos, ci = 0, 0
        while pos < steps2:
            end = min(steps2, pos + chunk)
            seg = stage2[pos: end + 1]
            s_end = float(seg[-1])
            sf, sc = {}, {}
            y = run_segment(moss_guider, y, empty_noise(y), sampler, seg, seed + 1000 + 2 * ci, sf)
            if y_crop is None:
                y_crop = run_segment(kg, crop_x0, crop_noise, sampler, seg, seed + 1001, sc)
            else:
                y_crop = run_segment(kg, y_crop, empty_noise(y_crop), sampler, seg, seed + 1001 + 2 * ci, sc)
            pos, ci = end, ci + 1
            if sync_every > 0 and pos < steps2 and s_end > 0 and "x0" in sf and "x0" in sc and klein_weight > 0:
                d = latent_crop_delta(sf["x0"].float(), sc["x0"].float(), box, sync_mask)
                y = y + (klein_weight * d).to(y.dtype)
                print(f"{LOG} sync @ sigma {s_end:.4f}")

    full_img = vae.decode(y.to(inter))[..., :3].to(inter)
    crop_out = vae.decode(y_crop.to(inter))[..., :3].to(inter)
    cm = comp_mask[None] * float(min(1.0, max(0.0, klein_weight)))
    stats = color_match_stats(full_img, crop_out, boxes, cm, color_match) if color_match > 0 else None
    stitched = paste_frames(full_img, crop_out, boxes, cm, color_stats=stats)
    try:
        y_final = vae.encode(stitched[..., :3]).to(inter)
    except Exception:
        y_final = y
    out = latent_image.copy(); out.pop("noise_mask", None); out["samples"] = y_final
    dout = latent_image.copy(); dout.pop("noise_mask", None); dout["samples"] = y_crop
    info = {"detected": True, "mode": "crop_zoom", "split_sigma": s_split, "zoom": round(zoom, 3),
            "crop": [round(float(v), 2) for v in box], "detections": det_info,
            "references": [r["concept"] for r in references], "independent_klein_schedule": independent,
            "crop_noise": crop_noise_mode,
            "crop_source": crop_source}
    return (out, dout, stitched, crop_out, cm, json.dumps(info))


def _masked_joint(y, kg, moss_guider, sampler, stage2, k_stage2, independent, seed, comp_mask, klein_weight,
                  sync_every, redetect_sigma, vae, sam3_model, sam3_clip, references, sam3_threshold,
                  mask_grow, mask_feather, latent_image, det_info, s_split, detail_mask):
    from .h3_split_detail import prepare_composite_mask
    inter = comfy.model_management.intermediate_device()
    _, _, lh, lw = y.shape
    w = float(min(1.0, max(0.0, klein_weight)))
    m_lat = (pixel_mask_to_latent(comp_mask, lh, lw) * w).to(inter)
    redetected = None

    def blend(ym, yk, m):
        return (m.to(ym.dtype) * yk.to(ym.dtype) + (1 - m.to(ym.dtype)) * ym)

    if independent:
        y_m = run_segment(moss_guider, y, empty_noise(y), sampler, stage2, seed + 1000, {})
        y_k = run_segment(kg, y, empty_noise(y), sampler, k_stage2, seed + 1001, {})
        y = blend(y_m, y_k, m_lat)
    else:
        steps2 = stage2.numel() - 1
        chunk = steps2 if sync_every <= 0 else max(1, sync_every)
        pos, ci = 0, 0
        y_k = None
        while pos < steps2:
            end = min(steps2, pos + chunk)
            seg = stage2[pos: end + 1]
            s_end = float(seg[-1])
            sm, sk = {}, {}
            y_m = run_segment(moss_guider, y, empty_noise(y), sampler, seg, seed + 1000 + 2 * ci, sm)
            y_k = run_segment(kg, y, empty_noise(y), sampler, seg, seed + 1001 + 2 * ci, sk)
            y = blend(y_m, y_k, m_lat)
            pos, ci = end, ci + 1
            if (redetected is None and redetect_sigma > 0 and 0 < s_end <= redetect_sigma and pos < steps2
                    and detail_mask is None and references and "x0" in sm and "x0" in sk):
                x0 = blend(sm["x0"], sk["x0"], m_lat)
                _, masks, info = detect_all(vae, sam3_model, sam3_clip, x0, references, sam3_threshold)
                fnd = [m for m in masks if float(m.sum()) > 0]
                if fnd:
                    comp_mask = prepare_composite_mask(torch.stack(fnd).amax(0)[None], mask_grow, mask_feather, temporal=0)[0]
                    m_lat = (pixel_mask_to_latent(comp_mask, lh, lw) * w).to(inter)
                    redetected = {"sigma": s_end, "detections": info}
                    print(f"{LOG} re-detected @ sigma {s_end:.4f}")
                else:
                    redetected = {"sigma": s_end, "detections": info, "kept_previous_mask": True}

    img = vae.decode(y.to(inter))[..., :3].to(inter)
    kimg = vae.decode(y_k.to(inter))[..., :3].to(inter) if y_k is not None else img
    out = latent_image.copy(); out.pop("noise_mask", None); out["samples"] = y
    kout = latent_image.copy(); kout.pop("noise_mask", None); kout["samples"] = y_k if y_k is not None else y
    mask_out = F.interpolate(comp_mask[None, None] * w, size=(img.shape[1], img.shape[2]), mode="bilinear", align_corners=False)[:, 0]
    info = {"detected": True, "mode": "masked_joint", "split_sigma": s_split, "klein_weight": w,
            "detections": det_info, "redetect": redetected,
            "references": [r["concept"] for r in references], "independent_klein_schedule": independent}
    return (out, kout, img, kimg, mask_out.to(inter), json.dumps(info))
