# cfg_cache.py
#
# RA-CFGCache (arXiv 2609.36433): reuse the cond and uncond predictions across
# steps, refreshing both only when the estimated error of the *guided* output
# has built up past a threshold. The paper's point is that the two branches'
# caching errors partly cancel in the CFG combination
#     guided = (1 - s) u + s c
#     r_g^2  = (1-s)^2 r_u^2 + s^2 r_c^2 + 2 s (1-s) rho r_u r_c
# so a cache policy that looks at each branch alone refreshes too often (or,
# when rho is low, too rarely).
#
# Proxies used here (no model hooks, so it works on all six target models):
#   d_k   relative L1 change of the sampler input x since the previous call
#   r_c = a_c d_k,  r_u = a_u d_k  where a_c, a_u are learned online at each
#         refresh from the real relative change of each branch's velocity per
#         unit of accumulated input change (EMA)
#   rho   cosine between the two branches' velocity changes at the last refresh
# Reuse happens in velocity space (v = (x - x0) / sigma), which stays valid
# when x moves; x0 is rebuilt from the cached v at the current x and sigma.

import torch

import comfy.samplers

from .guidance_utils import apply_post_cfg

LOG = "[ZLD][RA-CFGCache]"


def _sig(timestep):
    return float(timestep.detach().float().flatten()[0]) if isinstance(timestep, torch.Tensor) else float(timestep)


def _rel_l1(a, b):
    return float((a.float() - b.float()).abs().mean() / b.float().abs().mean().clamp_min(1e-8))


class RACFGCacheGuider(comfy.samplers.CFGGuider):
    def __init__(self, model_patcher, threshold=0.3, warmup_steps=2, final_full_steps=1, max_skips=4, ema=0.5,
                 rho_init=0.5, log_tag=""):
        super().__init__(model_patcher)
        self.log_tag = str(log_tag or "")
        self.threshold = threshold
        self.warmup = warmup_steps
        self.final_full = final_full_steps
        self.max_skips = max_skips
        self.ema = ema
        self.rho_init = rho_init
        self._reset()

    def _reset(self):
        self.cache = None        # (v_c, v_u)
        self.prev_cache = None
        self.prev_x = None
        self.last_sigma = None
        self.acc_d = 0.0         # input change accumulated since last refresh
        self.R = 0.0
        self.a_c = None
        self.a_u = None
        self.rho = self.rho_init
        self.skips = 0
        self.calls = 0
        self.full = 0

    def _branches(self, x, timestep, model_options):
        pos, neg = self.conds.get("positive"), self.conds.get("negative")
        from .h3 import is_h3_model
        if neg is None or self.cfg == 1.0:
            c = comfy.samplers.calc_cond_batch(self.inner_model, [pos], x, timestep, model_options)[0]
            return c, c
        if is_h3_model(self.model_patcher):
            c = comfy.samplers.calc_cond_batch(self.inner_model, [pos], x, timestep, model_options)[0]
            u = comfy.samplers.calc_cond_batch(self.inner_model, [neg], x, timestep, model_options)[0]
            return c, u
        c, u = comfy.samplers.calc_cond_batch(self.inner_model, [pos, neg], x, timestep, model_options)
        return c, u

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        s = _sig(timestep)
        if self.last_sigma is not None and s > self.last_sigma + 1e-6:
            self._summary()
            self._reset()
        self.last_sigma = s
        sigmas = model_options.get("transformer_options", {}).get("sample_sigmas", None)
        n_total = (len(sigmas) - 1) if sigmas is not None else None
        sc = max(s, 1e-6)

        d = _rel_l1(x, self.prev_x) if self.prev_x is not None and self.prev_x.shape == x.shape else 0.0
        self.prev_x = x.detach()
        self.acc_d += d

        # error estimate for reusing the cache at this call
        refresh = self.cache is None or self.calls < self.warmup or self.skips >= self.max_skips
        if n_total is not None and sigmas is not None:
            remaining = int((sigmas > s + 1e-6).logical_not().sum()) - 1
            if remaining <= self.final_full:
                refresh = True
        if not refresh:
            cfg = float(self.cfg)
            a_c = self.a_c if self.a_c is not None else 1.0
            a_u = self.a_u if self.a_u is not None else 1.0
            r_c, r_u = a_c * d, a_u * d
            r_g2 = (1 - cfg) ** 2 * r_u ** 2 + cfg ** 2 * r_c ** 2 + 2 * cfg * (1 - cfg) * self.rho * r_u * r_c
            r_g = max(r_g2, 0.0) ** 0.5
            if self.R + r_g > self.threshold:
                refresh = True
            else:
                self.R += r_g

        self.calls += 1
        if refresh:
            c, u = self._branches(x, timestep, model_options)
            v_c = (x - c) / sc
            v_u = (x - u) / sc
            if self.cache is not None and self.acc_d > 1e-8:
                pv_c, pv_u = self.cache
                if pv_c.shape == v_c.shape:
                    e_c = _rel_l1(v_c, pv_c) / self.acc_d
                    e_u = _rel_l1(v_u, pv_u) / self.acc_d
                    self.a_c = e_c if self.a_c is None else self.ema * self.a_c + (1 - self.ema) * e_c
                    self.a_u = e_u if self.a_u is None else self.ema * self.a_u + (1 - self.ema) * e_u
                    dc, du = (v_c - pv_c).float().flatten(), (v_u - pv_u).float().flatten()
                    rho = float((dc * du).sum() / (dc.norm() * du.norm()).clamp_min(1e-8))
                    self.rho = self.ema * self.rho + (1 - self.ema) * rho
            self.cache = (v_c.detach(), v_u.detach())
            self.acc_d = 0.0
            self.R = 0.0
            self.skips = 0
            self.full += 1
        else:
            v_c, v_u = self.cache
            c = x - sc * v_c
            u = x - sc * v_u
            self.skips += 1
        if self.conds.get("negative") is None or self.cfg == 1.0:
            out = c
        else:
            out = u + (c - u) * self.cfg
        return apply_post_cfg(self.inner_model, out, c, u, self.conds.get("positive"), self.conds.get("negative"),
                              self.cfg, x, timestep, model_options)

    def _summary(self):
        if self.calls:
            msg = (f"{LOG} {self.full}/{self.calls} calls ran the model "
                   f"(saved {100.0 * (1 - self.full / self.calls):.0f}% of model calls), rho={self.rho:.2f}")
            print(msg)
            if self.log_tag:
                from .runlog import emit
                emit(self.log_tag, "RACFGCacheGuider", msg, compute_fraction=self.full / self.calls,
                     metrics={"calls": self.calls, "calls_full": self.full, "rho": self.rho,
                              "err_scale_cond": self.a_c, "err_scale_uncond": self.a_u},
                     settings={"threshold": self.threshold, "warmup_steps": self.warmup,
                               "final_full_steps": self.final_full, "max_skips": self.max_skips, "cfg": self.cfg})

    def inner_sample(self, *args, **kwargs):
        self._reset()
        try:
            return super().inner_sample(*args, **kwargs)
        finally:
            self._summary()
