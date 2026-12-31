# sol2_attn.py
#
# Sol-Attn2: block-sparse attention that picks its blocks by a cutoff and keeps regrouping the tokens while the video takes shape
# (arXiv 2612.45446, NVlabs/Sana branch sol-engine, Apache-2.0).
#
#   selection  groups of 128 queries score every block of 64 keys, mean query . mean key. Blocks above mean + beta * deviation of
#              the group's scores are read exactly, the others through their average (as in quasar.py)
#   regrouping tokens start in 4 x 4 x 4 tiles. Then, per layer and head, every token moves to the block whose centre is nearest,
#              measured on key + 0.25 query; a price on full blocks keeps them even (their K64_bar step, flat version)
#   beta       follows the wanted sparsity: after each call  beta += 0.85 log(measured share / wanted share), per layer
#   4-bit      NVIDIA's own kernel does all of the above and computes in 4-bit (NVFP4) on Blackwell cards: B300, RTX PRO 6000, RTX 5090.
#              It is used when their package is installed; it isn't included here. The paper's speed figures are for it.
#              With sparsity 0 it computes full attention in 4-bit.
#
# Without the kernel the same selection and regrouping run through the pack's `flex` and `reference` paths at the model's own precision.
# Their per-block key centring only serves the 4-bit rounding and has no effect there.
# Differences: prompt, reference and sound rows of MiniMax H3 stay exact and don't enter the statistics on our own paths; `flex`
# groups 64 queries instead of 128, because it needs equal blocks.

import math

import torch

from .astra_attn import attend_heads
from .quasar import _blockify, patch_model, quasar_flex
from .spade import SpadeState, _mean

ALPHA_Q, GAIN, PRICE = 0.25, 0.85, 0.35


def kernel():
    """(module, None) when NVIDIA's package can run on this machine, else (None, reason)."""
    if not torch.cuda.is_available():
        return None, "no CUDA device"
    cap = torch.cuda.get_device_capability()
    if cap not in ((10, 3), (12, 0)):
        return None, f"this card (compute capability {cap[0]}.{cap[1]}) has no 4-bit attention hardware; it needs 10.3 or 12.0"
    try:
        import sol_attn2
        return sol_attn2, None
    except Exception as e:
        return None, f"the sol_attn2 package is not installed ({e})"


def share_schedule(share, n, mode):
    """Wanted share of exact blocks for each of n sparse steps. front-loaded: 1.5 x on the first eight, same mean."""
    if mode != "front-loaded" or n <= 8:
        return [share] * n
    front = min(1.0, 1.5 * share)
    rest = (n * share - 8 * front) / (n - 8)
    return [front] * 8 + [rest] * (n - 8) if rest > 0 else [share] * n


def refresh_steps(mode, n):
    """Sparse steps on which tokens are regrouped."""
    if mode.startswith("every"):
        return set(range(n))
    if mode.startswith("released"):
        return {i for i in range(n) if i < 3 or i % 4 == 0}
    return set()


def regroup(k, q, perm, price, bk=64, chunk=1 << 27):
    """One balanced regrouping pass. k, q [H,N,d], perm [H,N] (block order now), price [H,nb]. Returns (perm, price)."""
    H, N, d = k.shape
    nb = N // bk
    if nb < 2:
        return perm, price
    x = k.float()
    if ALPHA_Q and q is not None:
        rms = lambda t: t.float().square().mean((1, 2)).sqrt()
        x = x + q.float() * (ALPHA_Q * rms(k) / rms(q).clamp_min(1e-6))[:, None, None]
    x = x.gather(1, perm[..., None].expand(-1, -1, d))
    c = x[:, :nb * bk].view(H, nb, bk, d).mean(2)
    half = 0.5 * c.square().sum(-1)
    step = max(1, chunk // (H * nb * 4))
    where = torch.cat([(torch.matmul(x[:, a:a + step], c.transpose(1, 2)) - (half + price)[:, None]).argmax(-1) for a in range(0, N, step)], 1)
    count = torch.zeros(H, nb, device=k.device).scatter_add_(1, where, torch.ones_like(where, dtype=torch.float32))
    dev = (half.mean(-1).clamp_min(1.0) * 0.6).sqrt()
    price = price + dev[:, None] * (PRICE / bk) * (count - bk)
    price = price - price.mean(-1, keepdim=True)
    return perm.gather(1, where.argsort(dim=1, stable=True)), price


class Sol2State(SpadeState):
    label = "[ZLD][Sol-Attn2]"
    node = "SolAttn2"

    def __init__(self, sparsity=0.8, reorder="released", schedule="front-loaded", backend="auto", beta=1.35, **kw):
        self.kernel, self.why = kernel() if backend in ("auto", "4-bit kernel") else (None, None)
        if backend == "4-bit kernel" and self.kernel is None:
            print(f"{self.label} 4-bit kernel not available: {self.why}. Using the pack's own paths.")
        inner = backend if backend in ("reference", "flex") else "auto"
        super().__init__(sparsity=sparsity, block=64, tiles=reorder != "off", backend=inner, **kw)
        self.bq = 128 if backend == "reference" else 64
        self.share, self.reorder, self.schedule, self.beta0 = max(0.0, 1.0 - float(sparsity)), reorder, schedule, float(beta)

    def new_run(self):
        super().new_run()
        self._beta, self._perm, self._step_no, self._to = {}, {}, {}, {}

    def summary(self):
        s = super().summary()
        s["settings"].update(reorder=self.reorder, schedule=self.schedule)
        if self._beta:
            s["beta_mean"] = sum(self._beta.values()) / len(self._beta)
        return s

    def dense_call(self, to, layer):
        self._to, self._layer = to, layer
        return super().dense_call(to, layer)

    def position(self, key):
        """(index of this sparse step, sparse steps in the run)."""
        step, _ = self.step_frac(self._to)
        if step is None:
            self._step_no[key] = self._step_no.get(key, -1) + 1
            return self._step_no[key], 50
        n = len(self._to["sample_sigmas"]) - 1
        live = [i for i in range(n) if not (i / n < self.dense_first - 1e-9 or i / n >= 1 - self.dense_last - 1e-9)]
        return (live.index(step) if step in live else 0), max(1, len(live))

    def select(self, q, k, scale, beta):
        N = q.shape[2]
        qb, _, _ = _blockify(q, self.bq)
        kb, kcnt, kvalid = _blockify(k, self.bk)
        kbar = _mean(kb, N)
        s = torch.matmul(_mean(qb, N), kbar.transpose(-1, -2)) * scale
        cut = s.mean(-1, keepdim=True) + beta * s.std(-1, keepdim=True, unbiased=False)
        count = (s > cut).sum(-1)
        K = max(1, int(count.max()))
        idx = s.topk(K, dim=-1).indices
        sel = torch.zeros_like(s, dtype=torch.bool).scatter_(3, idx, torch.arange(K, device=s.device) < count[..., None])
        return {"qb": qb, "kb": kb, "kcnt": kcnt, "kvalid": kvalid, "kbar": kbar, "idx": idx, "sel": sel, "nQ": qb.shape[2], "nK": kb.shape[2],
                "K": K, "N": N, "knum": count}

    def order(self, key, q, k, sparse_step, n):
        """Per-head token order [B,H,N], or None while the tiles are still in use."""
        if not refresh_steps(self.reorder, n):
            return None
        B, H, N, _ = q.shape
        held = self._perm.get(key)
        if held is None or held[0].shape != (B, H, N) or sparse_step in refresh_steps(self.reorder, n) and held[2] != sparse_step:
            perm, price = (held[0].long(), held[1]) if held is not None and held[0].shape == (B, H, N) else (
                torch.arange(N, device=q.device).expand(B, H, N), torch.zeros(B, H, max(1, N // self.bk), device=q.device))
            got = [regroup(k[b], q[b], perm[b], price[b], self.bk) for b in range(B)]
            held = (torch.stack([g[0] for g in got]).to(torch.int32), torch.stack([g[1] for g in got]), sparse_step)
            self._perm[key] = held
        return held[0].long()

    def run_kernel(self, q, k, v, beta, ek, ev):
        """NVIDIA's kernel, one picture at a time. Returns (out, share of exact blocks)."""
        E = 0 if ek is None else ek.shape[2]
        pin = -E % 64                                            # these video keys share the last exact block with the prompt
        lay = lambda t: t.transpose(0, 1).unsqueeze(0).to(torch.bfloat16).contiguous()        # [H,N,d] -> [1,N,H,d]
        out, share = [], []
        for b in range(q.shape[0]):
            kk, vv = k[b], v[b]
            if E:
                kk, vv = (torch.cat([e[b], t[:, t.shape[1] - pin:], t[:, :t.shape[1] - pin]], 1) for e, t in ((ek, kk), (ev, vv)))
            if self.share >= 1:
                out.append(self.kernel.attention(lay(q[b]), lay(kk), lay(vv), 0.0, prefix=kk.shape[1]))
                share.append(1.0)
                continue
            o, state = self.kernel.attention(lay(q[b]), lay(kk), lay(vv), beta, prefix=E, return_state=True)
            share.append(self.kernel_share(state, kk.shape[1], (E + 63) // 64))
            out.append(o)
        return torch.cat(out).transpose(1, 2), sum(share) / len(share)

    @staticmethod
    def kernel_share(state, tk, sink):
        words = state.words                                      # one bit per key block, lowest first
        nb = (tk + 63) // 64
        bits = (words.view(torch.int32)[..., None] >> torch.arange(32, device=words.device, dtype=torch.int32)) & 1
        return float(bits.flatten(-2)[..., sink:nb].float().mean())

    def run(self, attend, q, k, v, scale, extra_k, extra_v, gen):
        branch = tuple(self._to.get("cond_or_uncond", ()) or ())
        key = (self._layer, branch, q.shape[2])
        at, n = self.position(key)
        want = share_schedule(self.share, n, self.schedule)[min(at, n - 1)]
        perm = self.order(key, q, k, at, n) if self.share < 1 else None
        take = lambda t: t if perm is None else t.gather(2, perm[..., None].expand(-1, -1, -1, t.shape[-1]))
        qo, ko, vo = take(q), take(k), take(v)
        beta = self._beta.get(self._layer, self.beta0)
        info, used, out = None, None, None
        if self.kernel is not None:
            if q.shape[-1] != 128 or abs(scale - 128 ** -0.5) > 1e-6:
                self.kernel, self.why = None, f"it needs heads of 128 channels, this model has {q.shape[-1]}"
            else:
                try:
                    out, share = self.run_kernel(qo, ko, vo, beta, extra_k, extra_v)
                    used = "4-bit kernel"
                except Exception as e:
                    self.kernel, self.why = None, repr(e)
            if self.kernel is None:
                print(f"{self.label} 4-bit kernel stopped: {self.why}. Using the pack's own paths from now on.")
        if out is None and self.share >= 1:
            kk, vv = (ko, vo) if extra_k is None else (torch.cat([ko, extra_k], 2), torch.cat([vo, extra_v], 2))
            out, share, used = torch.nn.functional.scaled_dot_product_attention(qo, kk, vv, scale=scale), 1.0, "dense"
        if out is None:
            info = self.fitted(self.select(qo, ko, scale, beta), qo, ko, vo, scale, extra_k, extra_v)
            share = float(info["sel"].float().mean())
            if self.backend != "reference" and self.flex_failed is None and (q.device.type == "cuda" or self.backend == "flex"):
                try:
                    out, used = quasar_flex(qo, ko, vo, self, scale, extra_k, extra_v, info), "flex"
                except Exception as e:
                    self.flex_failed = repr(e)
                    print(f"{self.label} flex backend failed, using reference from now on: {e}")
            if out is None:
                out, used = attend_heads(qo, ko, vo, self, scale, extra_k, extra_v, info), "reference"
        if self.share < 1:
            self._beta[self._layer] = max(-4.0, min(8.0, beta + GAIN * math.log(max(share, 1e-4) / max(want, 1e-4))))
        if perm is not None:
            out = torch.empty_like(out).scatter_(2, perm[..., None].expand_as(out), out)
        return out, used, {"K": share, "nK": 1}

    def check_call(self, q, k, v, out, scale, extra_k, extra_v, gen):
        rows = torch.randperm(q.shape[2], generator=gen)[:self.probe_rows].to(q.device)
        kk, vv = (k, v) if extra_k is None else (torch.cat([k, extra_k], 2), torch.cat([v, extra_v], 2))
        ref = torch.nn.functional.scaled_dot_product_attention(q[:, :, rows].float(), kk.float(), vv.float(), scale=scale)
        return {"rel_err": float((out[:, :, rows].float() - ref).norm() / ref.norm().clamp_min(1e-8)), "rel_err_norec": None, "kept_mass": None, "jensen": None}


def patch_sol2(model, **opts):
    m, st = patch_model(model, state=Sol2State(**opts))
    print(f"{st.label} " + ("NVIDIA's 4-bit kernel" if st.kernel is not None else f"without the 4-bit kernel ({st.why})" if st.why else f"{st.backend} path"))
    return m, st
