#!/usr/bin/env python3
"""
Core code for a toy check of "Diffusion Transformers Are Provably Optimal In-Context Generators"
(Fu, Wakayama, Kawata, Nitanda, Lee & Suzuki, arXiv:2610.05333).

The paper's claim: a Diffusion Transformer (DiT) pretrained on many tasks does not output a single
"best guess" for the query; it generates samples from the POSTERIOR PREDICTIVE distribution
        P(z* | H_n) = ∫ P(z* | H_n, θ) Π(dθ | H_n),
which stays broad (even multimodal) while the prompt is ambiguous and contracts as demonstrations
accumulate. Attention computes the posterior weights over tasks, diffusion turns the resulting
mixture into samples (Section 3.1, Fig. 2).

Two task families (input-output prompts, d_x = d_z = 1). In both, every hypothesis is conjugate
Gaussian, so the exact posterior predictive is a Gaussian mixture with one component per hypothesis
and can be compared with the DiT's samples.

  --task sign    (1-D version of the paper's Appendix J.1 experiment)
        G ~ Uniform{+1, -1},  a ~ N(a0, sd_a^2),  b | G ~ N(G * b0, sd_b^2),  z = a + b x + eps
        Context inputs are drawn near the intercept (|x| <= ctx_range), so a few examples barely reveal
        the sign of b; a query far away (x* ≈ 1) has a bimodal predictive, one mode per sign.

  --task family  (the task of tf_as_bayes, Wakayama & Suzuki, d = 1)
        family I ~ Categorical(alphas) over ("linear", "tanh"),   w | I ~ N(mu_I, tau^2)
        z = w * phi_I(x) + eps,   phi_linear(x) = x,  phi_tanh(x) = tanh(x),   x ~ N(0, 1)
        With mus = (3, -3) the sign of one example reveals the family; with mus = (3, 3) the families
        differ only in shape (straight vs saturating) and identification is gradual.

Diffusion (Section 2.3-2.4 of the paper):
    forward OU process  Z_t = e^{-t} Z_0 + sqrt(1 - e^{-2t}) xi,   t in [t0, T]
    the network predicts the scaled score  ~s = sigma_t * score = -E[xi | Z_t, H_n]   (eps-prediction)
    training time density ∝ 1 / sigma_t^2 (variance-balanced DSM). Writing lambda = log(alpha_t^2 / sigma_t^2),
    this density is exactly Uniform(lambda_min, lambda_max), so we sample log-SNR uniformly.
    sampler: the paper's exponential-Euler reverse step on a grid uniform in the same clock.
    Outputs are divided by a fixed z_scale before diffusion (the family task has |z| up to ~15).

Usage:
    python dit_icl.py train                          # sign task: train, save checkpoints/dit_<cfg>.pt, evaluate
    python dit_icl.py train --task family            # tf_as_bayes task with mus = (3, -3)
    python dit_icl.py train --task family --mus 3,3  # same-sign priors
    python dit_icl.py eval [--task ...] [--ckpt PATH]
"""

import argparse
import math
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import ndtr

T_END = 5.0                                                    # T of the paper (t0 is task dependent)

# =============================================================================
# 1. Tasks (Definition 2.1, input-output prompts) and their exact posterior predictive
# =============================================================================


def _gauss_loglik(r, C):
    """log N(r; 0, C) for a k-vector r (k may be 0)."""
    k = len(r)
    if k == 0:
        return 0.0
    L = np.linalg.cholesky(C)
    u = np.linalg.solve(L, r)
    return -0.5 * u @ u - np.log(np.diag(L)).sum() - 0.5 * k * np.log(2 * np.pi)


class Instance:
    """One task drawn from the prior, and the demonstrations sampled from it so far (used by the demo)."""

    def __init__(self, cfg, rng, hyp, f, desc):
        self.cfg, self.rng, self.hyp, self.f, self.desc = cfg, rng, hyp, f, desc
        self.xs, self.zs = [], []

    def add(self, x=None):
        x = self.cfg.context_x(self.rng) if x is None else float(x)
        self.xs.append(float(x))
        self.zs.append(float(self.f(x) + self.cfg.sigma * self.rng.standard_normal()))


@dataclass
class TaskConfig:
    """--task sign: z = a + b x + eps with a latent slope sign G (Appendix J.1, 1-D)."""
    a0: float = 0.0            # prior mean of the intercept a
    sd_a: float = 0.2          # prior sd of a
    b0: float = 1.5            # |prior mean| of the slope b; the sign is the latent G
    sd_b: float = 0.3          # prior sd of b around G * b0
    sigma: float = 0.25        # observation noise
    p_plus: float = 0.5        # Pr(G = +1)
    ctx_range: float = 0.2     # "ambiguous" context inputs: x ~ U[-ctx_range, ctx_range]
    x_range: float = 1.0       # queries (and "informative" contexts): x ~ U[-x_range, x_range]
    z_scale: float = 1.0       # diffusion runs on z / z_scale
    t0: float = 1e-3           # early-stopping time of the reverse diffusion

    kind = "sign"
    default_p = 32
    default_probe = 1.0
    eval_ks = (0, 1, 2, 4, 8, 16, 32)

    @property
    def signs(self):
        return (+1, -1)

    @property
    def hyp_names(self):
        return ("+1", "-1")

    @property
    def hyp_labels(self):
        return ("G=+1", "G=-1")

    @property
    def hyp_colors(self):
        return ("#e41a1c", "#1f78b4")

    @property
    def priors(self):
        return (self.p_plus, 1 - self.p_plus)

    def ckpt_name(self):
        return f"checkpoints/dit_b{self.b0:g}_ctx{self.ctx_range:g}_sigma{self.sigma:g}.pt"

    def sample_episodes(self, B, k, Q, gen, mode="train"):
        """B episodes, each with k context pairs and Q held-out queries (all from the same task).
        mode="train": half of the episodes have ambiguous contexts (|x| <= ctx_range), the rest cover the
        full range (so the model also learns to use informative demonstrations, e.g. clicks in the demo).
        mode="default": ambiguous contexts only (what Enter adds in the demo)."""
        narrow_frac = 0.5 if mode == "train" else 1.0
        g = torch.where(torch.rand(B, 1, generator=gen) < self.p_plus, 1.0, -1.0)
        a = self.a0 + self.sd_a * torch.randn(B, 1, generator=gen)
        b = g * self.b0 + self.sd_b * torch.randn(B, 1, generator=gen)
        half = torch.where(torch.rand(B, 1, generator=gen) < narrow_frac, self.ctx_range, self.x_range)
        cx = (2 * torch.rand(B, k, generator=gen) - 1) * half
        cz = a + b * cx + self.sigma * torch.randn(B, k, generator=gen)
        qx = (2 * torch.rand(B, Q, generator=gen) - 1) * self.x_range
        qz = a + b * qx + self.sigma * torch.randn(B, Q, generator=gen)
        return dict(cx=cx, cz=cz, qx=qx, qz=qz, hyp=((1 - g[:, 0]) / 2).long(), a=a[:, 0], b=b[:, 0])

    def episode_mean(self, ep, i, x):
        return float(ep["a"][i] + ep["b"][i] * x)

    def bayes_predictive(self, cx, cz, qx):
        """Exact posterior predictive for one prompt (Eq. (169)-(172)).
            cx, cz : (k,) context,   qx : (Q,) query inputs
        Returns dict with post (H,) = Pr(hypothesis | C_n) and mean, sd (H,Q), so that
            p(z* | C_n, x*) = sum_h post[h] N(z*; mean[h], sd[h]^2).
        (The input distribution does not depend on the task, so the query x* carries no information.)"""
        cx, cz, qx = (np.asarray(v, dtype=np.float64).reshape(-1) for v in (cx, cz, qx))
        k = len(cx)
        Phi = np.stack([np.ones(k), cx], 1)
        Phq = np.stack([np.ones(len(qx)), qx], 1)
        S0 = np.diag([self.sd_a ** 2, self.sd_b ** 2])
        S0i = np.linalg.inv(S0)
        s2 = self.sigma ** 2
        logp, means, sds = [], [], []
        for g, prior in zip(self.signs, self.priors):
            m0 = np.array([self.a0, g * self.b0])
            logp.append(np.log(prior) + _gauss_loglik(cz - Phi @ m0, s2 * np.eye(k) + Phi @ S0 @ Phi.T))
            Sn = np.linalg.inv(S0i + Phi.T @ Phi / s2)
            mn = Sn @ (S0i @ m0 + Phi.T @ cz / s2)
            means.append(Phq @ mn)
            sds.append(np.sqrt(s2 + np.einsum("qi,ij,qj->q", Phq, Sn, Phq)))
        return _normalize(logp, means, sds)

    # --- demo helpers ---
    def new_instance(self, rng, hyp=None):
        hyp = (0 if rng.random() < self.p_plus else 1) if hyp is None else hyp
        a = self.a0 + self.sd_a * rng.standard_normal()
        b = self.signs[hyp] * self.b0 + self.sd_b * rng.standard_normal()
        return Instance(self, rng, hyp, lambda x: a + b * np.asarray(x, dtype=np.float64),
                        f"G={self.signs[hyp]:+d}, a={a:+.2f}, b={b:+.2f}")

    def context_x(self, rng):
        return rng.uniform(-self.ctx_range, self.ctx_range)

    def z_limit(self, inst, grid):
        return self.b0 * self.x_range + 3.2 * np.sqrt(self.sd_a ** 2 + self.sd_b ** 2 + self.sigma ** 2)

    def shade(self):
        return [(-self.ctx_range, self.ctx_range)], f"shaded: |x| ≤ {self.ctx_range:g}, where Enter draws demonstrations"

    def enter_help(self):
        return f"|x| ≤ {self.ctx_range:g}"


FEATURES = {"linear": (lambda x: x, lambda x: x),
            "tanh": (np.tanh, torch.tanh),
            "oddquad": (lambda x: x * np.abs(x), lambda x: x * x.abs())}   # (numpy, torch)


@dataclass
class FamilyConfig:
    """--task family: the task mixture of tf_as_bayes (Wakayama & Suzuki) with d = 1."""
    families: tuple = ("linear", "tanh")
    mus: tuple = (3.0, -3.0)      # prior mean of w per family
    alphas: tuple = (0.5, 0.5)    # mixture weights
    tau: float = 1.0              # prior sd of w
    sigma: float = 0.1            # observation noise
    wide_frac: float = 0.5        # training only: fraction of episodes whose inputs are U[-x_range, x_range]
    x_range: float = 3.0          # plotted query range (and the uniform-input range above)
    z_scale: float = 4.0          # diffusion runs on z / z_scale
    t0: float = 1e-5              # small, so that the reverse process resolves sigma / z_scale = 0.025

    kind = "family"
    default_p = 20
    default_probe = 2.0
    eval_ks = (0, 1, 2, 3, 5, 10, 20)

    @property
    def hyp_names(self):
        return tuple(self.families)

    @property
    def hyp_labels(self):
        return tuple(self.families)

    @property
    def hyp_colors(self):
        pal = {"linear": "#e41a1c", "tanh": "#ff7f00", "oddquad": "#1f78b4"}
        return tuple(pal.get(f, "gray") for f in self.families)

    @property
    def priors(self):
        a = np.asarray(self.alphas, dtype=np.float64)
        return tuple(a / a.sum())

    def ckpt_name(self):
        mus = "_".join(f"{m:g}" for m in self.mus)
        return f"checkpoints/dit_family_{'_'.join(self.families)}_mu{mus}_sigma{self.sigma:g}.pt"

    def sample_episodes(self, B, k, Q, gen, mode="train"):
        """As in tf_as_bayes: family I ~ Categorical(alphas), w ~ N(mu_I, tau^2), x ~ N(0, 1).
        mode="train": for a fraction wide_frac of the episodes the context inputs are U[-x_range, x_range]
        instead, and every query is U[-x_range, x_range] with probability 1/2 (otherwise N(0, 1)), so that
        the whole plotted range and clicked demonstrations are covered. This changes only which prompts
        are seen in pretraining, not the posterior predictive that is learned.
        mode="default": x ~ N(0, 1) for the contexts (what Enter adds in the demo)."""
        H = len(self.families)
        fam = torch.multinomial(torch.tensor(self.priors, dtype=torch.float32), B, replacement=True, generator=gen)
        w = torch.tensor(self.mus, dtype=torch.float32)[fam] + self.tau * torch.randn(B, generator=gen)
        R = self.x_range
        wide = torch.rand(B, 1, generator=gen) < (self.wide_frac if mode == "train" else 0.0)
        cx = torch.where(wide, (2 * torch.rand(B, k, generator=gen) - 1) * R, torch.randn(B, k, generator=gen))
        quni = torch.rand(B, Q, generator=gen) < 0.5
        qx = torch.where(quni, (2 * torch.rand(B, Q, generator=gen) - 1) * R, torch.randn(B, Q, generator=gen))

        def feat(x):
            return torch.stack([FEATURES[f][1](x) for f in self.families])[fam, torch.arange(B)]

        cz = w[:, None] * feat(cx) + self.sigma * torch.randn(B, k, generator=gen)
        qz = w[:, None] * feat(qx) + self.sigma * torch.randn(B, Q, generator=gen)
        assert H == len(self.mus) == len(self.alphas)
        return dict(cx=cx, cz=cz, qx=qx, qz=qz, hyp=fam, w=w)

    def episode_mean(self, ep, i, x):
        return float(ep["w"][i]) * float(FEATURES[self.families[int(ep["hyp"][i])]][0](x))

    def bayes_predictive(self, cx, cz, qx):
        """Exact posterior predictive: per family a scalar conjugate update of w,
            A = 1/tau^2 + sum phi_i^2 / sigma^2,  m = (mu/tau^2 + sum phi_i z_i / sigma^2) / A,
            z* | family, D ~ N(m phi(x*), sigma^2 + phi(x*)^2 / A),
        and Pr(family | D) ∝ alpha * N(z; mu phi, sigma^2 I + tau^2 phi phi^T)."""
        cx, cz, qx = (np.asarray(v, dtype=np.float64).reshape(-1) for v in (cx, cz, qx))
        k, s2, t2 = len(cx), self.sigma ** 2, self.tau ** 2
        logp, means, sds = [], [], []
        for name, mu, prior in zip(self.families, self.mus, self.priors):
            phi = FEATURES[name][0]
            ph, phq = phi(cx), phi(qx)
            logp.append(np.log(prior) + _gauss_loglik(cz - mu * ph, s2 * np.eye(k) + t2 * np.outer(ph, ph)))
            A = 1 / t2 + ph @ ph / s2
            m = (mu / t2 + ph @ cz / s2) / A
            means.append(m * phq)
            sds.append(np.sqrt(s2 + phq ** 2 / A))
        return _normalize(logp, means, sds)

    # --- demo helpers ---
    def new_instance(self, rng, hyp=None):
        hyp = int(rng.choice(len(self.families), p=np.asarray(self.priors))) if hyp is None else hyp
        name = self.families[hyp]
        w = self.mus[hyp] + self.tau * rng.standard_normal()
        phi = FEATURES[name][0]
        return Instance(self, rng, hyp, lambda x: w * phi(np.asarray(x, dtype=np.float64)), f"{name}, w={w:+.2f}")

    def context_x(self, rng):
        return rng.standard_normal()

    def z_limit(self, inst, grid):
        return max(4.0, 1.6 * np.abs(inst.f(grid)).max() + 1.0)   # fixed per task (as in tf_as_bayes)

    def shade(self):
        R = self.x_range
        return [(-R, -2.0), (2.0, R)], "shaded: |x| > 2, rarely seen as a demonstration since x ~ N(0,1)"

    def enter_help(self):
        return "x ~ N(0,1)"


def _normalize(logp, means, sds):
    logp = np.array(logp)
    post = np.exp(logp - logp.max())
    return dict(post=post / post.sum(), mean=np.array(means), sd=np.array(sds))


TASKS = {"sign": TaskConfig, "family": FamilyConfig}


def ckpt_name(cfg):
    return cfg.ckpt_name()


def bayes_predictive(cfg, cx, cz, qx):
    return cfg.bayes_predictive(cx, cz, qx)


def mixture_pdf(post, mean, sd, z):
    """Density of sum_h post[h] N(mean[h], sd[h]^2) on z.
    post (H,);  mean, sd (H,) -> returns (Z,);   mean, sd (H,Q) -> returns (Z,Q)."""
    mean, sd, z = np.asarray(mean), np.asarray(sd), np.asarray(z)
    zz = z.reshape(z.shape + (1,) * mean.ndim)
    dens = np.exp(-0.5 * ((zz - mean) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd)
    w = np.asarray(post).reshape((-1,) + (1,) * (mean.ndim - 1))
    return (w * dens).sum(axis=1)


def mixture_cdf(post, mean, sd, z):
    """CDF of a 1-D Gaussian mixture (post, mean, sd are 1-D arrays of the same length)."""
    z = np.asarray(z)[:, None]
    return (np.asarray(post) * ndtr((z - mean) / sd)).sum(-1)


def w1_samples_vs_mixture(samples, post, mean, sd, zgrid):
    """1-Wasserstein distance between an empirical distribution and a Gaussian mixture (on a fine grid)."""
    s = np.sort(np.asarray(samples))
    F_emp = np.searchsorted(s, zgrid, side="right") / len(s)
    return np.trapezoid(np.abs(F_emp - mixture_cdf(post, mean, sd, zgrid)), zgrid)


def w1_mixture_vs_mixture(p1, m1, s1, p2, m2, s2, zgrid):
    return np.trapezoid(np.abs(mixture_cdf(p1, m1, s1, zgrid) - mixture_cdf(p2, m2, s2, zgrid)), zgrid)


def w1_grid(cfg, scale=1.0):
    L = 6 * cfg.z_scale * scale
    return np.linspace(-L, L, 6001)


# =============================================================================
# 2. Diffusion: OU process, log-SNR clock, exponential-Euler sampler (Section 2.4)
# =============================================================================


def lam_bounds(cfg):
    """log-SNR at t = T (min) and t = t0 (max)."""
    return -math.log(math.expm1(2 * T_END)), -math.log(math.expm1(2 * cfg.t0))


def t_of_lam(lam):
    """OU time t for log-SNR lambda = log(e^{-2t} / (1 - e^{-2t}))."""
    return 0.5 * torch.log1p(torch.exp(-lam))


def alpha_sigma(lam):
    t = t_of_lam(lam)
    return torch.exp(-t), torch.sqrt(-torch.expm1(-2 * t))


@torch.no_grad()
def sample(model, cfg, cx, cz, qx, steps=100, gen=None, random_shift=True):
    """Generate one z* per query with the paper's exponential-Euler reverse sampler.
        cx, cz : (B,k) context,  qx : (B,Q) query inputs   ->  (B,Q) samples
    Grid: uniform in the inverse-variance clock u(t) = ∫ sigma^-2 dt, i.e. uniform in log-SNR,
    optionally with a random shift of the whole grid (as in the paper's randomized sampler).
        Z_{v_{j-1}} = e^D Z + 2 (e^D - 1) s(Z, v_j) + sqrt(e^{2D} - 1) xi,   D = v_j - v_{j-1},
    with s = ~s / sigma_t = -eps_hat / sigma_t."""
    dev = next(model.parameters()).device
    zs = cfg.z_scale
    cx, cz, qx = cx.to(dev), (cz / zs).to(dev), qx.to(dev)
    B, Q = qx.shape
    lmin, lmax = lam_bounds(cfg)
    lam = torch.linspace(lmin, lmax, steps + 1, dtype=torch.float64)   # lam[0]: t = T,  lam[-1]: t = t0
    if random_shift:
        h = (lmax - lmin) / steps
        shift = h * torch.rand(1, generator=gen, dtype=torch.float64)
        lam = torch.cat([lam[:1], (lam[1:-1] + shift), lam[-1:]])
    ts = t_of_lam(lam)
    ctx = model.encode_context(cx, cz)
    z = torch.randn(B, Q, generator=gen).to(dev)
    for j in range(steps):
        D = ts[j].item() - ts[j + 1].item()
        lam_j = torch.full((B, Q), lam[j].item(), device=dev)
        _, sig = alpha_sigma(lam_j)
        score = -model.denoise(ctx, qx, z, lam_j) / sig
        noise = torch.randn(B, Q, generator=gen).to(dev)
        z = math.exp(D) * z + 2 * math.expm1(D) * score + math.sqrt(math.expm1(2 * D)) * noise
    return z.cpu() * zs


# =============================================================================
# 3. Prompt-conditioned Diffusion Transformer
# =============================================================================


class MLP(nn.Module):
    def __init__(self, i, h, o):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """One DiT block with two token streams.
    context tokens  : self-attention among the demonstrations (+ a learned null token), no time input;
    query tokens    : (x*, z_t) tokens, AdaLN-Zero modulated by the diffusion time, attend to the
                      context tokens and to themselves (but not to other queries, so each query is an
                      independent prompt  [c_1, ..., c_k, (x*, z_t, t)] ).
    No positional embeddings: the model is permutation invariant in the demonstrations."""

    def __init__(self, w, heads):
        super().__init__()
        self.h = heads
        self.ln_c1, self.ln_c2 = nn.LayerNorm(w), nn.LayerNorm(w)
        self.qkv_c, self.proj_c, self.mlp_c = nn.Linear(w, 3 * w), nn.Linear(w, w), MLP(w, 4 * w, w)
        self.ln_q1 = nn.LayerNorm(w, elementwise_affine=False)
        self.ln_q2 = nn.LayerNorm(w, elementwise_affine=False)
        self.qkv_q, self.proj_q, self.mlp_q = nn.Linear(w, 3 * w), nn.Linear(w, w), MLP(w, 4 * w, w)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(w, 6 * w))
        nn.init.zeros_(self.ada[1].weight); nn.init.zeros_(self.ada[1].bias)

    def context(self, hc):
        """Context stream update; also returns this layer's context keys/values for the queries."""
        B, n, w = hc.shape
        q, k, v = self.qkv_c(self.ln_c1(hc)).view(B, n, 3, self.h, w // self.h).unbind(2)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        hc2 = hc + self.proj_c(o.transpose(1, 2).reshape(B, n, w))
        hc2 = hc2 + self.mlp_c(self.ln_c2(hc2))
        return hc2, (k, v)

    def query(self, hq, kv_ctx, temb):
        B, Q, w = hq.shape
        H, dh = self.h, w // self.h
        kc, vc = kv_ctx                                                       # (B,n,H,dh)
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(temb).chunk(6, -1)
        u = self.ln_q1(hq) * (1 + sc1) + sh1
        q, k, v = self.qkv_q(u).view(B, Q, 3, H, dh).unbind(2)                # (B,Q,H,dh)
        s_ctx = torch.einsum("bqhd,bkhd->bhqk", q, kc) / math.sqrt(dh)        # (B,H,Q,n)
        s_self = (q * k).sum(-1).transpose(1, 2)[..., None] / math.sqrt(dh)   # (B,H,Q,1)
        att = torch.softmax(torch.cat([s_ctx, s_self], -1), -1)
        o = torch.einsum("bhqk,bkhd->bqhd", att[..., :-1], vc) + att[..., -1:].permute(0, 2, 1, 3) * v
        hq = hq + g1 * self.proj_q(o.reshape(B, Q, w))
        hq = hq + g2 * self.mlp_q(self.ln_q2(hq) * (1 + sc2) + sh2)
        return hq


class DiTICL(nn.Module):
    """eps_hat(z_t, t | x*, C_k) = -sigma_t * score  (the paper's scaled score ~s, up to sign)."""

    def __init__(self, width=64, depth=4, heads=4, n_freq=16):
        super().__init__()
        self.ctx_in = MLP(2, width, width)
        self.qry_in = MLP(2, width, width)
        self.null = nn.Parameter(torch.zeros(1, 1, width))                   # always-present context token (k = 0 works)
        self.register_buffer("freqs", torch.exp(torch.linspace(math.log(0.05), math.log(5.0), n_freq)))
        self.t_in = MLP(2 * n_freq, width, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.ln_out = nn.LayerNorm(width, elementwise_affine=False)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.out = nn.Linear(width, 1)
        for m in (self.ada_out[1], self.out):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def encode_context(self, cx, cz):
        """Run the context stream once; returns the per-layer keys/values (reused at every diffusion step)."""
        B = cx.shape[0]
        hc = torch.cat([self.null.expand(B, 1, -1), self.ctx_in(torch.stack([cx, cz], -1))], 1)
        kvs = []
        for blk in self.blocks:
            hc, kv = blk.context(hc)
            kvs.append(kv)
        return kvs

    def denoise(self, kvs, qx, zt, lam):
        """kvs: context keys/values from encode_context;  qx: query inputs x*;  zt: noisy (scaled) outputs Z_t;
        lam: diffusion time as log-SNR.  qx, zt, lam have shape (B,Q); returns eps_hat (B,Q)."""
        a = lam[..., None] * self.freqs
        temb = self.t_in(torch.cat([a.sin(), a.cos()], -1))
        hq = self.qry_in(torch.stack([qx, zt], -1)) + temb
        for blk, kv in zip(self.blocks, kvs):
            hq = blk.query(hq, kv, temb)
        sh, sc = self.ada_out(temb).chunk(2, -1)
        return self.out(self.ln_out(hq) * (1 + sc) + sh).squeeze(-1)

    def forward(self, cx, cz, qx, zt, lam):
        return self.denoise(self.encode_context(cx, cz), qx, zt, lam)


# =============================================================================
# 4. Pretraining with the variance-balanced DSM loss (Eq. (7))
# =============================================================================


def train(model, cfg, p, steps, batch, n_query, lr, device, seed=0, log_every=0):
    """Fresh episodes at every step (N grows with steps; no task labels are ever given to the model).
    Every step uses one context length k ~ U{0..p} for the whole batch (as in the paper's App. J.1),
    and n_query independent held-out queries per episode, each with its own diffusion time and noise."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    lmin, lmax = lam_bounds(cfg)
    zs = cfg.z_scale
    model.train()
    t_start, acc, cnt = time.time(), 0.0, 0
    for step in range(1, steps + 1):
        k = int(torch.randint(0, p + 1, (1,), generator=gen))
        ep = cfg.sample_episodes(batch, k, n_query, gen, mode="train")
        lam = lmin + (lmax - lmin) * torch.rand(batch, n_query, generator=gen)   # = density ∝ 1/sigma_t^2
        al, sg = alpha_sigma(lam)
        xi = torch.randn(batch, n_query, generator=gen)
        zt = al * ep["qz"] / zs + sg * xi
        cx, cz, qx, zt, lam, xi = (v.to(device) for v in (ep["cx"], ep["cz"] / zs, ep["qx"], zt, lam, xi))
        loss = ((model(cx, cz, qx, zt, lam) - xi) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if log_every:
            acc, cnt = acc + loss.detach(), cnt + 1
            if step % log_every == 0 or step == steps:
                print(f"  step {step:6d}/{steps}  bDSM loss {(acc / cnt).item():.4f}  ({time.time() - t_start:6.1f}s)",
                      flush=True)
                acc, cnt = 0.0, 0
    return model.eval()


def pick_device(name="auto"):
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def save_ckpt(path, model, cfg, p, steps, arch):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(dict(state_dict=model.cpu().state_dict(), kind=cfg.kind, task=asdict(cfg), p=p, steps=steps,
                    arch=arch), path)


def load_ckpt(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = DiTICL(**ck["arch"])
    model.load_state_dict(ck["state_dict"])
    task = dict(ck["task"])
    for key in ("families", "mus", "alphas"):
        if key in task:
            task[key] = tuple(task[key])
    return model.eval(), TASKS[ck.get("kind", "sign")](**task), ck["p"], ck


# =============================================================================
# 5. Evaluation against the exact posterior predictive (App. J.1 metrics)
# =============================================================================


@torch.no_grad()
def evaluate(model, cfg, ks=None, n_tasks=64, n_samples=512, probe=None, steps=100, seed=123):
    """For nested contexts of each length k (drawn as Enter does in the demo) and a fixed query x* = probe:
        mode err  : |generated - exact| probability of the upper mode (paper's right-probability error;
                    the boundary is the midpoint between the two hypotheses' predictive means)
        W1 gen    : W1(DiT samples, exact posterior predictive)      -> pretraining + sampling error
        W1 prompt : W1(exact posterior predictive, true task law)    -> finite-prompt task uncertainty
        W1 total  : W1(DiT samples, true task law)                   (cf. decomposition (3))"""
    ks = cfg.eval_ks if ks is None else ks
    probe = cfg.default_probe if probe is None else probe
    gen = torch.Generator().manual_seed(seed)
    ep = cfg.sample_episodes(n_tasks, max(ks), 1, gen, mode="default")
    zgrid = w1_grid(cfg)
    qx = torch.full((n_tasks, n_samples), float(probe))
    rows = []
    for k in ks:
        cx, cz = ep["cx"][:, :k], ep["cz"][:, :k]
        s = sample(model, cfg, cx, cz, qx, steps=steps, gen=gen).numpy()
        me, wg, wp, wt = [], [], [], []
        for b in range(n_tasks):
            bz = cfg.bayes_predictive(cx[b].numpy(), cz[b].numpy(), [probe])
            post, mean, sd = bz["post"], bz["mean"][:, 0], bz["sd"][:, 0]
            zb = mean.mean()
            exact_up = float((post * (1 - ndtr((zb - mean) / sd))).sum())
            me.append(abs((s[b] > zb).mean() - exact_up))
            true_m = cfg.episode_mean(ep, b, probe)
            wg.append(w1_samples_vs_mixture(s[b], post, mean, sd, zgrid))
            wp.append(w1_mixture_vs_mixture(post, mean, sd, [1.0], [true_m], [cfg.sigma], zgrid))
            wt.append(w1_samples_vs_mixture(s[b], [1.0], [true_m], [cfg.sigma], zgrid))
        rows.append(dict(k=k, mode_err=np.mean(me), w1_gen=np.mean(wg), w1_prompt=np.mean(wp), w1_total=np.mean(wt)))
    return rows


def print_eval(rows):
    print(f"  {'k':>3}  {'mode err':>9}  {'W1 gen':>8}  {'W1 prompt':>9}  {'W1 total':>8}")
    for r in rows:
        print(f"  {r['k']:3d}  {r['mode_err']:9.4f}  {r['w1_gen']:8.4f}  {r['w1_prompt']:9.4f}  {r['w1_total']:8.4f}")


# =============================================================================
# 6. Command line
# =============================================================================


def add_task_args(ap):
    d, f = TaskConfig(), FamilyConfig()
    ap.add_argument("--task", choices=list(TASKS), default="sign",
                    help="sign: 1-D App. J.1 task (default);  family: the linear/tanh task of tf_as_bayes")
    ap.add_argument("--sigma", type=float, default=None,
                    help=f"observation noise (default: {d.sigma} for sign, {f.sigma} for family)")
    g = ap.add_argument_group("--task sign")
    g.add_argument("--b0", type=float, default=d.b0, help="|prior mean| of the slope; its sign is latent")
    g.add_argument("--sd-a", type=float, default=d.sd_a)
    g.add_argument("--sd-b", type=float, default=d.sd_b)
    g.add_argument("--ctx-range", type=float, default=d.ctx_range, help="ambiguous contexts: x ~ U[-r, r]")
    g = ap.add_argument_group("--task family")
    g.add_argument("--families", default=",".join(f.families), help="comma-separated: linear, tanh, oddquad")
    g.add_argument("--mus", default="3,-3",
                   help="prior means of w per family. 3,-3 (tf_as_bayes default: the sign identifies the family) "
                        "or 3,3 (the families differ only in shape)")
    g.add_argument("--tau", type=float, default=f.tau, help="prior sd of w")


def task_from_args(args):
    if args.task == "sign":
        return TaskConfig(b0=args.b0, sd_a=args.sd_a, sd_b=args.sd_b, ctx_range=args.ctx_range,
                          sigma=TaskConfig.sigma if args.sigma is None else args.sigma)
    fams = tuple(args.families.split(","))
    mus = tuple(float(v) for v in args.mus.split(","))
    assert len(mus) == len(fams), "--mus needs one value per family"
    return FamilyConfig(families=fams, mus=mus, alphas=tuple([1.0 / len(fams)] * len(fams)), tau=args.tau,
                        sigma=FamilyConfig.sigma if args.sigma is None else args.sigma)


def add_train_args(ap):
    ap.add_argument("--train-steps", type=int, default=20000)
    ap.add_argument("--p", type=int, default=None,
                    help="maximum context length in pretraining, k ~ U{0..p} (default: 32 sign, 20 family)")
    ap.add_argument("--batch", type=int, default=64, help="episodes per step")
    ap.add_argument("--n-query", type=int, default=32, help="held-out queries per episode")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--device", default="auto", help="training device (sampling runs on CPU)")


def train_from_args(args, cfg, path):
    arch = dict(width=args.width, depth=args.depth, heads=4)
    p = cfg.default_p if args.p is None else args.p
    device = pick_device(args.device)
    print(f"training DiT on task {cfg}: {arch}, p={p}, steps={args.train_steps}, device={device}  (-> {path})")
    torch.manual_seed(0)
    model = DiTICL(**arch).to(device)
    print(f"  {sum(v.numel() for v in model.parameters()):,} parameters")
    train(model, cfg, p, args.train_steps, args.batch, args.n_query, args.lr, device,
          log_every=max(1, args.train_steps // 40))
    save_ckpt(path, model, cfg, p, args.train_steps, arch)
    return model.cpu().eval(), cfg, p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--probe", type=float, default=None, help="query x* used for evaluation (default: per task)")
    ap.add_argument("--sample-steps", type=int, default=100, help="reverse diffusion steps M")
    add_task_args(ap)
    add_train_args(ap)
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    cfg = task_from_args(args)
    if args.cmd == "train":
        model, cfg, _ = train_from_args(args, cfg, args.ckpt or cfg.ckpt_name())
    else:
        model, cfg, _, _ = load_ckpt(args.ckpt or cfg.ckpt_name())
    probe = cfg.default_probe if args.probe is None else args.probe
    print(f"evaluation of task {cfg.kind} at x* = {probe} (M = {args.sample_steps}):")
    print_eval(evaluate(model, cfg, probe=probe, steps=args.sample_steps))


if __name__ == "__main__":
    main()
