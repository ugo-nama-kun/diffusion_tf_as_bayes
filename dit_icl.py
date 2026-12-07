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

Task family (a 1-D version of the paper's Appendix J.1 experiment; input-output prompts, d_x = d_z = 1):
    G ~ Uniform{+1, -1}                          (latent sign of the rule, shared within an episode)
    a ~ N(a0, sd_a^2),  b | G ~ N(G * b0, sd_b^2)
    z = a + b x + eps,  eps ~ N(0, sigma^2)
Context inputs x_i are drawn near the intercept (|x| <= ctx_range), so a few examples barely reveal
the sign of b; a query far away (x* ≈ 1) then has a bimodal posterior predictive with one mode per
sign. Both hypotheses are conjugate Gaussian, so the exact posterior predictive is a two-component
Gaussian mixture (Eq. (169)-(172) of the paper) and can be compared with the DiT's samples.

Diffusion (Section 2.3-2.4 of the paper):
    forward OU process  Z_t = e^{-t} Z_0 + sqrt(1 - e^{-2t}) xi,   t in [t0, T]
    the network predicts the scaled score  ~s = sigma_t * score = -E[xi | Z_t, H_n]   (eps-prediction)
    training time density ∝ 1 / sigma_t^2 (variance-balanced DSM). Writing lambda = log(alpha_t^2 / sigma_t^2),
    this density is exactly Uniform(lambda_min, lambda_max), so we sample log-SNR uniformly.
    sampler: the paper's exponential-Euler reverse step on a grid uniform in the same clock.

Usage:
    python dit_icl.py train                 # train and save checkpoints/dit_<cfg>.pt, then evaluate
    python dit_icl.py eval --ckpt PATH      # evaluate a checkpoint against the exact posterior predictive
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

# =============================================================================
# 1. Data-generating process (Definition 2.1, input-output prompts)
# =============================================================================


@dataclass
class TaskConfig:
    a0: float = 0.0            # prior mean of the intercept a
    sd_a: float = 0.2          # prior sd of a
    b0: float = 1.5            # |prior mean| of the slope b; the sign is the latent G
    sd_b: float = 0.3          # prior sd of b around G * b0
    sigma: float = 0.25        # observation noise
    p_plus: float = 0.5        # Pr(G = +1)
    ctx_range: float = 0.2     # "ambiguous" context inputs: x ~ U[-ctx_range, ctx_range]
    x_range: float = 1.0       # queries (and "informative" contexts): x ~ U[-x_range, x_range]

    @property
    def signs(self):
        return (+1, -1)


def ckpt_name(cfg: TaskConfig):
    return f"checkpoints/dit_b{cfg.b0:g}_ctx{cfg.ctx_range:g}_sigma{cfg.sigma:g}.pt"


def sample_episodes(cfg: TaskConfig, B, k, Q, gen, narrow_frac=0.5):
    """B episodes, each with k context pairs and Q held-out queries (all from the same task).
    For a fraction `narrow_frac` of episodes the context inputs are restricted to |x| <= ctx_range
    (ambiguous demonstrations), for the rest they cover the full range (so the model also learns to
    use informative demonstrations, e.g. those added by clicking in the demo).
    Returns float32 CPU tensors."""
    g = torch.where(torch.rand(B, 1, generator=gen) < cfg.p_plus, 1.0, -1.0)
    a = cfg.a0 + cfg.sd_a * torch.randn(B, 1, generator=gen)
    b = g * cfg.b0 + cfg.sd_b * torch.randn(B, 1, generator=gen)
    half = torch.where(torch.rand(B, 1, generator=gen) < narrow_frac, cfg.ctx_range, cfg.x_range)
    cx = (2 * torch.rand(B, k, generator=gen) - 1) * half
    cz = a + b * cx + cfg.sigma * torch.randn(B, k, generator=gen)
    qx = (2 * torch.rand(B, Q, generator=gen) - 1) * cfg.x_range
    qz = a + b * qx + cfg.sigma * torch.randn(B, Q, generator=gen)
    return dict(cx=cx, cz=cz, qx=qx, qz=qz, g=g[:, 0], a=a[:, 0], b=b[:, 0])


# =============================================================================
# 2. Exact posterior predictive (Eq. (169)-(172))
# =============================================================================


def bayes_predictive(cfg: TaskConfig, cx, cz, qx):
    """Exact posterior predictive for one prompt.
        cx, cz : (k,) context,   qx : (Q,) query inputs
    Returns dict with
        post (2,)   : Pr(G = g | C_n) for g = (+1, -1)
        mean (2,Q), sd (2,Q) : the Gaussian component N(mu_g(x*), sd_g(x*)^2) of each sign
    so that p(z* | C_n, x*) = sum_g post[g] N(z*; mean[g], sd[g]^2).
    (G is independent of x, so the query input carries no information about the task here.)"""
    cx = np.asarray(cx, dtype=np.float64).reshape(-1)
    cz = np.asarray(cz, dtype=np.float64).reshape(-1)
    qx = np.asarray(qx, dtype=np.float64).reshape(-1)
    k = len(cx)
    Phi = np.stack([np.ones(k), cx], 1)                       # (k,2)
    Phq = np.stack([np.ones(len(qx)), qx], 1)                 # (Q,2)
    S0 = np.diag([cfg.sd_a ** 2, cfg.sd_b ** 2])
    S0i = np.linalg.inv(S0)
    s2 = cfg.sigma ** 2
    logp, means, sds = [], [], []
    for g, prior in zip(cfg.signs, (cfg.p_plus, 1 - cfg.p_plus)):
        m0 = np.array([cfg.a0, g * cfg.b0])
        # Gaussian marginal likelihood N(c; Phi m0, sigma^2 I + Phi S0 Phi^T)   (Eq. (170))
        C = s2 * np.eye(k) + Phi @ S0 @ Phi.T
        r = cz - Phi @ m0
        if k:
            L = np.linalg.cholesky(C)
            u = np.linalg.solve(L, r)
            ll = -0.5 * u @ u - np.log(np.diag(L)).sum() - 0.5 * k * np.log(2 * np.pi)
        else:
            ll = 0.0
        logp.append(np.log(prior) + ll)
        # conjugate update (Eq. (169)) and predictive component (Eq. (171))
        Sn = np.linalg.inv(S0i + Phi.T @ Phi / s2)
        mn = Sn @ (S0i @ m0 + Phi.T @ cz / s2)
        means.append(Phq @ mn)
        sds.append(np.sqrt(s2 + np.einsum("qi,ij,qj->q", Phq, Sn, Phq)))
    logp = np.array(logp)
    post = np.exp(logp - logp.max())
    return dict(post=post / post.sum(), mean=np.array(means), sd=np.array(sds))


def mixture_pdf(post, mean, sd, z):
    """Density of sum_g post[g] N(mean[g], sd[g]^2) on z.
    post (2,);  mean, sd (2,) -> returns (Z,);   mean, sd (2,Q) -> returns (Z,Q)."""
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


# =============================================================================
# 3. Diffusion: OU process, log-SNR clock, exponential-Euler sampler (Section 2.4)
# =============================================================================

T0, T_END = 1e-3, 5.0                                         # [t0, T] of the paper
LAM_MAX = -math.log(math.expm1(2 * T0))                        # log-SNR at t0  (≈ +6.2)
LAM_MIN = -math.log(math.expm1(2 * T_END))                     # log-SNR at T   (≈ -10)


def t_of_lam(lam):
    """OU time t for log-SNR lambda = log(e^{-2t} / (1 - e^{-2t}))."""
    return 0.5 * torch.log1p(torch.exp(-lam))


def alpha_sigma(lam):
    t = t_of_lam(lam)
    return torch.exp(-t), torch.sqrt(-torch.expm1(-2 * t))


@torch.no_grad()
def sample(model, cx, cz, qx, steps=100, gen=None, random_shift=True):
    """Generate one z* per query with the paper's exponential-Euler reverse sampler.
        cx, cz : (B,k) context,  qx : (B,Q) query inputs   ->  (B,Q) samples
    Grid: uniform in the inverse-variance clock u(t) = ∫ sigma^-2 dt, i.e. uniform in log-SNR,
    optionally with a random shift of the whole grid (as in the paper's randomized sampler).
        Z_{v_{j-1}} = e^D Z + 2 (e^D - 1) s(Z, v_j) + sqrt(e^{2D} - 1) xi,   D = v_j - v_{j-1},
    with s = ~s / sigma_t = -eps_hat / sigma_t."""
    dev = next(model.parameters()).device
    cx, cz, qx = cx.to(dev), cz.to(dev), qx.to(dev)
    B, Q = qx.shape
    lam = torch.linspace(LAM_MIN, LAM_MAX, steps + 1, dtype=torch.float64)   # lam[0]: t = T,  lam[-1]: t = t0
    if random_shift:
        h = (LAM_MAX - LAM_MIN) / steps
        shift = h * torch.rand(1, generator=gen, dtype=torch.float64)
        lam = torch.cat([lam[:1], (lam[1:-1] + shift), lam[-1:]])
    ts = t_of_lam(lam)
    ctx = model.encode_context(cx, cz)
    z = torch.randn(B, Q, generator=gen).to(dev)
    for j in range(steps):
        t_hi, t_lo = ts[j].item(), ts[j + 1].item()
        D = t_hi - t_lo
        lam_j = torch.full((B, Q), lam[j].item(), device=dev)
        _, sig = alpha_sigma(lam_j)
        eps = model.denoise(ctx, qx, z, lam_j)
        score = -eps / sig
        noise = torch.randn(B, Q, generator=gen).to(dev)
        z = math.exp(D) * z + 2 * math.expm1(D) * score + math.sqrt(math.expm1(2 * D)) * noise
    return z.cpu()


# =============================================================================
# 4. Prompt-conditioned Diffusion Transformer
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
# 5. Pretraining with the variance-balanced DSM loss (Eq. (7))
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
    model.train()
    t_start, acc, cnt = time.time(), 0.0, 0
    for step in range(1, steps + 1):
        k = int(torch.randint(0, p + 1, (1,), generator=gen))
        ep = sample_episodes(cfg, batch, k, n_query, gen)
        lam = LAM_MIN + (LAM_MAX - LAM_MIN) * torch.rand(batch, n_query, generator=gen)   # = density ∝ 1/sigma_t^2
        al, sg = alpha_sigma(lam)
        xi = torch.randn(batch, n_query, generator=gen)
        zt = al * ep["qz"] + sg * xi
        cx, cz, qx, zt, lam, xi = (v.to(device) for v in (ep["cx"], ep["cz"], ep["qx"], zt, lam, xi))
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
    torch.save(dict(state_dict=model.cpu().state_dict(), task=asdict(cfg), p=p, steps=steps, arch=arch), path)


def load_ckpt(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = DiTICL(**ck["arch"])
    model.load_state_dict(ck["state_dict"])
    return model.eval(), TaskConfig(**ck["task"]), ck["p"], ck


# =============================================================================
# 6. Evaluation against the exact posterior predictive (App. J.1 metrics)
# =============================================================================


@torch.no_grad()
def evaluate(model, cfg, ks=(0, 1, 2, 4, 8, 16, 32), n_tasks=64, n_samples=512, probe=1.0, steps=100, seed=123):
    """For nested ambiguous contexts of each length k and a fixed query x* = probe, report
        mode err  : |generated - exact| probability of the upper mode (paper's right-probability error)
        W1 gen    : W1(DiT samples, exact posterior predictive)      -> pretraining + sampling error
        W1 prompt : W1(exact posterior predictive, true task law)    -> finite-prompt task uncertainty
        W1 total  : W1(DiT samples, true task law)                   (cf. decomposition (3))"""
    gen = torch.Generator().manual_seed(seed)
    ep = sample_episodes(cfg, n_tasks, max(ks), 1, gen, narrow_frac=1.0)
    zgrid = np.linspace(-6, 6, 4001)
    qx = torch.full((n_tasks, n_samples), probe)
    rows = []
    for k in ks:
        cx, cz = ep["cx"][:, :k], ep["cz"][:, :k]
        s = sample(model, cx, cz, qx, steps=steps, gen=gen).numpy()
        me, wg, wp, wt = [], [], [], []
        for b in range(n_tasks):
            bz = bayes_predictive(cfg, cx[b].numpy(), cz[b].numpy(), [probe])
            post, mean, sd = bz["post"], bz["mean"][:, 0], bz["sd"][:, 0]
            zb = mean.mean()
            exact_up = float((post * (1 - ndtr((zb - mean) / sd))).sum())
            me.append(abs((s[b] > zb).mean() - exact_up))
            true_m = float(ep["a"][b] + ep["b"][b] * probe)
            wg.append(w1_samples_vs_mixture(s[b], post, mean, sd, zgrid))
            wp.append(w1_mixture_vs_mixture(post, mean, sd, [1.0], [true_m], [cfg.sigma], zgrid))
            wt.append(w1_samples_vs_mixture(s[b], [1.0], [true_m], [cfg.sigma], zgrid))
        rows.append(dict(k=k, mode_err=np.mean(me), w1_gen=np.mean(wg), w1_prompt=np.mean(wp), w1_total=np.mean(wt)))
    return rows


def print_eval(rows):
    print(f"  {'k':>3}  {'mode err':>9}  {'W1 gen':>8}  {'W1 prompt':>9}  {'W1 total':>8}")
    for r in rows:
        print(f"  {r['k']:3d}  {r['mode_err']:9.4f}  {r['w1_gen']:8.4f}  {r['w1_prompt']:9.4f}  {r['w1_total']:8.4f}")


def add_task_args(ap):
    d = TaskConfig()
    ap.add_argument("--b0", type=float, default=d.b0, help="|prior mean| of the slope; its sign is latent")
    ap.add_argument("--sd-a", type=float, default=d.sd_a)
    ap.add_argument("--sd-b", type=float, default=d.sd_b)
    ap.add_argument("--sigma", type=float, default=d.sigma, help="observation noise")
    ap.add_argument("--ctx-range", type=float, default=d.ctx_range, help="ambiguous contexts: x ~ U[-r, r]")


def task_from_args(args):
    return TaskConfig(b0=args.b0, sd_a=args.sd_a, sd_b=args.sd_b, sigma=args.sigma, ctx_range=args.ctx_range)


def add_train_args(ap):
    ap.add_argument("--train-steps", type=int, default=20000)
    ap.add_argument("--p", type=int, default=32, help="maximum context length in pretraining (k ~ U{0..p})")
    ap.add_argument("--batch", type=int, default=64, help="episodes per step")
    ap.add_argument("--n-query", type=int, default=32, help="held-out queries per episode")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--device", default="auto", help="training device (sampling runs on CPU)")


def train_from_args(args, cfg, path):
    arch = dict(width=args.width, depth=args.depth, heads=4)
    device = pick_device(args.device)
    print(f"training DiT: {arch}, p={args.p}, steps={args.train_steps}, device={device}  (-> {path})")
    torch.manual_seed(0)
    model = DiTICL(**arch).to(device)
    print(f"  {sum(v.numel() for v in model.parameters()):,} parameters")
    train(model, cfg, args.p, args.train_steps, args.batch, args.n_query, args.lr, device,
          log_every=max(1, args.train_steps // 40))
    save_ckpt(path, model, cfg, args.p, args.train_steps, arch)
    return model.cpu().eval(), cfg, args.p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--probe", type=float, default=1.0, help="query x* used for evaluation")
    ap.add_argument("--sample-steps", type=int, default=100, help="reverse diffusion steps M")
    add_task_args(ap)
    add_train_args(ap)
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    if args.cmd == "train":
        cfg = task_from_args(args)
        path = args.ckpt or ckpt_name(cfg)
        model, cfg, _ = train_from_args(args, cfg, path)
    else:
        model, cfg, _, ck = load_ckpt(args.ckpt or ckpt_name(task_from_args(args)))
    print(f"evaluation at x* = {args.probe} (ambiguous contexts |x| <= {cfg.ctx_range}, M = {args.sample_steps}):")
    print_eval(evaluate(model, cfg, probe=args.probe, steps=args.sample_steps))


if __name__ == "__main__":
    main()
