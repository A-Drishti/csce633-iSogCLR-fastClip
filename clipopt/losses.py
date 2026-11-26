"""Contrastive losses for single-GPU CLIP training.

Implemented (all with the same gradient scale w.r.t. the encoders, so optimizers are comparable):

  clip          mini-batch contrastive loss (MBCL), fixed or learnable global temperature
  sogclr        GCL  + FCCO moving average u, constant gamma, constant tau        (SogCLR)
  fastclip_v1   GCL  + FCCO, cosine gamma schedule, constant tau                  (FastCLIP-v1)
  isogclr       RGCL + individual taus updated by momentum SGD, constant gamma    (iSogCLR)
  fastclip_v2   RGCL + individual taus updated by Adam, cosine gamma               (FastCLIP-v2)
  fastclip_v3   RGCL-g: one learnable global tau (model.logit_scale), cosine gamma (FastCLIP-v3)

Notation (project PDF): for anchor image i, g1_i = 1/(B-1) * sum_{j!=i} exp((h_i.e_j - h_i.e_i)/tau),
u_i <- (1-gamma) u_i + gamma g_i, and the encoder gradient is  tau * grad(g_i) / (eps + u_i).

Numerics: with tau ~ 0.01, (sim diff)/tau reaches ~200, so exp() overflows fp32. As in the
reference iSogCLR / FastCLIP code we keep a per-sample running max b_i and store u in the shifted
scale  u_i * exp(-b_i). All loss math runs in fp32 even under AMP.

LBFGS support: every loss takes `commit`. commit=True (first evaluation of a step) updates the
per-sample state (u, b, taus) and caches the batch's state; commit=False re-evaluates the surrogate
for new weights with that cached state frozen, which is what a line search needs.

References: github.com/zhqiu/contrastive-learning-iSogCLR (models/losses.py),
github.com/Optimization-AI/fast_clip (src/fast_clip/loss.py).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


def _pair_diffs(img, txt):
    sim = img @ txt.t()                      # [B, B], sim[i, j] = h_i . e_j
    diag = sim.diagonal()
    d_img = sim - diag[:, None]              # anchor image i vs texts j
    d_txt = sim.t() - diag[:, None]          # anchor text i vs images j
    return d_img, d_txt


class _Base(nn.Module):
    uses_global_tau = False      # True -> needs model.logit_scale to be trainable

    def __init__(self):
        super().__init__()
        self._masks = {}
        self._cache = {}
        self.gamma = 1.0

    def mask(self, b, device):
        if b not in self._masks:
            self._masks[b] = 1.0 - torch.eye(b, device=device)
        return self._masks[b]

    def set_epoch(self, epoch, max_epoch):
        pass

    def tau_arrays(self):
        return None


class MBCL(_Base):
    """Standard CLIP loss (OpenCLIP style)."""

    def __init__(self, learnable_tau=False):
        super().__init__()
        self.uses_global_tau = learnable_tau

    def forward(self, img, txt, idx, logit_scale, commit=True):
        img, txt = img.float(), txt.float()
        s = logit_scale.float().exp()
        logits = s * img @ txt.t()
        labels = torch.arange(img.shape[0], device=img.device)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        tau = (1.0 / s).detach()
        return loss, {"tau_img": tau, "tau_txt": tau, "gamma": torch.tensor(0.0)}


class _FCCO(_Base):
    """Shared FCCO machinery: moving-average estimators u (shifted by running max b)."""

    def __init__(self, n, gamma=0.8, gamma_schedule="constant", gamma_decay_epochs=-1, eps=1e-14):
        super().__init__()
        self.gamma_final = gamma
        self.gamma = gamma
        self.gamma_schedule = gamma_schedule
        self.gamma_decay_epochs = gamma_decay_epochs
        self.eps = eps
        for name in ("u_I", "u_T", "b_I", "b_T"):
            self.register_buffer(name, torch.zeros(n))

    def set_epoch(self, epoch, max_epoch):
        # FastCLIP: gamma = 1 in epoch 0, then cosine decay to gamma_final over gamma_decay_epochs.
        if self.gamma_schedule == "constant":
            self.gamma = self.gamma_final
            return
        E = self.gamma_decay_epochs if self.gamma_decay_epochs > 0 else max(1, max_epoch // 2)
        if epoch == 0:
            self.gamma = 1.0
        elif epoch >= E:
            self.gamma = self.gamma_final
        else:
            self.gamma = 0.5 * (1 + math.cos(math.pi * epoch / E)) * (1 - self.gamma_final) + self.gamma_final

    def _side(self, diffs, tau, idx, u_buf, b_buf, commit, key):
        """diffs: [B,B] (row = anchor); tau: [B] per-anchor temperature (may carry grad).
        Returns g (shifted), exp terms e, z = diffs/tau, u (shifted), b."""
        B = diffs.shape[0]
        m = self.mask(B, diffs.device)
        z = diffs / tau[:, None]
        if commit:
            b_old, u_old = b_buf[idx], u_buf[idx]
            b_new = torch.maximum(b_old, (z.detach() * m).max(dim=1).values)
            e = torch.exp(z - b_new[:, None]) * m
            g = e.sum(dim=1) / (B - 1)
            g_d = g.detach()
            u_new = (1.0 - self.gamma) * u_old * torch.exp(b_old - b_new) + self.gamma * g_d
            # first visit (u == 0) or numerically broken entries: initialise u with the batch estimate
            bad = (u_old < 1e-35) | ~torch.isfinite(u_old) | ~torch.isfinite(u_new)
            u_new = torch.where(bad, g_d, u_new)
            u_buf[idx] = u_new
            b_buf[idx] = b_new
            self._cache[key] = (u_new, b_new)
        else:
            u_new, b_new = self._cache[key]
            e = torch.exp(z - b_new[:, None]) * m
            g = e.sum(dim=1) / (B - 1)
        return g, e, z, u_new, b_new


class GCL(_FCCO):
    """Global contrastive loss with a constant temperature (SogCLR, FastCLIP-v1)."""

    def __init__(self, n, tau=0.01, **kw):
        super().__init__(n, **kw)
        self.tau = tau

    def forward(self, img, txt, idx, logit_scale=None, commit=True):
        img, txt = img.float(), txt.float()
        d_img, d_txt = _pair_diffs(img, txt)
        t = torch.full((img.shape[0],), self.tau, device=img.device)
        gI, _, _, uI, bI = self._side(d_img, t, idx, self.u_I, self.b_I, commit, "I")
        gT, _, _, uT, bT = self._side(d_txt, t, idx, self.u_T, self.b_T, commit, "T")
        loss = self.tau * (gI / (uI + self.eps) + gT / (uT + self.eps)).mean()
        with torch.no_grad():
            obj = self.tau * (torch.log(uI) + bI + torch.log(uT) + bT).mean()
        return loss, {"tau_img": t.mean(), "tau_txt": t.mean(), "gamma": torch.tensor(self.gamma), "obj_est": obj}


class RGCLIndividual(_FCCO):
    """Robust GCL with an individual temperature per image and per text (iSogCLR, FastCLIP-v2).

    tau_update='sgdm' : iSogCLR rule  m <- (1-beta) m + beta*grad ; tau <- tau - eta*m
    tau_update='adam' : FastCLIP-v2 rule (per-sample Adam with exact per-sample bias correction)
    """

    def __init__(self, n, tau_init=0.01, rho=6.0, tau_min=5e-3, tau_max=1.0, tau_update="sgdm",
                 eta_init=0.03, eta_sched="const", eta_min=1e-4, beta_u=0.9,
                 lr_tau=0.0133, beta1_tau=0.9, beta2_tau=0.999, eps_tau=1e-8, grad_clip=5.0, **kw):
        super().__init__(n, **kw)
        self.rho, self.tau_min, self.tau_max = rho, tau_min, tau_max
        self.tau_update = tau_update
        self.eta_init, self.eta_sched, self.eta_min, self.beta_u = eta_init, eta_sched, eta_min, beta_u
        self.eta = eta_init
        self.lr_tau, self.beta1, self.beta2, self.eps_tau = lr_tau, beta1_tau, beta2_tau, eps_tau
        self.grad_clip = grad_clip
        self.register_buffer("tau_I", torch.full((n,), tau_init))
        self.register_buffer("tau_T", torch.full((n,), tau_init))
        for name in ("m_I", "m_T", "v_I", "v_T", "cnt_I", "cnt_T"):
            self.register_buffer(name, torch.zeros(n))

    def set_epoch(self, epoch, max_epoch):
        super().set_epoch(epoch, max_epoch)
        if self.eta_sched == "cosine":
            self.eta = self.eta_min + (self.eta_init - self.eta_min) * math.cos(math.pi * (epoch / max_epoch) / 2)
        else:
            self.eta = self.eta_init

    def _tau_step(self, tau_buf, m_buf, v_buf, cnt_buf, idx, tau_old, grad):
        grad = grad.clamp(-self.grad_clip, self.grad_clip)
        if self.tau_update == "sgdm":
            m = (1.0 - self.beta_u) * m_buf[idx] + self.beta_u * grad
            m_buf[idx] = m
            new = tau_old - self.eta * m
        else:  # adam
            c = cnt_buf[idx] + 1
            cnt_buf[idx] = c
            m = self.beta1 * m_buf[idx] + (1 - self.beta1) * grad
            v = self.beta2 * v_buf[idx] + (1 - self.beta2) * grad ** 2
            m_buf[idx], v_buf[idx] = m, v
            m_hat = m / (1 - self.beta1 ** c)
            v_hat = v / (1 - self.beta2 ** c)
            new = tau_old - self.lr_tau * m_hat / (v_hat.sqrt() + self.eps_tau)
        tau_buf[idx] = new.clamp(self.tau_min, self.tau_max)

    def forward(self, img, txt, idx, logit_scale=None, commit=True):
        img, txt = img.float(), txt.float()
        B = img.shape[0]
        d_img, d_txt = _pair_diffs(img, txt)
        if commit:
            tI, tT = self.tau_I[idx].clone(), self.tau_T[idx].clone()
            self._cache["tau"] = (tI, tT)
        else:
            tI, tT = self._cache["tau"]
        gI, eI, zI, uI, bI = self._side(d_img, tI, idx, self.u_I, self.b_I, commit, "I")
        gT, eT, zT, uT, bT = self._side(d_txt, tT, idx, self.u_T, self.b_T, commit, "T")
        loss = (tI * gI / (uI + self.eps)).mean() + (tT * gT / (uT + self.eps)).mean()

        stats = {"tau_img": tI.mean(), "tau_txt": tT.mean(), "gamma": torch.tensor(self.gamma)}
        if commit:
            with torch.no_grad():
                # d/dtau [tau*log g(tau) + rho*tau] = log g + rho - sum_j (e_ij/g_i) * z_ij / (B-1)
                grad_I = torch.log(uI) + bI + self.rho - (eI * zI.detach()).sum(1) / (B - 1) / (uI + self.eps)
                grad_T = torch.log(uT) + bT + self.rho - (eT * zT.detach()).sum(1) / (B - 1) / (uT + self.eps)
                self._tau_step(self.tau_I, self.m_I, self.v_I, self.cnt_I, idx, tI, grad_I)
                self._tau_step(self.tau_T, self.m_T, self.v_T, self.cnt_T, idx, tT, grad_T)
                obj = (tI * (torch.log(uI) + bI) + tT * (torch.log(uT) + bT)).mean() + self.rho * (tI + tT).mean()
                stats.update(grad_tau_img=grad_I.mean(), grad_tau_txt=grad_T.mean(), obj_est=obj)
        return loss, stats

    def tau_arrays(self):
        return {"tau_img": self.tau_I.detach().cpu().numpy(), "tau_txt": self.tau_T.detach().cpu().numpy()}


class RGCLGlobal(_FCCO):
    """RGCL-g (FastCLIP-v3): one learnable global temperature tau = 1/exp(model.logit_scale).

    Objective: tau * mean_i[log g1_i + log g2_i] + 2*rho*tau. Encoder gradient tau*grad(g)/u (same as
    GCL); the temperature gets the exact compositional gradient through the three terms below.
    """
    uses_global_tau = True

    def __init__(self, n, rho=6.5, **kw):
        super().__init__(n, **kw)
        self.rho = rho

    def forward(self, img, txt, idx, logit_scale, commit=True):
        img, txt = img.float(), txt.float()
        B = img.shape[0]
        s = logit_scale.float().exp()
        tau = (1.0 / s).expand(B)
        d_img, d_txt = _pair_diffs(img, txt)
        gI, _, _, uI, bI = self._side(d_img, tau, idx, self.u_I, self.b_I, commit, "I")
        gT, _, _, uT, bT = self._side(d_txt, tau, idx, self.u_T, self.b_T, commit, "T")
        log_u = (torch.log(uI) + bI + torch.log(uT) + bT).detach()
        loss = ((gI / (uI + self.eps) + gT / (uT + self.eps)).mean() / s.detach()
                + 2.0 * self.rho / s + log_u.mean() / s)
        with torch.no_grad():
            t = 1.0 / s
            obj = t * log_u.mean() + 2 * self.rho * t
        return loss, {"tau_img": t, "tau_txt": t, "gamma": torch.tensor(self.gamma), "obj_est": obj}


# ---------------------------------------------------------------------------------------------
METHOD_ROOT = {"isogclr": "iSogCLR", "fastclip_v1": "FastCLIP", "fastclip_v2": "FastCLIP",
               "fastclip_v3": "FastCLIP", "clip": "baselines", "sogclr": "baselines"}


def build_loss(args, n):
    m = args.method
    if m == "clip":
        return MBCL(learnable_tau=args.learnable_tau)
    if m in ("sogclr", "fastclip_v1"):
        sched = "constant" if m == "sogclr" else args.gamma_schedule
        return GCL(n, tau=args.tau_init, gamma=args.gamma, gamma_schedule=sched,
                   gamma_decay_epochs=args.gamma_decay_epochs)
    if m == "isogclr":
        return RGCLIndividual(n, tau_init=args.tau_init, rho=args.rho, tau_min=args.tau_min, tau_max=args.tau_max,
                              tau_update=args.tau_update, eta_init=args.eta_init, eta_sched=args.eta_sched,
                              beta_u=args.beta_u, lr_tau=args.lr_tau_individual,
                              gamma=args.gamma, gamma_schedule="constant")
    if m == "fastclip_v2":
        return RGCLIndividual(n, tau_init=args.tau_init, rho=args.rho, tau_min=args.tau_min, tau_max=args.tau_max,
                              tau_update=args.tau_update, eta_init=args.eta_init, eta_sched=args.eta_sched,
                              beta_u=args.beta_u, lr_tau=args.lr_tau_individual,
                              gamma=args.gamma, gamma_schedule=args.gamma_schedule,
                              gamma_decay_epochs=args.gamma_decay_epochs)
    if m == "fastclip_v3":
        return RGCLGlobal(n, rho=args.rho, gamma=args.gamma, gamma_schedule=args.gamma_schedule,
                          gamma_decay_epochs=args.gamma_decay_epochs)
    raise ValueError(m)
