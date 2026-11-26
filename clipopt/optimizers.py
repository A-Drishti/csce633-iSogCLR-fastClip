"""Optimizers compared in the project.

first-order (one forward/backward per step):
  adamw   torch.optim.AdamW                                    (course / FastCLIP default)
  radam   torch.optim.RAdam (decoupled weight decay)
  sgd     SGD + Nesterov momentum
  lamb    LAMB, layer-wise trust ratio (You et al. 2020; option in the FastCLIP codebase)
  lion    Lion, sign-momentum (Chen et al. 2023)
  muon    Muon (Newton-Schulz orthogonalised momentum) for hidden 2-D/4-D weights,
          AdamW for embeddings, projections, biases and norms (Jordan et al. 2024)
quasi-Newton (closure based, several forward/backward passes per step):
  lbfgs   torch.optim.LBFGS with strong-Wolfe line search on each mini-batch
  slbfgs  stochastic L-BFGS with same-batch curvature pairs (s, y measured on the same
          mini-batch with the same dropout masks) and a trust-region style step clip
          (Schraudolph et al. 2007; Berahas et al. 2016). Two passes per step.

The temperature parameter of FastCLIP-v3 / learnable-tau CLIP is always handled by its own small
AdamW optimizer (lr_tau), as in FastCLIP, so changing the model optimizer does not also change
the temperature rule.
"""
import math

import torch
from torch.optim import Optimizer


# ------------------------------------------------------------------------------------- LAMB
class LAMB(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-6, weight_decay=0.01):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(p)
                    st["v"] = torch.zeros_like(p)
                st["step"] += 1
                st["m"].mul_(b1).add_(g, alpha=1 - b1)
                st["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
                m_hat = st["m"] / (1 - b1 ** st["step"])
                v_hat = st["v"] / (1 - b2 ** st["step"])
                upd = m_hat / (v_hat.sqrt() + group["eps"])
                trust = 1.0
                if group["weight_decay"] != 0:
                    upd.add_(p, alpha=group["weight_decay"])
                    w_norm, u_norm = p.norm(), upd.norm()
                    if w_norm > 0 and u_norm > 0:
                        trust = (w_norm / u_norm).item()
                p.add_(upd, alpha=-group["lr"] * trust)
        return loss


# ------------------------------------------------------------------------------------- Lion
class Lion(Optimizer):
    def __init__(self, params, lr=5e-5, betas=(0.9, 0.99), weight_decay=0.2):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(torch.sign(m * b1 + p.grad * (1 - b1)), alpha=-group["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)
        return loss


# ------------------------------------------------------------------------------------- Muon
def native_bf16():
    """True only on GPUs with hardware bf16 (Ampere+, e.g. A100/L4). T4/V100 only emulate it (slow)."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def _newton_schulz5(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    use_bf16 = G.is_cuda and native_bf16()
    X = G.bfloat16() if use_bf16 else G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.t()
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.t()
        X = a * X + (b * A + c * A @ A) @ X
    if transposed:
        X = X.t()
    return X.to(G.dtype)


class MuonWithAuxAdam(Optimizer):
    """Param groups carry use_muon=True/False. Muon groups: lr, momentum, weight_decay.
    AdamW groups: lr, betas, eps, weight_decay."""

    def __init__(self, param_groups):
        for g in param_groups:
            g.setdefault("weight_decay", 0.0)
            if g["use_muon"]:
                g.setdefault("momentum", 0.95)
                g.setdefault("ns_steps", 5)
            else:
                g.setdefault("betas", (0.9, 0.999))
                g.setdefault("eps", 1e-8)
        super().__init__(param_groups, dict())

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if group["use_muon"]:
                    if not st:
                        st["buf"] = torch.zeros_like(p)
                    buf = st["buf"]
                    buf.mul_(group["momentum"]).add_(p.grad)
                    g = p.grad.add(buf, alpha=group["momentum"])          # Nesterov
                    g2 = g.reshape(g.size(0), -1)                           # conv [out, in*k*k]
                    upd = _newton_schulz5(g2, group["ns_steps"])
                    upd = upd * max(1.0, g2.size(0) / g2.size(1)) ** 0.5
                    p.mul_(1 - lr * wd)
                    p.add_(upd.view_as(p), alpha=-lr)
                else:
                    b1, b2 = group["betas"]
                    if not st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(p)
                        st["v"] = torch.zeros_like(p)
                    st["step"] += 1
                    st["m"].mul_(b1).add_(p.grad, alpha=1 - b1)
                    st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    m_hat = st["m"] / (1 - b1 ** st["step"])
                    v_hat = st["v"] / (1 - b2 ** st["step"])
                    p.mul_(1 - lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(group["eps"]), value=-lr)
        return loss


# ------------------------------------------------------------------------- stochastic L-BFGS
class StochasticLBFGS(Optimizer):
    """closure(commit: bool) must zero grads, run forward+backward, and return the loss.

    Per step: g = grad(w; batch); d = -H g (two-loop recursion); w' = w + clip(lr * d);
    g' = grad(w'; same batch, same dropout masks); store (s, y) if s.y > 0 (curvature condition).
    """

    def __init__(self, params, lr=1.0, history_size=5, max_step_norm=1.0, init_step_norm=0.1,
                 curvature_eps=1e-8):
        super().__init__(params, dict(lr=lr, history_size=history_size, max_step_norm=max_step_norm,
                                      init_step_norm=init_step_norm, curvature_eps=curvature_eps))
        if len(self.param_groups) != 1:
            raise ValueError("StochasticLBFGS supports a single param group")
        self._params = [p for p in self.param_groups[0]["params"] if p.requires_grad]
        self.state["global"] = {"s": [], "y": [], "rho": [], "n_skipped": 0, "n_steps": 0}

    def _flat_grad(self):
        return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1).float()
                          for p in self._params])

    def _add(self, step):
        off = 0
        with torch.no_grad():
            for p in self._params:
                n = p.numel()
                p.add_(step[off: off + n].view_as(p).to(p.dtype))
                off += n

    def step(self, closure):
        grp = self.param_groups[0]
        st = self.state["global"]
        loss = closure(True)
        g = self._flat_grad()
        if not torch.isfinite(g).all():
            st["n_skipped"] += 1
            return loss
        # two-loop recursion
        q = g.clone()
        alphas = []
        for s, y, rho in zip(reversed(st["s"]), reversed(st["y"]), reversed(st["rho"])):
            a = rho * torch.dot(s, q)
            q.add_(y, alpha=-a)
            alphas.append(a)
        if st["s"]:
            s, y = st["s"][-1], st["y"][-1]
            q.mul_(torch.dot(s, y) / torch.dot(y, y))
            for (s, y, rho), a in zip(zip(st["s"], st["y"], st["rho"]), reversed(alphas)):
                b = rho * torch.dot(y, q)
                q.add_(s, alpha=a - b)
            step = q.mul_(-grp["lr"])
        else:
            step = q.mul_(-grp["init_step_norm"] / (q.norm() + 1e-12))
        n = step.norm()
        if n > grp["max_step_norm"]:
            step.mul_(grp["max_step_norm"] / n)
        self._add(step)
        closure(False)                       # gradient at the new point, same batch
        y = self._flat_grad() - g
        del g
        sy = torch.dot(step, y)
        if torch.isfinite(sy) and sy > grp["curvature_eps"] * step.norm() * y.norm():
            st["s"].append(step)
            st["y"].append(y)
            st["rho"].append(1.0 / sy)
            if len(st["s"]) > grp["history_size"]:
                st["s"].pop(0)
                st["y"].pop(0)
                st["rho"].pop(0)
        else:
            st["n_skipped"] += 1
        st["n_steps"] += 1
        return loss

    def state_dict(self):          # history is large and stale after resume; do not checkpoint it
        return {"param_groups": [{k: v for k, v in self.param_groups[0].items() if k != "params"}]}

    def load_state_dict(self, sd):
        pass


# ---------------------------------------------------------------------------------- factory
def _split_params(model):
    decay, no_decay, temp = [], [], []
    for n, p in model.named_parameters():
        if n == "logit_scale":
            temp.append(p)
            continue
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "bn" in n or "norm" in n.lower() or n.endswith(".bias"):
            no_decay.append((n, p))
        else:
            decay.append((n, p))
    return decay, no_decay, temp


def is_closure_optimizer(name):
    return name in ("lbfgs", "slbfgs")


def build_optimizer(args, model):
    """Returns (optimizer, temp_optimizer_or_None, l2_params_for_closure_optimizers)."""
    decay, no_decay, temp = _split_params(model)
    temp_opt = None
    if temp and temp[0].requires_grad:
        temp_opt = torch.optim.AdamW(temp, lr=args.lr_tau, weight_decay=0.0)

    o, lr, wd = args.optimizer, args.lr, args.weight_decay
    groups = [{"params": [p for _, p in decay], "weight_decay": wd},
              {"params": [p for _, p in no_decay], "weight_decay": 0.0}]
    if o == "adamw":
        opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    elif o == "radam":
        opt = torch.optim.RAdam(groups, lr=lr, decoupled_weight_decay=True)
    elif o == "sgd":
        opt = torch.optim.SGD(groups, lr=lr, momentum=args.momentum, nesterov=True)
    elif o == "lamb":
        opt = LAMB(groups, lr=lr)
    elif o == "lion":
        opt = Lion(groups, lr=lr, betas=(0.9, 0.99))
    elif o == "muon":
        def muon_ok(n, p):
            return p.ndim >= 2 and "embeddings" not in n and "proj" not in n \
                and n != "visual_encoder.conv1.weight"
        mu = [p for n, p in decay if muon_ok(n, p)]
        aux_decay = [p for n, p in decay if not muon_ok(n, p)]
        opt = MuonWithAuxAdam([
            {"params": mu, "use_muon": True, "lr": args.muon_lr, "weight_decay": wd, "momentum": 0.95},
            {"params": aux_decay, "use_muon": False, "lr": lr, "weight_decay": wd},
            {"params": [p for _, p in no_decay], "use_muon": False, "lr": lr, "weight_decay": 0.0},
        ])
    elif o == "lbfgs":
        params = [p for _, p in decay] + [p for _, p in no_decay]
        opt = torch.optim.LBFGS(params, lr=lr, max_iter=args.lbfgs_max_iter, history_size=args.lbfgs_history,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-12)
    elif o == "slbfgs":
        params = [p for _, p in decay] + [p for _, p in no_decay]
        opt = StochasticLBFGS(params, lr=lr, history_size=args.lbfgs_history,
                              max_step_norm=args.lbfgs_max_step_norm)
    else:
        raise ValueError(o)
    l2_params = [p for _, p in decay] if is_closure_optimizer(o) else []
    return opt, temp_opt, l2_params
