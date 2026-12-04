"""NumPy MLP (d -> 64 -> 32 -> 3), AdamW, and Memory-Based Unlearning (MBU).

PyTorch was not installed in the execution environment (and package installs are
blocked), so forward/backward passes are written by hand. The model, losses and
update rules mirror the PyTorch MBU code supplied by the user:
  * frozen memory = copy of the original model, used in eval mode (no dropout)
  * Step A  : gradient ASCENT on forget batch      loss = -lam_f * NLL(forget)
  * Step B+C: retain NLL + lam_m * KL(q_frozen || p_current) on a retain batch
    (nn.KLDivLoss(reduction="batchmean") with target = frozen probabilities)
  * each step: grad-norm clipping (1.0) then one AdamW step; the same optimiser
    state is shared by the ascent and descent steps; weight_decay = 0 during unlearning.
"""
import time
import numpy as np


def log_softmax(z):
    m = z.max(1, keepdims=True)
    s = z - m
    return s - np.log(np.exp(s).sum(1, keepdims=True))


class MLP:
    def __init__(self, d_in, h1=64, h2=32, n_out=3, seed=0, dropout=0.1):
        rng = np.random.default_rng(seed)
        self.p = {
            "W1": rng.normal(0, np.sqrt(2 / d_in), (d_in, h1)), "b1": np.zeros(h1),
            "W2": rng.normal(0, np.sqrt(2 / h1), (h1, h2)), "b2": np.zeros(h2),
            "W3": rng.normal(0, np.sqrt(2 / h2), (h2, n_out)), "b3": np.zeros(n_out),
        }
        self.dropout = dropout

    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    def clone(self):
        m = MLP.__new__(MLP)
        m.p = {k: v.copy() for k, v in self.p.items()}
        m.dropout = self.dropout
        return m

    def forward(self, X, train=False, rng=None):
        p, d = self.p, self.dropout
        z1 = X @ p["W1"] + p["b1"]; a1 = np.maximum(z1, 0)
        m1 = (rng.random(a1.shape) >= d) / (1 - d) if train and d > 0 else np.ones_like(a1)
        h1 = a1 * m1
        z2 = h1 @ p["W2"] + p["b2"]; a2 = np.maximum(z2, 0)
        m2 = (rng.random(a2.shape) >= d) / (1 - d) if train and d > 0 else np.ones_like(a2)
        h2 = a2 * m2
        z3 = h2 @ p["W3"] + p["b3"]
        return log_softmax(z3), (X, z1, m1, h1, z2, m2, h2, z3)

    def predict_logp(self, X):
        return self.forward(X, train=False)[0]

    def backward(self, cache, g_logp):
        """g_logp = dLoss/d(log-probabilities). Returns gradient dict."""
        X, z1, m1, h1, z2, m2, h2, z3 = cache
        p = self.p
        sm = np.exp(log_softmax(z3))
        dz3 = g_logp - sm * g_logp.sum(1, keepdims=True)
        g = {"W3": h2.T @ dz3, "b3": dz3.sum(0)}
        dz2 = (dz3 @ p["W3"].T) * m2 * (z2 > 0)
        g["W2"], g["b2"] = h1.T @ dz2, dz2.sum(0)
        dz1 = (dz2 @ p["W2"].T) * m1 * (z1 > 0)
        g["W1"], g["b1"] = X.T @ dz1, dz1.sum(0)
        return g


class AdamW:
    def __init__(self, params, lr, wd, betas=(0.9, 0.999), eps=1e-8):
        self.lr, self.wd, self.b1, self.b2, self.eps = lr, wd, betas[0], betas[1], eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            params[k] *= (1 - self.lr * self.wd)                      # decoupled decay
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def clip_grads(grads, max_norm):
    tot = np.sqrt(sum(float((g ** 2).sum()) for g in grads.values()))
    if tot > max_norm:
        for k in grads:
            grads[k] = grads[k] * (max_norm / (tot + 1e-6))
    return tot


def nll(logp, y):
    return float(-logp[np.arange(len(y)), y].mean())


def onehot(y, k=3):
    o = np.zeros((len(y), k)); o[np.arange(len(y)), y] = 1.0
    return o


def train_model(Xtr, ytr, Xva, yva, seed, epochs=200, batch=128, lr=1e-3, wd=1e-2,
                patience=15, dropout=0.1):
    """Cross-entropy training with AdamW, dropout, early stopping on validation NLL."""
    rng = np.random.default_rng(seed)
    model = MLP(Xtr.shape[1], seed=seed, dropout=dropout)
    opt = AdamW(model.p, lr, wd)
    best, best_p, wait, hist = np.inf, None, 0, []
    t0 = time.perf_counter()
    for ep in range(epochs):
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            logp, cache = model.forward(Xtr[b], train=True, rng=rng)
            g = model.backward(cache, -onehot(ytr[b]) / len(b))
            clip_grads(g, 1.0)
            opt.step(model.p, g)
        vl = nll(model.predict_logp(Xva), yva)
        hist.append(vl)
        if vl < best - 1e-4:
            best, best_p, wait = vl, {k: v.copy() for k, v in model.p.items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.p = best_p
    return model, {"val_nll": hist, "best_val_nll": best, "epochs_run": len(hist)}, time.perf_counter() - t0


def mbu_unlearn(orig, Xf, yf, Xr, yr, *, lr, epochs, lam_f, lam_r, lam_m, batch, seed, clip=1.0):
    """Memory-Based Unlearning. `orig` is left untouched; returns (unlearned_model, history, seconds)."""
    rng = np.random.default_rng(seed)
    model = orig.clone()
    memory = orig.clone()                       # frozen copy of the original = memory
    opt = AdamW(model.p, lr, wd=0.0, eps=1e-8)
    retain_perm, rpos = rng.permutation(len(Xr)), 0
    hist = []
    t0 = time.perf_counter()
    for ep in range(epochs):
        fperm = rng.permutation(len(Xf))
        fl = rl = mk = 0.0; nb = 0
        for i in range(0, len(fperm), batch):
            fb = fperm[i:i + batch]
            if rpos + batch > len(retain_perm):               # cycle through retain set
                retain_perm, rpos = rng.permutation(len(Xr)), 0
            rb = retain_perm[rpos:rpos + batch]; rpos += batch

            # Step A: gradient ASCENT on forget NLL  (loss = -lam_f * NLL)
            logp, cache = model.forward(Xf[fb], train=True, rng=rng)
            fl += nll(logp, yf[fb])
            g = model.backward(cache, lam_f * onehot(yf[fb]) / len(fb))
            clip_grads(g, clip); opt.step(model.p, g)

            # Step B+C: retain NLL + lam_m * KL(q_frozen || p_current)
            logp_r, cache_r = model.forward(Xr[rb], train=True, rng=rng)
            q = np.exp(memory.predict_logp(Xr[rb]))
            with np.errstate(divide="ignore", invalid="ignore"):
                kl = float(np.where(q > 0, q * (np.log(q) - logp_r), 0.0).sum(1).mean())
            rl += nll(logp_r, yr[rb]); mk += kl; nb += 1
            g = model.backward(cache_r, (-lam_r * onehot(yr[rb]) - lam_m * q) / len(rb))
            clip_grads(g, clip); opt.step(model.p, g)
        hist.append({"epoch": ep + 1, "forget_nll": fl / nb, "retain_nll": rl / nb, "memory_kl": mk / nb})
    return model, hist, time.perf_counter() - t0
