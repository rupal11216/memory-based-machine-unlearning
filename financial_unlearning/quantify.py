"""NumPy port of the user's quantification engine (same maths; see notes).

Kept identical to the supplied torch code:
  accuracy_loss, margins, klom (30-bin histogram KL, 0.5/99.5 percentile clipping,
  +1e-3 added to counts, KL(oracle || model)), membership_score.
Changed (and why):
  * torch -> numpy (torch is not installed here); log-prob outputs are fed in place of
    logits - margins and the membership score are invariant to the log-softmax shift.
  * membership_inference: the supplied code truncates with [:n] (the EARLIEST n
    observations). With chronologically ordered financial data that confounds
    membership with calendar period, so here members/non-members are sub-sampled at
    random (seeded) and the AUC is averaged over many draws. The supplied first-n
    version is also reported (MIA_AUC_firstn) for transparency.
  * a retain-set MIA (class-balanced) is added.
  * financial_utility (spread P&L) is NOT used: it assumes a spread-widening task and
    this experiment is volatility-regime classification, not a trading strategy.
"""
import numpy as np
from scipy.special import logsumexp, log_softmax
from sklearn.metrics import roc_auc_score


def accuracy_loss(logits, y):
    lp = log_softmax(logits, axis=1)
    return float((logits.argmax(1) == y).mean()), float(-lp[np.arange(len(y)), y].mean())


def margins(logits, y):
    z = logits[np.arange(len(y)), y]
    other = logits.copy(); other[np.arange(len(y)), y] = -np.inf
    return z - other.max(1)


def klom(oracle_logits, model_logits, y):
    """Histogram-based KL( P_oracle || Q_model ) between margin distributions
    (custom population-level measure; NOT the per-example KLoM of Georgiev et al.)."""
    p, q = margins(oracle_logits, y), margins(model_logits, y)
    lo, hi = np.percentile(np.concatenate([p, q]), [0.5, 99.5])
    edges = np.linspace(lo, hi, 31)
    P = np.histogram(np.clip(p, lo, hi), edges)[0] + 1e-3
    Q = np.histogram(np.clip(q, lo, hi), edges)[0] + 1e-3
    P, Q = P / P.sum(), Q / Q.sum()
    return float(np.sum(P * np.log(P / Q)))


def membership_score(logits, y):
    z = logits[np.arange(len(y)), y]
    other = logits.copy(); other[np.arange(len(y)), y] = -np.inf
    return z - logsumexp(other, axis=1)


def mia_forget(f_logits, f_y, t_logits, t_y, forget_label, seed, draws=50):
    """Members: forget-set training samples. Non-members: held-out test samples of the same class."""
    tm = t_y == forget_label
    t_logits, t_y = t_logits[tm], t_y[tm]
    if len(t_y) < 20 or len(f_y) < 20:
        return np.nan, np.nan, np.nan
    n = min(len(f_y), len(t_y))
    sf_all, st_all = membership_score(f_logits, f_y), membership_score(t_logits, t_y)
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(draws):
        sf = sf_all[rng.choice(len(sf_all), n, replace=False)]
        st = st_all[rng.choice(len(st_all), n, replace=False)]
        aucs.append(roc_auc_score(np.r_[np.ones(n), np.zeros(n)], np.r_[sf, st]))
    firstn = roc_auc_score(np.r_[np.ones(n), np.zeros(n)], np.r_[sf_all[:n], st_all[:n]])  # supplied-code variant
    return float(np.mean(aucs)), float(np.std(aucs)), float(firstn)


def mia_retain(r_logits, r_y, t_logits, t_y, retain_labels, seed, draws=50):
    """Class-balanced: for each retain class use n_c = min(#train, #test) members and non-members."""
    rng = np.random.default_rng(seed)
    parts = []
    for c in retain_labels:
        a, b = np.where(r_y == c)[0], np.where(t_y == c)[0]
        n = min(len(a), len(b))
        if n < 20:
            return np.nan, np.nan
        parts.append((membership_score(r_logits[a], r_y[a]), membership_score(t_logits[b], t_y[b]), n))
    aucs = []
    for _ in range(draws):
        sm, sn = [], []
        for s_tr, s_te, n in parts:
            sm.append(s_tr[rng.choice(len(s_tr), n, replace=False)])
            sn.append(s_te[rng.choice(len(s_te), n, replace=False)])
        sm, sn = np.concatenate(sm), np.concatenate(sn)
        aucs.append(roc_auc_score(np.r_[np.ones(len(sm)), np.zeros(len(sn))], np.r_[sm, sn]))
    return float(np.mean(aucs)), float(np.std(aucs))


def mia_attack_advantage(member_logits, member_y, nonmember_logits, nonmember_y, seed, draws=50):
    """Direction-invariant MIA AUC: max(AUC, 1-AUC) per balanced random draw.

    Values near 0.5 indicate chance-level distinguishability; larger values mean
    the membership scores are distinguishable in either direction.
    """
    from sklearn.metrics import roc_auc_score
    sm = membership_score(member_logits, member_y)
    sn = membership_score(nonmember_logits, nonmember_y)
    if len(sm) < 20 or len(sn) < 20:
        return np.nan, np.nan
    n = min(len(sm), len(sn))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(draws):
        a = sm[rng.choice(len(sm), n, replace=False)]
        b = sn[rng.choice(len(sn), n, replace=False)]
        auc = roc_auc_score(np.r_[np.ones(n), np.zeros(n)], np.r_[a, b])
        vals.append(max(auc, 1.0 - auc))
    return float(np.mean(vals)), float(np.std(vals))


def mia_retain_attack_advantage(r_logits, r_y, t_logits, t_y, retain_labels, seed, draws=50):
    """Direction-invariant, class-balanced retain-set MIA attack advantage."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    parts = []
    for c in retain_labels:
        a, b = np.where(r_y == c)[0], np.where(t_y == c)[0]
        n = min(len(a), len(b))
        if n < 20:
            return np.nan, np.nan
        parts.append((membership_score(r_logits[a], r_y[a]), membership_score(t_logits[b], t_y[b]), n))
    vals = []
    for _ in range(draws):
        sm, sn = [], []
        for s_tr, s_te, n in parts:
            sm.append(s_tr[rng.choice(len(s_tr), n, replace=False)])
            sn.append(s_te[rng.choice(len(s_te), n, replace=False)])
        sm, sn = np.concatenate(sm), np.concatenate(sn)
        auc = roc_auc_score(np.r_[np.ones(len(sm)), np.zeros(len(sn))], np.r_[sm, sn])
        vals.append(max(auc, 1.0 - auc))
    return float(np.mean(vals)), float(np.std(vals))
