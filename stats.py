"""
Publication-grade paired statistical tests for weight-space programming scaling studies.
Zero external stats dependencies (pure Python math + numpy) so results are 100% deterministic.

Computes:
  - Accuracy, Delta Accuracy (percentage points)
  - Relative Error Reduction (ERR = (err_base - err_new) / err_base)
  - Paired flip counts (Wrong->Right vs Right->Wrong)
  - Exact two-sided McNemar p-value (binomial exact test on discordant pairs)
  - 95% paired bootstrap confidence interval for Delta Accuracy (B=5000, seed=42)
  - Paired NLL / PPL chunk statistics (delta PPL, delta NLL, chunk win rate, paired z-score)
"""
import math
import numpy as np


def exact_mcnemar_p(w2r: int, r2w: int) -> float:
    """Exact two-sided McNemar test via symmetric binomial(n=w2r+r2w, p=0.5)."""
    n = w2r + r2w
    if n == 0:
        return 1.0
    k = min(w2r, r2w)
    # Sum_{i=0..k} C(n, i) * 0.5^n * 2
    log_half_n = -n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        tail += math.exp(log_c + log_half_n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(base_flags, new_flags, n_boot: int = 5000, seed: int = 42, alpha: float = 0.05):
    """95% paired bootstrap CI for (acc_new - acc_base)."""
    b = np.asarray(base_flags, dtype=np.float64)
    a = np.asarray(new_flags, dtype=np.float64)
    diff = a - b
    n = len(diff)
    if n == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return (lo, hi)


def relative_error_reduction(acc_base: float, acc_new: float) -> float:
    err_base = max(1e-9, 1.0 - acc_base)
    err_new = 1.0 - acc_new
    return (err_base - err_new) / err_base


def newcombe_paired_ci(base_flags, new_flags, z: float = 1.959963984540054) -> tuple[float, float]:
    """
    Newcombe (1998) Method 10 Wilson-score 95% CI for paired binary difference (p_new - p_base).
    Unlike naive bootstrap, never collapses to [0, 0] when all n observed differences are zero!
    """
    n = len(base_flags)
    if n == 0:
        return (0.0, 0.0)
    a = sum(1 for b, c in zip(base_flags, new_flags) if b == 1 and c == 1)
    b = sum(1 for b, c in zip(base_flags, new_flags) if b == 1 and c == 0)  # r2w
    c = sum(1 for b, c in zip(base_flags, new_flags) if b == 0 and c == 1)  # w2r
    d = sum(1 for b, c in zip(base_flags, new_flags) if b == 0 and c == 0)

    def _wilson(k: int) -> tuple[float, float]:
        p = k / n
        denom = 1.0 + (z * z) / n
        center = (p + (z * z) / (2.0 * n)) / denom
        half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
        return max(0.0, center - half), min(1.0, center + half)

    p1 = (a + c) / n  # new
    p2 = (a + b) / n  # base
    l1, u1 = _wilson(a + c)
    l2, u2 = _wilson(a + b)

    # Correlation phi between paired binary outcomes (Newcombe 1998 eq. 10)
    denom_phi = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    if denom_phi > 0:
        num = a * d - b * c
        # Apply continuity-style damping per Newcombe Method 10 when num > 0
        phi = max(0.0, (abs(num) - n / 2.0)) / denom_phi if num > 0 else num / denom_phi
    else:
        phi = 0.0

    dl1, du1 = p1 - l1, u1 - p1
    dl2, du2 = p2 - l2, u2 - p2
    delta = p1 - p2
    lo = delta - math.sqrt(max(0.0, dl1 * dl1 - 2.0 * phi * dl1 * du2 + du2 * du2))
    hi = delta + math.sqrt(max(0.0, du1 * du1 - 2.0 * phi * du1 * dl2 + dl2 * dl2))
    return (max(-1.0, lo), min(1.0, hi))


def compare_binary_flags(base_flags, new_flags, n_boot: int = 5000, seed: int = 42) -> dict:
    assert len(base_flags) == len(new_flags)
    n = len(base_flags)
    c_base = int(sum(base_flags))
    c_new = int(sum(new_flags))
    acc_base = c_base / n
    acc_new = c_new / n
    delta = acc_new - acc_base
    w2r = sum(1 for a, b in zip(base_flags, new_flags) if a == 0 and b == 1)
    r2w = sum(1 for a, b in zip(base_flags, new_flags) if a == 1 and b == 0)
    p_val = exact_mcnemar_p(w2r, r2w)
    ci_lo, ci_hi = paired_bootstrap_ci(base_flags, new_flags, n_boot=n_boot, seed=seed)
    w_lo, w_hi = newcombe_paired_ci(base_flags, new_flags)
    err = relative_error_reduction(acc_base, acc_new)
    return {
        "n": n,
        "base_correct": c_base,
        "new_correct": c_new,
        "base_acc": round(acc_base, 5),
        "new_acc": round(acc_new, 5),
        "delta_acc": round(delta, 5),
        "err": round(err, 5),
        "w2r": w2r,
        "r2w": r2w,
        "mcnemar_p": round(p_val, 6),
        "ci95_lo": round(ci_lo, 5),
        "ci95_hi": round(ci_hi, 5),
        "wilson_ci95_lo": round(w_lo, 5),
        "wilson_ci95_hi": round(w_hi, 5),
        "sig_05": bool(p_val < 0.05),
    }


def compare_chunk_nlls(base_nlls, new_nlls) -> dict:
    b = np.asarray(base_nlls, dtype=np.float64)
    a = np.asarray(new_nlls, dtype=np.float64)
    d = a - b  # negative = improvement
    base_mean = float(b.mean())
    new_mean = float(a.mean())
    d_mean = float(d.mean())
    d_se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0
    z = d_mean / d_se if d_se > 1e-12 else 0.0
    wins = int((d < 0).sum())
    losses = int((d > 0).sum())
    sign_p = exact_mcnemar_p(wins, losses)
    return {
        "chunks": int(len(d)),
        "base_nll": round(base_mean, 5),
        "new_nll": round(new_mean, 5),
        "delta_nll": round(d_mean, 5),
        "base_ppl": round(math.exp(base_mean), 4),
        "new_ppl": round(math.exp(new_mean), 4),
        "delta_ppl": round(math.exp(new_mean) - math.exp(base_mean), 4),
        "rel_ppl_pct": round((math.exp(new_mean) / math.exp(base_mean) - 1.0) * 100.0, 3),
        "chunks_improved": wins,
        "chunks_worsened": losses,
        "sign_p": round(sign_p, 6),
        "paired_z": round(z, 3),
    }
