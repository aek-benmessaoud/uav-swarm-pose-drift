"""Shared paired-comparison statistics.

paired_details   two-sided paired Wilcoxon signed-rank test and Cliff's delta
                 with a paired-bootstrap 95 % percentile interval
paired_tost      paired two one-sided tests (t and Wilcoxon versions)
holm_bonferroni  Holm step-down adjustment
"""

import numpy as np
from scipy import stats


def paired_details(a, b, n_boot=5000, seed=20261025):
    """Paired Wilcoxon + Cliff's delta with paired-bootstrap CI."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    difference = a - b
    zero = np.abs(difference) < 1e-12
    n_eff = int(np.sum(~zero))
    if n_eff == 0:
        return {
            "p": 1.0, "n_eff": 0, "n_zero": int(np.sum(zero)),
            "delta": 0.0, "delta_low": 0.0, "delta_high": 0.0,
        }
    try:
        p = float(stats.wilcoxon(
            a, b, zero_method="wilcox"
        ).pvalue)
    except ValueError:
        p = 1.0

    def delta_of(x, y):
        if x.size == 0:
            return np.nan
        return float(
            (np.sum(x[:, None] > y[None, :])
             - np.sum(x[:, None] < y[None, :]))
            / (x.size * y.size)
        )

    delta = delta_of(a, b)
    if n_boot <= 0:
        return {
            "p": p, "n_eff": n_eff, "n_zero": int(np.sum(zero)),
            "delta": delta, "delta_low": np.nan, "delta_high": np.nan,
        }
    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        pick = rng.integers(0, len(a), len(a))
        samples[index] = delta_of(a[pick], b[pick])
    return {
        "p": p, "n_eff": n_eff, "n_zero": int(np.sum(zero)),
        "delta": delta,
        "delta_low": float(np.percentile(samples, 2.5)),
        "delta_high": float(np.percentile(samples, 97.5)),
    }


def holm_bonferroni(ps):
    n = len(ps)
    order = np.argsort(ps)
    out = [None] * n
    for rank, idx in enumerate(order):
        out[idx] = min(1.0, ps[idx] * (n - rank))
    # enforce monotonicity
    for i in range(n - 1, 0, -1):
        out[order[i - 1]] = min(out[order[i - 1]], out[order[i]])
    return out


def _tost_pvalues(differences, margin):
    """Return the paired t-TOST p-value and its two one-sided components."""
    differences = np.asarray(differences, dtype=float)
    n = len(differences)
    mean = float(np.mean(differences))
    standard_error = float(stats.sem(differences))
    if standard_error == 0:
        p_lower = 0.0 if mean > -margin else 1.0
        p_upper = 0.0 if mean < margin else 1.0
    else:
        df = n - 1
        lower_t = (mean + margin) / standard_error
        upper_t = (mean - margin) / standard_error
        p_lower = float(stats.t.sf(lower_t, df))
        p_upper = float(stats.t.cdf(upper_t, df))
    return max(p_lower, p_upper), p_lower, p_upper


def _wilcoxon_tost_pvalues(differences, margin):
    """Wilcoxon signed-rank TOST using shifted paired differences."""
    differences = np.asarray(differences, dtype=float)

    def one_sided(values, alternative):
        if np.all(np.abs(values) < 1e-12):
            return 1.0
        return float(
            stats.wilcoxon(
                values,
                alternative=alternative,
                zero_method="wilcox",
                method="auto",
            ).pvalue
        )

    p_lower = one_sided(differences + margin, "greater")
    p_upper = one_sided(differences - margin, "less")
    return max(p_lower, p_upper), p_lower, p_upper


def _mean_ci90(differences):
    differences = np.asarray(differences, dtype=float)
    mean = float(np.mean(differences))
    standard_error = float(stats.sem(differences))
    if standard_error == 0:
        return mean, mean
    critical_value = float(stats.t.ppf(0.95, len(differences) - 1))
    half_width = critical_value * standard_error
    return mean - half_width, mean + half_width


def paired_tost(a, b, margin, alpha=0.05):
    """Paired TOST (t-test and Wilcoxon versions); the t-test decides on disagreement."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 3:
        raise ValueError("paired TOST requires equal one-dimensional samples")
    if margin <= 0 or not 0 < alpha < 1:
        raise ValueError("margin must be positive and alpha must be in (0, 1)")

    differences = a - b
    shapiro_p = (
        1.0 if np.all(np.abs(differences - differences[0]) < 1e-12)
        else float(stats.shapiro(differences).pvalue)
    )
    t_p, _, _ = _tost_pvalues(differences, margin)
    wilcoxon_p, _, _ = _wilcoxon_tost_pvalues(differences, margin)
    selected_method = "wilcoxon" if shapiro_p < 0.05 else "paired_t"
    selected_p = wilcoxon_p if selected_method == "wilcoxon" else t_p
    alternative_method = (
        "paired_t" if selected_method == "wilcoxon" else "wilcoxon"
    )
    alternative_p = t_p if selected_method == "wilcoxon" else wilcoxon_p

    diverges = (selected_p < alpha) != (alternative_p < alpha)
    if diverges:
        selected_method = "paired_t"
        selected_p = t_p
        alternative_method = "wilcoxon"
        alternative_p = wilcoxon_p

    ci_low, ci_high = _mean_ci90(differences)
    return {
        "n": len(differences),
        "mean_diff": float(np.mean(differences)),
        "ci90_low": ci_low,
        "ci90_high": ci_high,
        "margin": float(margin),
        "p_tost_raw": float(selected_p),
        "equivalent": bool(selected_p < alpha),
        "method": selected_method,
        "method_alt": alternative_method,
        "p_tost_alt": float(alternative_p),
        "shapiro_p": shapiro_p,
    }
