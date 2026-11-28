"""
Publication-Grade Statistical Inference & Token-Level Shannon Entropy Module for SautiLM-Eval v2.

Implements:
- Wilson Score 95% Confidence Intervals (exact for binary proportions near 0% or 100%)
- Stratified Non-Parametric Bootstrap 95% CIs (B = 10,000 resamples)
- Exact McNemar's Test for paired binary pass/fail comparisons (+ Cohen's g & Odds Ratio)
- Two-Sided Paired Permutation Test (10,000 sign flips) for continuous chrF++ / BLEU-4 / semantic scores
- Holm-Bonferroni multiple-comparison p-value adjustment
- Exact Token-Level Predictive Shannon Entropy H_t (bits/token) from llama-server `top_logprobs`
- Hallucination Detection AUROC (Mann-Whitney U) & Risk-Coverage Curve (AURC)
- Expected Calibration Error (ECE) & Binary Outcome Entropy H_b(p)
"""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Dict[str, float]:
    """Exact Wilson score confidence interval for binomial proportion k / n (returned in 0..100%)."""
    if n <= 0:
        return {"k": 0, "n": 0, "rate_pct": 0.0, "ci_low_pct": 0.0, "ci_high_pct": 0.0}
    p = max(0.0, min(1.0, k / n))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return {
        "k": int(k),
        "n": int(n),
        "rate_pct": round(p * 100.0, 2),
        "ci_low_pct": round(lo * 100.0, 2),
        "ci_high_pct": round(hi * 100.0, 2),
    }


def binary_outcome_entropy(p: float) -> float:
    """Binary Shannon entropy H_b(p) in bits (0.0 at certainty 0 or 1; 1.0 at maximum uncertainty 0.5)."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return round(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)), 4)


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
    strata: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Stratified (when strata given) or standard percentile bootstrap 95% CI + median & IQR."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {
            "n": 0, "mean": 0.0, "std": 0.0, "median": 0.0, "iqr": 0.0,
            "ci_low": 0.0, "ci_high": 0.0,
        }
    mean_v = sum(vals) / n
    std_v = statistics.stdev(vals) if n > 1 else 0.0
    sorted_vals = sorted(vals)
    med_v = statistics.median(sorted_vals)
    q1 = sorted_vals[int(0.25 * (n - 1))]
    q3 = sorted_vals[int(0.75 * (n - 1))]

    if n == 1:
        return {
            "n": 1, "mean": round(mean_v, 3), "std": 0.0, "median": round(med_v, 3),
            "iqr": 0.0, "ci_low": round(mean_v, 3), "ci_high": round(mean_v, 3),
        }

    try:
        import numpy as np  # type: ignore

        np_rng = np.random.default_rng(seed)
        if strata is not None and len(strata) == n:
            groups: Dict[str, List[float]] = defaultdict(list)
            for v, s in zip(vals, strata):
                groups[str(s)].append(v)
            acc_arr = np.zeros(n_resamples, dtype=np.float64)
            for g in groups.values():
                arr_g = np.asarray(g, dtype=np.float64)
                m = len(arr_g)
                idx = np_rng.integers(0, m, size=(n_resamples, m))
                acc_arr += arr_g[idx].sum(axis=1)
            boot_arr = np.sort(acc_arr / n)
        else:
            arr = np.asarray(vals, dtype=np.float64)
            idx = np_rng.integers(0, n, size=(n_resamples, n))
            boot_arr = np.sort(arr[idx].mean(axis=1))
        lo_idx = max(0, int(math.floor((alpha / 2.0) * n_resamples)))
        hi_idx = min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1)
        ci_lo = float(boot_arr[lo_idx])
        ci_hi = float(boot_arr[hi_idx])
    except ImportError:
        rng = random.Random(seed)
        boot_means: List[float] = []
        if strata is not None and len(strata) == n:
            groups = defaultdict(list)
            for v, s in zip(vals, strata):
                groups[str(s)].append(v)
            group_lists = list(groups.values())
            for _ in range(n_resamples):
                acc = 0.0
                for g in group_lists:
                    m = len(g)
                    for _i in range(m):
                        acc += g[rng.randrange(m)]
                boot_means.append(acc / n)
        else:
            for _ in range(n_resamples):
                acc = 0.0
                for _i in range(n):
                    acc += vals[rng.randrange(n)]
                boot_means.append(acc / n)
        boot_means.sort()
        lo_idx = max(0, int(math.floor((alpha / 2.0) * n_resamples)))
        hi_idx = min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1)
        ci_lo = boot_means[lo_idx]
        ci_hi = boot_means[hi_idx]

    return {
        "n": n,
        "mean": round(mean_v, 3),
        "std": round(std_v, 3),
        "median": round(med_v, 3),
        "iqr": round(q3 - q1, 3),
        "ci_low": round(ci_lo, 3),
        "ci_high": round(ci_hi, 3),
    }


def mcnemar_exact(passes_a: Sequence[bool], passes_b: Sequence[bool]) -> Dict[str, Any]:
    """
    Exact two-sided binomial McNemar's test on paired binary outcomes (System A vs System B).
    - b: A passed, B failed
    - c: A failed, B passed (positive lift for B when c > b)
    """
    if len(passes_a) != len(passes_b):
        raise ValueError("passes_a and passes_b must have identical length")
    n = len(passes_a)
    both_pass = sum(1 for a, b in zip(passes_a, passes_b) if a and b)
    both_fail = sum(1 for a, b in zip(passes_a, passes_b) if (not a) and (not b))
    a_only = sum(1 for a, b in zip(passes_a, passes_b) if a and (not b))  # b
    b_only = sum(1 for a, b in zip(passes_a, passes_b) if (not a) and b)  # c
    disc = a_only + b_only

    if disc == 0:
        p_val = 1.0
        cohen_g = 0.0
        odds_ratio: Optional[float] = 1.0
    else:
        k_min = min(a_only, b_only)
        # Exact two-sided binomial tail probability with p = 0.5
        tail = sum(math.comb(disc, i) for i in range(k_min + 1)) / (2.0**disc)
        p_val = min(1.0, 2.0 * tail)
        cohen_g = (b_only / disc) - 0.5
        odds_ratio = (b_only / a_only) if a_only > 0 else float("inf")

    delta_pct = ((sum(passes_b) - sum(passes_a)) / n * 100.0) if n > 0 else 0.0
    return {
        "n": n,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "a_only_pass": a_only,
        "b_only_pass": b_only,
        "discordant": disc,
        "delta_pct": round(delta_pct, 2),
        "p_value": round(p_val, 6),
        "cohen_g": round(cohen_g, 4),
        "odds_ratio": round(odds_ratio, 3) if odds_ratio is not None and math.isfinite(odds_ratio) else "inf",
    }


def paired_permutation_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_perms: int = 10_000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Two-sided exact/Monte-Carlo paired permutation test on per-item deltas (B - A),
    plus 95% bootstrap CI on the mean paired difference. Standard in ACL / MT evaluation.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have identical length")
    n = len(scores_a)
    if n == 0:
        return {"n": 0, "mean_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}

    deltas = [float(b) - float(a) for a, b in zip(scores_a, scores_b)]
    obs_mean = sum(deltas) / n
    abs_obs = abs(obs_mean)
    if abs_obs == 0.0:
        return {"n": n, "mean_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}

    try:
        import numpy as np  # type: ignore

        np_rng = np.random.default_rng(seed)
        d_arr = np.asarray(deltas, dtype=np.float64)
        signs = np_rng.choice(np.array([-1.0, 1.0]), size=(n_perms, n))
        perm_means = np.abs((signs @ d_arr) / n)
        extreme = int(np.sum(perm_means >= abs_obs - 1e-12))
    except ImportError:
        rng = random.Random(seed)
        extreme = 0
        for _ in range(n_perms):
            s = 0.0
            for d in deltas:
                s += d if rng.getrandbits(1) else -d
            if abs(s / n) >= abs_obs - 1e-12:
                extreme += 1
    p_val = (extreme + 1) / (n_perms + 1)
    delta_ci = bootstrap_ci(deltas, n_resamples=n_perms, seed=seed + 1)
    return {
        "n": n,
        "mean_delta": round(obs_mean, 3),
        "ci_low": delta_ci["ci_low"],
        "ci_high": delta_ci["ci_high"],
        "p_value": round(p_val, 6),
    }


def holm_bonferroni(p_values: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni step-down family-wise error rate adjustment."""
    if not p_values:
        return {}
    m = len(p_values)
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for rank, (key, p) in enumerate(ordered):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[key] = round(running_max, 6)
    return adjusted


def token_shannon_entropy_from_logprobs(
    top_logprobs_per_token: Sequence[Sequence[float]],
) -> Dict[str, float]:
    """
    Computes exact predictive Shannon entropy H_t (in bits/token) across generated tokens
    using top-k log-probabilities returned by llama-server (`logprobs=True, top_logprobs=20`).
    """
    token_entropies: List[float] = []
    chosen_nlls: List[float] = []
    for lp_list in top_logprobs_per_token:
        valid = [float(x) for x in lp_list if x is not None and math.isfinite(float(x))]
        if not valid:
            continue
        # Convert logprobs (natural log) to normalized probability distribution over top-k + tail mass
        probs_raw = [math.exp(lp) for lp in valid]
        total_p = sum(probs_raw)
        if total_p <= 0.0:
            continue
        # If top-k covers < 1.0, normalize over top-k (standard truncated entropy lower bound)
        probs = [p / total_p for p in probs_raw]
        h_t = -sum(p * math.log2(p) for p in probs if p > 0.0)
        token_entropies.append(h_t)
        chosen_nlls.append(-valid[0])

    if not token_entropies:
        return {
            "num_tokens": 0,
            "mean_entropy_bits": 0.0,
            "max_entropy_bits": 0.0,
            "p90_entropy_bits": 0.0,
            "first5_entropy_bits": 0.0,
            "mean_nll": 0.0,
        }
    s_ent = sorted(token_entropies)
    p90 = s_ent[min(len(s_ent) - 1, int(0.90 * len(s_ent)))]
    first5 = token_entropies[: min(5, len(token_entropies))]
    return {
        "num_tokens": len(token_entropies),
        "mean_entropy_bits": round(sum(token_entropies) / len(token_entropies), 4),
        "max_entropy_bits": round(max(token_entropies), 4),
        "p90_entropy_bits": round(p90, 4),
        "first5_entropy_bits": round(sum(first5) / len(first5), 4),
        "mean_nll": round(sum(chosen_nlls) / len(chosen_nlls), 4),
    }


def hallucination_auroc_and_aurc(
    entropies: Sequence[float],
    is_correct: Sequence[bool],
) -> Dict[str, Any]:
    """
    Evaluates predictive Shannon entropy as an unsupervised hallucination / error detector:
    - AUROC: probability that an incorrect response has higher entropy than a correct response (Mann-Whitney U).
    - Selective Risk-Coverage curve & AURC: accuracy when abstaining on the highest-entropy fraction.
    """
    if len(entropies) != len(is_correct) or not entropies:
        return {"n": 0, "auroc": None, "aurc": None, "selective_accuracy_by_coverage": {}}

    n = len(entropies)
    wrong_ent = [float(h) for h, ok in zip(entropies, is_correct) if not ok]
    right_ent = [float(h) for h, ok in zip(entropies, is_correct) if ok]

    auroc: Optional[float] = None
    if wrong_ent and right_ent:
        wins = 0.0
        for hw in wrong_ent:
            for hr in right_ent:
                if hw > hr:
                    wins += 1.0
                elif hw == hr:
                    wins += 0.5
        auroc = round(wins / (len(wrong_ent) * len(right_ent)), 4)

    # Sort ascending by entropy (lowest uncertainty = accepted first)
    ordered = sorted(zip(entropies, is_correct), key=lambda x: float(x[0]))
    risks: List[float] = []
    cum_err = 0
    for idx, (_h, ok) in enumerate(ordered, start=1):
        if not ok:
            cum_err += 1
        risks.append(cum_err / idx)
    aurc = round(sum(risks) / len(risks), 4)

    sel_acc: Dict[str, float] = {}
    for cov in (100, 80, 60, 40):
        k = max(1, int(round(n * cov / 100.0)))
        acc = sum(1 for _h, ok in ordered[:k] if ok) / k
        sel_acc[f"cov_{cov}pct"] = round(acc * 100.0, 2)

    return {
        "n": n,
        "n_correct": len(right_ent),
        "n_incorrect": len(wrong_ent),
        "mean_entropy_correct_bits": round(sum(right_ent) / len(right_ent), 4) if right_ent else None,
        "mean_entropy_incorrect_bits": round(sum(wrong_ent) / len(wrong_ent), 4) if wrong_ent else None,
        "auroc": auroc,
        "aurc": aurc,
        "selective_accuracy_by_coverage": sel_acc,
    }


def expected_calibration_error(
    confidences: Sequence[float],
    is_correct: Sequence[bool],
    n_bins: int = 10,
) -> float:
    """Computes standard L1 Expected Calibration Error (ECE in 0..1)."""
    if len(confidences) != len(is_correct) or not confidences:
        return 0.0
    n = len(confidences)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        members = [
            (float(c), bool(ok))
            for c, ok in zip(confidences, is_correct)
            if (lo <= float(c) < hi) or (b == n_bins - 1 and float(c) == 1.0)
        ]
        if not members:
            continue
        avg_conf = sum(c for c, _ in members) / len(members)
        avg_acc = sum(1.0 for _, ok in members if ok) / len(members)
        ece += (len(members) / n) * abs(avg_acc - avg_conf)
    return round(ece, 4)
