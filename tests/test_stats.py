"""Analytical unit tests for SautiLM-Eval statistical inference and Shannon entropy module."""

import math
import unittest

from src.stats import (
    binary_outcome_entropy,
    bootstrap_ci,
    expected_calibration_error,
    hallucination_auroc_and_aurc,
    holm_bonferroni,
    mcnemar_exact,
    paired_permutation_test,
    token_shannon_entropy_from_logprobs,
    wilson_ci,
)


class TestStatsAndEntropy(unittest.TestCase):
    def test_wilson_ci_bounds_exact(self) -> None:
        # 8/8 = 100% -> Wilson 95% lower bound is ~67.56%, upper bound 100%
        w = wilson_ci(8, 8)
        self.assertEqual(w["rate_pct"], 100.0)
        self.assertAlmostEqual(w["ci_low_pct"], 67.56, delta=0.2)
        self.assertEqual(w["ci_high_pct"], 100.0)

        w0 = wilson_ci(0, 10)
        self.assertEqual(w0["rate_pct"], 0.0)
        self.assertEqual(w0["ci_low_pct"], 0.0)
        self.assertGreater(w0["ci_high_pct"], 25.0)

    def test_stratified_bootstrap_ci(self) -> None:
        vals = [10.0] * 20 + [90.0] * 20
        strata = ["A"] * 20 + ["B"] * 20
        b = bootstrap_ci(vals, n_resamples=2000, strata=strata, seed=7)
        # Every stratum is constant -> stratified bootstrap mean is identically 50.0
        self.assertEqual(b["mean"], 50.0)
        self.assertEqual(b["ci_low"], 50.0)
        self.assertEqual(b["ci_high"], 50.0)

    def test_mcnemar_exact_and_holm_bonferroni(self) -> None:
        # System A passes 20, System B passes 60 (40 gains, 0 regressions) -> p << 0.001
        a = [True] * 20 + [False] * 100
        b = [True] * 60 + [False] * 60
        mc = mcnemar_exact(a, b)
        self.assertEqual(mc["b_only_pass"], 40)
        self.assertEqual(mc["a_only_pass"], 0)
        self.assertLess(mc["p_value"], 1e-6)
        self.assertEqual(mc["cohen_g"], 0.5)

        adj = holm_bonferroni({"h1": 0.001, "h2": 0.02, "h3": 0.04})
        self.assertAlmostEqual(adj["h1"], 0.003, places=5)
        self.assertAlmostEqual(adj["h2"], 0.04, places=5)
        self.assertAlmostEqual(adj["h3"], 0.04, places=5)

    def test_paired_permutation_detects_clear_lift(self) -> None:
        a = [20.0 + (i % 5) for i in range(60)]
        b = [v + 15.0 for v in a]
        res = paired_permutation_test(a, b, n_perms=2000, seed=42)
        self.assertAlmostEqual(res["mean_delta"], 15.0, places=2)
        self.assertLess(res["p_value"], 0.002)

    def test_shannon_entropy_and_hallucination_auroc(self) -> None:
        # Uniform over 4 tokens -> log2(4) = 2.0 bits; deterministic 1 token -> 0.0 bits
        lp_uniform4 = [math.log(0.25)] * 4
        lp_certain = [math.log(0.9999), math.log(0.0001)]
        e_u = token_shannon_entropy_from_logprobs([lp_uniform4, lp_uniform4])
        e_c = token_shannon_entropy_from_logprobs([lp_certain])
        self.assertAlmostEqual(e_u["mean_entropy_bits"], 2.0, delta=1e-3)
        self.assertLess(e_c["mean_entropy_bits"], 0.01)

        # Perfect separation: low entropy = correct, high entropy = wrong -> AUROC = 1.0
        au = hallucination_auroc_and_aurc(
            entropies=[0.1, 0.2, 0.3, 1.5, 2.0, 2.5],
            is_correct=[True, True, True, False, False, False],
        )
        self.assertEqual(au["auroc"], 1.0)
        self.assertEqual(au["selective_accuracy_by_coverage"]["cov_40pct"], 100.0)
        self.assertEqual(binary_outcome_entropy(0.5), 1.0)
        self.assertEqual(binary_outcome_entropy(1.0), 0.0)
        self.assertEqual(expected_calibration_error([0.9, 0.9], [True, True]), 0.1)


if __name__ == "__main__":
    unittest.main()
