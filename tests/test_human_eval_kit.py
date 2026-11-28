"""Unit tests for Blind Native Human Evaluation Kit (ISP Bunia / Dr Lokpari)."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from src.human_eval_kit import (
    cohens_kappa,
    export_blind_human_eval_sheet,
    score_completed_human_eval,
    spearman_rho,
)


class TestHumanEvalKit(unittest.TestCase):
    def test_cohens_kappa_and_spearman_rho(self) -> None:
        self.assertEqual(cohens_kappa([1, 2, 3, 1, 2, 3], [1, 2, 3, 1, 2, 3]), 1.0)
        self.assertAlmostEqual(spearman_rho([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]), 1.0, places=4)
        self.assertAlmostEqual(spearman_rho([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]), -1.0, places=4)

    def test_blind_export_and_unblind_scoring_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            bench = tdir / "bench.jsonl"
            items = []
            for st in ("A_pair", "B_glot"):
                for i in range(4):
                    items.append({
                        "id": f"{st}-{i}",
                        "stratum": st,
                        "prompt": f"Prompt {st} {i}",
                        "reference": f"Ref {st} {i}",
                    })
            bench.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

            r1 = tdir / "sys1.jsonl"
            r2 = tdir / "sys2.jsonl"
            r1.write_text(
                "\n".join(json.dumps({"id": x["id"], "response": "GOOD", "semantic_accuracy": 100.0, "chrf_pp": 80.0}) for x in items) + "\n",
                encoding="utf-8",
            )
            r2.write_text(
                "\n".join(json.dumps({"id": x["id"], "response": "BAD", "semantic_accuracy": 0.0, "chrf_pp": 10.0}) for x in items) + "\n",
                encoding="utf-8",
            )

            exp = export_blind_human_eval_sheet(
                {"sautilm_sovereign": r1, "qwen3_zerorag": r2},
                benchmark_path=bench,
                out_dir=tdir / "out",
                per_stratum=3,
                seed=42,
            )
            self.assertEqual(exp["num_items"], 6)
            self.assertEqual(exp["num_rows"], 12)

            # Simulate two human raters filling the blinded CSV deterministically based on response text
            csv_in = Path(exp["csv_path"])
            rater1 = tdir / "rater1.csv"
            rater2 = tdir / "rater2.csv"
            for r_out in (rater1, rater2):
                with open(csv_in, "r", encoding="utf-8-sig") as fin, open(r_out, "w", encoding="utf-8-sig", newline="") as fout:
                    reader = csv.DictReader(fin)
                    writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
                    writer.writeheader()
                    for row in reader:
                        score = "3" if row["system_response"] == "GOOD" else "1"
                        row["score_tones_1_to_3"] = score
                        row["score_meaning_1_to_3"] = score
                        row["score_naturalness_1_to_3"] = score
                        writer.writerow(row)

            res = score_completed_human_eval(
                [rater1, rater2],
                Path(exp["key_path"]),
                auto_run_files={"sautilm_sovereign": r1, "qwen3_zerorag": r2},
            )
            self.assertEqual(res["systems"]["sautilm_sovereign"]["meaning"]["mean"], 3.0)
            self.assertEqual(res["systems"]["qwen3_zerorag"]["meaning"]["mean"], 1.0)
            self.assertEqual(res["inter_annotator_agreement"]["cohen_kappa_meaning"], 1.0)
            self.assertEqual(res["automatic_metric_correlation"]["spearman_human_meaning_vs_semantic_acc"], 1.0)


if __name__ == "__main__":
    unittest.main()
