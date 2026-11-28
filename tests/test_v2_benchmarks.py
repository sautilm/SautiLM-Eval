"""Strict integrity, zero-hint, and self-consistency unit tests for SautiLM-Eval v2 (N = 240)."""

from collections import Counter
import json
from pathlib import Path
import re
import unittest

from src.build_v2_benchmarks import (
    BENCHMARK_DIR,
    DEFAULT_LEXICON_PATH,
    build_and_freeze_v2_benchmarks,
    strip_tones,
)
from src.metrics import evaluate_semantic_accuracy


class TestV2Benchmarks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.summary = build_and_freeze_v2_benchmarks()
        cls.bb_items = [
            json.loads(line)
            for line in (BENCHMARK_DIR / "bbadha_eval_v2.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.dom_items = [
            json.loads(line)
            for line in (BENCHMARK_DIR / "domain_eval_v3.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.blocklist = json.loads(
            (BENCHMARK_DIR / "eval_blocklist_hashes.json").read_text(encoding="utf-8")
        )

    def test_exact_counts_and_stratification(self) -> None:
        self.assertEqual(len(self.bb_items), 120)
        self.assertEqual(len(self.dom_items), 120)

        bb_strata = Counter(it["stratum"] for it in self.bb_items)
        self.assertEqual(len(bb_strata), 6)
        for st, cnt in bb_strata.items():
            self.assertEqual(cnt, 20, f"Bbadha stratum {st} expected 20, got {cnt}")

        dom_counts = Counter(it["domain"] for it in self.dom_items)
        self.assertEqual(dom_counts, {"STEM": 30, "Ius": 30, "Med": 30, "Agri": 30})

        split_counts = Counter(it["split_tag"] for it in self.bb_items)
        self.assertEqual(split_counts["unseen_headword_oov"], 40)
        self.assertEqual(split_counts["negative_abstention"], 20)
        self.assertEqual(split_counts["heldout_unseen_prompt"], 60)

    def test_unique_ids_prompts_and_blocklist(self) -> None:
        all_items = self.bb_items + self.dom_items
        ids = [it["id"] for it in all_items]
        prompts = [it["prompt"].strip().lower() for it in all_items]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate item IDs detected")
        self.assertEqual(len(prompts), len(set(prompts)), "Duplicate prompts detected")
        self.assertEqual(self.blocklist["total_prompt_hashes"], 240)
        self.assertGreaterEqual(len(self.blocklist["oov_reserved_headwords_exact"]), 40)

    def test_every_reference_passes_its_own_strict_semantic_checks(self) -> None:
        for it in self.bb_items + self.dom_items:
            score, details = evaluate_semantic_accuracy(
                it["reference"],
                semantic_checks=it.get("semantic_checks", []),
                forbidden_patterns=it.get("forbidden_patterns", []),
            )
            self.assertTrue(
                details["semantic_pass"],
                f"Reference failed own semantic_checks on {it['id']}: {details} | ref={it['reference']}",
            )
            self.assertEqual(score, 100.0, f"Reference score != 100 on {it['id']}")

    def test_zero_parenthetical_answer_leakage_in_prompts(self) -> None:
        # Ensure no numeric answer or exact target Bbadha word is leaked inside parentheses in prompts
        for it in self.dom_items:
            prompt = it["prompt"]
            for paren in re.findall(r"\(([^)]+)\)", prompt):
                # Never leak computed answers like '(U=30 V)', '(350 mg par prise)', '(chacun)', '(usufruit)', '(AUSCGIE)'
                self.assertNotRegex(
                    paren,
                    r"=\s*\d+|\b\d{2,4}\s*mg\s*(?:par\s+prise|/\s*prise)|chacun|usufruit|auscgie",
                    f"Potential answer leakage in prompt {it['id']}: ({paren})",
                )

    def test_stratum_e_pseudo_words_do_not_exist_in_lexicon(self) -> None:
        lex = json.loads(DEFAULT_LEXICON_PATH.read_text(encoding="utf-8"))
        plain_lex = {strip_tones(str(e.get("bbadha") or "")).replace("'", "") for e in lex}
        for it in self.bb_items:
            if it["stratum"] == "E_negative_abstention_nonwords":
                m = re.search(r'"([^"]+)"', it["prompt"])
                self.assertIsNotNone(m)
                pw = strip_tones(m.group(1)).replace("'", "")
                self.assertNotIn(pw, plain_lex, f"Pseudo-word {m.group(1)} collided with real lexicon!")


if __name__ == "__main__":
    unittest.main()
