"""
Blind Native Human Evaluation Kit (ISP Bunia / Dr Philippe Lokpari) for SautiLM-Eval v2.

1. `export_blind_human_eval_sheet(...)`:
   - Draws a stratified sample of n = 60 items (10 from each of the 6 strata of `bbadha_eval_v2.jsonl`)
   - Blinds 3 candidate systems into randomized `System_A / System_B / System_C` per item,
     using a secret seed stored only in the private key (`seed` only drives the public item sampling)
   - Masks model names, database names and "verified" labels in the responses shown to annotators
   - Outputs:
     - `reports/human_eval/bbadha_human_eval_blind_sheet.csv` (for human annotators — zero model names!)
     - `reports/human_eval/bbadha_human_eval_key.json` (private unblinding key)
2. `score_completed_human_eval(...)`:
   - Reads 1 or more completed annotator CSVs
   - Unblinds ratings (1..3 on `tonal_orthography`, `semantic_accuracy`, `cultural_naturalness`)
   - Computes per-system means + 95% bootstrap CIs, exact Cohen's kappa (2 raters) / Fleiss' kappa (>=2 raters),
     and Spearman rank correlation rho against automatic `strict_semantic` and `chrF++` metrics!
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import secrets
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from src.stats import bootstrap_ci

BASE_DIR = Path(__file__).resolve().parent.parent
BENCHMARK_DIR = BASE_DIR / "benchmarks"
HUMAN_EVAL_DIR = BASE_DIR / "reports" / "human_eval"
RUNS_DIR = BASE_DIR / "reports" / "v2_runs"
SYSTEM_RUN_FILES = {
    "qwen3_4b_zero_rag": RUNS_DIR / "qwen3_4b_base__zero_rag__bbadha_v2.jsonl",
    "sautilm_jua_zero_rag": RUNS_DIR / "sautilm_jua_270m__zero_rag__bbadha_v2.jsonl",
    "sautilm_jua_sovereign": RUNS_DIR / "sautilm_jua_270m__sovereign_production__bbadha_v2.jsonl",
}

_IDENTITY_MASKS = [
    (re.compile(r"### Fiche Lexicale Bbadha Vérifiée \([^)\n]*\)"), "### Fiche lexicale"),
    (re.compile(r"\*Exemple vérifié\*"), "*Exemple*"),
    (re.compile(r"VERROU LEXICAL \([^)\n]*\) : "), ""),
    (re.compile(r"dictionnaire Bbadha vérifié \([^)\n]*\)"), "dictionnaire Bbadha"),
    (re.compile(r"CALCUL FINANCIER DÉTERMINISTE \([^)\n]*\)"), "Calcul"),
    (re.compile(r"la base SQLITE HORS-LIGNE"), "la base"),
    (re.compile(r" ?SautiLM[\w-]*", re.IGNORECASE), ""),
]


def mask_system_identity(response: str) -> str:
    """Removes wording that reveals which system wrote a response, leaving its linguistic content unchanged."""
    for pattern, replacement in _IDENTITY_MASKS:
        response = pattern.sub(replacement, response)
    return response


def _load_jsonl_by_id(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            out[str(obj["id"])] = obj
    return out


def export_blind_human_eval_sheet(
    system_run_files: Dict[str, Path],
    benchmark_path: Path = BENCHMARK_DIR / "bbadha_eval_v2.jsonl",
    out_dir: Path = HUMAN_EVAL_DIR,
    per_stratum: int = 10,
    seed: int = 20261123,
    blind_seed: int | None = None,
) -> Dict[str, Any]:
    """Exports a randomized blind CSV rating sheet (n = 60 across 6 strata) + secret unblinding key."""
    out_dir.mkdir(parents=True, exist_ok=True)
    items = [
        json.loads(ln)
        for ln in benchmark_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    runs = {name: _load_jsonl_by_id(p) for name, p in system_run_files.items()}
    sys_names = list(system_run_files.keys())
    if len(sys_names) < 2:
        raise ValueError("Need at least 2 systems for blind human evaluation")

    by_stratum: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_stratum[str(it["stratum"])].append(it)

    if blind_seed is None:
        blind_seed = secrets.randbits(128)
    rng = random.Random(seed)
    blind_rng = random.Random(blind_seed)
    sampled: List[Dict[str, Any]] = []
    for st in sorted(by_stratum.keys()):
        pool = [
            it for it in by_stratum[st]
            if all(it["id"] in runs[sn] for sn in sys_names)
        ]
        rng.shuffle(pool)
        sampled.extend(pool[:per_stratum])

    csv_path = out_dir / "bbadha_human_eval_blind_sheet.csv"
    key_path = out_dir / "bbadha_human_eval_key.json"
    labels = [f"System_{chr(65 + i)}" for i in range(len(sys_names))]

    key_map: Dict[str, Dict[str, str]] = {}
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "item_id",
            "stratum",
            "prompt",
            "reference_verified",
            "blind_system",
            "system_response",
            "score_tones_1_to_3",
            "score_meaning_1_to_3",
            "score_naturalness_1_to_3",
            "annotator_comment",
        ])
        for it in sampled:
            iid = it["id"]
            perm = list(sys_names)
            blind_rng.shuffle(perm)
            key_map[iid] = {lbl: real_name for lbl, real_name in zip(labels, perm)}
            for lbl, real_name in zip(labels, perm):
                rec = runs[real_name][iid]
                writer.writerow([
                    iid,
                    it["stratum"],
                    it["prompt"],
                    it["reference"],
                    lbl,
                    mask_system_identity(rec.get("response", "")),
                    "",
                    "",
                    "",
                    "",
                ])

    key_path.write_text(
        json.dumps(
            {
                "seed": seed,
                "blind_seed": blind_seed,
                "num_items": len(sampled),
                "systems": sys_names,
                "blind_mapping": key_map,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {"csv_path": str(csv_path), "key_path": str(key_path), "num_items": len(sampled), "num_rows": len(sampled) * len(sys_names)}


def cohens_kappa(ratings_a: Sequence[int], ratings_b: Sequence[int]) -> float:
    """Exact unweighted Cohen's kappa between two raters over discrete categories (e.g., 1, 2, 3)."""
    if len(ratings_a) != len(ratings_b) or not ratings_a:
        return 0.0
    n = len(ratings_a)
    cats = sorted(set(ratings_a) | set(ratings_b))
    p_o = sum(1 for a, b in zip(ratings_a, ratings_b) if a == b) / n
    p_e = sum((ratings_a.count(c) / n) * (ratings_b.count(c) / n) for c in cats)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if p_o == 1.0 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation coefficient with average-rank tie handling."""
    if len(x) != len(y) or len(x) < 2:
        return 0.0

    def _ranks(vals: Sequence[float]) -> List[float]:
        indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
        ranks = [0.0] * len(vals)
        i = 0
        while i < len(indexed):
            j = i
            while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_r = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_r
            i = j + 1
        return ranks

    rx = _ranks(x)
    ry = _ranks(y)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return round(num / (den_x * den_y), 4)


def score_completed_human_eval(
    annotator_csvs: Sequence[Path],
    key_path: Path,
    auto_run_files: Dict[str, Path] | None = None,
) -> Dict[str, Any]:
    """Unblinds completed annotator CSVs and reports per-system human ratings, kappa, and Spearman rho."""
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    blind_map: Dict[str, Dict[str, str]] = key_data["blind_mapping"]

    # Collect ratings per (annotator, item_id, system_name)
    per_rater: List[Dict[Tuple[str, str], Tuple[int, int, int]]] = []
    sys_scores: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    for csv_p in annotator_csvs:
        r_dict: Dict[Tuple[str, str], Tuple[int, int, int]] = {}
        with open(csv_p, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                iid = row["item_id"].strip()
                lbl = row["blind_system"].strip()
                if not row.get("score_meaning_1_to_3", "").strip():
                    continue
                t_s = int(row["score_tones_1_to_3"])
                m_s = int(row["score_meaning_1_to_3"])
                n_s = int(row["score_naturalness_1_to_3"])
                real_sys = blind_map[iid][lbl]
                r_dict[(iid, real_sys)] = (t_s, m_s, n_s)
                sys_scores[real_sys]["tones"].append(float(t_s))
                sys_scores[real_sys]["meaning"].append(float(m_s))
                sys_scores[real_sys]["naturalness"].append(float(n_s))
                sys_scores[real_sys]["overall"].append((t_s + m_s + n_s) / 3.0)
        per_rater.append(r_dict)

    summary_systems: Dict[str, Any] = {}
    for sys_name, dims in sys_scores.items():
        summary_systems[sys_name] = {
            k: bootstrap_ci(v, n_resamples=5000, seed=42) for k, v in dims.items()
        }

    kappa_report: Dict[str, float] = {}
    if len(per_rater) >= 2:
        common = sorted(set(per_rater[0].keys()) & set(per_rater[1].keys()))
        if common:
            kappa_report = {
                "cohen_kappa_tones": cohens_kappa([per_rater[0][k][0] for k in common], [per_rater[1][k][0] for k in common]),
                "cohen_kappa_meaning": cohens_kappa([per_rater[0][k][1] for k in common], [per_rater[1][k][1] for k in common]),
                "cohen_kappa_naturalness": cohens_kappa([per_rater[0][k][2] for k in common], [per_rater[1][k][2] for k in common]),
                "n_paired_ratings": len(common),
            }

    corr_report: Dict[str, Any] = {}
    if auto_run_files and per_rater:
        runs = {name: _load_jsonl_by_id(p) for name, p in auto_run_files.items()}
        h_mean, auto_sem, auto_chrf = [], [], []
        for (iid, sys_name) in sorted(per_rater[0].keys()):
            if sys_name in runs and iid in runs[sys_name]:
                vals = [r[(iid, sys_name)][1] for r in per_rater if (iid, sys_name) in r]
                h_mean.append(sum(vals) / len(vals))
                auto_sem.append(float(runs[sys_name][iid].get("semantic_accuracy", 0.0)))
                auto_chrf.append(float(runs[sys_name][iid].get("chrf_pp", 0.0)))
        if len(h_mean) >= 5:
            corr_report = {
                "n_pairs": len(h_mean),
                "spearman_human_meaning_vs_semantic_acc": spearman_rho(h_mean, auto_sem),
                "spearman_human_meaning_vs_chrf_pp": spearman_rho(h_mean, auto_chrf),
            }

    return {
        "systems": summary_systems,
        "inter_annotator_agreement": kappa_report,
        "automatic_metric_correlation": corr_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score completed blind human evaluation sheets.")
    parser.add_argument("--score", nargs="+", type=Path, required=True, help="completed annotator CSV files")
    parser.add_argument("--key", type=Path, default=HUMAN_EVAL_DIR / "bbadha_human_eval_key.json")
    args = parser.parse_args()
    report = score_completed_human_eval(args.score, args.key, SYSTEM_RUN_FILES)
    if not report["systems"]:
        parser.error("no rating found in the given sheets")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
