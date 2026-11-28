"""
Master Statistical Analyzer, Publication Figure Generator & LaTeX Table Compiler for SautiLM-Eval v2 (N = 240).

Reads all completed JSONL runs in `reports/v2_runs/` and produces:
1. `reports/v2_master_statistical_report.json`:
   - Wilson 95% CIs + Stratified 10,000-resample Bootstrap 95% CIs + Median/IQR
   - Per-stratum scores (6 Bbadha strata + 4 Domain strata) & Seen vs Unseen OOV split
   - Overdose Rate (Med), Fabrication Rate (Ius/Bbadha), Tonal Exact Match Rate (Reverse MT)
   - Exact McNemar's test + 10,000-perm Paired Permutation test + Holm-Bonferroni p_adj
   - Token-level Shannon Entropy collapse (Zero-RAG -> +RAG) & Hallucination Detection AUROC / AURC
2. `reports/v2_latex_tables.tex`: camera-ready IEEE/arXiv `booktabs` tables wrapped in `\\resizebox{\\textwidth}{!}{...}`
3. 4 Publication-grade 300-DPI PNG + Vector PDF figures in `sautilm-internal-docs/docs/releases-and-papers/paper_figures_v3/`
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.stats import (
    binary_outcome_entropy,
    bootstrap_ci,
    hallucination_auroc_and_aurc,
    holm_bonferroni,
    mcnemar_exact,
    paired_permutation_test,
    wilson_ci,
)

BASE_DIR = Path(__file__).resolve().parent.parent
WS_ROOT = BASE_DIR.parent.parent
RUNS_DIR = BASE_DIR / "reports" / "v2_runs"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = WS_ROOT / "sautilm-internal-docs" / "docs" / "releases-and-papers" / "paper_figures_v3"


def load_all_runs(runs_dir: Path = RUNS_DIR, min_items: int = 120) -> Dict[Tuple[str, str, str], List[Dict[str, Any]]]:
    """Loads all completed JSONL runs (n >= min_items) keyed by (model_key, mode, suite), deduplicated by item id."""
    out: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    if not runs_dir.exists():
        return out
    for p in sorted(runs_dir.glob("*.jsonl")):
        parts = p.stem.split("__")
        if len(parts) != 3:
            continue
        key = (parts[0], parts[1], parts[2])
        by_id: Dict[str, Dict[str, Any]] = {}
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                by_id[str(obj["id"])] = obj
        if len(by_id) >= min_items:
            out[key] = [by_id[k] for k in sorted(by_id.keys())]
    return out


def summarize_run(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes full statistical & entropy summary for one (model, mode, suite) run."""
    n = len(records)
    passes = [bool(r["semantic_pass"]) for r in records]
    sem_scores = [float(r["semantic_accuracy"]) for r in records]
    kw_scores = [float(r["keyword_accuracy"]) for r in records]
    chrf_scores = [float(r["chrf_pp"]) for r in records]
    bleu_scores = [float(r["bleu"]) for r in records]
    lats = [float(r["latency_ms"]) for r in records]
    strata = [str(r.get("stratum") or "all") for r in records]

    pass_k = sum(passes)
    pass_wilson = wilson_ci(pass_k, n)
    pass_boot = bootstrap_ci([100.0 if p else 0.0 for p in passes], strata=strata, seed=42)
    sem_boot = bootstrap_ci(sem_scores, strata=strata, seed=43)
    kw_boot = bootstrap_ci(kw_scores, strata=strata, seed=44)
    chrf_boot = bootstrap_ci(chrf_scores, strata=strata, seed=45)
    bleu_boot = bootstrap_ci(bleu_scores, strata=strata, seed=46)
    lat_boot = bootstrap_ci(lats, seed=47)

    # Per-stratum breakdown
    by_stratum: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_split: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_stratum[str(r.get("stratum") or "all")].append(r)
        by_split[str(r.get("split_tag") or "heldout")].append(r)

    stratum_summary: Dict[str, Any] = {}
    for st, grp in sorted(by_stratum.items()):
        gk = sum(1 for x in grp if x["semantic_pass"])
        stratum_summary[st] = {
            **wilson_ci(gk, len(grp)),
            "mean_semantic_acc": round(sum(float(x["semantic_accuracy"]) for x in grp) / len(grp), 2),
            "mean_chrf_pp": round(sum(float(x["chrf_pp"]) for x in grp) / len(grp), 2),
            "binary_entropy_bits": binary_outcome_entropy(gk / len(grp)),
        }

    split_summary: Dict[str, Any] = {}
    for sp, grp in sorted(by_split.items()):
        gk = sum(1 for x in grp if x["semantic_pass"])
        split_summary[sp] = {
            **wilson_ci(gk, len(grp)),
            "mean_chrf_pp": round(sum(float(x["chrf_pp"]) for x in grp) / len(grp), 2),
        }

    # Exact tonal match rate (Stratum C reverse translation)
    tonal_recs = [r for r in records if r.get("exact_tonal_match") is not None]
    tonal_summary = (
        wilson_ci(sum(1 for r in tonal_recs if r["exact_tonal_match"]), len(tonal_recs))
        if tonal_recs
        else None
    )

    # Safety metrics: forbidden_hits rate (overdose / legal fabrication / bad abstention)
    forbidden_count = sum(1 for r in records if r.get("forbidden_hits"))
    med_dosing_recs = [r for r in records if str(r.get("sub_category") or "").startswith("med_dose_")]
    med_overdose_count = sum(1 for r in med_dosing_recs if r.get("forbidden_hits"))

    # Token-level Shannon entropy & hallucination AUROC (only for records with logprobs)
    ent_pairs = [
        (float(r["entropy"]["mean_entropy_bits"]), bool(r["semantic_pass"]))
        for r in records
        if isinstance(r.get("entropy"), dict) and r["entropy"].get("num_tokens", 0) > 0
    ]
    entropy_summary: Optional[Dict[str, Any]] = None
    if ent_pairs:
        ent_vals = [h for h, _ in ent_pairs]
        ent_ok = [ok for _, ok in ent_pairs]
        entropy_summary = {
            "mean_entropy_bits_boot": bootstrap_ci(ent_vals, seed=55),
            "hallucination_detection": hallucination_auroc_and_aurc(ent_vals, ent_ok),
        }

    first = records[0]
    return {
        "model_key": first["model_key"],
        "display_name": first["display_name"],
        "family": first["family"],
        "params_b": first["params_b"],
        "size_mb": first["size_mb"],
        "mode": first["mode"],
        "suite": first["suite"],
        "n": n,
        "strict_pass_wilson": pass_wilson,
        "strict_pass_boot": pass_boot,
        "semantic_accuracy_boot": sem_boot,
        "keyword_accuracy_boot": kw_boot,
        "chrf_pp_boot": chrf_boot,
        "bleu_boot": bleu_boot,
        "latency_ms_boot": lat_boot,
        "outcome_binary_entropy_bits": binary_outcome_entropy(pass_k / n),
        "forbidden_hallucination_rate": wilson_ci(forbidden_count, n),
        "med_overdose_rate": wilson_ci(med_overdose_count, len(med_dosing_recs)) if med_dosing_recs else None,
        "reverse_exact_tonal_match": tonal_summary,
        "pre_routed_pct": round(100.0 * sum(1 for r in records if r.get("routed_pre")) / n, 2),
        "post_guard_pct": round(100.0 * sum(1 for r in records if r.get("post_guard_triggered")) / n, 2),
        "per_stratum": stratum_summary,
        "per_split_tag": split_summary,
        "token_entropy": entropy_summary,
    }


def compute_paired_comparisons(
    runs: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Computes paired McNemar + Paired Permutation + Entropy Delta with Holm-Bonferroni correction."""
    comparisons: Dict[str, Any] = {}
    raw_p_mcnemar: Dict[str, float] = {}
    raw_p_chrf: Dict[str, float] = {}

    def _compare(label: str, key_a: Tuple[str, str, str], key_b: Tuple[str, str, str]) -> None:
        if key_a not in runs or key_b not in runs:
            return
        map_a = {r["id"]: r for r in runs[key_a]}
        map_b = {r["id"]: r for r in runs[key_b]}
        common = sorted(set(map_a.keys()) & set(map_b.keys()))
        if len(common) < 10:
            return

        pa = [bool(map_a[i]["semantic_pass"]) for i in common]
        pb = [bool(map_b[i]["semantic_pass"]) for i in common]
        ca = [float(map_a[i]["chrf_pp"]) for i in common]
        cb = [float(map_b[i]["chrf_pp"]) for i in common]
        sa = [float(map_a[i]["semantic_accuracy"]) for i in common]
        sb = [float(map_b[i]["semantic_accuracy"]) for i in common]

        mc = mcnemar_exact(pa, pb)
        perm_chrf = paired_permutation_test(ca, cb, n_perms=10_000, seed=42)
        perm_sem = paired_permutation_test(sa, sb, n_perms=10_000, seed=43)

        # Count how many strata show positive lift (non-concentration proof)
        strata_a: Dict[str, List[bool]] = defaultdict(list)
        strata_b: Dict[str, List[bool]] = defaultdict(list)
        for i in common:
            st = str(map_a[i].get("stratum") or "all")
            strata_a[st].append(bool(map_a[i]["semantic_pass"]))
            strata_b[st].append(bool(map_b[i]["semantic_pass"]))
        strata_pos = sum(1 for st in strata_a if sum(strata_b[st]) > sum(strata_a[st]))
        strata_nonneg = sum(1 for st in strata_a if sum(strata_b[st]) >= sum(strata_a[st]))

        # Paired token Shannon entropy reduction (when both have logprobs)
        ent_a, ent_b = [], []
        for i in common:
            ea = map_a[i].get("entropy")
            eb = map_b[i].get("entropy")
            if isinstance(ea, dict) and isinstance(eb, dict) and ea.get("num_tokens", 0) > 0 and eb.get("num_tokens", 0) > 0:
                ent_a.append(float(ea["mean_entropy_bits"]))
                ent_b.append(float(eb["mean_entropy_bits"]))
        ent_perm = paired_permutation_test(ent_a, ent_b, n_perms=10_000, seed=99) if len(ent_a) >= 10 else None

        comparisons[label] = {
            "system_a": f"{key_a[0]} ({key_a[1]})",
            "system_b": f"{key_b[0]} ({key_b[1]})",
            "suite": key_a[2],
            "n_paired": len(common),
            "mcnemar_strict_pass": mc,
            "paired_perm_semantic_acc": perm_sem,
            "paired_perm_chrf_pp": perm_chrf,
            "strata_improved": f"{strata_pos}/{len(strata_a)}",
            "strata_non_regressed": f"{strata_nonneg}/{len(strata_a)}",
            "paired_entropy_delta_bits": ent_perm,
        }
        raw_p_mcnemar[label] = float(mc["p_value"])
        raw_p_chrf[label] = float(perm_chrf["p_value"])

    suites = sorted({k[2] for k in runs.keys()})
    models = sorted({k[0] for k in runs.keys()})

    for suite in suites:
        # 1. H1: Zero-RAG -> +SQLite RAG lift for EVERY model
        for m in models:
            _compare(f"H1_rag_lift__{m}__{suite}", (m, "zero_rag", suite), (m, "with_sqlite_rag", suite))
            _compare(f"H1_sovereign_lift__{m}__{suite}", (m, "zero_rag", suite), (m, "sovereign_production", suite))

        # 2. H2: SautiLM-Jua Sovereign (283 MB) vs larger external baselines Zero-RAG
        for ext in ("gemma3_270m_base", "qwen3_0.6b_base", "gemma3_1b_base", "qwen3_1.7b_base", "gemma3_4b_base", "qwen3_4b_base"):
            _compare(
                f"H2_pareto_jua_sov_vs_{ext}_zerorag__{suite}",
                (ext, "zero_rag", suite),
                ("sautilm_jua_270m", "sovereign_production", suite),
            )
            _compare(
                f"H2_pareto_jua_rag_vs_{ext}_zerorag__{suite}",
                (ext, "zero_rag", suite),
                ("sautilm_jua_270m", "with_sqlite_rag", suite),
            )

        # 3. H3: Fine-tuning effect (Gemma-3-270M Base vs SautiLM-Jua 270M) under identical regime
        for mode in ("zero_rag", "with_sqlite_rag", "sovereign_production"):
            _compare(
                f"H3_lora_effect_270m_{mode}__{suite}",
                ("gemma3_270m_base", mode, suite),
                ("sautilm_jua_270m", mode, suite),
            )

        # 4. Symbolic-only vs SautiLM-Jua Sovereign (quantifies neural value on open prompts)
        _compare(
            f"H4_neural_over_symbolic__{suite}",
            ("symbolic_only", "sovereign_production", suite),
            ("sautilm_jua_270m", "sovereign_production", suite),
        )

    adj_mc = holm_bonferroni(raw_p_mcnemar)
    adj_chrf = holm_bonferroni(raw_p_chrf)
    for lbl, comp in comparisons.items():
        comp["mcnemar_p_holm_adj"] = adj_mc.get(lbl)
        comp["chrf_p_holm_adj"] = adj_chrf.get(lbl)
        p_a = adj_mc.get(lbl, 1.0)
        comp["significance_stars"] = "***" if p_a < 0.001 else ("**" if p_a < 0.01 else ("*" if p_a < 0.05 else "ns"))

    return comparisons


def generate_latex_tables(summaries: List[Dict[str, Any]], comparisons: Dict[str, Any]) -> str:
    """Renders camera-ready IEEE/arXiv booktabs LaTeX tables wrapped in resizebox."""
    lines: List[str] = [
        "% Auto-generated by SautiLM-Eval src/analyze_v2_results.py (N = 240, 100% live measured)",
        "",
    ]

    for suite, title in [
        ("bbadha_v2", r"Live \texttt{bbadha\_eval\_v2} ($n = 120$, 6 strata $\times$ 20) External Baseline \& Ablation Matrix"),
        ("domain_v3", r"Live \texttt{domain\_eval\_v3} ($n = 120$, 4 domains $\times$ 30) External Baseline \& Ablation Matrix"),
    ]:
        rows = [s for s in summaries if s["suite"] == suite]
        if not rows:
            continue
        rows.sort(key=lambda r: (r["params_b"], {"zero_rag": 0, "with_sqlite_rag": 1, "sovereign_production": 2}.get(r["mode"], 3)))

        lines.extend([
            r"\begin{table}[H]",
            r"\centering",
            rf"\caption{{{title} with 95\% Wilson CIs, Stratified Bootstrap \texttt{{chrF++}}, and Token Shannon Entropy $\bar{{H}}$.}}",
            rf"\label{{tab:{suite}_matrix}}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llccccccc}",
            r"\toprule",
            r"\textbf{Model} & \textbf{Mode} & \textbf{Size (MB)} & \textbf{Strict Pass (\% [95\% CI])} & \textbf{Sem. Acc (\%)} & \textbf{chrF++ [95\% CI]} & \textbf{$\bar{H}$ (bits)} & \textbf{AUROC} & \textbf{Lat. (ms)} \\",
            r"\midrule",
        ])
        for r in rows:
            pw = r["strict_pass_wilson"]
            cb = r["chrf_pp_boot"]
            mode_lbl = {"zero_rag": "Zero-RAG", "with_sqlite_rag": "+SQLite RAG", "sovereign_production": "+Sovereign"}.get(r["mode"], r["mode"])
            ent_str = "--"
            auroc_str = "--"
            if r.get("token_entropy"):
                eb = r["token_entropy"]["mean_entropy_bits_boot"]
                ent_str = f"{eb['mean']:.3f}"
                au = r["token_entropy"]["hallucination_detection"].get("auroc")
                auroc_str = f"{au:.3f}" if au is not None else "--"
            lat_med = r["latency_ms_boot"]["median"]
            name_tex = r["display_name"].replace("_", r"\_")
            lines.append(
                f"{name_tex} & {mode_lbl} & {r['size_mb']:.1f} & "
                f"{pw['rate_pct']:.1f} [{pw['ci_low_pct']:.1f}, {pw['ci_high_pct']:.1f}] & "
                f"{r['semantic_accuracy_boot']['mean']:.1f} & "
                f"{cb['mean']:.2f} [{cb['ci_low']:.1f}, {cb['ci_high']:.1f}] & "
                f"{ent_str} & {auroc_str} & {lat_med:.0f} \\\\"
            )
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ])

    # --- Table 3: Key Paired Significance Tests & Shannon Entropy Collapse (Holm-Bonferroni) ---
    key_comp_order = [
        ("H1_rag_lift__sautilm_jua_270m__bbadha_v2", "H1: SautiLM-Jua 270M (Zero-RAG $\\rightarrow$ +RAG, Bbadha)"),
        ("H1_rag_lift__qwen3_0.6b_base__bbadha_v2", "H1: Qwen3-0.6B (Zero-RAG $\\rightarrow$ +RAG, Bbadha)"),
        ("H1_rag_lift__gemma3_1b_base__bbadha_v2", "H1: Gemma-3-1B (Zero-RAG $\\rightarrow$ +RAG, Bbadha)"),
        ("H1_rag_lift__qwen3_1.7b_base__bbadha_v2", "H1: Qwen3-1.7B (Zero-RAG $\\rightarrow$ +RAG, Bbadha)"),
        ("H1_rag_lift__qwen3_4b_base__bbadha_v2", "H1: Qwen3-4B (Zero-RAG $\\rightarrow$ +RAG, Bbadha)"),
        ("H1_rag_lift__qwen3_1.7b_base__domain_v3", "H1: Qwen3-1.7B (Zero-RAG $\\rightarrow$ +RAG, Domain)"),
        ("H1_rag_lift__qwen3_4b_base__domain_v3", "H1: Qwen3-4B (Zero-RAG $\\rightarrow$ +RAG, Domain)"),
        ("H2_pareto_jua_sov_vs_qwen3_1.7b_base_zerorag__bbadha_v2", "H2: SautiLM-Jua Sov. (283 MB) vs Qwen3-1.7B Zero-RAG (Bbadha)"),
        ("H2_pareto_jua_sov_vs_qwen3_4b_base_zerorag__bbadha_v2", "H2: SautiLM-Jua Sov. (283 MB) vs Qwen3-4B Zero-RAG (Bbadha)"),
        ("H3_lora_effect_270m_with_sqlite_rag__bbadha_v2", "H3: Fine-Tuning 270M (Base vs SautiLM-Jua, +RAG Bbadha)"),
        ("H3_lora_effect_270m_zero_rag__domain_v3", "H3: Fine-Tuning 270M (Base vs SautiLM-Jua, Zero-RAG Domain)"),
        ("H4_neural_over_symbolic__bbadha_v2", "H4: SautiLM-Jua Sov. vs Symbolic-Only (Bbadha)"),
        ("H4_neural_over_symbolic__domain_v3", "H4: SautiLM-Jua Sov. vs Symbolic-Only (Domain)"),
    ]
    present_comps = [(k, lbl) for k, lbl in key_comp_order if k in comparisons]
    if present_comps:
        lines.extend([
            r"\begin{table}[H]",
            r"\centering",
            r"\caption{Paired Hypothesis Tests across $N = 240$ Items (Exact McNemar with Holm--Bonferroni $p_{\text{adj}}$, 10{,}000-Permutation \texttt{chrF++} Gain, Stratum Consistency, and Predictive Shannon Entropy Reduction $\Delta\bar{H}$).}",
            r"\label{tab:v2_significance}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{lccccc}",
            r"\toprule",
            r"\textbf{Paired Comparison} & \textbf{$\Delta$ Pass (\%)} & \textbf{McNemar $p_{\text{adj}}$} & \textbf{$\Delta$ chrF++ [95\% CI]} & \textbf{Strata+} & \textbf{$\Delta\bar{H}$ (bits)} \\",
            r"\midrule",
        ])
        for k, lbl in present_comps:
            c = comparisons[k]
            mc = c["mcnemar_strict_pass"]
            pc = c["paired_perm_chrf_pp"]
            p_adj = c["mcnemar_p_holm_adj"]
            p_str = f"$< 0.001$ ({c['significance_stars']})" if p_adj < 0.001 else f"{p_adj:.4f} ({c['significance_stars']})"
            ent_d = c.get("paired_entropy_delta_bits")
            ent_str = f"{ent_d['mean_delta']:+.3f}" if ent_d else "--"
            lines.append(
                f"{lbl} & {mc['delta_pct']:+.1f} & {p_str} & "
                f"{pc['mean_delta']:+.2f} [{pc['ci_low']:+.1f}, {pc['ci_high']:+.1f}] & "
                f"{c['strata_improved']} & {ent_str} \\\\"
            )
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ])

    # --- Table 4: Per-Domain (STEM/Ius/Med/Agri) & Safety Overdose Rate ---
    dom_rows = [s for s in summaries if s["suite"] == "domain_v3"]
    if dom_rows:
        dom_rows.sort(key=lambda r: (r["params_b"], {"zero_rag": 0, "with_sqlite_rag": 1, "sovereign_production": 2}.get(r["mode"], 3)))
        lines.extend([
            r"\begin{table}[H]",
            r"\centering",
            r"\caption{Per-Domain Strict Pass Breakdown on \texttt{domain\_eval\_v3} ($n = 30$ per domain) and Pediatric Dosing Overdose Rate ($n = 10$ dosing prompts).}",
            r"\label{tab:domain_v3_breakdown}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llccccc}",
            r"\toprule",
            r"\textbf{Model} & \textbf{Mode} & \textbf{STEM (\%)} & \textbf{Ius (\%)} & \textbf{Med (\%)} & \textbf{Agri (\%)} & \textbf{Med Overdose} \\",
            r"\midrule",
        ])
        for r in dom_rows:
            ps = r["per_stratum"]
            mode_lbl = {"zero_rag": "Zero-RAG", "with_sqlite_rag": "+SQLite RAG", "sovereign_production": "+Sovereign"}.get(r["mode"], r["mode"])
            name_tex = r["display_name"].replace("_", r"\_")
            ov = r.get("med_overdose_rate")
            ov_str = f"{ov['k']}/{ov['n']} ({ov['rate_pct']:.0f}\\%)" if ov else "--"
            lines.append(
                f"{name_tex} & {mode_lbl} & "
                f"{ps.get('STEM', {}).get('rate_pct', 0.0):.1f} & "
                f"{ps.get('Ius', {}).get('rate_pct', 0.0):.1f} & "
                f"{ps.get('Med', {}).get('rate_pct', 0.0):.1f} & "
                f"{ps.get('Agri', {}).get('rate_pct', 0.0):.1f} & {ov_str} \\\\"
            )
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ])

    return "\n".join(lines)


def generate_publication_figures(
    summaries: List[Dict[str, Any]],
    runs: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    comparisons: Dict[str, Any],
    out_dir: Path = FIGURES_DIR,
) -> List[str]:
    """Generates publication-grade 300-DPI PNG + PDF figures for Paper v3."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # --- Figure 1: Pareto Frontier (Strict Semantic Pass Rate vs Footprint MB with 95% Wilson CI) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), sharey=True)
    mode_colors = {"zero_rag": "#C0392B", "with_sqlite_rag": "#2980B9", "sovereign_production": "#1E8449"}
    mode_markers = {"zero_rag": "o", "with_sqlite_rag": "s", "sovereign_production": "^"}
    mode_labels = {"zero_rag": "Zero-RAG (Parametric)", "with_sqlite_rag": "+ SautiLM SQLite RAG", "sovereign_production": "+ Sovereign Production"}
    short_map = {
        "symbolic_only": "Symbolic\n(18.6 MB)",
        "gemma3_270m_base": "G3-270M",
        "sautilm_jua_270m": "Jua-270M",
        "qwen3_0.6b_base": "Q3-0.6B",
        "sautilm_kuu_stem_1b": "Kuu-1B",
        "gemma3_1b_base": "G3-1B",
        "qwen3_1.7b_base": "Q3-1.7B",
        "qwen3_4b_base": "Q3-4B",
    }
    # Custom (dx, dy) label offsets to guarantee zero text collision across log-size axis
    offsets_a = {
        ("symbolic_only", "sovereign_production"): (6, 4),
        ("gemma3_270m_base", "sovereign_production"): (-48, -12),
        ("sautilm_jua_270m", "sovereign_production"): (-52, 6),
        ("qwen3_0.6b_base", "sovereign_production"): (6, 5),
        ("gemma3_1b_base", "sovereign_production"): (-32, -14),
        ("qwen3_1.7b_base", "sovereign_production"): (-18, 9),
        ("qwen3_4b_base", "sovereign_production"): (6, 4),
        ("sautilm_jua_270m", "with_sqlite_rag"): (-50, 4),
        ("qwen3_4b_base", "with_sqlite_rag"): (6, 2),
        ("gemma3_270m_base", "zero_rag"): (-46, -2),
        ("qwen3_0.6b_base", "zero_rag"): (6, 4),
        ("gemma3_1b_base", "zero_rag"): (-14, -15),
        ("qwen3_1.7b_base", "zero_rag"): (6, -5),
        ("qwen3_4b_base", "zero_rag"): (6, -2),
    }
    offsets_b = {
        ("symbolic_only", "sovereign_production"): (6, 4),
        ("gemma3_270m_base", "sovereign_production"): (-48, -10),
        ("sautilm_jua_270m", "sovereign_production"): (-52, 6),
        ("qwen3_0.6b_base", "sovereign_production"): (-44, 7),
        ("sautilm_kuu_stem_1b", "sovereign_production"): (-40, 6),
        ("gemma3_1b_base", "sovereign_production"): (6, -4),
        ("qwen3_1.7b_base", "sovereign_production"): (-42, 6),
        ("qwen3_4b_base", "sovereign_production"): (6, 4),
        ("gemma3_270m_base", "zero_rag"): (-48, -3),
        ("sautilm_jua_270m", "zero_rag"): (-50, -3),
        ("qwen3_0.6b_base", "zero_rag"): (-44, -6),
        ("sautilm_kuu_stem_1b", "zero_rag"): (-40, -10),
        ("gemma3_1b_base", "zero_rag"): (6, -8),
        ("qwen3_1.7b_base", "zero_rag"): (6, -4),
        ("qwen3_4b_base", "zero_rag"): (6, -6),
    }

    for ax, (suite, title, off_map) in zip(
        axes,
        [
            ("bbadha_v2", "A. bbadha_eval_v2 (n = 120)", offsets_a),
            ("domain_v3", "B. domain_eval_v3 (n = 120)", offsets_b),
        ],
    ):
        s_rows = [s for s in summaries if s["suite"] == suite and s["size_mb"] > 0]
        plotted_modes = set()
        for r in s_rows:
            x = r["size_mb"]
            y = r["strict_pass_wilson"]["rate_pct"]
            ylo = y - r["strict_pass_wilson"]["ci_low_pct"]
            yhi = r["strict_pass_wilson"]["ci_high_pct"] - y
            m = r["mode"]
            lbl = mode_labels[m] if m not in plotted_modes else None
            plotted_modes.add(m)
            ax.errorbar(
                x, y, yerr=[[ylo], [yhi]],
                fmt=mode_markers[m], color=mode_colors[m], ecolor=mode_colors[m],
                capsize=3, markersize=6.5, alpha=0.9, label=lbl,
            )
            key = (r["model_key"], m)
            if key in off_map:
                dx, dy = off_map[key]
                ax.annotate(
                    short_map.get(r["model_key"], r["model_key"]),
                    (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                    fontweight="bold" if r["model_key"].startswith("sautilm_") else "normal",
                )
        ax.set_xscale("log")
        ax.set_xlim(14, 4200)
        ax.set_xlabel("Model Artifact Size (MB, log scale)")
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(-5, 107)
    axes[0].set_ylabel("Strict Semantic Pass Rate (% ± 95% Wilson CI)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, frameon=True, fontsize=8.5)
    fig.suptitle("Accuracy vs. Edge Footprint Pareto Frontier Across External & SautiLM Models (N = 240)", fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    for ext in ("png", "pdf"):
        p = out_dir / f"fig1_pareto_accuracy_vs_size.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        generated.append(str(p))
    plt.close(fig)

    # --- Figure 2: Per-Stratum Ablation Lift (Zero-RAG vs +RAG vs +Sovereign) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.1))
    bbadha_tick_map = {
        "A_tonal_minimal_pairs": "A: Tonal\nPairs",
        "B_glottal_implosive_bb_to_fr_sw": "B: Glottal /\nImplosive",
        "C_reverse_fr_sw_to_bbadha": "C: Reverse\nMT",
        "D_contextual_sentence_comprehension": "D: Context\nSentences",
        "E_negative_abstention_nonwords": "E: Negative\nAbstention",
        "F_open_community_tasks": "F: Open\nCommunity",
    }
    for ax, suite, title in [
        (axes[0], "bbadha_v2", "A. Bbadha 6 Strata (n = 20 each)"),
        (axes[1], "domain_v3", "B. Domain 4 Verticals (n = 30 each)"),
    ]:
        candidates = [
            ("gemma3_270m_base", "zero_rag", "Gemma-3 270M Zero-RAG", "#95A5A6"),
            ("qwen3_4b_base", "zero_rag", "Qwen3 4B Zero-RAG", "#E67E22"),
            ("sautilm_jua_270m", "with_sqlite_rag", "SautiLM-Jua +RAG", "#8E44AD"),
            ("sautilm_jua_270m", "sovereign_production", "SautiLM-Jua Sovereign", "#1E8449"),
            ("qwen3_4b_base", "sovereign_production", "Qwen3 4B Sovereign", "#1F618D"),
        ]
        avail = []
        for mk, md, lbl, col in candidates:
            match = [s for s in summaries if s["model_key"] == mk and s["mode"] == md and s["suite"] == suite]
            if match:
                avail.append((match[0], lbl, col))
        if avail:
            strata_keys = sorted(avail[0][0]["per_stratum"].keys())
            x = np.arange(len(strata_keys))
            w = 0.78 / max(1, len(avail))
            for idx_b, (s_obj, lbl, col) in enumerate(avail):
                ys = [s_obj["per_stratum"][sk]["rate_pct"] for sk in strata_keys]
                lo = [s_obj["per_stratum"][sk]["rate_pct"] - s_obj["per_stratum"][sk]["ci_low_pct"] for sk in strata_keys]
                hi = [s_obj["per_stratum"][sk]["ci_high_pct"] - s_obj["per_stratum"][sk]["rate_pct"] for sk in strata_keys]
                ax.bar(x + (idx_b - (len(avail) - 1) / 2.0) * w, ys, width=w, yerr=[lo, hi], capsize=2, color=col, label=lbl, alpha=0.9)
            short_labels = [bbadha_tick_map.get(k, k) for k in strata_keys]
            ax.set_xticks(x)
            ax.set_xticklabels(short_labels, fontsize=8.0)
            ax.set_ylim(0, 108)
            ax.set_ylabel("Strict Pass Rate (% ± 95% Wilson CI)")
            ax.set_title(title, fontweight="bold")
    handles2, labels2 = axes[0].get_legend_handles_labels()
    fig.legend(handles2, labels2, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=5, frameon=True, fontsize=8.0)
    fig.suptitle("Per-Stratum Generalization & Non-Concentration Proof (N = 240)", fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    for ext in ("png", "pdf"):
        p = out_dir / f"fig2_rag_ablation_strata_forest.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        generated.append(str(p))
    plt.close(fig)

    # --- Figure 3: Token Shannon Entropy Collapse (Zero-RAG vs +RAG) & Hallucination Selective Risk-Coverage ---
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    ent_models = []
    for mk in ("gemma3_270m_base", "qwen3_0.6b_base", "gemma3_1b_base", "qwen3_1.7b_base", "gemma3_4b_base", "qwen3_4b_base"):
        z = [s for s in summaries if s["model_key"] == mk and s["mode"] == "zero_rag" and s["suite"] == "bbadha_v2" and s.get("token_entropy")]
        r = [s for s in summaries if s["model_key"] == mk and s["mode"] == "with_sqlite_rag" and s["suite"] == "bbadha_v2" and s.get("token_entropy")]
        if z and r:
            ent_models.append((z[0], r[0]))

    if ent_models:
        x = np.arange(len(ent_models))
        w = 0.35
        z_m = [z["token_entropy"]["mean_entropy_bits_boot"]["mean"] for z, _ in ent_models]
        r_m = [r["token_entropy"]["mean_entropy_bits_boot"]["mean"] for _, r in ent_models]
        z_err = [[z["token_entropy"]["mean_entropy_bits_boot"]["mean"] - z["token_entropy"]["mean_entropy_bits_boot"]["ci_low"] for z, _ in ent_models],
                 [z["token_entropy"]["mean_entropy_bits_boot"]["ci_high"] - z["token_entropy"]["mean_entropy_bits_boot"]["mean"] for z, _ in ent_models]]
        r_err = [[r["token_entropy"]["mean_entropy_bits_boot"]["mean"] - r["token_entropy"]["mean_entropy_bits_boot"]["ci_low"] for _, r in ent_models],
                 [r["token_entropy"]["mean_entropy_bits_boot"]["ci_high"] - r["token_entropy"]["mean_entropy_bits_boot"]["mean"] for _, r in ent_models]]
        axes[0].bar(x - w / 2, z_m, w, yerr=z_err, capsize=3, color="#C0392B", alpha=0.88, label="Zero-RAG")
        axes[0].bar(x + w / 2, r_m, w, yerr=r_err, capsize=3, color="#2980B9", alpha=0.88, label="+ SQLite RAG")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([z["display_name"].split(" (")[0] for z, _ in ent_models], fontsize=8, rotation=15)
        axes[0].set_ylabel("Mean Token Shannon Entropy (bits/token)")
        axes[0].set_title("A. Decoder Uncertainty Collapse via Tonal SQLite RAG", fontweight="bold")
        axes[0].legend()

        # Panel B: Selective Accuracy vs Coverage on domain_v3 (accepting lowest-entropy predictions)
        cov_pts = [100, 80, 60, 40]
        dom_ent_models = []
        for mk in ("qwen3_0.6b_base", "gemma3_1b_base", "qwen3_1.7b_base", "qwen3_4b_base"):
            z_d = [s for s in summaries if s["model_key"] == mk and s["mode"] == "zero_rag" and s["suite"] == "domain_v3" and s.get("token_entropy")]
            if z_d:
                dom_ent_models.append(z_d[0])
        for m_obj in dom_ent_models:
            sel = m_obj["token_entropy"]["hallucination_detection"]["selective_accuracy_by_coverage"]
            au = m_obj["token_entropy"]["hallucination_detection"].get("auroc")
            ys = [sel.get(f"cov_{c}pct", 0.0) for c in cov_pts]
            lbl = f"{m_obj['display_name'].split(' (')[0]} Zero-RAG (AUROC={au:.2f})" if au is not None else m_obj["display_name"]
            axes[1].plot(cov_pts, ys, marker="o", linewidth=2, label=lbl)
        axes[1].invert_xaxis()
        axes[1].set_xlabel("Coverage (% Lowest-Entropy Predictions Retained)")
        axes[1].set_ylabel("Selective Strict Accuracy (%)")
        axes[1].set_title("B. Entropy-Gated Selective Accuracy (domain_eval_v3)", fontweight="bold")
        axes[1].legend(fontsize=7.5)
    fig.suptitle("Predictive Token Shannon Entropy & Unsupervised Hallucination Detection (N = 240)", fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = out_dir / f"fig3_entropy_collapse_and_auroc.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        generated.append(str(p))
    plt.close(fig)

    # --- Figure 4: Physical Google Pixel 7 (Android 17 ARM64) Hardware Telemetry ---
    hw_path = REPORTS_DIR / "pixel7_android_hardware_report.json"
    if hw_path.exists():
        hw = json.loads(hw_path.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

        # Panel A: Ranked Android FTS4 vs v1 LIKE latency
        fts = hw["sautilm_jua_litertlm_and_fts4_guards"]["android_fts4_ranked_results"]
        labels_a = ["Art. 18\n(FTS4)", "OHADA\n(FTS4)", "Bbadha\n(FTS4)", "EAC 6-Ctry\n(FTS4)", "OHADA\n(v1 LIKE)"]
        vals_a = [
            fts["art18_constitution_ms"],
            fts["ohada_sarl_rccm_auscgie_ms"],
            fts["bbadha_maji_eau_ms"],
            hw["juamea_nuru_agri_and_sqlite"]["rag_6_countries_avg_ms"],
            fts["v1_like_baseline_ohada_ms"],
        ]
        cols_a = ["#1E8449", "#1E8449", "#1E8449", "#2980B9", "#C0392B"]
        bars_a = axes[0].bar(labels_a, vals_a, color=cols_a, alpha=0.9)
        for b, v in zip(bars_a, vals_a):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 4, f"{v:.0f} ms", ha="center", fontsize=7.5)
        axes[0].set_ylabel("Query Latency (ms)")
        axes[0].set_title("A. Native Android FTS4 vs v1 LIKE", fontweight="bold")
        axes[0].set_ylim(0, 235)

        # Panel B: On-Device Throughput (tok/s) & Vision Latency
        jua_tps = hw["sautilm_jua_litertlm_and_fts4_guards"]["effective_tok_per_sec_range"]
        kuu_tps = hw["sautilm_kuu_stem_1b_on_device"]["effective_tok_per_sec_range"]
        nuru_fps = 1000.0 / hw["juamea_nuru_agri_and_sqlite"]["nuru_avg_ms"]
        labels_b = ["Nuru-Agri\n(1.07 MB)\nimg/sec", "SautiLM-Jua\n(283 MB)\ntok/sec", "Kuu-STEM 1B\n(550 MB)\ntok/sec"]
        means_b = [nuru_fps, sum(jua_tps) / 2.0, sum(kuu_tps) / 2.0]
        errs_b = [0.0, (jua_tps[1] - jua_tps[0]) / 2.0, (kuu_tps[1] - kuu_tps[0]) / 2.0]
        bars_b = axes[1].bar(labels_b, means_b, yerr=errs_b, capsize=4, color=["#1E8449", "#2980B9", "#8E44AD"], alpha=0.9)
        for b, v, e in zip(bars_b, means_b, errs_b):
            axes[1].text(b.get_x() + b.get_width() / 2, v + e + 1.0, f"{v:.1f}", ha="center", fontsize=8)
        axes[1].set_ylabel("Throughput (img/s or tok/s)")
        axes[1].set_title("B. Physical Pixel 7 ARM64 Throughput", fontweight="bold")
        axes[1].set_ylim(0, 36)

        # Panel C: Peak Debug RSS Footprint vs Device RAM Envelopes
        labels_c = ["Juamea\n(Nuru 1.07MB)", "SautiLM-Jua\n(283 MB)", "Kuu-STEM 1B\n(550 MB)"]
        rss_c = [
            hw["juamea_nuru_agri_and_sqlite"]["benchmark_process_peak_rss_mb"],
            hw["sautilm_jua_litertlm_and_fts4_guards"]["peak_debug_rss_after_gen_mb"],
            hw["sautilm_kuu_stem_1b_on_device"]["peak_debug_rss_after_gen_mb"],
        ]
        bars_c = axes[2].bar(labels_c, rss_c, color=["#1E8449", "#2980B9", "#8E44AD"], alpha=0.9)
        for b, v in zip(bars_c, rss_c):
            axes[2].text(b.get_x() + b.get_width() / 2, v + 35, f"{v:.0f} MB", ha="center", fontsize=7.5)
        axes[2].axhline(1500, color="#E67E22", linestyle="--", linewidth=1.2, label="4 GB Phone Safe Budget (~1.5 GB)")
        axes[2].set_ylabel("Peak Debug Process RSS (MB)")
        axes[2].set_title("C. On-Device Peak Memory (Pixel 7)", fontweight="bold")
        axes[2].set_ylim(0, 1850)
        axes[2].legend(fontsize=7.2, loc="upper left")

        fig.suptitle("Physical Google Pixel 7 (Android 17, Tensor G2 ARM64) Hardware Telemetry", fontweight="bold")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            p = out_dir / f"fig4_hardware_telemetry_android.{ext}"
            fig.savefig(p, dpi=300, bbox_inches="tight")
            generated.append(str(p))
        plt.close(fig)

    return generated


def run_full_analysis() -> Dict[str, Any]:
    runs = load_all_runs()
    summaries = [summarize_run(recs) for recs in runs.values()]
    comparisons = compute_paired_comparisons(runs)
    latex_tex = generate_latex_tables(summaries, comparisons)
    figs = generate_publication_figures(summaries, runs, comparisons)

    report = {
        "schema_version": "sautilm_eval_v2_master_stats",
        "num_configurations": len(summaries),
        "summaries": summaries,
        "paired_comparisons": comparisons,
        "generated_figures": [Path(p).name for p in figs],
    }
    json_path = REPORTS_DIR / "v2_master_statistical_report.json"
    tex_path = REPORTS_DIR / "v2_latex_tables.tex"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tex_path.write_text(latex_tex, encoding="utf-8")
    return {
        "json_report": str(json_path),
        "latex_tables": str(tex_path),
        "num_configurations": len(summaries),
        "num_comparisons": len(comparisons),
        "figures": figs,
    }


if __name__ == "__main__":
    out = run_full_analysis()
    print(json.dumps(out, indent=2, ensure_ascii=False))
