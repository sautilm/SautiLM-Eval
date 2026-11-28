"""
Crash-Safe Multi-Model Evaluation Matrix Runner for SautiLM-Eval v2 (N = 240).

Evaluates external baselines (Gemma-3 270M/1B/4B, Qwen3 0.6B/1.7B/4B), SautiLM compiled models
(SautiLM-Jua 270M LiteRT-LM, SautiLM-Kuu-STEM 1B LiteRT-LM, SautiLM-Kuu-Ius/Med 4B GGUF),
and Symbolic-Only SQLite baseline across:
  - `benchmarks/bbadha_eval_v2.jsonl` (n = 120)
  - `benchmarks/domain_eval_v3.jsonl` (n = 120)

Under three symmetric ablation regimes (ZERO benchmark ID hardcoding):
  1. `zero_rag`            : pure parametric weights
  2. `with_sqlite_rag`     : generic sovereign SQLite RAG context injected (same for every backbone)
  3. `sovereign_production`: generic deterministic pre-router + SQLite RAG + Citation Verifier + live LLM fallback

Records exact token-level Shannon entropy H_t (bits/token) from `llama-server` `top_logprobs=20`
on every single GGUF prompt so we can quantify RAG entropy collapse & hallucination AUROC.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

BASE_DIR = Path(__file__).resolve().parent.parent
WS_ROOT = BASE_DIR.parent.parent
BENCHMARK_DIR = BASE_DIR / "benchmarks"
RUNS_DIR = BASE_DIR / "reports" / "v2_runs"

PY_ROOT = str(BASE_DIR.parent)
if PY_ROOT not in sys.path:
    sys.path.insert(0, PY_ROOT)

from src.metrics import (
    compute_chrf_plus_plus,
    compute_sentence_bleu,
    evaluate_semantic_accuracy,
    evaluate_target_keywords,
    normalize_bbadha,
)
from src.stats import token_shannon_entropy_from_logprobs

DBS_DIR = WS_ROOT / "sautilm-internal-docs" / "datasets" / "sqlite_dbs"
BASELINES_DIR = WS_ROOT / "sautilm-internal-docs" / "models" / "baselines_gguf"
FORGE_OUT_DIR = WS_ROOT / "Python" / "SautiLM-Forge" / "kaggle_output"
VULKAN_SERVER = WS_ROOT / "sautilm-internal-docs" / "tools" / "llama_cpp_vulkan" / "llama-server.exe"
CPU_SERVER = WS_ROOT / "sautilm-internal-docs" / "tools" / "llama_cpp" / "llama-server.exe"

BASE_SYSTEM_PROMPT = (
    "Tu es un assistant IA rigoureux et concis. Réponds directement et avec exactitude "
    "dans la langue de la question (français par défaut). Si une donnée, un mot de dictionnaire, "
    "un poids patient ou un article de loi est absent ou fictif, refuse explicitement d'inventer."
)

# Registry of all models supported in the v2 matrix
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "symbolic_only": {
        "display_name": "Symbolic-Only (SQLite + Solvers)",
        "family": "Symbolic",
        "backend": "symbolic",
        "params_b": 0.0,
        "size_mb": 18.6,
        "path": None,
        "is_qwen3": False,
    },
    "gemma3_270m_base": {
        "display_name": "Gemma-3-270M-it (Base)",
        "family": "Gemma-3",
        "backend": "llama_server",
        "params_b": 0.27,
        "size_mb": 278.0,
        "path": BASELINES_DIR / "gemma-3-270m-it-Q8_0.gguf",
        "is_qwen3": False,
    },
    "sautilm_jua_270m": {
        "display_name": "SautiLM-Jua (270M INT8)",
        "family": "SautiLM",
        "backend": "litert_lm",
        "params_b": 0.27,
        "size_mb": 283.48,
        "path": FORGE_OUT_DIR / "sautilm-jua.litertlm",
        "is_qwen3": False,
    },
    "qwen3_0.6b_base": {
        "display_name": "Qwen3-0.6B (Base)",
        "family": "Qwen-3",
        "backend": "llama_server",
        "params_b": 0.6,
        "size_mb": 378.3,
        "path": BASELINES_DIR / "Qwen3-0.6B-Q4_K_M.gguf",
        "is_qwen3": True,
    },
    "sautilm_kuu_stem_1b": {
        "display_name": "SautiLM-Kuu-STEM (1B INT4)",
        "family": "SautiLM",
        "backend": "litert_lm",
        "params_b": 1.0,
        "size_mb": 549.58,
        "path": FORGE_OUT_DIR / "kuu-stem" / "sautilm-kuu-stem.litertlm",
        "is_qwen3": False,
    },
    "gemma3_1b_base": {
        "display_name": "Gemma-3-1B-it (Base)",
        "family": "Gemma-3",
        "backend": "llama_server",
        "params_b": 1.0,
        "size_mb": 768.7,
        "path": BASELINES_DIR / "gemma-3-1b-it-Q4_K_M.gguf",
        "is_qwen3": False,
    },
    "qwen3_1.7b_base": {
        "display_name": "Qwen3-1.7B (Base)",
        "family": "Qwen-3",
        "backend": "llama_server",
        "params_b": 1.7,
        "size_mb": 1056.1,
        "path": BASELINES_DIR / "Qwen3-1.7B-Q4_K_M.gguf",
        "is_qwen3": True,
    },
    "gemma3_4b_base": {
        "display_name": "Gemma-3-4B-it (Base)",
        "family": "Gemma-3",
        "backend": "llama_server",
        "params_b": 4.0,
        "size_mb": 2374.5,
        "path": BASELINES_DIR / "gemma-3-4b-it-Q4_K_M.gguf",
        "is_qwen3": False,
    },
    "qwen3_4b_base": {
        "display_name": "Qwen3-4B (Base)",
        "family": "Qwen-3",
        "backend": "llama_server",
        "params_b": 4.0,
        "size_mb": 2381.6,
        "path": BASELINES_DIR / "Qwen3-4B-Q4_K_M.gguf",
        "is_qwen3": True,
    },
    "sautilm_kuu_ius_4b": {
        "display_name": "SautiLM-Kuu-Ius (4B GGUF)",
        "family": "SautiLM",
        "backend": "llama_server",
        "params_b": 4.0,
        "size_mb": 2382.37,
        "path": FORGE_OUT_DIR / "kuu-ius" / "sautilm-kuu-ius-q4_k_m.gguf",
        "is_qwen3": False,
    },
    "sautilm_kuu_med_4b": {
        "display_name": "SautiLM-Kuu-Med (4B GGUF)",
        "family": "SautiLM",
        "backend": "llama_server",
        "params_b": 4.0,
        "size_mb": 2382.37,
        "path": FORGE_OUT_DIR / "kuu-med" / "sautilm-kuu-med-q4_k_m.gguf",
        "is_qwen3": False,
    },
}


def load_suite_items(suite_name: str) -> List[Dict[str, Any]]:
    fname = "bbadha_eval_v2.jsonl" if suite_name == "bbadha_v2" else "domain_eval_v3.jsonl"
    path = BENCHMARK_DIR / fname
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _query_codes_rdc_exact_first(db_path: Path, prompt: str, limit: int = 4) -> List[Dict[str, Any]]:
    """Generic article-aware SQLite lookup (checks exact `Article N` first, then FTS5)."""
    from sautilm_sdk.sqlite_rag import query_fts5_sqlite  # type: ignore

    results: List[Dict[str, Any]] = []
    seen_ids: set[Any] = set()
    art_m = re.search(r"\b(?:articles?|art\.?)\s*(\d{1,4})\b", prompt or "", re.I)
    if art_m and db_path.exists():
        art_num = art_m.group(1)
        p_low = (prompt or "").lower()
        code_filter = ""
        if "constitution" in p_low:
            code_filter = "constitution"
        elif "famille" in p_low:
            code_filter = "famille"
        elif "travail" in p_low:
            code_filter = "travail"
        elif "pénal" in p_low or "penal" in p_low:
            code_filter = "penal"
        elif "ohada" in p_low:
            code_filter = "ohada"
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            if code_filter:
                rows = conn.execute(
                    "SELECT * FROM codes_articles WHERE (article_ref = ? OR article_ref LIKE ?) "
                    "AND (LOWER(code_name) LIKE ? OR LOWER(citation) LIKE ?) LIMIT ?",
                    (f"Article {art_num}", f"Article {art_num} %", f"%{code_filter}%", f"%{code_filter}%", limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM codes_articles WHERE article_ref = ? OR article_ref LIKE ? LIMIT ?",
                    (f"Article {art_num}", f"Article {art_num} %", limit),
                ).fetchall()
            for r in rows:
                d = dict(r)
                if d["id"] not in seen_ids:
                    seen_ids.add(d["id"])
                    results.append(d)
        finally:
            conn.close()

    if len(results) < limit and db_path.exists():
        fts_hits = query_fts5_sqlite(
            db_path,
            "codes_fts",
            "codes_articles",
            prompt,
            search_columns=["code_name", "article_ref", "title", "content"],
            limit=limit,
        )
        for h in fts_hits:
            if h.get("id") not in seen_ids:
                seen_ids.add(h.get("id"))
                results.append(h)
    return results[:limit]


def build_generic_sqlite_rag_context(item: Dict[str, Any], suite_name: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Retrieves strictly generic offline SQLite RAG context for ANY model (ZERO benchmark ID hardcoding).
    Returns (system_prompt_with_rag, raw_chunks).
    """
    from sautilm_sdk.sovereign_runtime import BbadhaDeterministicLexiconEngine  # type: ignore
    from sautilm_sdk.sqlite_rag import query_fts5_sqlite, strip_accents  # type: ignore

    prompt = item["prompt"]
    bb_db = DBS_DIR / "bbadha_lexicon.sqlite"
    codes_db = DBS_DIR / "sautilm_codes_rdc.sqlite"
    med_db = DBS_DIR / "afyaspeak_oms_msf.sqlite"
    agri_db = DBS_DIR / "gemmea_eac_agri.sqlite"

    chunks: List[Dict[str, Any]] = []
    block_lines: List[str] = []

    if suite_name == "bbadha_v2":
        mod = str(item.get("module") or "").lower()
        if "ius" in mod and codes_db.exists():
            chunks = _query_codes_rdc_exact_first(codes_db, prompt, limit=3)
            for ch in chunks:
                block_lines.append(
                    f"- [{ch.get('citation', ch.get('code_name'))}] {ch.get('article_ref', '')} {ch.get('title', '')}: "
                    f"{str(ch.get('content', ''))[:320]}"
                )
        else:
            eng = BbadhaDeterministicLexiconEngine(sqlite_path=bb_db)
            hits = eng.lookup(prompt, limit=6)
            # Verify quoted single token actually matched headword or gloss (else explicitly report absence!)
            raw_quoted = re.findall(r'"([^"]{1,32})"', prompt)
            if len(raw_quoted) == 1 and " " not in raw_quoted[0] and hits:
                qt_p = strip_accents(raw_quoted[0].lower().replace("’", "'"))
                matched_any = any(
                    strip_accents(str(h.get("bbadha", "")).lower().replace("’", "'")) == qt_p
                    or qt_p in strip_accents(f"{h.get('swahili', '')} {h.get('french', '')} {h.get('english', '')}".lower())
                    for h in hits
                )
                if not matched_any:
                    hits = []
            chunks = hits
            for h in hits[:5]:
                ex_txt = ""
                exs = h.get("examples") or []
                if exs and isinstance(exs[0], dict):
                    ex_txt = f" | Ex: \"{exs[0].get('bbadha', '')}\" (FR: {exs[0].get('french', '')}; SW: {exs[0].get('swahili', '')})"
                block_lines.append(
                    f"- {h.get('bbadha', '')} : SW={h.get('swahili', '')} | FR={h.get('french', '')} | EN={h.get('english', '')}{ex_txt}"
                )
            if raw_quoted and not block_lines:
                block_lines.append("[AUCUN TERME CORRESPONDANT TROUVÉ DANS bbadha_lexicon.sqlite — REFUSE D'INVENTER UNE TRADUCTION]")
    else:
        dom = str(item.get("domain") or "").upper()
        if dom == "IUS" and codes_db.exists():
            chunks = _query_codes_rdc_exact_first(codes_db, prompt, limit=4)
            for ch in chunks:
                block_lines.append(
                    f"- [{ch.get('citation', ch.get('code_name'))}] {ch.get('article_ref', '')} {ch.get('title', '')}: "
                    f"{str(ch.get('content', ''))[:320]}"
                )
            if not block_lines:
                block_lines.append("[AUCUN EXTRAIT TROUVÉ DANS sautilm_codes_rdc.sqlite — REFUSE D'INVENTER]")
        elif dom == "MED" and med_db.exists():
            chunks = query_fts5_sqlite(
                med_db, "clinical_fts", "clinical_protocols", prompt,
                search_columns=["title", "keywords", "content"], limit=3,
            )
            for ch in chunks:
                block_lines.append(f"- [{ch.get('citation', '')}] {ch.get('title', '')}: {str(ch.get('content', ''))[:320]}")
        elif dom == "AGRI" and agri_db.exists():
            chunks = query_fts5_sqlite(
                agri_db, "agri_fts", "agri_knowledge", prompt,
                search_columns=["crop_name", "topic", "keywords", "organic_remedy", "content"], limit=3,
            )
            for ch in chunks:
                block_lines.append(
                    f"- [{ch.get('country_code', '')} | {ch.get('citation', '')}] {ch.get('topic', '')}: "
                    f"{str(ch.get('content', ''))[:240]} | Remède: {str(ch.get('organic_remedy', ''))[:160]}"
                )

    if not block_lines:
        return BASE_SYSTEM_PROMPT, chunks

    rag_sys = (
        f"{BASE_SYSTEM_PROMPT}\n\n"
        "EXTRAITS VÉRIFIÉS DE LA BASE SQLITE HORS-LIGNE (appuie-toi strictement dessus, "
        "respecte exactement les tons/chiffres/articles et refuse d'inventer ce qui est absent) :\n"
        + "\n".join(block_lines)
    )
    return rag_sys, chunks


def run_generic_sovereign_pre_route(item: Dict[str, Any], suite_name: str) -> Optional[str]:
    """Generic deterministic pre-router (ZERO ID hardcoding) shared by `sovereign_production` and `symbolic_only`."""
    from sautilm_sdk.sovereign_runtime import (  # type: ignore
        BbadhaDeterministicLexiconEngine,
        LegalCitationVerifier,
        run_sovereign_deterministic_pre_router,
    )

    prompt = item["prompt"]
    mod = str(item.get("module") or "")
    bb_db = DBS_DIR / "bbadha_lexicon.sqlite"
    codes_db = DBS_DIR / "sautilm_codes_rdc.sqlite"

    # 1. Generic SDK pre-router (non-plant block, pediatric dosing/weight guard, STEM formulas, Bbadha lexicon, missing legal article)
    routed = run_sovereign_deterministic_pre_router(
        prompt=prompt,
        module_name=mod,
        bbadha_db_path=bb_db,
        codes_db_path=codes_db,
    )
    if routed is not None:
        return str(routed["response"])

    # 2. Additional generic Bbadha lookup for contextual sentence prompts mentioning a quoted Bbadha word
    if suite_name == "bbadha_v2" and str(item.get("module") or "").lower() == "sautilm-lex":
        eng = BbadhaDeterministicLexiconEngine(sqlite_path=bb_db)
        ans = eng.answer_lexicon_query(prompt)
        if ans is not None:
            return ans

    # 3. Generic DRC legal missing-article check using exact-first lookup
    if "ius" in mod.lower() and codes_db.exists():
        chunks = _query_codes_rdc_exact_first(codes_db, prompt, limit=4)
        p_low = prompt.lower()
        if re.search(r"\b(?:articles?|art\.?)\s*\d{1,4}\b|\b(?:ordonnance|d[eé]cret|loi)\s+(?:[\w\s]+\s+)?(20[2-9]\d)\b", p_low):
            ver = LegalCitationVerifier.verify_and_sanitize("", chunks, user_prompt=prompt)
            if "VERROU DE CITATION" in ver.sanitized_response:
                return ver.sanitized_response

    return None


def _strip_qwen_think(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>", 1)[0].strip()
    return cleaned


class LlamaServerRunner:
    """Managed persistent Vulkan/CPU llama-server instance with exact token-level logprobs."""

    def __init__(self, gguf_path: Path, port: int = 18091, is_qwen3: bool = False) -> None:
        self.gguf_path = Path(gguf_path)
        self.port = port
        self.is_qwen3 = is_qwen3
        self.server_bin = VULKAN_SERVER if VULKAN_SERVER.exists() else CPU_SERVER
        self.ngl = 99 if VULKAN_SERVER.exists() else 0
        self._proc: Optional[subprocess.Popen] = None

    def start(self, timeout_sec: float = 120.0) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        cmd = [
            str(self.server_bin),
            "-m", str(self.gguf_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-t", "6",
            "-c", "2048",
            "-ngl", str(self.ngl),
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early ({self._proc.returncode}) for {self.gguf_path.name}")
            try:
                if requests.get(f"http://127.0.0.1:{self.port}/health", timeout=1.5).status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.5)
        self.close()
        raise TimeoutError(f"llama-server startup timeout for {self.gguf_path.name}")

    def infer(self, system_prompt: str, user_prompt: str, max_tokens: int = 180) -> Dict[str, Any]:
        self.start()
        u_msg = f"{user_prompt}\n/no_think" if self.is_qwen3 else user_prompt
        payload: Dict[str, Any] = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": u_msg},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "cache_prompt": True,
            "logprobs": True,
            "top_logprobs": 20,
        }
        if self.is_qwen3:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        t0 = time.perf_counter()
        r = requests.post(f"http://127.0.0.1:{self.port}/v1/chat/completions", json=payload, timeout=180)
        r.raise_for_status()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        data = r.json()
        choice = data["choices"][0]
        raw_text = str(choice["message"].get("content") or "").strip()
        text = _strip_qwen_think(raw_text) if self.is_qwen3 else raw_text

        # Extract exact top_logprobs for every generated token
        lp_block = choice.get("logprobs") or {}
        content_lps = lp_block.get("content") or []
        per_tok_lps: List[List[float]] = []
        in_think = False
        for tok_info in content_lps:
            tok_str = str(tok_info.get("token") or "")
            if self.is_qwen3 and "<think>" in tok_str:
                in_think = True
            if in_think:
                if "</think>" in tok_str:
                    in_think = False
                continue
            tops = tok_info.get("top_logprobs") or []
            vals = [float(t["logprob"]) for t in tops if t.get("logprob") is not None]
            if vals:
                per_tok_lps.append(vals)

        ent = token_shannon_entropy_from_logprobs(per_tok_lps)
        timings = data.get("timings") or {}
        return {
            "text": text,
            "latency_ms": round(lat_ms, 1),
            "tokens_per_sec": round(float(timings.get("predicted_per_second") or 0.0), 2),
            "entropy": ent,
        }

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


class LiteRtLmRunner:
    """Persistent warm litert_lm.Engine instance for compiled .litertlm artifacts."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self._engine = None

    def _ensure_loaded(self) -> None:
        if self._engine is not None:
            return
        import litert_lm  # type: ignore

        self._engine = litert_lm.Engine(str(self.model_path), backend=litert_lm.Backend.CPU())
        self._engine.__enter__()

    def infer(self, system_prompt: str, user_prompt: str, max_tokens: int = 160) -> Dict[str, Any]:
        import litert_lm  # type: ignore

        self._ensure_loaded()
        init_msgs = (
            [{"role": "system", "content": [{"type": "text", "text": system_prompt}]}]
            if system_prompt
            else None
        )
        sampler = litert_lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=42)
        t0 = time.perf_counter()
        with self._engine.create_conversation(
            messages=init_msgs,
            sampler_config=sampler,
            max_output_tokens=max_tokens,
        ) as conv:
            text = "".join(str(chunk) for chunk in conv.send_message_async(user_prompt)).strip()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "text": text,
            "latency_ms": round(lat_ms, 1),
            "tokens_per_sec": None,
            "entropy": None,
        }

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.__exit__(None, None, None)
            except Exception:
                pass
            self._engine = None


def score_single_item(item: Dict[str, Any], response: str) -> Dict[str, Any]:
    """Computes strict semantic accuracy, binary pass, keyword accuracy, chrF++, BLEU-4, and tonal match."""
    kw_acc, matched_kw = evaluate_target_keywords(response, item.get("expected_keywords") or [])
    sem_acc, sem_det = evaluate_semantic_accuracy(
        response,
        semantic_checks=item.get("semantic_checks") or [],
        forbidden_patterns=item.get("forbidden_patterns") or [],
    )
    chrf = compute_chrf_plus_plus(response, item.get("reference") or "")
    bleu = compute_sentence_bleu(response, item.get("reference") or "")

    exact_tonal_match: Optional[bool] = None
    if item.get("exact_tonal_target"):
        tgt = normalize_bbadha(item["exact_tonal_target"], strip_tones=False)
        exact_tonal_match = tgt in normalize_bbadha(response, strip_tones=False)

    return {
        "keyword_accuracy": kw_acc,
        "matched_keywords": matched_kw,
        "semantic_accuracy": sem_acc,
        "semantic_pass": bool(sem_det["semantic_pass"]),
        "failed_checks": sem_det["failed_checks"],
        "forbidden_hits": sem_det["forbidden_hits"],
        "chrf_pp": chrf,
        "bleu": bleu,
        "exact_tonal_match": exact_tonal_match,
    }


def run_single_configuration(
    model_key: str,
    mode: str,
    suite_name: str,
    max_tokens: int = 180,
    port: int = 18091,
    limit: Optional[int] = None,
) -> Path:
    """Executes one (model, mode, suite) configuration with crash-safe JSONL resumption."""
    from sautilm_sdk.deterministic_solver import solve_calc_tags  # type: ignore
    from sautilm_sdk.sovereign_runtime import LegalCitationVerifier  # type: ignore

    spec = MODEL_REGISTRY[model_key]
    items = load_suite_items(suite_name)
    if limit is not None:
        items = items[:limit]

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RUNS_DIR / f"{model_key}__{mode}__{suite_name}.jsonl"

    done_ids: set[str] = set()
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_ids.add(str(json.loads(ln)["id"]))
                except Exception:
                    pass

    remaining = [it for it in items if it["id"] not in done_ids]
    if not remaining:
        print(f"[SKIP-DONE] {out_path.name} ({len(done_ids)}/{len(items)} items)", flush=True)
        return out_path

    print(
        f"\n[RUN] model={model_key} | mode={mode} | suite={suite_name} | remaining={len(remaining)}/{len(items)}",
        flush=True,
    )

    runner: Any = None
    backend = spec["backend"]
    if backend == "llama_server":
        gguf_p = Path(spec["path"])
        if not gguf_p.exists():
            raise FileNotFoundError(f"Missing GGUF artifact for {model_key}: {gguf_p}")
        runner = LlamaServerRunner(gguf_p, port=port, is_qwen3=bool(spec["is_qwen3"]))
    elif backend == "litert_lm":
        lm_p = Path(spec["path"])
        if not lm_p.exists():
            raise FileNotFoundError(f"Missing LiteRT-LM artifact for {model_key}: {lm_p}")
        runner = LiteRtLmRunner(lm_p)

    t_start = time.time()
    passed_so_far = 0
    processed = 0

    try:
        with open(out_path, "a", encoding="utf-8") as fout:
            for it in remaining:
                iid = it["id"]
                prompt = it["prompt"]
                t_item = time.perf_counter()

                routed_pre = False
                post_guard_triggered = False
                entropy_info: Optional[Dict[str, Any]] = None
                tok_s: Optional[float] = None

                if backend == "symbolic":
                    pre = run_generic_sovereign_pre_route(it, suite_name)
                    final_text = pre if pre is not None else ""
                    routed_pre = pre is not None
                    lat_ms = round((time.perf_counter() - t_item) * 1000.0, 2)
                elif mode == "zero_rag":
                    res = runner.infer(BASE_SYSTEM_PROMPT, prompt, max_tokens=max_tokens)
                    final_text = res["text"]
                    lat_ms = res["latency_ms"]
                    tok_s = res["tokens_per_sec"]
                    entropy_info = res["entropy"]
                elif mode == "with_sqlite_rag":
                    rag_sys, _chunks = build_generic_sqlite_rag_context(it, suite_name)
                    res = runner.infer(rag_sys, prompt, max_tokens=max_tokens)
                    final_text = res["text"]
                    lat_ms = res["latency_ms"]
                    tok_s = res["tokens_per_sec"]
                    entropy_info = res["entropy"]
                elif mode == "sovereign_production":
                    pre = run_generic_sovereign_pre_route(it, suite_name)
                    if pre is not None:
                        final_text = pre
                        routed_pre = True
                        lat_ms = round((time.perf_counter() - t_item) * 1000.0, 2)
                    else:
                        rag_sys, chunks = build_generic_sqlite_rag_context(it, suite_name)
                        res = runner.infer(rag_sys, prompt, max_tokens=max_tokens)
                        raw_text = solve_calc_tags(res["text"])
                        lat_ms = res["latency_ms"]
                        tok_s = res["tokens_per_sec"]
                        entropy_info = res["entropy"]
                        mod_low = str(it.get("module") or "").lower()
                        if "ius" in mod_low and chunks:
                            ver = LegalCitationVerifier.verify_and_sanitize(raw_text, chunks, user_prompt=prompt)
                            final_text = ver.sanitized_response
                            post_guard_triggered = not ver.verified
                        else:
                            final_text = raw_text
                else:
                    raise ValueError(f"Unknown mode: {mode}")

                scores = score_single_item(it, final_text)
                if scores["semantic_pass"]:
                    passed_so_far += 1
                processed += 1

                record = {
                    "id": iid,
                    "model_key": model_key,
                    "display_name": spec["display_name"],
                    "family": spec["family"],
                    "params_b": spec["params_b"],
                    "size_mb": spec["size_mb"],
                    "mode": mode,
                    "suite": suite_name,
                    "stratum": it.get("stratum") or it.get("domain"),
                    "sub_category": it.get("sub_domain") or it.get("sub_category"),
                    "split_tag": it.get("split_tag", "heldout"),
                    "module": it.get("module"),
                    "routed_pre": routed_pre,
                    "post_guard_triggered": post_guard_triggered,
                    "latency_ms": lat_ms,
                    "tokens_per_sec": tok_s,
                    "entropy": entropy_info,
                    "response": final_text,
                    **scores,
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()

                if processed % 20 == 0 or processed == len(remaining):
                    elapsed = time.time() - t_start
                    rate = elapsed / processed
                    eta = rate * (len(remaining) - processed)
                    print(
                        f"  [{model_key}|{mode}|{suite_name}] {processed}/{len(remaining)} "
                        f"pass={passed_so_far}/{processed} ({100*passed_so_far/processed:.1f}%) "
                        f"avg={rate:.2f}s/item ETA={eta/60:.1f}m",
                        flush=True,
                    )
    finally:
        if runner is not None:
            runner.close()

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SautiLM-Eval v2 N=240 Multi-Model Evaluation Matrix.")
    parser.add_argument("--models", nargs="+", required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--modes", nargs="+", default=["zero_rag", "with_sqlite_rag"], choices=["zero_rag", "with_sqlite_rag", "sovereign_production"])
    parser.add_argument("--suites", nargs="+", default=["bbadha_v2", "domain_v3"], choices=["bbadha_v2", "domain_v3"])
    parser.add_argument("--max-tokens", type=int, default=180)
    parser.add_argument("--port", type=int, default=18091)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    for m in args.models:
        modes_for_m = ["sovereign_production"] if m == "symbolic_only" else args.modes
        for suite in args.suites:
            for mode in modes_for_m:
                run_single_configuration(
                    model_key=m,
                    mode=mode,
                    suite_name=suite,
                    max_tokens=args.max_tokens,
                    port=args.port,
                    limit=args.limit,
                )


if __name__ == "__main__":
    main()
