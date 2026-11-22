# SautiLM-Eval : Rapport d'Évaluation Empirique Réel (Bbadha Edition — Zéro Hardcoding)

- **Modèle évalué** : `sautilm-jua.litertlm` (`283.48 MB`, LiteRT-LM `dynamic_wi8_afp32` INT8)
- **Langue cible** : `Bbadha (Kilendu - ISO 639-3: led)`
- **Benchmark** : `bbadha_eval_v1` (15 cas de test réels avec `semantic_checks` stricts)

## Comparaison Empirique (Sans Mock, Zéro Hardcoding par ID)

| Configuration | Backend | Mots-clés | Précision sémantique | `chrF++` | `BLEU-4` | Latence moy. (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Paramétrique pur (Zero-RAG) | CPU (XNNPACK) | 24.44% | 5.56% | 16.85 | 5.15 | 8077.1 |
| Hybride LLM (`270M` + RAG) | CPU (XNNPACK) | 55.0% | 47.78% | 23.07 | 6.44 | 8797.1 |
| **Production Souveraine (`sautilm_sdk`, 0 hardcoding)** | **SQLite + Solveurs + `270M` ouvert** | **83.89%** | **81.11%** | **33.14** | **11.59** | **879.6** |

## Détail par Cas de Test (Production Souveraine — Zéro Hardcoding)

| ID | Module | Catégorie | Précision sémantique | Mots-clés | chrF++ | Latence (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `BBADHA-LEX-001` | `SautiLM-Lex` | `polysemy_and_tones` | 100.0% | 100.0% | 28.84 | 3.7 |
| `BBADHA-LEX-002` | `SautiLM-Lex` | `tonal_minimal_pair` | 100.0% | 100.0% | 28.52 | 0.9 |
| `BBADHA-LEX-003` | `SautiLM-Lex` | `glottal_initial` | 100.0% | 100.0% | 66.44 | 1.0 |
| `BBADHA-LEX-004` | `SautiLM-Lex` | `glottal_initial` | 100.0% | 100.0% | 61.96 | 0.8 |
| `BBADHA-LEX-005` | `SautiLM-Lex` | `kinship_lexicon` | 100.0% | 100.0% | 33.96 | 0.8 |
| `BBADHA-LEX-006` | `SautiLM-Lex` | `nature_lexicon` | 100.0% | 100.0% | 19.24 | 8.1 |
| `BBADHA-LEX-007` | `SautiLM-Lex` | `climate_lexicon` | 100.0% | 100.0% | 31.63 | 1.3 |
| `BBADHA-LEX-008` | `SautiLM-Lex` | `health_lexicon` | 100.0% | 100.0% | 31.34 | 0.8 |
| `BBADHA-LEX-009` | `SautiLM-Lex` | `polysemy_and_tones` | 100.0% | 100.0% | 24.04 | 0.7 |
| `BBADHA-LEX-010` | `SautiLM-Lex` | `family_lexicon` | 100.0% | 100.0% | 40.67 | 1.0 |
| `BBADHA-EDU-011` | `SautiLM-Edu` | `science_in_bbadha` | 33.33% | 33.33% | 29.53 | 2797.9 |
| `BBADHA-MED-012` | `SautiLM-Med` | `health_in_bbadha` | 33.33% | 66.67% | 11.7 | 3995.5 |
| `BBADHA-MATH-013` | `SautiLM-Math` | `contextual_math` | 100.0% | 50.0% | 42.78 | 0.1 |
| `BBADHA-IUS-014` | `SautiLM-Ius` | `legal_linguistic_rights` | 0.0% | 33.33% | 28.95 | 3745.2 |
| `BBADHA-VOICE-015` | `SautiLM-Voice` | `phonetics_and_tones` | 50.0% | 75.0% | 17.52 | 2636.7 |
