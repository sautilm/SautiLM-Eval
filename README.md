# SautiLM-Eval

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24445686.svg)](https://doi.org/10.5281/zenodo.24445686) [![ORCID](https://img.shields.io/badge/ORCID-0009-0007-6097-4340-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0007-6097-4340)

Suite d'évaluation scientifique et empirique hors-ligne pour l'écosystème **SautiLM Research** (`SautiLM-Radi`, `SautiLM-Nuru`, `SautiLM-Jua`, `SautiLM-Kuu`), sans mocks ni gonflage de métriques.

---

## Benchmarks & Protocole Statistique (v6 : `N = 240` + Suites Diagnostiques v5.1)

1. **`bbadha_eval_v2` (`n = 120` items stratifiés : 6 strates x 20, Bbadha / Kilendu, ISO 639-3 : `led`)**
   - Strates : `A_tonal_minimal_pairs`, `B_glottal_implosive_bb_to_fr_sw`, `C_reverse_fr_sw_to_bbadha`, `D_contextual_sentence_comprehension`, `E_negative_abstention_nonwords`, `F_open_community_tasks` (revue linguistique exportée dans `benchmarks/strate_f_lokpari_review.csv`).
   - Partition anti-fuite gelée dans `benchmarks/eval_blocklist_hashes.json` : `240` empreintes SHA-256 de prompts + `50` vedettes Bbadha strictement réservées hors-vocabulaire (`40` items `unseen_headword_oov`, `60` `heldout_unseen_prompt`, `20` `negative_abstention`), zéro fuite de réponse dans les prompts.
   - Inférence symétrique sous 3 régimes identiques (`zero_rag`, `with_sqlite_rag`, `sovereign_production`) sur **8 systèmes** (`Symbolic-Only`, `Gemma-3-270M-it`, `SautiLM-Jua 270M`, `Qwen3-0.6B`, `SautiLM-Kuu-STEM 1B`, `Gemma-3-1B-it`, `Qwen3-1.7B`, `Qwen3-4B`) : **41 configurations complètes = 4 920 inférences réelles**.
   - Inférence statistique (`src/stats.py`) : intervalles de confiance exacts de Wilson 95 %, bootstrap stratifié à `10 000` tirages (`chrF++`, précision sémantique), test exact de McNemar apparié avec correction de Holm-Bonferroni (`p_adj`), test de permutation apparié (`10 000` inversions), entropie de Shannon prédictive au niveau token (`top_logprobs = 20` sur `llama-server`) et détection non supervisée d'hallucinations (`AUROC`, `AURC`).
   - Kit d'évaluation humaine à l'aveugle (partiel : le format en fiche de certaines réponses reste reconnaissable) (`src/human_eval_kit.py`) : `60` items x `3` systèmes anonymisés = `180` lignes à noter, tirage secret, noms de modèles et mentions « vérifié » masqués dans les réponses. La feuille, la clef et les sorties brutes des modèles ne sont pas publiées tant que la notation est en cours (calcul automatisé du kappa de Cohen et du rho de Spearman).

2. **`domain_eval_v3` (`n = 120` items : 4 domaines x 30, zéro fuite parenthétique)**
   - Couvre `STEM` (EXETAT RDC), `Ius` (Constitution 2006, Code de la Famille, OHADA, Code Pénal), `Med` (OMS/MSF/PNLP, dont `10` calculs posologiques pédiatriques mesurant le taux de surdosage) et `Agri` (INERA/EAC, manioc, maïs, café, banane).

3. **Suites diagnostiques v5.1 et profilage terrain / matériel**
   - `bbadha_eval_v1` (`n = 15`) et `domain_eval_v2` (`n = 10`, incluant `SautiLM-Kuu-Med 4B` et `SautiLM-Kuu-Ius 4B` sur Vulkan GPU) : suites diagnostiques conservées pour traçabilité historique.
   - `nuru_agri_ood_field_benchmark_v1` (`467` photos terrain sauvages hors-distribution, dont `227` aveugles strictes sur `SautiLM-Nuru-Agri v2`).
   - `afyaspeak_live_v3` (prototype clinique pré-pilote : TTS FR/SW -> `faster-whisper` CPU différé -> `3D-Speaker` ONNX -> `SautiLM-Kuu-Med 4B` Vulkan -> verrous posologiques et cliniques + signature `AuthMed` HMAC).
   - `pixel7_physical_android_hardware_v2` (mesures physiques ARM64 sur Google Pixel 7, Android 17).

---

## Résultats Principaux v6 (`N = 240`, 41 configurations = 4 920 inférences réelles)

Rapport source complet : [`reports/v2_master_statistical_report.json`](reports/v2_master_statistical_report.json) et tableaux LaTeX générés dans [`reports/v2_latex_tables.tex`](reports/v2_latex_tables.tex).

### 1. `bbadha_eval_v2` (`n = 120`, 6 strates x 20) : Baselines Externes & Ablation

| Modèle | Mode | Taille (Mo) | Strict Pass (% [IC 95 % Wilson]) | OOV (`n=40`) | Abstention (`n=20`) | Tonal exact (`n=20`) | `chrF++` [IC 95 %] | Entropie H (bits) | AUROC | Latence méd. (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Symbolic-Only` (SQLite + Solveurs) | `+Sovereign` | 18,6 | 69,2 [60,4 ; 76,7] | 75,0 % | 100,0 % | 100,0 % | 31,92 [29,7 ; 34,3] | - | - | 6 |
| `Gemma-3-270M-it` (Base) | `Zero-RAG` | 278,0 | 0,8 [0,1 ; 4,6] | 0,0 % | 0,0 % | 0,0 % | 14,13 [12,4 ; 16,0] | 1,166 | 0,521 | 992 |
| `SautiLM-Jua` (270M INT8) | `Zero-RAG` | 283,5 | 1,7 [0,5 ; 5,9] | 2,5 % | 0,0 % | 0,0 % | 20,59 [19,3 ; 21,9] | - | - | 2 620 |
| `Gemma-3-270M-it` (Base) | `+SQLite RAG` | 278,0 | 0,8 [0,1 ; 4,6] | 0,0 % | 0,0 % | 0,0 % | 12,71 [10,8 ; 14,7] | 1,128 | 0,958 | 740 |
| **`SautiLM-Jua` (270M INT8)** | **`+SQLite RAG`** | **283,5** | **18,3 [12,4 ; 26,2]** | **30,0 %** | 0,0 % | 15,0 % | **25,80 [23,8 ; 27,8]** | - | - | 2 807 |
| `Gemma-3-270M-it` (Base) | `+Sovereign` | 278,0 | 69,2 [60,4 ; 76,7] | 75,0 % | 100,0 % | 100,0 % | 35,26 [33,0 ; 37,6] | 1,913 | - | 10 |
| **`SautiLM-Jua` (270M INT8)** | **`+Sovereign`** | **283,5** | **79,2 [71,0 ; 85,5]** | **87,5 %** | **100,0 %** | **100,0 %** | **40,52 [37,9 ; 43,2]** | - | - | **3** |
| `Qwen3-0.6B` (Base) | `Zero-RAG` | 378,3 | 6,7 [3,4 ; 12,6] | 2,5 % | 0,0 % | 0,0 % | 23,97 [22,1 ; 25,8] | 0,813 | 0,615 | 2 703 |
| `Qwen3-0.6B` (Base) | `+SQLite RAG` | 378,3 | 24,2 [17,4 ; 32,5] | 27,5 % | 0,0 % | 0,0 % | 30,85 [28,8 ; 32,8] | 0,635 | 0,639 | 4 821 |
| `Qwen3-0.6B` (Base) | `+Sovereign` | 378,3 | 82,5 [74,7 ; 88,3] | 87,5 % | 100,0 % | 100,0 % | 42,41 [40,1 ; 44,7] | 0,717 | 0,646 | 32 |
| `Gemma-3-1B-it` (Base) | `Zero-RAG` | 768,7 | 9,2 [5,2 ; 15,7] | 2,5 % | 20,0 % | 0,0 % | 26,68 [25,3 ; 28,1] | 0,860 | 0,579 | 11 497 |
| `Gemma-3-1B-it` (Base) | `+SQLite RAG` | 768,7 | 21,7 [15,2 ; 29,9] | 27,5 % | 0,0 % | 0,0 % | 28,97 [27,1 ; 30,9] | 0,698 | 0,368 | 6 606 |
| `Gemma-3-1B-it` (Base) | `+Sovereign` | 768,7 | 82,5 [74,7 ; 88,3] | 90,0 % | 100,0 % | 100,0 % | 40,92 [38,8 ; 43,0] | 0,728 | 0,396 | 17 |
| `Qwen3-1.7B` (Base) | `Zero-RAG` | 1 056,1 | 9,2 [5,2 ; 15,7] | 2,5 % | 0,0 % | 5,0 % | 29,79 [28,3 ; 31,2] | 0,515 | 0,739 | 9 474 |
| `Qwen3-1.7B` (Base) | `+SQLite RAG` | 1 056,1 | 30,8 [23,3 ; 39,6] | 42,5 % | 0,0 % | 0,0 % | 35,94 [34,4 ; 37,5] | 0,392 | 0,486 | 8 793 |
| `Qwen3-1.7B` (Base) | `+Sovereign` | 1 056,1 | 88,3 [81,4 ; 92,9] | 97,5 % | 100,0 % | 100,0 % | 42,71 [40,5 ; 44,9] | 0,438 | 0,680 | 4 |
| `Qwen3-4B` (Base) | `Zero-RAG` | 2 381,6 | 17,5 [11,7 ; 25,3] | 0,0 % | 65,0 % | 5,0 % | 28,26 [26,9 ; 29,6] | 0,400 | 0,817 | 25 004 |
| `Qwen3-4B` (Base) | `+SQLite RAG` | 2 381,6 | 44,2 [35,6 ; 53,1] | 55,0 % | 15,0 % | 60,0 % | 42,06 [40,3 ; 43,9] | 0,200 | 0,566 | 24 349 |
| **`Qwen3-4B` (Base)** | **`+Sovereign`** | **2 381,6** | **89,2 [82,3 ; 93,6]** | **97,5 %** | **100,0 %** | **100,0 %** | **43,85 [41,7 ; 46,0]** | 0,271 | 0,429 | 18 |

### 2. `domain_eval_v3` (`n = 120`, 4 domaines x 30) : Baselines Externes, Ventillation & Sécurité Posologique

| Modèle | Mode | Taille (Mo) | Strict Pass (% [IC 95 %]) | STEM | Ius | Med | Agri | Surdosage Med | Entropie H (bits) | AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Symbolic-Only` (SQLite + Solveurs) | `+Sovereign` | 18,6 | 25,8 [18,8 ; 34,3] | 13,3 % | 10,0 % | 63,3 % | 16,7 % | 0/10 | - | - |
| `Gemma-3-270M-it` (Base) | `Zero-RAG` / `+RAG` / `+Sov` | 278,0 | 3,3 / 5,8 / 40,0 | 3,3 / 3,3 / 16,7 | 6,7 / 10,0 / 56,7 | 0,0 / 3,3 / 63,3 | 3,3 / 6,7 / 23,3 | 0/10 | 0,921 / 1,132 / 1,087 | 0,612 / 0,738 / 0,595 |
| **`SautiLM-Jua` (270M INT8)** | `Zero-RAG` / `+RAG` / `+Sov` | **283,5** | **15,0 / 15,8 / 44,2** | 23,3 / 23,3 / 30,0 | 10,0 / 16,7 / 60,0 | 13,3 / 16,7 / 66,7 | 13,3 / 6,7 / 20,0 | **0/10** | - | - |
| `Qwen3-0.6B` (Base) | `Zero-RAG` / `+RAG` / `+Sov` | 378,3 | 30,8 / 39,2 / 64,2 | 63,3 / 63,3 / 63,3 | 10,0 / 20,0 / 56,7 | 40,0 / 40,0 / 86,7 | 10,0 / 33,3 / 50,0 | 0/10 | 0,646 / 0,458 / 0,471 | 0,798 / 0,716 / 0,661 |
| `SautiLM-Kuu-STEM` (1B INT4) | `Zero-RAG` / `+RAG` / `+Sov` | 549,6 | 20,8 / 23,3 / 50,8 | 26,7 / 26,7 / 36,7 | 10,0 / 13,3 / 56,7 | 26,7 / 26,7 / 66,7 | 20,0 / 26,7 / 43,3 | 0/10 | - | - |
| `Gemma-3-1B-it` (Base) | `Zero-RAG` / `+RAG` / `+Sov` | 768,7 | 31,7 / 32,5 / 60,0 | 53,3 / 53,3 / 56,7 | 6,7 / 16,7 / 63,3 | 30,0 / 23,3 / 70,0 | 36,7 / 36,7 / 50,0 | 0/10 | 0,521 / 0,356 / 0,342 | 0,615 / 0,670 / 0,607 |
| `Qwen3-1.7B` (Base) | `Zero-RAG` / `+RAG` / `+Sov` | 1 056,1 | 51,7 / 62,5 / 80,0 | 86,7 / 86,7 / 90,0 | 13,3 / 30,0 / 70,0 | 66,7 / 76,7 / 86,7 | 40,0 / 56,7 / 73,3 | 0/10 / **1/10** / **0/10** | 0,368 / 0,251 / 0,244 | 0,758 / 0,684 / 0,753 |
| **`Qwen3-4B` (Base)** | `Zero-RAG` / `+RAG` / `+Sov` | **2 381,6** | **67,5 / 70,8 / 85,8** | **100,0 / 100,0 / 100,0** | 30,0 / 33,3 / **70,0** | 80,0 / 86,7 / **93,3** | 60,0 / 63,3 / **80,0** | **0/10** | 0,251 / 0,178 / 0,172 | 0,721 / 0,729 / 0,667 |

### 3. Tests d'Hypothèses Appariés (`McNemar` Exact + Correction de Holm-Bonferroni & Entropie)

| Hypothèse & Comparaison Appariée (`n = 120`) | Gain Pass | `p_adj` (Holm) | Gain `chrF++` [IC 95 %] | Strates améliorées | Variation entropie H |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **H1 (RAG Bbadha)** : `SautiLM-Jua 270M` (`Zero-RAG` vs `+RAG`) | `+16,7 pp` | `< 0,001` (`***`) | `+5,21 [+2,6 ; +7,9]` | `4/6` | - |
| **H1 (RAG Bbadha)** : `Qwen3-0.6B` (`Zero-RAG` vs `+RAG`) | `+17,5 pp` | `0,0014` (`**`) | `+6,88 [+4,5 ; +9,4]` | `3/6` | `-0,178 bit` (`p=0,0001`) |
| **H1 (RAG Bbadha)** : `Qwen3-1.7B` (`Zero-RAG` vs `+RAG`) | `+21,7 pp` | `< 0,001` (`***`) | `+6,15 [+4,2 ; +8,2]` | `3/6` | `-0,122 bit` (`p=0,0001`) |
| **H1 (RAG Bbadha)** : `Qwen3-4B` (`Zero-RAG` vs `+RAG`) | `+26,7 pp` | `< 0,001` (`***`) | `+13,80 [+11,3 ; +16,4]` | `4/6` | `-0,200 bit` (`-50 %`, `p=0,0001`) |
| **H2 (Pareto Bbadha)** : `SautiLM-Jua Sov.` (`283 Mo`) vs `Qwen3-4B Zero-RAG` (`2,38 Go`) | **`+61,7 pp`** | **`< 0,001` (`***`)** | `+12,26 [+6,5 ; +17,9]` | `5/6` | - |
| **H2 (Pareto Bbadha)** : `SautiLM-Jua Sov.` (`283 Mo`) vs `Qwen3-1.7B Zero-RAG` | **`+70,0 pp`** | **`< 0,001` (`***`)** | `+10,74 [+3,9 ; +17,3]` | `5/6` | - |
| **H3 (Effet LoRA 270M)** : `Gemma-3-270M Base` vs `SautiLM-Jua` (`+RAG`, Bbadha) | `+17,5 pp` | `< 0,001` (`***`) | `+13,09 [+10,0 ; +16,1]` | `5/6` | - |
| **H3 (Effet LoRA 270M)** : `Gemma-3-270M Base` vs `SautiLM-Jua` (`Zero-RAG`, Domain) | `+11,7 pp` | `0,0127` (`*`) | `+7,04 [+4,7 ; +9,5]` | `4/4` | - |
| **H4 (Apport Neuronal)** : `Symbolic-Only` vs `SautiLM-Jua Sov.` (Bbadha / Domain) | `+10,0 / +18,3 pp` | `0,0127 (*)` / `< 0,001 (***)` | `+8,60` / `+15,13` | `2/6` / `4/4` | - |

> *Transparence scientifique :* sur `domain_eval_v3`, `Qwen3-4B Zero-RAG` (`67,5 %`, `100 %` STEM) surpasse `SautiLM-Jua 270M + Sovereign` (`44,2 %`, `p_adj = 0,0127`), et `Gemma-3-1B-it Q4_K_M` (`31,7 %` / `60,0 %`) surpasse l'artefact actuel `SautiLM-Kuu-STEM 1B INT4` (`20,8 %` / `50,8 %`), ce qui motive le passage à un entraînement multi-tâches élargi et confirme l'intérêt d'un `sautilm_sdk` indépendant du modèle sous-jacent (atteignant `89,2 %` Bbadha et `85,8 %` Domain couplé à `Qwen3-4B`).

---

## Suites Diagnostiques v5.1, Vision Terrain OOD, Clinique Pré-Pilote & Matériel Pixel 7

| Suite de vérification | Échantillon | Résultat brut / base | Résultat gardé / sélectif | Latence / Débit | Constat empirique clé |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `bbadha_eval_v1` (sonde diagnostique) | `n = 15` | 24,4 % KW / 5,6 % Sem | **83,9 % KW / 81,1 % Sem** (`chrF++ 33,14`) | 879,6 ms (`< 5 ms` FTS4) | RAG tonal `+42,2 pp` ; couche déterministe `+33,3 pp` sans hardcoding par ID |
| `domain_eval_v2` (sonde 270M/1B/4B) | `n = 10` | 20,0 % KW / 15,0 % Sem | **100,0 % KW / 100,0 % Sem** | 23,4-28,1 s (`4B` Vulkan) | `LegalCitationVerifier` FTS5 intercepte les articles RDC/OHADA fabriqués |
| `nuru_agri_ood_field_benchmark_v1` | `n = 806` val / `467` OOD (`227` aveugles) | 92,1 % Val / 61,7 % aveugle | **0,9231 F1 / 80,3 % sélectif aveugle** (`>= 0,55`) | 27,8 ms (PC) / 51,64 ms (Pixel 7) | `maize_rust` 90,0 % sélectif ; shift champ sur tomate/banane documenté (`Nuru-Agri v3`) |
| `afyaspeak_live_v3` (`Kuu-Med 4B`) | Pré-pilote TTS FR/SW | FR 8,0 % / SW 44,2 % WER (CPU différé) | **10/10 diarisation 3D-Speaker, 0 surdosage, HMAC OK** | 9,66 s FR / 19,06 s SW | `verify_soap_clinical_grounding()` bloque une hallucination d'auscultation (`crépitants`) |
| `pixel7_physical_android_hardware_v2` | Google Pixel 7 (Android 17, 150 iters) | 204 ms SQL `LIKE` v1 | **15-73 ms FTS4, 5/5 gardes verts, 457 ms Agri E2E** | **19,0-29,8 tok/s** (`Jua 270M`), **4,4-15,0 tok/s** (`Kuu 1B`) | RSS pic debug : 677,5 Mo (`Juamea`), 1 290,1 Mo (`Jua`), 1 486,3 Mo (`Kuu-STEM 1B`) |

---

## Exécution Locale

```bash
# 1. Suite de tests unitaires (24/24 tests : évaluateur, benchmarks v2/v3, stats, kit humain)
python -m unittest discover -s tests -v

# 2. Reconstruction vérifiée des benchmarks gelés N = 240 et de la blocklist SHA-256
python -m src.build_v2_benchmarks

# 3. Exécution de la matrice multi-modèles (ex. Symbolic-Only, LiteRT-LM, GGUF via llama-server)
python -m src.run_v2_matrix --models symbolic_only sautilm_jua_270m qwen3_0.6b_base --suites bbadha_v2 domain_v3

# 4. Compilation du rapport statistique maître, des tableaux LaTeX et des 4 figures v3
python -m src.analyze_v2_results

# 5. Scoring du kit d'évaluation humaine aveugle après annotation par les linguistes
python -m src.human_eval_kit --score reports/human_eval/bbadha_human_eval_blind_sheet.csv
```

Rapports JSON complets dans [`reports/`](reports/) (`v2_master_statistical_report.json`, `v2_latex_tables.tex`, `sautilm_jua_bbadha_report.json`, `sautilm_domain_eval_v2_report.json`, `afyaspeak_live_benchmark_report.json`, `nuru_agri_ood_field_benchmark_report.json`, `pixel7_android_hardware_report.json`).

---

## Citation Académique (DOI & ORCID)

- **Technical Report DOI** : [`10.5281/zenodo.24445686`](https://doi.org/10.5281/zenodo.24445686)
- **Authors ORCID** : Georges Byona ([`0009-0007-6097-4340`](https://orcid.org/0009-0007-6097-4340)) | Abraham Imani ([`0009-0000-7431-6153`](https://orcid.org/0009-0000-7431-6153))

```bibtex
@techreport{byona2026sautilmjua,
  title       = {{SautiLM-Jua}: Domain-Isolated On-Device Language Modeling, Tonal {RAG} Grounding, and Sovereign Edge Deployment for Low-Resource Languages of Eastern {DR Congo}},
  author      = {Byona, Georges and Imani, Abraham and Lokpari, Philippe and Losinu, Jean de Dieu},
  institution = {SautiLM Research},
  address     = {Bunia, Ituri, Democratic Republic of the Congo},
  year        = {2026},
  month       = nov,
  doi         = {10.5281/zenodo.24445686},
  url         = {https://doi.org/10.5281/zenodo.24445686},
  note        = {Authors ORCID: Georges Byona (0009-0007-6097-4340), Abraham Imani (0009-0000-7431-6153)}
}
```
