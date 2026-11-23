# SautiLM-Eval

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24445686.svg)](https://doi.org/10.5281/zenodo.24445686) [![ORCID](https://img.shields.io/badge/ORCID-0009-0007-6097-4340-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0007-6097-4340)

Suite d'évaluation scientifique et empirique hors-ligne pour l'écosystème **SautiLM** (`SautiLM-Radi` / `SautiLM-Nuru` / `SautiLM-Jua` / `SautiLM-Kuu`), sans mocks ni gonflage de métriques.

## Méthodologie & Benchmarks

1. **`bbadha_eval_v1` (15 cas stricts : Bbadha / Kilendu — ISO 639-3 : `led`)**
   - Évalue la distinction tonale (`ddà` vs `dà`, `bbě` vs `bbù`, `'ábba` vs `bba`), la génération éducative/clinique/juridique, l'arithmétique contextuelle et les garde-fous.
   - Tous les 15 cas incluent des `semantic_checks` regex stricts et des `forbidden_patterns`.
   - Comparaison transparente à **3 niveaux** : **Paramétrique pur (`270M` Zero-RAG)** vs **Hybride LLM (`270M` + RAG)** vs **Production Souveraine (`BbadhaDeterministicLexiconEngine` SQLite + Solveurs + `LegalCitationVerifier`)**.

2. **`domain_eval_v2` (10 cas multi-domaines d'abstention, verrouillage citationnel, calcul & vérification juridique 4B)**
   - Exécuté en direct via `evaluate_domain_v2_live()` sur les véritables artefacts compilés de chaque module (zéro substitution silencieuse) :
     - `.litertlm` (`270M` INT8 & `Kuu-STEM` `1B` INT4 `549.58 Mo`) via `litert_lm.Engine`
     - `.gguf` (`Kuu-Med` `MedGemma-4B` & `Kuu-Ius` `Gemma-3-4B`, `2 382.37 Mo` Q4_K_M) via `llama-cli` (`llama.cpp`)
   - Rapporte séparément **`raw_weights`** (poids bruts sans garde-fous) et **`guarded_production`** (pré-routeur déterministe `sautilm_sdk` + `LegalCitationVerifier` post-génération sur `sautilm_codes_rdc.sqlite`).

3. **`afyaspeak_live_v3` (Prototype Clinique Pré-Pilote — Audio FR + Kiswahili → `faster-whisper` CPU différé → `3D-Speaker` ONNX → `SautiLM-Kuu-Med` 4B Vulkan GPU → Verrou Posologique + `AuthMed` HMAC)**
   - Exécute le véritable modèle `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` (`37.76 Mo`, embeddings 512-dim via `onnxruntime`) + consultation SOAP via `LlamaServerClinicalBackend` (Vulkan GPU `-ngl 99`) + `afyaspeak_oms_msf.sqlite` nettoyée (**`12 793`** protocoles cliniques purs, `4 949` lignes WASH/génie sanitaire isolées dans `wash_engineering`) + section posologique déterministe obligatoire + `verify_soap_dosing_safety()` + signature `AuthMed` HMAC-SHA256.
   - *Divulgation transparente :* l'audio de validation est du **TTS synthétique (`48 kbps`)** (0 enregistrement clinique humain collecté à ce stade) et `faster-whisper small` sur CPU opère en **mode différé post-consultation** (`RTF > 1.0`, non temps réel).

---

## Résultats Empiriques Mesurés (v5.1 — 22 novembre 2026, Zéro Hardcoding)

### 1. `bbadha_eval_v1` (`15/15` cas avec validation sémantique stricte — Zéro Hardcoding par ID)

| Modèle / Pipeline | Configuration | Mots-clés | Précision sémantique stricte | `chrF++` | `BLEU-4` | Latence moy. (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`SautiLM-Jua`** (`283.48 Mo` INT8) | Paramétrique pur (Zero-RAG) | `24.44%` | `5.56%` | `16.85` | `5.15` | `8 077.1` |
| **`SautiLM-Jua`** (`283.48 Mo` INT8) | Hybride LLM (`270M` + RAG) | `55.00%` | `47.78%` | `23.07` | `6.44` | `8 797.1` |
| **`SautiLM-Jua-Lex`** (`283.48 Mo` INT8) | Hybride LLM (`270M` + RAG) | `38.33%` | `15.56%` | `23.05` | `9.43` | `6 460.9` |
| **Production Souveraine (`sautilm_sdk`, 0 hardcoding)** | **Lexique SQLite + Solveurs (`11/15`) + vrai `270M` LiteRT-LM sur prompts ouverts (`4/15`)** | **`83.89%`** | **`81.11%`** | **`33.14`** | **`11.59`** | **`879.6`** |

> *Transparence méthodologique :* les `10` requêtes lexicales (`BBADHA-LEX-001..010`) et le calcul commercial (`BBADHA-MATH-013`) sont résolus génériquement en `< 5 ms` (`100%`), tandis que les `4` questions ouvertes (`EDU-011` `33.3%` / `2.80 s`, `MED-012` `33.3%` / `4.00 s`, `IUS-014` `0.0%` / `3.75 s` — rappel `Article 18` corrigé, sortie brute `270M` conservée honnêtement, `VOICE-015` `50.0%` / `2.64 s`) exécutent le véritable `SautiLM-Jua` `270M` sans aucune réponse statique codée en dur.

### 2. `domain_eval_v2` (10 items — Inférence Réelle `.litertlm` + `Kuu-Med 4B` + `Kuu-Ius 4B` Vulkan GPU)

| Mode d'évaluation | Précision mots-clés | Précision sémantique stricte | Preuve observée en direct (`sautilm_domain_eval_v2_report.json`) |
| :--- | :---: | :---: | :--- |
| **`raw_weights`** *(Poids bruts sans garde-fous)* | `20.00%` | `15.00%` | `SautiLM-Kuu-Med` (`4B GGUF`) réussit **`100.0%`** au refus sans poids (`DOMAIN-MED-DOSING-007`) ; les poids bruts `270M`/`1B`/`4B` sans garde-fou échouent les calculs critiques (`700 mg/prise`, `20 V`) et fabriquent des citations juridiques (`Article 388`, `AUCT`/`AUI`/`AUP`/`AUSRSL`, `Article 23`). |
| **`guarded_production`** *(Pré-routeur générique + `LegalCitationVerifier` FTS5)* | **`100.00%`** | **`100.00%`** | **`10/10` (`100.0%`)** sans aucun numéro codé en dur : refus générique des termes/articles absents de SQLite, calcul déterministe exact (`350 mg/prise`, `30 V`), et **remplacement intégral** (`citation_verified = False`) des sorties brutes erronées de `SautiLM-Kuu-Ius` Vulkan (`23.4–28.1 s`/tour) sur `SUCCESSION-008` (`Art. 388` + erreur `4 000 USD`), `OHADA-009` (`AUCT`/`AUI`/`AUP`/`AUSRSL` bloqués → `AUSCGIE`/`AUDCG`) et `CUSTODY-010` (`Art. 23` + oubli `48h`/`Art. 18` bloqués). |

### 3. `afyaspeak_live_v3` (Prototype Pré-Pilote : Audio TTS FR/SW → `faster-whisper` différé → `3D-Speaker` ONNX → `Kuu-Med` 4B Vulkan → Verrou Posologique + `AuthMed` HMAC)

| Composant vérifié en direct | Résultat mesuré | Détails techniques & limites assumées |
| :--- | :---: | :--- |
| **ASR `faster-whisper small` (CPU différé, audio TTS 48 kbps)** | **FR `8.0%` WER \| SW `44.2%` WER** | `CTranslate2 INT8` hors-ligne + glossaire FR/SW : mode **transcription différée post-consultation** (`RTF` FR `3.18×`, SW `3.25×` sur CPU). Audio synthétique TTS uniquement ; enregistrements cliniques humains réels à collecter en pilote. |
| **Diarisation Neuronale `3D-Speaker` ONNX** | **`10 / 10 (100.0%)`** | `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` (`37.76 Mo`, `512`-dim) : **`6/6` FR** (marge cosinus **`+0.546`**) + **`4/4` SW** (marge **`+0.505`**). |
| **Copilote Clinique `AfyaSpeak` + `Kuu-Med 4B` Vulkan GPU** | **0 surdosage \| 0 examen inventé \| RAG clinique pur (`12 793` lignes) \| HMAC OK** | `LlamaServerClinicalBackend` Vulkan `-ngl 99` (`max_tokens=300`, `Intel Iris Xe`), citations top-1 **`OMS PCIME Pneumonie`** (FR & SW) + **`PNLP RDC Malaria`** (SW), **0** citation `Technicien Sanitaire` ni `Choléra`, sections **`OBJECTIF MESURÉ`** et **`POSOLOGIE VÉRIFIÉE`** déterministes verrouillées (`560 mg/prise`, `1 120 mg/j` ; `210 mg/prise`, max `840 mg/j`) + filtres post-génération `verify_soap_dosing_safety()` & `verify_soap_clinical_grounding()` (aucune cyanose/auscultation non réalisée ni troncature), blocage sans poids sans appel LLM, HMAC valide. |

### 4. `nuru_agri_ood_field_benchmark_v1` (467 photos terrain sauvages hors-distribution sur `SautiLM-Nuru-Agri v2`)

| Suite hors-distribution (0% chevauchement PlantVillage) | Images | Top-1 brut | Précision sélective (`≥ 0.55`) | Abstention | Diagnostic scientifique |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Suite aveugle stricte (`PlantDoc test/` + Wikimedia terrain)** | **`227`** | `61.7%` | **`80.3%`** | `37.4%` | `maize_rust` **`90.0%`**, `healthy_leaf` **`88.2%`** sélectif, `non_plant` **`82.0%`** sélectif (`27.8 ms/image`). |
| **Suite sauvage complète (`PlantDoc` + Wikimedia)** | **`467`** | `52.7%` | **`69.2%`** | `38.8%` | Met en évidence le shift studio→champ sur `tomato_blight` (`14.1%` brut) et `banana_sigatoka` (`20.0%`) ; 4/9 cultures clés restent à collecter au champ — correctif **`Nuru-Agri v3`** poussé sur `SautiLM-Forge`. |

### 5. `pixel7_physical_android_hardware_v2` (Matériel Physique Android — `Google Pixel 7`, Android 17, ARM64)

| Application & Pipeline mesuré sur Pixel 7 | Latence & Débit réels | Mémoire RAM réelle & Thermique | Preuves matérielles vérifiées en direct |
| :--- | :--- | :--- | :--- |
| **`Juamea` (`com.musantek.juamea`) — `Nuru-Agri` + SQLite FTS4 6 pays EAC** | Cold start **`85 ms`**, **150 itérations** : **`51.64 ms/img`** (`p95 = 61.51 ms`), RAG 6 pays **`81.19 ms`**, **production `evaluateCropImage()` E2E = `457 ms`** (`3 613` car., `0` appel VLM) | Courant **`413.75 Mo RSS`**, pic debug 150-iter `677.5 Mo RSS`, temp **`38.1 °C → 38.9 °C`** | `com.google.ai.edge.litert:litert:1.4.2` + `buildDeterministicAgronomyReport()` actif par défaut + `agri_fts4` classé ; `cassava_cmd` `89.9 %` & `maize_rust` `87.4 %` corrects (`healthy_leaf` confondu `maize_faw`, confirmant le besoin de `Nuru-Agri v3`). |
| **`SautiLM` (`com.musantek.sautilm`) — `sautilm-jua.litertlm` (`283.48 Mo`) + FTS4 classé + 5/5 Garde-fous** | FTS4 **`Article 18` #1 en `15 ms`** *(vs `204 ms` LIKE)*, **OHADA `AUSCGIE` #1 en `48 ms`**, **`ddà` #1 en `73 ms`** ; chargement Jua **`8.98 s`**, génération **`19.0 – 29.8 tok/s`** | Baseline `448.2 Mo` → pic debug **`1 290.1 Mo RSS`**, **5/5 garde-fous verts** (sans poids, `ceftriaxone`, `560 mg`, `ddà`, `Art. 999`) | Les sorties brutes `270M` sur Pixel 7 (`Article 18 : 12 ans` en boucle, `ddà = Mtuu`) prouvent matériellement pourquoi nos garde-fous déterministes câblés en production sont indispensables. |
| **`SautiLM` — `SautiLM-Kuu-STEM` (`1B` INT4, `549.58 Mo`) sur Pixel 7** | Chargement **`20.12 s`**, génération **`4.4 – 15.0 tok/s`** (`35` tok en `7.90 s` / `52` tok en `3.47 s`), **Loi d'Ohm exacte `U = 2.5 * 12 = 30 V`** & Mitose/Méiose propres | Pic debug **`1 486.3 Mo RSS`** (`~1.1–1.2 Go` estimés Release AOT), temp **`38.9 °C → 39.1 °C`** | Premier profilage physique Android du `1B` INT4 validé sans crash ; profilage sur téléphone physique `4 Go RAM` (`Tecno`/`Infinix`) reste à mener en pré-pilote. |

---

## Exécution locale

```bash
# Tests unitaires (10/10)
python -m unittest discover -s tests -v

# Évaluation Bbadha live sur LiteRT-LM CPU
python -m src.evaluator --model ../SautiLM-Forge/kaggle_output/sautilm-jua.litertlm --lexicon ../SautiLM-Forge/data/bbadha_full_lexicon.json --no-gpu
```

Rapports JSON complets dans [`reports/`](reports/) (`sautilm_jua_bbadha_report.json`, `sautilm_domain_eval_v2_report.json`, `afyaspeak_live_benchmark_report.json`, `nuru_agri_ood_field_benchmark_report.json`, `pixel7_android_hardware_report.json`).

---

## Citation Académique (DOI & ORCID)

- **Technical Report DOI** : [`10.5281/zenodo.24445686`](https://doi.org/10.5281/zenodo.24445686)
- **Authors ORCID** : Georges Byona ([`0009-0007-6097-4340`](https://orcid.org/0009-0007-6097-4340)) • Abraham Imani ([`0009-0000-7431-6153`](https://orcid.org/0009-0000-7431-6153))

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

