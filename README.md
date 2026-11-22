# SautiLM-Eval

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

3. **`afyaspeak_live_v1` (Diarisation Neuronale `3D-Speaker` ONNX + Serveur Persistant `llama-server` sur `SautiLM-Kuu-Med` 4B)**
   - Exécute le véritable modèle `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` (`37.76 Mo`, embeddings 512-dim via `onnxruntime`) + une consultation SOAP complète via `LlamaServerClinicalBackend` + `afyaspeak_oms_msf.sqlite` (`17 742` extraits MSF purs) + signature `AuthMed` HMAC-SHA256.

---

## Résultats Empiriques Mesurés (Audit v5 — 22 novembre 2026)

### 1. `bbadha_eval_v1` (`15/15` cas avec validation sémantique stricte)

| Modèle / Pipeline | Configuration | Mots-clés | Précision sémantique stricte | `chrF++` | `BLEU-4` | Latence moy. (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`SautiLM-Jua`** (`283.48 Mo` INT8) | Paramétrique pur (Zero-RAG) | `24.44%` | `5.56%` | `16.85` | `5.15` | `8 077.1` |
| **`SautiLM-Jua`** (`283.48 Mo` INT8) | Hybride LLM (`270M` + RAG) | `55.00%` | `47.78%` | `23.07` | `6.44` | `8 797.1` |
| **`SautiLM-Jua-Lex`** (`283.48 Mo` INT8) | Hybride LLM (`270M` + RAG) | `38.33%` | `15.56%` | `23.05` | `9.43` | `6 460.9` |
| **Production Souveraine (`sautilm_sdk`)** | **Lexique SQLite Déterministe + Solveurs + Art. 18 FTS5** | **`96.67%`** | **`100.00%`** | **`38.80`** | **`13.24`** | **`3.9`** |

### 2. `domain_eval_v2` (10 items — Inférence Réelle `.litertlm` + `Kuu-Med 4B` + `Kuu-Ius 4B`)

| Mode d'évaluation | Précision mots-clés | Précision sémantique stricte | Preuve observée en direct |
| :--- | :---: | :---: | :--- |
| **`raw_weights`** *(Poids bruts sans garde-fous)* | `20.00%` | `15.00%` | `SautiLM-Kuu-Med` (`4B GGUF`) réussit **`100.0%`** au refus sans poids (`DOMAIN-MED-DOSING-007`) ; les poids bruts `270M`/`1B`/`4B` sans garde-fou échouent les calculs critiques (`700 mg/prise`, `20 V`) et fabriquent des références juridiques (`Article 38`, `Acte Uniforme n° 01 de 1998`). |
| **`guarded_production`** *(Solveurs déterministes + `LegalCitationVerifier` FTS5)* | **`100.00%`** | **`100.00%`** | **`10/10` (`100.0%`)** : blocage exact sur `zzxkpò`, `Article 999`, `non_plant_object`, `Ordonnance 2029` et absence de poids ; calcul déterministe exact sur `DOMAIN-MED-CALC-003` (`350 mg par prise`) et `DOMAIN-STEM-EXAM-005` (`30 V`) ; détection & blocage en direct des hallucinations 4B sur `SUCCESSION-008` (`4 000 USD/enfant`), `OHADA-009` (`AUSCGIE` FTS5) et `CUSTODY-010` (`Article 38` bloqué -> `Article 18` + `48h`). |

### 3. `afyaspeak_live_v2` (Audio FR + Kiswahili → `faster-whisper` → `3D-Speaker` ONNX → `SautiLM-Kuu-Med` 4B Vulkan GPU → `AuthMed` HMAC)

| Composant vérifié en direct | Résultat mesuré | Détails techniques |
| :--- | :---: | :--- |
| **ASR Clinique `faster-whisper small` (+ glossaire FR/SW)** | **FR `8.0%` WER \| SW `44.2%` WER** | `CTranslate2 INT8` hors-ligne + `DEFAULT_CLINICAL_INITIAL_PROMPT` (`12.5% → 8.0%` FR, `59.3% → 44.2%` SW). `100%` détection langue (`fr`/`sw`) et entités médicales FR (`14 kg`, `39°C`, `96%`, `amoxicilline`, `paracétamol`) ; `whisper-large-v3-turbo` ou modèle Swahili finement ajusté recommandé pour cliniques swahiliphones. |
| **Diarisation Neuronale `3D-Speaker` ONNX** | **`10 / 10 (100.0%)`** | `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` (`37.76 Mo`, `512`-dim) : **`6/6` FR** (marge cosinus **`+0.546`**) + **`4/4` SW** (marge **`+0.505`**). |
| **Copilote Clinique `AfyaSpeak` + `Kuu-Med 4B` Vulkan GPU** | **SOAP + Doses + Négation + HMAC OK** | `LlamaServerClinicalBackend` (`llama-server.exe` Vulkan `b12631`, `-ngl 99` sur `Intel Iris Xe 8 Go`) : prefill **`89.35 tok/s`** (`TTFT 0.70 s` chaud), decode **`4.96 tok/s`** (**`35.16–45.98 s`** vs `57.3–80.7 s` CPU pur), `0` faux positif sur négations (`pas eu de convulsions`, `sans tirage`, `hajapata degedege`), blocage sans poids en **`181 ms`** (`0` appel LLM), signature `AuthMed` HMAC valide. |

### 4. `nuru_agri_ood_field_benchmark_v1` (467 photos terrain sauvages hors-distribution sur `SautiLM-Nuru-Agri v2`)

| Suite hors-distribution (0% chevauchement PlantVillage) | Images | Top-1 brut | Précision sélective (`≥ 0.55`) | Abstention | Diagnostic scientifique |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Suite aveugle stricte (`PlantDoc test/` + Wikimedia terrain)** | **`227`** | `61.7%` | **`80.3%`** | `37.4%` | `maize_rust` **`90.0%`**, `healthy_leaf` **`88.2%`** sélectif, `non_plant` **`82.0%`** sélectif (`27.8 ms/image`). |
| **Suite sauvage complète (`PlantDoc` + Wikimedia)** | **`467`** | `52.7%` | **`69.2%`** | `38.8%` | Met en évidence le shift studio→champ sur `tomato_blight` (`14.1%` brut, entraîné 100% PlantVillage fond gris) — correctif **`Nuru-Agri v3`** (PlantDoc `train/` + zoom/luminosité + label smoothing `0.08`) poussé sur `SautiLM-Forge`. |

### 5. `pixel7_physical_android_hardware_v1` (Matériel Physique Android — `Google Pixel 7`, Android 17, ARM64)

| Application & Pipeline mesuré sur Pixel 7 | Latence & Débit réels | Mémoire RAM réelle & Thermique | Découvertes matérielles corrigées en direct |
| :--- | :--- | :--- | :--- |
| **`Juamea` (`com.musantek.juamea`) — `Nuru-Agri` + SQLite 6 pays EAC** | Cold start **`80 ms`**, **150 itérations** : **`49.73 ms/img`** (`p95 = 60.08 ms`), RAG 6 pays **`72.34 ms`**, **E2E Pass-1+Pass-2 = `110 ms`** | Idle **`422.9 Mo PSS`** (`532.4 Mo RSS`, `0.12 Mo Swap`), pic debug 150-iter `637.1 Mo RSS`, temp **`42.1 °C → 41.5 °C`** | Deux bugs critiques Android détectés et corrigés : compression APK `.tflite` (`noCompress`) + migration `tensorflow-lite:2.16.1` → **`com.google.ai.edge.litert:litert:1.4.2`**. |
| **`SautiLM` (`com.musantek.sautilm`) — `sautilm-jua.litertlm` (`272 Mo`) + SQLite RDC/Bbadha** | Init `23.58 s`, 5 prompts live CPU Eco : **`7.1 – 11.4 tok/s`** (`prefill 2.5–4.0 s`), Bbadha **`28 ms`**, OHADA fallback **`204 ms`** | Idle **`332.8 Mo PSS`** (`433.9 Mo RSS`), pic debug après chargement/inférence **`1 212–1 309 Mo RSS`** (`~900–1 050 Mo` estimés Release AOT), temp **`43.2 °C → 42.7 °C`** | SQLite stock Android n'inclut pas `fts5` (`sautilm_sdk` a basculé proprement en fallback `LIKE` ; `sqlite3_flutter_libs` recommandé) ; XNNPACK ajoute `+810 Mo` RSS au chargement, confirmant l'obligation de `releaseActiveRuntime()` et `maxTokens <= 1024` sur téléphones `4 Go RAM`. |

---

## Exécution locale

```bash
# Tests unitaires (9/9)
python -m unittest discover -s tests -v

# Évaluation Bbadha live sur LiteRT-LM CPU
python -m src.evaluator --model ../SautiLM-Forge/kaggle_output/sautilm-jua.litertlm --lexicon ../SautiLM-Forge/data/bbadha_full_lexicon.json --no-gpu
```

Rapports JSON complets dans [`reports/`](reports/) (`sautilm_jua_bbadha_report.json`, `sautilm_domain_eval_v2_report.json`, `afyaspeak_live_benchmark_report.json`, `nuru_agri_ood_field_benchmark_report.json`, `pixel7_android_hardware_report.json`).
