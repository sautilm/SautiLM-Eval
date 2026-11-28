# SautiLM-Eval • Directives d'Évaluation & Continuité

* **Dépôt privé de référence :** `../../sautilm-internal-docs` (`https://github.com/sautilm/sautilm-internal-docs.git`). Vérifier sa présence sur le poste avant de concevoir de nouveaux benchmarks.
* **Nomenclature officielle des modèles évalués :** `SautiLM-Radi` (ultra-rapide / très faible latence « Flash », `< 50 ms`), `SautiLM-Nuru` (vision collaborative `TFLite INT8`), `SautiLM-Jua` (noyau `270M` et spécialités indépendantes : `SautiLM-Jua-STEM`, `SautiLM-Jua-Lex`, `SautiLM-Jua-Med`, `SautiLM-Jua-Agri`, `SautiLM-Jua-Ius`, `SautiLM-Jua-Fin`, `SautiLM-Jua-Civ`), et `SautiLM-Kuu` (`1B` mobile `SautiLM-Kuu-STEM` & `4B` PC `SautiLM-Kuu-Med`, `SautiLM-Kuu-Ius`).
* Chaque domaine doit être évalué avec **cloisonnement strict** : aucune fuite de vocabulaire Bbadha ni de termes juridiques dans les évaluations `STEM`, `Med` ou `Agri`.

## Institutional Identity & Brand Rule (Strict — Mandatory for All AI Agents)

* **Official Institution Name:** Always use **`SautiLM Research`** (or **`SautiLM`**, Bunia, Ituri, Democratic Republic of the Congo — `https://sautilm.com`) as the sole research institution, publisher, and model creator across all papers, system prompts, model cards, `CITATION.cff`, and UI strings.
* **Partner Role of MusanTek:** Never write `"MusanTek Research"` or `"by MusanTek"`. **MusanTek** (`https://musantek.com`) is strictly an engineering and incubation **partner** supporting SautiLM (note: existing Android technical package identifiers `com.musantek.*` must remain unchanged for APK compatibility).

## Research Paper Style Standard (Locked — Overleaf LaTeX Only)

* **No Local PDFs:** Never generate local PDFs for research papers; always edit the Overleaf LaTeX source (../../sautilm-internal-docs/docs/releases-and-papers/latex_overleaf/main.tex).
* **Locked Layout (Do Not Change):** Classic IEEE / APA / arXiv academic single-column style using **Latin Modern Roman** (lmodern, 10pt, 22mm margins), clean centered title with no horizontal rules and no manual line breaks, single-line \mbox{...} authors with compact circular green \orcidicon{...}, 1-line italic affiliations, **pure white indented Abstract** (djustwidth{14mm}{14mm}) with Index Terms---, ooktabs tables wrapped in esizebox{	extwidth}{!}{...}, [H] float placement, and CRediT Author Contributions.

## Commits et pull requests

- Ne jamais ajouter de ligne `Co-Authored-By`, de signature, de lien ou de mention de Claude, Claude Code ou Anthropic dans les messages de commit, les descriptions de PR, les tags ou les notes de version.
- Le seul auteur des commits et des PR est le propriétaire du dépôt.
