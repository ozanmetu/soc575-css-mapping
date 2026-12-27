# SOC575 CSS Mapping (Exploratory Course Project)

Exploratory open-science workflow mapping **WHO** produces Computational Social Science (RQ1) and **WHAT** themes and epistemological orientations appear (RQ2) across four post-2009 journals using OpenAlex metadata, bibliometric/network analyses, unsupervised topic modeling, and a stratified 30-paper calibration pilot.

> **Methodological Audit & Parameters:** Detailed boundary rationales, counting definitions (*exploded* vs. *fractional*), smoothing parameters, code-audit findings, and open action items are maintained separately in [**`methodological_analytical_decisions_log.md`**](methodological_analytical_decisions_log.md).

## Project Overview & Analytical Pipeline

1. **Corpus Construction (`OpenAlex`):** Bounded venue-based metadata export (titles, abstracts, keywords, citations, affiliations) across four post-2009 CSS-aligned journals (`2,281` total papers in the core export).

2. **WHO (Actors, Geography & Training):**

   * Exploded country and institutional affiliation counts (`US`/`GB`/EU concentration) and journal-level geographic heatmaps.

   * Global publication and fractional citation choropleth maps ($\log(1 + \text{count})$).

   * Author citation visibility (*fractional* vs. *full-credit* dumbbell plot) and connected co-authorship core network ($\ge 3$ papers).

   * Illustrative origin-vs.-current mobility snapshot and **Top-15 doctoral-field trajectories** (centerpiece finding).

3. **WHAT (Themes, Shifts & Topic Modeling):**

   * Classical descriptive text analysis: title unigrams/bigrams, keyword co-occurrence pairs, and keyword $\times$ journal shares.

   * Classical corpus statistics: pre- vs. post-2020 smoothed log-odds keyword shifts ($\alpha = 0.5$, min 8 papers).

   * Unsupervised machine learning: **NMF topic modeling** on abstracts (`T1`–`T8`, human-labeled; see *Key Changes & Audit Flags* below).

4. **Calibration Pilot (**$n = 30$ **Full-Text PDFs):**

   * Volume-proportional stratified random sample (`seed = 5752026`) across the four venues and two eras (`pre-2020` vs. `2020+`; 7 populated strata).

   * Proof-of-concept pipeline combining zero-shot **LLM JSON rubric coding** (`Gemini Neon`), full-text bigram extraction, sentence embeddings, average-linkage hierarchical clustering, and a cosine similarity heatmap.

## Corpus Scope & Data-Sharing Norms

* **Included Venues (**$n = 4$**):** *EPJ Data Science* (2012–), *Big Data & Society* (2014–), *Journal of Computational Social Science* (2018–), and *Journal of Social Computing* (2020–).

* **Inclusion / Exclusion:** Post-2009 peer-reviewed research articles only (excludes editorials, errata, book reviews, and front/back matter). *Social Science Computer Review* (pre-2009 launch) and *JASSS* (simulation-focused scope) were excluded as explicit boundary decisions—see [`methodological_analytical_decisions_log.md`](methodological_analytical_decisions_log.md).

* **Data Sharing:** Only DOIs/OpenAlex IDs, aggregate tables, scripts, prompts, and derived summaries are committed here—**no copyrighted PDFs or restricted full-text dumps**.

## Key Process Changes & Known Audit Flags

To keep this project transparent and auditable, the following distinctions and revisions were identified during the final presentation review (full technical details are in [`methodological_analytical_decisions_log.md`](methodological_analytical_decisions_log.md)):

* **Statistical vs. ML Classification:** Title n-grams, keyword co-occurrence, and smoothed log-odds temporal shifts are **classical descriptive/corpus statistics** (not machine learning). Only **NMF topic modeling** and **sentence embeddings / hierarchical clustering** are unsupervised ML; the $n = 30$ rubric pass is **zero-shot generative AI annotation**.

* **Manual 2020 Split:** The $\le 2020$ vs. $2021+$ keyword-shift boundary was chosen manually as a substantive cutoff, not detected algorithmically.

* **NMF Topic Index Alignment:** The topic-name summary table uses 1-based IDs (`T1`–`T8`) while the exported heatmap uses 0-based IDs (`T0`–`T7`). Verify alignment before interpreting combined slides.

* **Embedding & PDF Boilerplate Caveats (**$n = 30$ **Pilot):**

  * Uncleaned PDF extraction allowed headers/licenses (`social science`, `creative commons`, `open access`) into the top full-text bigrams.

  * `all-MiniLM-L6-v2` silently truncates inputs at **256 word pieces** by default, and the script prepends `Journal:` metadata to the embedded string—meaning dendrogram/similarity clusters reflect *opening-text similarity plus venue metadata*, not pure full-text content.

  * Axis labels clipped both *Journal of Computational Social Science* and *Journal of Social Computing* to `"Journal of |"`.

## Repository Structure

* `methodological_analytical_decisions_log.md` — Dedicated methodological and analytical decisions log (boundary rules, counting formulas, code audits, and open action items).

* `scripts/` — Analysis and plotting scripts (run from the repository root so relative paths resolve cleanly).

* `docs/raw/` — Raw OpenAlex metadata exports for the four included journals.

* `code/llm_coding_prompt.md` — Exact JSON rubric prompt, model version, and run notes for the $n = 30$ calibration pass.

* `data/samples/` — Stratified 30-paper calibration sample (`what_calibration_sample_n30_2way_seed5752026.csv`) and stratum allocation table.

* `data/processed/` — Cleaned corpus tables, extracted text/audit files (`pdf_30_texts.jsonl`, `pdf_30_audit.csv`), and exploded author/country tables.

* `outputs/` — Generated tables and figures:

  * `outputs/maps/` — All-countries publication and fractional-citation world maps.

  * `outputs/citations/` — Star papers, venue citation distributions, age-adjusted impact, and author/country visibility (`top25_authors_visibility.csv`).

  * `outputs/collaboration/` — Productivity, co-authorship core network, and ROR summaries.

  * `outputs/top15_bios/` — Doctoral-field and trajectory summaries (`top15_degree_history.jpeg`).

  * `outputs/what_text/` — Title unigrams/bigrams, keyword co-occurrence, and smoothed log-odds temporal shifts.

  * `outputs/phase3_n30_baselines/` & `outputs/phase3_n30_embeddings/` — Descriptive baselines, dendrogram, and cosine similarity heatmap ($n = 30$).

  * `outputs/phase3_n30_coding/` — Raw LLM coding log (`llm_outputs_n30.jsonl`) and `human_audit_sheet_n30.csv`.

## Open Science & Limitations (Munich Manifesto Alignment)

* **Honesty:** Staggered journal launch dates create empty/low counts for newer venues (2009–2011 is empty); abstract-level coding compresses theoretical nuance; and the Top-15 PhD/mobility charts reflect small defined subsets rather than the entire field.

* **Justice & Diversity:** English-language, venue-bounded OpenAlex indexing under-represents non-English, Global South, and non-journal CSS scholarship. Gray regions on global maps indicate zero mapped affiliations in this 4-journal export, not zero research globally.

* **Resilience:** All sampling seeds (`5752026`), prompt texts, counting rules, and code-audit caveats are documented across `README.md`, `code/llm_coding_prompt.md`, and [`methodological_analytical_decisions_log.md`](methodological_analytical_decisions_log.md).

Because $n = 30$ is a small exploratory sample coded with zero-shot LLM assistance paired with targeted spot-checking rather than independent human double-coding, Phase 3 findings should be read strictly as **indicative patterns and a proof-of-concept** rather than corpus-wide estimates.