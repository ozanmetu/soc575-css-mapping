# Methodological & Analytical Decisions Log

**Project:** Mapping Computational Social Science (CSS) — WHO, WHAT & Calibration Pilot  
**Corpus:** 4 flagship post-2009 CSS-aligned journals via OpenAlex (`data/processed/css_4journals_merged.csv`)  
**Last Updated:** 2026-12-27

This log documents key boundary, counting, modeling, and validation decisions across the pipeline to ensure transparency, reproducibility, and clear distinction between classical descriptive statistics, unsupervised machine learning, and generative AI proof-of-concept steps.

---

## 1. Corpus & Boundary Specification

| Decision | Choice Made | Rationale | Caveats / Trade-offs |
| :--- | :--- | :--- | :--- |
| **Sampling strategy** | **Venue-based** (curated flagship journals) rather than keyword-only search | Produces a clean, auditable boundary with lower classification drift than noisy database queries or opaque subject labels. | Non-CSS papers inside selected venues may be included; CSS papers in general journals (e.g., *PNAS*, *Nature*) are excluded. |
| **Temporal anchor** | **Post-2009** journal launch criterion (anchored to Lazer et al., 2009) | Aligns the corpus with the contemporary institutionalization of CSS and avoids mixing legacy pre-2009 venues (e.g., *Social Science Computer Review*, 1983). | Creates **staggered entry windows** (2009–2011 empty; later launches like *JCSS* [2018] and *JSC* [2020] have fewer total years). Report normalized shares alongside raw counts. |
| **Selected journals (n = 4)** | *Big Data & Society* (2014), *EPJ Data Science* (2012), *Journal of Computational Social Science* (2018), *Journal of Social Computing* (2020) | Captures both the computational/trace-data core (*EPJ DS*, *JCSS*, *JSC*) and the critical/epistemological foil (*BD&S*) to avoid selection bias toward positivism. | Excluded simulation-only venues (e.g., *JASSS*, 1998) as a scope decision—not because ABM lies outside CSS. |

---

## 2. WHO Analysis (Actors, Geography, Mobility & Training)

### 2.1 Country & Institutional Counting
* **Exploded affiliations (`fig1_top10_countries.png`, `fig3_journal_country_heatmap.png`, `world_map_all_countries_log.jpg`):**
  * **Rule:** Multi-affiliation rows are unstacked so every country listed on a paper receives a mention count.
  * **Interpretation:** Measures *affiliation visibility/participation*, **not** unique authors or unique papers. Totals across countries exceed the paper count.
  * **ISO codes:** Standard ISO 3166-1 alpha-2 codes are used (`CN` = China, **not** Canada [`CA`]; `GB` = United Kingdom).
* **Global map scaling:**
  * Both world maps use $\log(1 + \text{count})$ color scaling so US volume does not wash out the long tail.
  * **Gray areas** indicate **zero mapped affiliations in this 4-journal English-language OpenAlex export**, *not* zero CSS research globally.
  * **Visual note:** Maps use a Pacific-centered projection; publication and citation maps use different color palettes (dark navy = high vs. yellow = high on Viridis).

### 2.2 Citation Visibility & Fractional Counting
* **Fractional vs. full-credit citations (`world_map_all_countries_citations_log.jpg`, `top25_authors_visibility.jpg`):**
  * **Rule:** For fractional citations, each paper's citation count is divided evenly by the number of distinct countries (or authors) on that `Work ID` ($1 / n$).
  * **Rationale:** Prevents double-counting global multi-author hits across every participating country/author.
  * **Dumbbell plot reading:** Line length indicates co-authorship dilution (long lines = large multi-author team hits); horizontal position on the $\log$ x-axis indicates actual citation visibility. Ranked by fractional citations.

### 2.3 Co-Authorship Core Network (`fig4_coauthorship_network_core.jpg`)
* **Filter:** Connected authors with **$\ge 3$ papers** in the 4-journal corpus (isolates removed for readability).
* **Interpretation:** Maps the *repeat, connected computational core*, not total visibility. Scholars with 1–2 highly cited papers (e.g., *Jenna Burrell*, Wachter–Mittelstadt–Floridi cluster) do not appear here.
* **Caveat:** Node placement reflects a force-directed layout algorithm, not geographic distance.

### 2.4 Mobility & Doctoral Training (`fig2_origin_vs_current_country.png`, `top15_degree_history.jpeg`)
* **Origin vs. current affiliation:** Small manually matched subset (max count = 5). Presented strictly as an **illustrative snapshot** of mobility/brain-gain patterns, not a field-wide statistical estimate.
* **Unit mismatch:** Origin counts **authors**; current affiliation counts **mentions**.
* **Top-15 PhD trajectories (centerpiece):** Ranked by article mentions inside the 4-journal corpus ($N = 15$). Key finding: 11/15 (73.3%) trained in Computer Science (6; 40.0%) or Physics (5; 33.3%), with 1 each in Sociology, Applied Math, Engineering, and Psychology/AI.
* **Visual flag:** Legend box slightly overlaps `Iran -> Ireland` on the bottom row (*Taha Yasseri*) in the exported JPEG.

---

## 3. WHAT Analysis (Classical Text Stats & Unsupervised ML)

### 3.1 Method Classification (Clarity Check)
| Method / Artifact | Classification | Notes |
| :--- | :--- | :--- |
| Title unigrams & bigrams (`fig1_title_unigrams_bigrams.png`) | Classical descriptive counting | Title-only; stopwords stripped via custom regex/list. Generic words (`how`, `through`, `big`) leaked into unigrams; bigrams provide cleaner signal. |
| Keyword co-occurrence (`fig4_keyword_cooccurrence_top20.png`) | Classical descriptive counting | Shared papers per normalized keyword pair. Strongly reflects **API-era data access** (13/20 top pairs include `twitter`). |
| Temporal keyword shifts (`fig3_keyword_temporal_shifts.png`) | Classical corpus statistics | **Smoothed log-odds ratio** comparing $\le 2020$ vs. $2021+$. Not machine learning. |
| Keywords $\times$ Journal (`fig1_keywords_x_journal_heatmap.png`) | Classical descriptive cross-tab | Independent column shares (`% of journal corpus`). |
| NMF Topic Modeling (`fig2_journal_nmf_topic_heatmap.png`) | **Unsupervised Machine Learning** | Matrix decomposition on abstracts. Human validation/labeling required. |
| Sentence Embeddings, Dendrogram & Similarity Matrix (`phase3_step3_embeddings.py`) | **Unsupervised Machine Learning** | Dense vector similarity + average-linkage hierarchical clustering ($n = 30$). |
| LLM JSON Rubric Coding ($n = 30$) | **Generative AI / Zero-Shot Annotation** | No model weights trained or fine-tuned. Proof-of-concept only. |

### 3.2 Temporal Keyword Shift Parameters (`what_titles_keywords.py`)
* **Era split:** `Year <= 2020` (`pre_2020`) vs. `Year >= 2021` (`2021_plus`). **Manually chosen** substantive cutoff (not algorithmically detected).
* **Minimum frequency:** Keywords must appear in **$\ge 8$ papers** total to suppress rare-term noise.
* **Smoothing:** $\alpha = 0.5$ pseudo-count added to numerator and denominator so zero counts in one period do not produce $\pm\infty$.
* **Denominator:** Unique `Work ID`s *with non-empty keywords* within each period.
* **Interpretation:** Negative ("fading") values indicate *lower relative odds in 2021+*, not absolute disappearance.

### 3.3 NMF Topic Modeling Audit
* **Alignment issue (MUST FIX before final slides):** The recommended topic-name table uses **1-based IDs (`T1`–`T8`)**, while `fig2_journal_nmf_topic_heatmap.png` uses **0-based IDs (`T0`–`T7`)** without labels. Verify index mapping before combining them on a slide.
* **Label refinement flags:**
  * `T2` (`Critical Big Data`) mixes critical terms with generic boilerplate (`data`, `big`, `research`, `science`, `article`).
  * `T6` (`Surveillance`) is more accurately labeled *Algorithmic Governance & Surveillance*.

---

## 4. Calibration Pilot ($n = 30$ Full-Text PDFs)

* **Scope:** Stratified sample of **30 manually downloaded PDFs** used strictly as a **proof-of-concept** for full-text computational coding (not representative of the entire corpus).
* **LLM JSON coding rubric:** Prompted zero-shot (`Gemini Neon`, new chat per paper) to emit `primary_topic`, `method_family`, `epistemic_stance`, `data_type`, a verbatim `evidence_quote`, `confidence`, and `brief_rationale`. Requires human inter-rater validation before scaling.
* **Full-text bigram check (`fig1_top15_bigrams.png`):** Uncleaned PDF extraction allowed header/license boilerplate (`social science`, `journal computational`, `creative commons`, `open access`, `new york`) to dominate the top ranks.

### Code Audit Findings (`phase3_step3_embeddings.py`)
1. **Silent token truncation:** `load_corpus()` slices `MAX_WORDS = 2500`, but `sentence-transformers/all-MiniLM-L6-v2` truncates inputs at **256 word pieces** (~180–200 words) by default. Everything after the opening paragraphs is ignored unless chunked and mean-pooled.
2. **Metadata leakage:** `make_input()` prepends `Journal: {row['journal']}` to `embed_input`. Combined with truncation, papers may cluster partly on journal name rather than pure content.
3. **Axis label clipping:** `r.journal[:10]` clips both *Journal of Computational Social Science* and *Journal of Social Computing* to `"Journal of |"`.
4. **Fallback logging:** Verify console output (`Backend: ...`) to confirm whether `all-MiniLM-L6-v2` or the `TF-IDF + TruncatedSVD` fallback generated the final plots.
5. **Cosine similarity interpretation (`fig4_similarity_heatmap_n30.jpg`):** Evaluated as a *diagnostic check* showing moderate, porous overlap (~0.2–0.5 off-diagonal) rather than sealed silos.

---

## 5. Open Action Items Before Final Submission

- [ ] Reconcile NMF topic IDs (`T0`–`T7` vs. `T1`–`T8`) and place topic names directly on the heatmap.
- [ ] Strip PDF headers, footers, and open-access license boilerplate before re-running full-text bigrams or embeddings.
- [ ] Remove `Journal:` prefix from `embed_input` and implement chunking/mean-pooling (or a longer-context model) if scaling embeddings beyond the $n = 30$ pilot.
- [ ] Replace `r.journal[:10]` with distinct short labels (`BD&S`, `EPJ DS`, `JCSS`, `JSC`) in dendrogram and similarity heatmap plots.
- [ ] Record exact denominator counts (`N` papers with non-missing country/abstract/keyword metadata) and `Backend:` string for final documentation.
- [ ] Fix legend overlap on `top15_degree_history.jpeg` (*Taha Yasseri* row: `Iran -> Ireland`) if re-exporting figures.