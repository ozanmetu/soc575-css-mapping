# SOC575 CSS Mapping (Exploratory Course Project)

Exploratory open-science workflow mapping **WHO** produces Computational Social Science (RQ1) and **WHAT** epistemological orientations appear (RQ2) across four post-2009 journals using OpenAlex metadata, citation/author-bio analyses, and a stratified 30-paper sample.

## Corpus Scope & Data Strategy
- **Venues:** *EPJ Data Science* (2012–), *Big Data & Society* (2014–), *Journal of Computational Social Science* (2018–), and *Journal of Social Computing* (2020–).
- **Inclusion criteria:** Post-2009 peer-reviewed research articles only (excludes editorials, errata, book reviews, and front/back matter). *Social Science Computer Review* (pre-2009) and *JASSS* (focused primarily on computer simulation rather than data-driven CSS) were excluded to keep this first-time course project manageable.
- **Raw metadata:** OpenAlex exports for the four included journals are stored in `docs/raw/`.
- **Data-sharing norm:** Only DOIs/OpenAlex IDs, aggregate counts, rubrics, prompts, and derived summaries are stored here—**no copyrighted PDFs or scraped full texts**.

## Repository Structure
- `scripts/` — Analysis and pipeline scripts consolidated from the project root (run from the repository root so relative paths resolve cleanly).
- `docs/raw/` — Raw OpenAlex metadata exports for the four included journals.
- `docs/decision-log.md` — Chronological log of corpus, sampling, coding, and workflow decisions.
- `code/llm_coding_prompt.md` — Prompt text, model details, and run notes for LLM-assisted coding.
- `data/samples/` — Stratified 30-paper calibration sample (`what_calibration_sample_n30_2way_seed5752026.csv`) and stratum allocation table.
- `data/processed/` — Cleaned corpus tables, extracted text/audit files (`pdf_30_texts.jsonl`, `pdf_30_audit.csv`), and exploded author/country tables.
- `outputs/` — Generated tables and figures:
  - `outputs/citations/` — Star papers, venue citation distributions, age-adjusted impact, and author/country visibility (`table_top15_authors.csv`, `top25_authors_visibility.csv`).
  - `outputs/top15_bios/` — Biographical summaries and figures derived from `authors_bios_clean.json`.
  - `outputs/phase3_n30_baselines/` — Descriptive text baselines for the *n* = 30 PDF sample.
  - `outputs/phase3_n30_coding/` — Raw LLM coding log (`llm_outputs_n30.jsonl`) and `human_audit_sheet_n30.csv`.

## Open Science & Limitations (Munich Manifesto Alignment)
- **Honesty:** Staggered launch years mean early periods have zero/low counts for newer venues (2009–2011 is empty); abstract-level coding can compress theory.
- **Justice & Diversity:** English-language, venue-bounded OpenAlex indexing under-represents non-English, Global South, and non-journal CSS work.
- **Resilience:** All filter rules, model names/dates, and manual audit checks are logged in `docs/decision-log.md` and `code/llm_coding_prompt.md`.

### Phase 3 ("WHAT") Sampling & Analysis Scope
Rather than downloading and coding the entire 2,281-paper corpus, Phase 3 uses a **volume-proportional stratified random sample of 30 papers** (`seed = 5752026`) spanning the four included journals and two time periods (`pre-2020` vs. `2020+`; 7 populated strata, as *Journal of Social Computing* launched in 2020).

- **Analysis approach:** Unsupervised baselines and LLM-assisted categorization are applied exclusively to this 30-paper sample (30 unique Work IDs) rather than the full corpus or full manual close-reading.
- **Reproducibility & transparency:** Exact prompts, model versions, and run dates are recorded under `code/` to account for LLM drift.
- **Known limitations:** Because *n* = 30 is a small exploratory sample and coding relies on LLM-assisted categorization paired with targeted spot-checking rather than independent human double-coding, Phase 3 findings should be read as **indicative patterns** rather than corpus-wide estimates. Biographical and metadata summaries should likewise be interpreted with caveats for empty nationality arrays, multi-country joint appointments, and pre-Bologna degree structures.
