# soc575-css-mapping
Exploratory course project mapping CSS authors and topics (open science workflow)
# SOC575 CSS Mapping (Exploratory Course Project)

Exploratory mapping of **WHO** produces Computational Social Science (RQ1) and **WHAT** epistemological orientations appear (RQ2) across four post-2009 journals using OpenAlex metadata and a human-validated sample.

## Corpus Scope
- **Venues:** *EPJ Data Science* (2012–), *Big Data & Society* (2014–), *Journal of Computational Social Science* (2018–), *Journal of Social Computing* (2020–).
- **Boundary rule:** Venue-based inclusion (peer-reviewed research articles; excludes editorials, errata, book reviews, and front/back matter).
- **Data-sharing norm:** Only DOIs/OpenAlex IDs, aggregate counts, rubrics, and prompts are stored here—**no copyrighted PDFs or scraped full texts**.

## Open Science & Limitations (Munich Manifesto Alignment)
- **Honesty:** Staggered launch years mean early periods have zero/low counts for newer venues; abstract-level coding can compress theory.
- **Justice & Diversity:** English-language, venue-bounded OpenAlex indexing under-represents non-English, Global South, and non-journal CSS work.
- **Resilience:** All filter rules, model names/dates, and manual audit checks are logged in `docs/decision-log.md` and `code/llm_coding_prompt.md`.

## Data Strategy
-Raw OpenAlex metadata exports for the four included journals (EPJ Data Science, Big Data & Society, Journal of Computational Social Science, and Journal of Social Computing) are stored in docs/raw. 
-To keep this first-time course project manageable, the corpus includes only post-2009 journals—excluding Social Science Computer Review (pre-2009) and JASSS (focused primarily on computer simulation rather than data-driven CSS).

## Limitations
### Phase 3 ("WHAT") Sampling & Analysis Scope
Rather than downloading and coding the entire 2,281-paper corpus, Phase 3 uses a **volume-proportional stratified random sample of 30 papers** (`seed = 5752026`) spanning the four included journals and two time periods (`pre-2020` vs. `2020+`; 7 populated strata, as *Journal of Social Computing* launched in 2020)[cite: 10]. 

- **Analysis approach:** Both unsupervised (topic/clustering) and supervised/LLM-assisted analyses are applied exclusively to this 30-paper sample rather than the full corpus or full manual close-reading.
- **Reproducibility & transparency:** Exact prompts, model versions, and run dates are recorded in `code/` to account for LLM drift.
- **Known limitation:** Because n = 30 is a small exploratory sample and coding relies on LLM-assisted categorization rather than independent human double-coding, Phase 3 findings should be read as **indicative patterns** rather than corpus-wide estimates.
