2026-12-19: Created repository for SOC575 exploratory CSS project.
#
2026-12-19: Finalized 4 post-2009 venues; excluded *Social Science Computer Review* (pre-2009 anchor) and *JASSS* (simulation focus) per proposal screening.
#
2026-12-19: Uploaded raw OpenAlex CSV exports for the four post-2009 journals to docs/raw, excluded Social Science Computer Review (pre-2009) and JASSS (simulation-focused) to keep the beginner course-project scope manageable, and deferred folder cleanup and OpenAlex ID verification.
#
2026-12-20: Audited completeness across all four journals and retained rows with missing abstracts or affiliations in the master corpus rather than dropping them; noted that Journal of Computational Social Science is missing 56.12% of abstracts and Journal of Social Computing has ~10–12% missingness in authors, institutions/ROR IDs, and countries, so missing-abstract records will be filtered out only during RQ2 text analysis.
#
- 2026-12-20 (Phase 2A — WHO): Computed exploded affiliation and author counts (`countries_exploded.csv`, `institutions_exploded.csv`, `authors_exploded.csv`) via `plot_who.py`; counts represent affiliation/author mentions rather than fractionalized credit, and *Journal of Social Computing* has roughly 10–12% missing institution/country metadata to note in table captions.
- 2026-12-20 (Phase 2A — Collaboration & ROR): Generated productivity, single- vs. multi-author, co-authorship network, and ROR tables/figures via `phase2_collab_and_ror.py` (keeping live ROR API enrichment optional/logged).
- 2026-12-20 (Phase 2B — Citations): Added `citation_analysis.py` outputs under `outputs/citations/` covering top-cited "star" papers, skewed venue distributions (medians/IQRs), publication-year age effects, and shared-credit author/country joins[cite: 10].
- 2026-12-20 (Repo Sync): Batch-pushed Phase 2 scripts, CSV summaries, and PNG figures from local `C:\Projects\soc575-css-mapping` instead of manual browser uploads[cite: 10, 11].
#
- 2026-12-20 (Phase 3 — Sampling Scope Pivot): Transitioned the "WHAT" (text/epistemology) analysis from full-corpus downloading to a volume-proportional stratified random sample of n = 30 papers drawn from the 2,281-paper merged corpus (seed: 5752026; saved as `data/samples/what_calibration_sample_n30_2way_seed5752026.csv`).
  - Stratification design: 4 post-2009 journals × 2 periods (`pre-2020` vs. `2020+`) = 7 populated strata (*Journal of Social Computing* has 0 pre-2020 papers due to its 2020 launch).
  - Allocation: *Big Data & Society* (12: 3 pre-2020, 9 2020+), *EPJ Data Science* (9: 3 pre-2020, 6 2020+), *Journal of Computational Social Science* (7: 1 pre-2020, 6 2020+), *Journal of Social Computing* (2: 0 pre-2020, 2 2020+).
- 2026-12-20 (Phase 3 — LLM-Assisted Analysis): Decided not to use AI to download full texts for the entire corpus and not to conduct full close-reading of all 30 papers. Instead, both unsupervised (e.g., topic modeling/clustering) and supervised/LLM-assisted analyses will be run solely on this 30-paper sample to explore themes, methods, and epistemological framing. Exact model names, dates, temperatures, and prompts will be logged under `code/`.
