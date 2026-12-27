# Top 3 Failures & Fixes (AICTE AI&DS Local RAG)

1. **Q2 — Program Educational Objectives (PEOs) omitted (`0/1` in both `top_k=4` and `top_k=6`)**
   - **What happened:** The assistant abstained despite PEOs belonging in a model curriculum.
   - **Root cause:** Fixed-character chunking without section headers split front-matter tables/pages away from semantic matches.
   - **Next fix:** Add metadata tagging (section/heading + TOC) and hybrid BM25 + dense retrieval.

2. **Q10 — Capstone / final-year project omitted (`0/1` in both runs)**
   - **What happened:** Abstained on project/capstone structure.
   - **Root cause:** Relevant mentions were scattered across curriculum tables/pages outside the top chunks.
   - **Next fix:** Increase chunk overlap slightly and index table-aware summaries per page.

3. **Q3 — Context-dilution regression at `top_k=6` (Duration: `1` at `top_k=4` → `0` at `top_k=6`)**
   - **What happened:** Answered "four years" cleanly at `top_k=4`, then abstained at `top_k=6`.
   - **Root cause:** Extra lower-similarity chunks crowded the prompt and triggered conservative abstention in `phi4-mini`.
   - **Next fix:** Add a similarity threshold filter or re-ranker before generation.