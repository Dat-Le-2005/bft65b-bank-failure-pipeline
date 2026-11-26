# BFT65B Pipeline Guardrails

- Always check `git status` before suggesting commits to ensure no files inside `data_raw/` or `data_processed/` are staged.
- In Part 2 (Data Quality & Panel): explicitly distinguish bank failures (`failures.parquet`) from mergers/other exits (`institutions.parquet`: `CHANGEC1`, `ENDEFYMD`, `ACTIVE`).
- In Part 3 (Scalable Processing): use Polars Lazy API (`scan_parquet`) to leverage projection and predicate pushdown; never convert a LazyFrame to pandas mid-pipeline.
- In Part 4 (Feature Pipeline): every lag, rolling window, and growth rate must be computed strictly within each `CERT` sorted ascending by `REPDTE` using past/current quarters only (`shift(1)`, `shift(4)`, etc.).
- In Part 5 (Modelling & Validation): report PR-AUC (Average Precision), ROC-AUC, and Recall@Top-k; never rely on accuracy alone. Estimate false-alarm vs missed-failure costs directly from FDIC data (`COST`, `QBFASSET`) to derive the alarm threshold.
