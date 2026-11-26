# AGENTS.md — BFT65B Bank Failure Early-Warning Pipeline

## Project Context
- **Course:** BFT65B – Big Data Analytics in Finance (National Economics University)
- **Goal:** Build a reliable, scalable, and reproducible Big-Data pipeline on public US FDIC data (1984Q1–2026Q2) to support an early-warning system for bank failure.
- **Primary Focus:** Data engineering (Part 1–3 = 60% of grade), leak-free feature pipeline (15%), honestly validated modelling + Spark MLlib demo (15%), conclusions & reproducibility (10%).
- **Core Questions to Answer with Measured Evidence:**
  - **Q1:** How should four decades of bank reports be stored and processed on a laptop, and when would a Spark cluster be needed?
  - **Q2:** What quality problems do the raw data contain, and how does the pipeline handle them without look-ahead bias?
  - **Q3:** Can the pipeline's output support an honestly validated early-warning model?

## Hard Constraints (NEVER Violate)
1. **Zero Data Leakage Gate:** Any use of future information caps Parts 4 and 5 together at 30% of their points.
   - Label definition: `y_{i,q} = 1` if bank `i` fails in `(q, q + 4 quarters]`. Mergers and voluntary closures are NOT failures (`y = 0`).
   - Modelling cutoff: Use quarters up to **2025Q2** only (later labels are right-censored/incomplete).
   - Temporal split: Test period MUST come strictly after Development period with a gap of **at least 4 quarters** and contain **at least 50 failures**.
   - Fit ALL preprocessing (imputation, winsorization/clipping, scaling, encoding, feature selection, threshold tuning) on **training/development data only**. Never compute global statistics across the full panel before splitting.
   - Use time-ordered validation (expanding/rolling window CV), NEVER random K-fold CV.
   - Evaluate on the Test period **exactly once** after all model, feature, and threshold decisions are locked.
2. **Data Scope:**
   - `Financials`: 1984Q1–2026Q2 (~1.68M rows)
   - `Failures`: full table (~4,100 rows)
   - `Institutions`: full table
   - Primary join key: `CERT` (and `REPDTE` for bank-quarter panel).
3. **Git & Submission Hygiene:**
   - **NEVER commit raw or processed data files** (`data_raw/`, `data_processed/`, `*.parquet`, `*.csv`).
   - Always set fixed random seeds (`SEED = 42`) in Python, NumPy, scikit-learn, LightGBM/XGBoost, and PySpark.
   - Keep `requirements.txt` pinned before final submission (`pip freeze > requirements.txt`).
   - Cite all external code, papers, and AI tools (including Google Antigravity) in both `README.md` and the final English report.

## Tech Stack & Engineering Standards
- **Primary Engine:** Polars (`pl.scan_parquet`, `LazyFrame`, expression API) for all core transformations on laptop. Always inspect and document `.explain()` query plans.
- **Benchmark Baseline:** pandas (fair apples-to-apples benchmark measuring wall-clock runtime and peak RSS memory via `psutil` / `tracemalloc`).
- **Distributed Demo:** PySpark (local mode, Colab, or Databricks Free) reproducing key transformations, verifying exact numerical match with Polars, inspecting `.explain(True)`, plus a short **Spark MLlib** demo in Part 5.
- **Directory Layout:**
  - `src/`: Modular, runnable Python scripts numbered by stage (`01_download_fdic.py` through `06_spark_mllib_demo.py`).
  - `notebooks/`: Clean exploratory/verification notebooks (save outputs before final commit).
  - `reports/figures/`: Exported publication-quality charts and CSV summary tables for the English report.
  - `tests/`: Automated checks for schema, zero duplicates on `(CERT, REPDTE)`, point-in-time integrity, and Polars-vs-PySpark parity.

## Agent Operating Protocol
- Before modifying or creating pipeline code, verify which Part (1–6) the change serves and confirm it introduces zero look-ahead bias.
- Whenever running benchmarks or experiments, save measured results (timings, file sizes, RAM, metrics) to `reports/figures/` as JSON/CSV so the report cites exact measured numbers rather than estimates.
- Do not delete or overwrite downloaded data in `data_raw/` without explicit user confirmation.
