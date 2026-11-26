# BFT65B Final Project: Scalable Big-Data Pipeline & Early-Warning System for US Bank Failures (1984Q1–2026Q2)

- **Student Name:** Le Minh Dat
- **Student ID:** 11230947
- **Course:** BFT65B – Big Data Analytics in Finance (National Economics University)
- **Repository:** https://github.com/Dat-Le-2005/bft65b-bank-failure-pipeline
- **Data Scope:** US FDIC BankFind Suite (`Financials` 1984Q1–2026Q2: 170 quarters, 1,682,739 rows; `Failures`: 4,117 rows; `Institutions`: 27,838 rows)
- **Reproducibility:** Fixed `SEED = 42` across Python, NumPy, scikit-learn, LightGBM, and PySpark; pinned dependencies in `requirements.txt`.

---

## 1. Key Empirical Findings

1. **Q1 — Storage Architecture & Processing Scalability (Parts 1 & 3):**
   - **Storage:** Year-partitioned Parquet with Zstd compression reduces the 1.68M-row Financials panel to **189.72 MB** (**2.23x** smaller than the **422.52 MB** uncompressed CSV) and accelerates selective pushdown queries (`5` columns, `YEAR >= 2008`) from **0.51s** (715.8 MB RSS) to **0.04s** (245.2 MB RSS — **12.8x** faster).
   - **Processing Engine:** On the 1,660,656-row modelling panel, Polars `LazyFrame` executes 8 CAMELS ratios, 11 bank-level point-in-time lag/growth/4Q-rolling features, and state-year/decade aggregations in **1.42s** vs. **7.92s** in pandas (**5.6x** faster overall; **9.4x** faster on window functions) and **3.88s** vs. **292.12s** in PySpark `local[*]` on Google Colab (**75.3x** faster due to zero JVM/shuffle overhead), with exact numerical parity verified across Polars, pandas, and PySpark. A multi-node Apache Spark cluster becomes necessary beyond **~100x scale** (~166M+ rows / >14 GB Parquet, ~101 GB working memory).
2. **Q2 — 40-Year Data Quality & Point-in-Time Panel Construction (Part 2):**
   - Uncovers both **explicit `NULL` regime shifts** (`P3ASSET` 100.0% missing in 1984–1993 and 73.5% in 1994–2003, introduced `2001Q1`) and **disguised `0.0` sentinels** (`RBCRWAJ` zero-coded in **64.31%** of 1984–1993 prior to Basel I in `1990Q1`, and **17.34%** in 2014–2026 due to post-2020 CBLR opt-outs).
   - Explicitly separates **3,218** true FDIC failure/assistance banks from **15,292** mergers and **1,129** voluntary exits (`y_fail_4q = 0`), drops **4,577** post-failure filings, and enforces the `<= 2025Q2` right-censoring cutoff (`1,660,656` clean in-scope rows, **0** duplicates).
3. **Q3 — Leak-Free Early-Warning Modelling & Cost-Sensitive Thresholding (Parts 4 & 5):**
   - **Locked Out-of-Time Split:** Development `1984Q1–2011Q4` (`1,354,383` rows, `3,134` failed banks) → **4-quarter embargo gap** `2012Q1–2012Q4` (`29,101` rows excluded) → single-shot Test `2013Q1–2025Q2` (`277,172` rows, **78** failed banks, `0.092%` base rate).
   - **Test Performance (Evaluated Once):** Locked `LightGBM_Shallow` achieves **PR-AUC = 0.3624** (**394x** lift over base rate; vs. `0.2986` Logistic baseline and `0.3504` Spark MLlib `GBTClassifier`), **ROC-AUC = 0.9633**, **Recall@Top-1% = 83.9%**, and **Brier = 0.00073**.
   - **Data-Driven Supervisory Threshold:** Calibrating $C_{FN} = \$3.122\text{M}$ (25% of Development median FDIC resolution cost $\$12.488\text{M}$) against $C_{FP} = \$0.15\text{M}$ (`20.8:1` ratio) yields Development OOF $\tau^* = 0.0190$. Applied once to Test, $\tau^*$ catches **69 / 78 (88.5%)** failing banks before failure at a **0.52%** alert rate, reducing expected cost by **40.9%** (`$341.8M` vs. `$578.0M` at naive $\tau = 0.50$).

---

## 2. Repository Structure

```text
.
├── AGENTS.md                                     # Antigravity workspace specifications & hard gates
├── .agents/rules/
│   └── bft65b-guardrails.md                      # Pipeline anti-leakage & git hygiene guardrails
├── src/
│   ├── 01_download_fdic.py                       # Resumable FDIC BankFind API downloader (1984Q1–2026Q2)
│   ├── 01b_storage_benchmark.py                  # Part 1: Completeness audit & CSV vs. Parquet benchmark
│   ├── 02_data_quality_panel.py                  # Part 2: 40-year quality audit & clean point-in-time panel
│   ├── 03_polars_pandas_benchmark.py             # Part 3: Polars Lazy vs. pandas benchmark, parity & scaling
│   ├── 04_feature_pipeline.py                    # Part 4: 63 causal CAMELS/temporal features & QuantileWinsorizer
│   └── 05_modelling_eval.py                      # Part 5: Expanding CV, FDIC cost threshold & single Test eval
├── notebooks/
│   └── 03b_pyspark_parity_and_mllib.ipynb        # Executed Colab notebook: PySpark parity, plans & Spark MLlib
├── reports/figures/                              # Measured JSON/CSV benchmark tables, query plans & 300-DPI PNGs
├── tests/
│   └── test_pipeline.py                          # Automated pytest suite (9 integrity & zero-leakage checks)
├── .gitignore                                    # Strictly excludes data_raw/, data_processed/, and *.parquet
├── requirements.txt                              # Exact pinned Python environment (pip freeze)
└── README.md
```

---

## 3. Environment Setup

Requires **Python 3.11+**. Raw and processed data directories (`data_raw/`, `data_processed/`) are excluded from Git via `.gitignore` and generated locally by the scripts below.

```powershell
# Clone repository
git clone https://github.com/Dat-Le-2005/bft65b-bank-failure-pipeline.git
cd bft65b-bank-failure-pipeline

# Create and activate virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# Install pinned dependencies
pip install -r requirements.txt
```

---

## 4. End-to-End Reproduction Guide

Run all commands from the repository root (`bft65b-bank-failure-pipeline/`):

```powershell
# Step 1A: Download raw FDIC data (1984Q1 -> 2026Q2, resumable; ~45–60 min on first run)
# (Optional quick smoke test on 4 quarters: python src/01_download_fdic.py --start 2023-03-31 --end 2023-12-31)
python src/01_download_fdic.py --start 1984-03-31 --end 2026-06-30

# Step 1B: Verify raw completeness & benchmark CSV vs. Parquet layouts (Part 1)
python src/01b_storage_benchmark.py

# Step 2: Run 40-year data quality audit & build point-in-time clean_panel.parquet (Part 2)
python src/02_data_quality_panel.py

# Step 3A: Benchmark Polars LazyFrame vs. pandas, verify numerical parity & export plans (Part 3)
python src/03_polars_pandas_benchmark.py

# Step 4: Build 63 strictly point-in-time features -> features_panel.parquet (Part 4)
python src/04_feature_pipeline.py

# Step 5: Run 5-fold expanding CV (4Q gap), calibrate FDIC cost threshold & evaluate Test ONCE (Part 5)
python src/05_modelling_eval.py

# Step 6: Run automated data-integrity & zero-leakage verification suite (9 tests)
pytest tests/ -v
```

### Reproducing PySpark Parity & Spark MLlib (`notebooks/03b_pyspark_parity_and_mllib.ipynb`)
The repository includes `notebooks/03b_pyspark_parity_and_mllib.ipynb` **with all execution outputs saved** from Google Colab (`Apache Spark 4.0.5`), along with exported outputs in `reports/figures/part3_pyspark_parity.csv` and `reports/figures/part5_spark_mllib_metrics.json`. To re-execute from scratch:
1. Open `notebooks/03b_pyspark_parity_and_mllib.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Upload locally generated `data_processed/clean_panel.parquet` (~143 MB) to `/content/clean_panel.parquet` (or place it at `MyDrive/bft65b/clean_panel.parquet`).
3. Select **Runtime → Run all** to reproduce the PySpark transformations, `.explain(True)` physical plans, exact Polars-vs-PySpark parity assertions (`0` NaN mismatches across all 19 features), and the leak-free Spark MLlib `LogisticRegression` and `GBTClassifier` pipeline.

---

## 5. Zero Data Leakage Verification Summary

All anti-leakage constraints are enforced by code design and verified automatically via `pytest tests/ -v`:
- **Target label (`y_fail_4q`):** Equals `1` strictly when FDIC `FAILDATE` falls in `(REPDTE, REPDTE + 4 quarters]`; mergers (`CHANGEC1` 221–226) and voluntary closures are explicitly classified and assigned `0`.
- **Post-failure & right-censored rows:** All Call Reports with `REPDTE >= FAILDATE` are removed; quarters after `2025Q2` are excluded from modelling.
- **Strict 4-quarter embargo gaps:** Enforced both between Development (`<= 2011Q4`) and Test (`>= 2013Q1`) and between every inner training and validation window across all 5 expanding-window CV folds.
- **Train-only preprocessing:** `QuantileWinsorizer(0.005, 0.995)`, `SimpleImputer(strategy="median")`, and `StandardScaler` are encapsulated inside scikit-learn / Spark ML `Pipeline` objects fitted strictly on training folds.
- **Single-shot Test evaluation:** Model architecture (`LightGBM_Shallow`) and cost-minimizing threshold ($\tau^* = 0.0190$) are locked strictly from Development CV and Development FDIC `COST` data before evaluating Test once.

---

## 6. Academic Integrity, References & AI Assistance Disclosure

### Data & Course Materials
- **FDIC BankFind Suite API & RIS Field Dictionary:** Federal Deposit Insurance Corporation, https://api.fdic.gov/banks/docs/ (accessed November 2026).
- **Course Starter Script:** `src/01_download_fdic.py` adapted from `fdic_download_starter.py` provided by the BFT65B course instructor (National Economics University).

### Methodological & Domain References
- Cole, R. A., & White, L. J. (2012). *Déjà Vu All Over Again: The Causes of U.S. Commercial Bank Failures This Time Around*. Journal of Financial Services Research, 42(1–2), 5–29.
- Betz, F., Oprica, S., Peltonen, T. A., & Sarlin, P. (2014). *Predicting Distress in European Banks*. Journal of Banking & Finance, 45, 225–241.
- Elkan, C. (2001). *The Foundations of Cost-Sensitive Learning*. Proceedings of the 17th International Joint Conference on Artificial Intelligence (IJCAI), 973–978.

### Software & Libraries
- **Polars** (`polars==2.2.0`), **Apache Arrow / PyArrow** (`pyarrow==26.0.1`), **Apache Spark / PySpark & MLlib** (`pyspark==4.0.5` on Google Colab), **LightGBM** (`lightgbm==4.7.0`), **scikit-learn** (`scikit-learn==1.9.1`), **pandas** (`pandas==3.1.1`), **NumPy** (`numpy==2.5.5`), **Matplotlib** (`matplotlib==3.11.2`), **Seaborn** (`seaborn==0.13.2`), **psutil** (`psutil==7.2.2`), and **pytest** (`pytest==9.2.0`).

### AI Tools Disclosure
- **Google Antigravity IDE** and **Google Gemini** were used as coding and engineering assistants during project development for modular script scaffolding, Polars/PySpark query optimization, edge-case debugging, automated test authoring, and documentation formatting.
- All pipeline design choices, zero-data-leakage safeguards, empirical benchmarks, statistical validations, and written interpretations were independently verified and validated by the author (**Le Minh Dat, ID: 11230947**).
