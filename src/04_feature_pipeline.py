"""
Part 4 (Feature Pipeline): Strictly Point-in-Time Feature Engineering & Leak-Free Preprocessors.

Builds a strictly causal bank-quarter feature table (`data_processed/features_panel.parquet`)
from `data_processed/clean_panel.parquet` using Polars LazyFrame:
  - CAMELS ratios (Capital, Asset Quality, Management/Earnings, Liquidity, Sensitivity/Funding)
  - Bank size, age, charter-type, and seasonality proxies
  - Explicit missingness & disguised zero-sentinel indicators for `RBCRWAJ`, `RBC1AAJ`, and
    `P3ASSET` to handle 40-year Call Report schema/regime shifts without leakage
  - Strictly point-in-time within-CERT lags (1Q, 4Q), 4Q changes/growth rates, and 4Q rolling
    means/standard deviations sorted ascending by `(CERT, repdte_date)`

Zero Data Leakage Gate
----------------------
- NO global imputation, winsorization, scaling, or target statistics are computed on the full
  panel. `features_panel.parquet` stores strictly causal per-bank observations only.
- Provides reusable scikit-learn `QuantileWinsorizer` and `Pipeline` builders whose bounds,
  medians, and scalers are fit strictly on training data only inside each CV fold and final Dev fit.
- Locked temporal split:
    * Development : 1984Q1–2011Q4 (repdte_date <= 2011-12-31)
    * Embargo Gap : 2012Q1–2012Q4 (4 quarters excluded from train and test)
    * Test        : 2013Q1–2025Q2 (2013-03-31 <= repdte_date <= 2025-06-30)

Outputs
-------
- `data_processed/features_panel.parquet`
- `reports/figures/part4_feature_list.csv`
- `reports/figures/part4_feature_summary.json`

Usage
-----
    python src/04_feature_pipeline.py
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Reproducibility & Locked Temporal Split Constants
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PANEL_PATH = PROJECT_ROOT / "data_processed" / "clean_panel.parquet"
DEFAULT_FEATURES_PATH = PROJECT_ROOT / "data_processed" / "features_panel.parquet"
DEFAULT_FIG_DIR = PROJECT_ROOT / "reports" / "figures"

DEV_END_DATE = date(2011, 12, 31)     # 1984Q1–2011Q4 (3,134 unique failed banks)
GAP_START_DATE = date(2012, 3, 31)    # 4-quarter embargo gap start
GAP_END_DATE = date(2012, 12, 31)     # 4-quarter embargo gap end
TEST_START_DATE = date(2013, 3, 31)   # 2013Q1–2025Q2 (78 unique failed banks)
TEST_END_DATE = date(2025, 6, 30)     # Modelling cutoff (2025Q2)

# Feature catalog: (column_name, category, definition, is_binary_flag)
FEATURE_CATALOG: list[tuple[str, str, str, bool]] = [
    # Capital Adequacy (C)
    ("equity_to_assets", "Capital (C)", "EQ / ASSET (ASSET > 0)", False),
    ("rbc1aaj_clean", "Capital (C)", "RBC1AAJ with disguised 0.0 sentinel recoded to NULL", False),
    ("rbcrwaj_clean", "Capital (C)", "RBCRWAJ with disguised 0.0 sentinel recoded to NULL", False),
    ("rbc1aaj_is_zero_sentinel", "Schema Flag", "1 if raw RBC1AAJ == 0.0 (pre-Basel/unreported sentinel)", True),
    ("rbcrwaj_is_zero_sentinel", "Schema Flag", "1 if raw RBCRWAJ == 0.0 (pre-1990 Basel I / post-2020 CBLR)", True),
    # Asset Quality (A)
    ("npl_to_loans", "Asset Quality (A)", "NCLNLS / LNLSGR (LNLSGR > 0)", False),
    ("npl_to_assets", "Asset Quality (A)", "NCLNLS / ASSET (ASSET > 0)", False),
    ("nonaccrual_to_assets", "Asset Quality (A)", "NAASSET / ASSET (ASSET > 0)", False),
    ("pastdue90_to_assets", "Asset Quality (A)", "P9ASSET / ASSET (ASSET > 0)", False),
    ("pastdue30_to_assets", "Asset Quality (A)", "P3ASSET / ASSET (ASSET > 0)", False),
    ("p3asset_is_missing", "Schema Flag", "1 if raw P3ASSET is NULL (unreported prior to 2001Q1)", True),
    ("ore_to_assets", "Asset Quality (A)", "ORE / ASSET (foreclosed real estate share)", False),
    ("loan_loss_reserve_ratio", "Asset Quality (A)", "LNATRES / LNLSGR (LNLSGR > 0)", False),
    ("reserve_coverage_npl", "Asset Quality (A)", "LNATRES / NCLNLS (NCLNLS > 0)", False),
    ("net_chargeoffs_to_loans", "Asset Quality (A)", "NTLNLS / LNLSGR (LNLSGR > 0)", False),
    ("texas_ratio", "Asset Quality (A)", "(NCLNLS + ORE) / (EQ + LNATRES) when denom > 0", False),
    ("re_loans_share", "Asset Quality (A)", "LNRE / LNLSGR (real estate loan concentration)", False),
    ("ci_loans_share", "Asset Quality (A)", "LNCI / LNLSGR (commercial & industrial loan share)", False),
    # Management & Earnings (M & E)
    ("ROA", "Earnings (E)", "FDIC annualized Return on Assets (%)", False),
    ("ROE", "Earnings (E)", "FDIC annualized Return on Equity (%)", False),
    ("NIMY", "Earnings (E)", "FDIC annualized Net Interest Margin (%)", False),
    ("net_interest_margin_calc", "Earnings (E)", "(INTINC - EINTEXP) / ASSET", False),
    ("efficiency_ratio", "Management (M)", "NONIX / (INTINC - EINTEXP + NONII) when denom > 0", False),
    ("provision_to_assets", "Earnings (E)", "ELNATR / ASSET (loan loss provision burden)", False),
    ("noninterest_inc_share", "Earnings (E)", "NONII / (INTINC - EINTEXP + NONII) when denom > 0", False),
    ("cost_of_funds", "Earnings (E)", "EINTEXP / DEP (DEP > 0)", False),
    # Liquidity & Funding (L)
    ("loans_to_deposits", "Liquidity (L)", "LNLSNET / DEP (DEP > 0)", False),
    ("loans_to_assets", "Liquidity (L)", "LNLSNET / ASSET (ASSET > 0)", False),
    ("liquid_assets_ratio", "Liquidity (L)", "(CHBAL + SC) / ASSET (cash + securities share)", False),
    ("brokered_dep_ratio", "Liquidity (L)", "BRO / DEP (wholesale/brokered funding reliance)", False),
    ("deposits_to_assets", "Liquidity (L)", "DEP / ASSET (core deposit funding share)", False),
    # Size, Age, Charter & Calendar Seasonality
    ("log_assets", "Size & Structure", "ln(ASSET) (ASSET > 0)", False),
    ("bank_age_years", "Size & Structure", "(repdte_date - est_date) / 365.25 when >= 0", False),
    ("quarters_in_panel", "Size & Structure", "Cumulative Call Reports filed by CERT up to t", False),
    ("is_national_charter", "Size & Structure", "1 if BKCLASS == 'N' (National Bank)", True),
    ("is_savings_thrift", "Size & Structure", "1 if BKCLASS in {'SB', 'SI'} (Savings/Thrift)", True),
    ("quarter_num", "Seasonality", "Fiscal quarter (1..4) capturing YTD flow accumulation", False),
    # Strictly Point-in-Time Lags (1Q, 4Q)
    ("equity_to_assets_lag1", "Temporal Lag", "1Q lag of equity_to_assets within CERT", False),
    ("equity_to_assets_lag4", "Temporal Lag", "4Q lag of equity_to_assets within CERT", False),
    ("roa_lag1", "Temporal Lag", "1Q lag of ROA within CERT", False),
    ("roa_lag4", "Temporal Lag", "4Q lag of ROA within CERT", False),
    ("npl_to_loans_lag1", "Temporal Lag", "1Q lag of npl_to_loans within CERT", False),
    ("npl_to_loans_lag4", "Temporal Lag", "4Q lag of npl_to_loans within CERT", False),
    ("liquid_assets_ratio_lag4", "Temporal Lag", "4Q lag of liquid_assets_ratio within CERT", False),
    ("ore_to_assets_lag4", "Temporal Lag", "4Q lag of ore_to_assets within CERT", False),
    ("texas_ratio_lag4", "Temporal Lag", "4Q lag of texas_ratio within CERT", False),
    # Strictly Point-in-Time Changes & Growth Rates
    ("equity_to_assets_delta_1q", "Temporal Change", "1Q change: equity_to_assets_t - lag1", False),
    ("equity_to_assets_delta_4q", "Temporal Change", "4Q change: equity_to_assets_t - lag4", False),
    ("roa_delta_4q", "Temporal Change", "4Q change: ROA_t - ROA_lag4", False),
    ("npl_to_loans_delta_4q", "Temporal Change", "4Q change: npl_to_loans_t - lag4", False),
    ("ore_to_assets_delta_4q", "Temporal Change", "4Q change: ore_to_assets_t - lag4", False),
    ("liquid_assets_ratio_delta_4q", "Temporal Change", "4Q change: liquid_assets_ratio_t - lag4", False),
    ("brokered_dep_ratio_delta_4q", "Temporal Change", "4Q change: brokered_dep_ratio_t - lag4", False),
    ("asset_growth_4q", "Temporal Growth", "4Q YoY growth: (ASSET_t - ASSET_lag4) / ASSET_lag4", False),
    ("loan_growth_4q", "Temporal Growth", "4Q YoY growth: (LNLSGR_t - LNLSGR_lag4) / LNLSGR_lag4", False),
    ("deposit_growth_4q", "Temporal Growth", "4Q YoY growth: (DEP_t - DEP_lag4) / DEP_lag4", False),
    ("equity_growth_4q", "Temporal Growth", "4Q YoY growth: (EQ_t - EQ_lag4) / EQ_lag4 (EQ_lag4 > 0)", False),
    # Strictly Point-in-Time 4Q Rolling Windows (past + current quarters only)
    ("roa_roll4q_mean", "Rolling 4Q", "4Q trailing mean of ROA (min_samples=2) within CERT", False),
    ("roa_roll4q_std", "Rolling 4Q", "4Q trailing std of ROA (min_samples=2, ddof=1) within CERT", False),
    ("equity_to_assets_roll4q_mean", "Rolling 4Q", "4Q trailing mean of equity_to_assets (min_samples=2)", False),
    ("equity_to_assets_roll4q_std", "Rolling 4Q", "4Q trailing std of equity_to_assets (min_samples=2, ddof=1)", False),
    ("npl_to_loans_roll4q_mean", "Rolling 4Q", "4Q trailing mean of npl_to_loans (min_samples=2)", False),
    ("liquid_assets_ratio_roll4q_mean", "Rolling 4Q", "4Q trailing mean of liquid_assets_ratio (min_samples=2)", False),
]

FEATURE_COLS: list[str] = [item[0] for item in FEATURE_CATALOG]
BINARY_FLAG_COLS: set[str] = {item[0] for item in FEATURE_CATALOG if item[3]}
META_COLS: list[str] = [
    "CERT", "REPDTE", "repdte_date", "year", "quarter", "STNAME", "inst_name",
    "BKCLASS", "exit_type", "fail_date", "fail_cost", "fail_qbfasset",
    "y_fail_4q", "split",
]


# ---------------------------------------------------------------------------
# Reusable Leak-Free scikit-learn Transformer & Pipeline Builders
# ---------------------------------------------------------------------------
class QuantileWinsorizer(BaseEstimator, TransformerMixin):
    """Clip continuous feature tails to empirical training quantiles [lower_q, upper_q].

    Strictly leak-free: bounds are learned ONLY during `.fit(X_train)`. Non-finite values
    (+/-inf) are mapped to NaN prior to quantile computation and clipping, while NaNs are
    preserved untouched so downstream imputers or native tree missing-value splits work cleanly.
    """

    def __init__(self, lower_q: float = 0.005, upper_q: float = 0.995) -> None:
        self.lower_q = lower_q
        self.upper_q = upper_q

    def _to_clean_float_array(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64).copy()
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        arr[~np.isfinite(arr)] = np.nan
        return arr

    def fit(self, X: Any, y: Any = None) -> "QuantileWinsorizer":
        if not (0.0 <= self.lower_q < self.upper_q <= 1.0):
            raise ValueError(f"Invalid quantiles: lower_q={self.lower_q}, upper_q={self.upper_q}")
        arr = self._to_clean_float_array(X)
        n_features = arr.shape[1]
        lower = np.full(n_features, -np.inf, dtype=np.float64)
        upper = np.full(n_features, np.inf, dtype=np.float64)
        for j in range(n_features):
            col = arr[:, j]
            valid = col[~np.isnan(col)]
            if valid.size > 0:
                lower[j] = float(np.quantile(valid, self.lower_q))
                upper[j] = float(np.quantile(valid, self.upper_q))
        self.lower_ = lower
        self.upper_ = upper
        self.n_features_in_ = n_features
        return self

    def transform(self, X: Any) -> np.ndarray:
        if not hasattr(self, "lower_") or not hasattr(self, "upper_"):
            raise RuntimeError("QuantileWinsorizer must be fitted before calling transform().")
        arr = self._to_clean_float_array(X)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {arr.shape[1]}")
        return np.clip(arr, self.lower_, self.upper_)


def build_linear_preprocessor(lower_q: float = 0.005, upper_q: float = 0.995) -> Pipeline:
    """Leak-free preprocessing pipeline for linear/logistic models (fit on train fold ONLY)."""
    return Pipeline([
        ("winsorizer", QuantileWinsorizer(lower_q=lower_q, upper_q=upper_q)),
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])


def build_tree_preprocessor(
    lower_q: float = 0.005,
    upper_q: float = 0.995,
    impute_median: bool = False,
) -> Pipeline:
    """Leak-free preprocessing pipeline for tree models (winsorizes extreme tails on train ONLY).

    When `impute_median=False`, NaNs are preserved so LightGBM learns optimal missing-value
    branch directions directly from training data. Set `impute_median=True` for estimators
    like scikit-learn HistGradientBoosting that require >=1 observed value per training column
    in pre-2001 folds (e.g., before P3ASSET was introduced in 2001Q1).
    """
    steps: list[tuple[str, Any]] = [
        ("winsorizer", QuantileWinsorizer(lower_q=lower_q, upper_q=upper_q)),
    ]
    if impute_median:
        steps.append(("imputer", SimpleImputer(strategy="median", keep_empty_features=True)))
    return Pipeline(steps)


# ---------------------------------------------------------------------------
# Polars LazyFrame Point-in-Time Feature Builder
# ---------------------------------------------------------------------------
def build_features_lazyframe(panel_path: Path) -> pl.LazyFrame:
    """Construct strictly causal bank-quarter feature LazyFrame from clean_panel.parquet."""
    lf = (
        pl.scan_parquet(panel_path)
        .filter(pl.col("in_model_scope"))
        .sort(["CERT", "repdte_date"])
    )

    op_income = pl.col("INTINC") - pl.col("EINTEXP") + pl.col("NONII")
    texas_denom = pl.col("EQ") + pl.col("LNATRES")

    # Stage 1: Same-quarter CAMELS ratios, schema flags, size/age/charter proxies, and split tags
    lf = lf.with_columns([
        # Capital
        pl.when(pl.col("ASSET") > 0).then(pl.col("EQ") / pl.col("ASSET")).otherwise(None).alias("equity_to_assets"),
        pl.when(pl.col("RBC1AAJ") == 0.0).then(None).otherwise(pl.col("RBC1AAJ")).alias("rbc1aaj_clean"),
        pl.when(pl.col("RBCRWAJ") == 0.0).then(None).otherwise(pl.col("RBCRWAJ")).alias("rbcrwaj_clean"),
        (pl.col("RBC1AAJ") == 0.0).fill_null(False).cast(pl.Int8).alias("rbc1aaj_is_zero_sentinel"),
        (pl.col("RBCRWAJ") == 0.0).fill_null(False).cast(pl.Int8).alias("rbcrwaj_is_zero_sentinel"),
        # Asset Quality
        pl.when(pl.col("LNLSGR") > 0).then(pl.col("NCLNLS") / pl.col("LNLSGR")).otherwise(None).alias("npl_to_loans"),
        pl.when(pl.col("ASSET") > 0).then(pl.col("NCLNLS") / pl.col("ASSET")).otherwise(None).alias("npl_to_assets"),
        pl.when(pl.col("ASSET") > 0).then(pl.col("NAASSET") / pl.col("ASSET")).otherwise(None).alias("nonaccrual_to_assets"),
        pl.when(pl.col("ASSET") > 0).then(pl.col("P9ASSET") / pl.col("ASSET")).otherwise(None).alias("pastdue90_to_assets"),
        pl.when(pl.col("ASSET") > 0).then(pl.col("P3ASSET") / pl.col("ASSET")).otherwise(None).alias("pastdue30_to_assets"),
        pl.col("P3ASSET").is_null().cast(pl.Int8).alias("p3asset_is_missing"),
        pl.when(pl.col("ASSET") > 0).then(pl.col("ORE") / pl.col("ASSET")).otherwise(None).alias("ore_to_assets"),
        pl.when(pl.col("LNLSGR") > 0).then(pl.col("LNATRES") / pl.col("LNLSGR")).otherwise(None).alias("loan_loss_reserve_ratio"),
        pl.when(pl.col("NCLNLS") > 0).then(pl.col("LNATRES") / pl.col("NCLNLS")).otherwise(None).alias("reserve_coverage_npl"),
        pl.when(pl.col("LNLSGR") > 0).then(pl.col("NTLNLS") / pl.col("LNLSGR")).otherwise(None).alias("net_chargeoffs_to_loans"),
        pl.when(texas_denom > 0).then((pl.col("NCLNLS") + pl.col("ORE")) / texas_denom).otherwise(None).alias("texas_ratio"),
        pl.when(pl.col("LNLSGR") > 0).then(pl.col("LNRE") / pl.col("LNLSGR")).otherwise(None).alias("re_loans_share"),
        pl.when(pl.col("LNLSGR") > 0).then(pl.col("LNCI") / pl.col("LNLSGR")).otherwise(None).alias("ci_loans_share"),
        # Earnings & Management
        pl.when(pl.col("ASSET") > 0).then((pl.col("INTINC") - pl.col("EINTEXP")) / pl.col("ASSET")).otherwise(None).alias("net_interest_margin_calc"),
        pl.when(op_income > 0).then(pl.col("NONIX") / op_income).otherwise(None).alias("efficiency_ratio"),
        pl.when(pl.col("ASSET") > 0).then(pl.col("ELNATR") / pl.col("ASSET")).otherwise(None).alias("provision_to_assets"),
        pl.when(op_income > 0).then(pl.col("NONII") / op_income).otherwise(None).alias("noninterest_inc_share"),
        pl.when(pl.col("DEP") > 0).then(pl.col("EINTEXP") / pl.col("DEP")).otherwise(None).alias("cost_of_funds"),
        # Liquidity & Funding
        pl.when(pl.col("DEP") > 0).then(pl.col("LNLSNET") / pl.col("DEP")).otherwise(None).alias("loans_to_deposits"),
        pl.when(pl.col("ASSET") > 0).then(pl.col("LNLSNET") / pl.col("ASSET")).otherwise(None).alias("loans_to_assets"),
        pl.when(pl.col("ASSET") > 0).then((pl.col("CHBAL") + pl.col("SC")) / pl.col("ASSET")).otherwise(None).alias("liquid_assets_ratio"),
        pl.when(pl.col("DEP") > 0).then(pl.col("BRO") / pl.col("DEP")).otherwise(None).alias("brokered_dep_ratio"),
        pl.when(pl.col("ASSET") > 0).then(pl.col("DEP") / pl.col("ASSET")).otherwise(None).alias("deposits_to_assets"),
        # Size, Age, Charter, Seasonality
        pl.when(pl.col("ASSET") > 0).then(pl.col("ASSET").log()).otherwise(None).alias("log_assets"),
        pl.when(pl.col("est_date").is_not_null() & (pl.col("repdte_date") >= pl.col("est_date")))
        .then((pl.col("repdte_date") - pl.col("est_date")).dt.total_days() / 365.25)
        .otherwise(None)
        .alias("bank_age_years"),
        pl.int_range(1, pl.len() + 1).over("CERT").cast(pl.Float64).alias("quarters_in_panel"),
        (pl.col("BKCLASS") == "N").fill_null(False).cast(pl.Int8).alias("is_national_charter"),
        pl.col("BKCLASS").is_in(["SB", "SI"]).fill_null(False).cast(pl.Int8).alias("is_savings_thrift"),
        pl.col("quarter").cast(pl.Float64).alias("quarter_num"),
        # Locked temporal split tag
        pl.when(pl.col("repdte_date") <= pl.lit(DEV_END_DATE)).then(pl.lit("dev"))
        .when(pl.col("repdte_date") >= pl.lit(TEST_START_DATE)).then(pl.lit("test"))
        .otherwise(pl.lit("gap"))
        .alias("split"),
    ])

    # Stage 2: Strictly point-in-time within-CERT lags (1Q, 4Q) and 4Q trailing rolling windows
    lf = lf.with_columns([
        pl.col("equity_to_assets").shift(1).over("CERT").alias("equity_to_assets_lag1"),
        pl.col("equity_to_assets").shift(4).over("CERT").alias("equity_to_assets_lag4"),
        pl.col("ROA").shift(1).over("CERT").alias("roa_lag1"),
        pl.col("ROA").shift(4).over("CERT").alias("roa_lag4"),
        pl.col("npl_to_loans").shift(1).over("CERT").alias("npl_to_loans_lag1"),
        pl.col("npl_to_loans").shift(4).over("CERT").alias("npl_to_loans_lag4"),
        pl.col("liquid_assets_ratio").shift(4).over("CERT").alias("liquid_assets_ratio_lag4"),
        pl.col("ore_to_assets").shift(4).over("CERT").alias("ore_to_assets_lag4"),
        pl.col("texas_ratio").shift(4).over("CERT").alias("texas_ratio_lag4"),
        pl.col("brokered_dep_ratio").shift(4).over("CERT").alias("_bro_ratio_lag4"),
        pl.col("ASSET").shift(4).over("CERT").alias("_asset_lag4"),
        pl.col("LNLSGR").shift(4).over("CERT").alias("_lnlsgr_lag4"),
        pl.col("DEP").shift(4).over("CERT").alias("_dep_lag4"),
        pl.col("EQ").shift(4).over("CERT").alias("_eq_lag4"),
        # Rolling 4Q trailing windows (current + 3 past quarters ONLY)
        pl.col("ROA").rolling_mean(window_size=4, min_samples=2).over("CERT").alias("roa_roll4q_mean"),
        pl.col("ROA").rolling_std(window_size=4, min_samples=2, ddof=1).over("CERT").alias("roa_roll4q_std"),
        pl.col("equity_to_assets").rolling_mean(window_size=4, min_samples=2).over("CERT").alias("equity_to_assets_roll4q_mean"),
        pl.col("equity_to_assets").rolling_std(window_size=4, min_samples=2, ddof=1).over("CERT").alias("equity_to_assets_roll4q_std"),
        pl.col("npl_to_loans").rolling_mean(window_size=4, min_samples=2).over("CERT").alias("npl_to_loans_roll4q_mean"),
        pl.col("liquid_assets_ratio").rolling_mean(window_size=4, min_samples=2).over("CERT").alias("liquid_assets_ratio_roll4q_mean"),
    ])

    # Stage 3: Strictly point-in-time 1Q/4Q changes & YoY growth rates
    lf = lf.with_columns([
        (pl.col("equity_to_assets") - pl.col("equity_to_assets_lag1")).alias("equity_to_assets_delta_1q"),
        (pl.col("equity_to_assets") - pl.col("equity_to_assets_lag4")).alias("equity_to_assets_delta_4q"),
        (pl.col("ROA") - pl.col("roa_lag4")).alias("roa_delta_4q"),
        (pl.col("npl_to_loans") - pl.col("npl_to_loans_lag4")).alias("npl_to_loans_delta_4q"),
        (pl.col("ore_to_assets") - pl.col("ore_to_assets_lag4")).alias("ore_to_assets_delta_4q"),
        (pl.col("liquid_assets_ratio") - pl.col("liquid_assets_ratio_lag4")).alias("liquid_assets_ratio_delta_4q"),
        (pl.col("brokered_dep_ratio") - pl.col("_bro_ratio_lag4")).alias("brokered_dep_ratio_delta_4q"),
        pl.when(pl.col("_asset_lag4") > 0).then((pl.col("ASSET") - pl.col("_asset_lag4")) / pl.col("_asset_lag4")).otherwise(None).alias("asset_growth_4q"),
        pl.when(pl.col("_lnlsgr_lag4") > 0).then((pl.col("LNLSGR") - pl.col("_lnlsgr_lag4")) / pl.col("_lnlsgr_lag4")).otherwise(None).alias("loan_growth_4q"),
        pl.when(pl.col("_dep_lag4") > 0).then((pl.col("DEP") - pl.col("_dep_lag4")) / pl.col("_dep_lag4")).otherwise(None).alias("deposit_growth_4q"),
        pl.when(pl.col("_eq_lag4") > 0).then((pl.col("EQ") - pl.col("_eq_lag4")) / pl.col("_eq_lag4")).otherwise(None).alias("equity_growth_4q"),
    ])

    return lf.select(META_COLS + FEATURE_COLS)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def run_part4_pipeline(panel_path: Path, out_features_path: Path, fig_dir: Path) -> None:
    if not panel_path.exists():
        raise FileNotFoundError(f"Clean panel not found: {panel_path}")
    out_features_path.parent.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("PART 4 — STRICTLY POINT-IN-TIME FEATURE PIPELINE (ZERO LEAKAGE)")
    print("=" * 74)

    feat_lf = build_features_lazyframe(panel_path)
    feat_df = feat_lf.collect()

    # Integrity checks
    assert feat_df.height == feat_df.unique(subset=["CERT", "REPDTE"]).height, "Duplicate (CERT, REPDTE) in features!"
    assert feat_df["repdte_date"].max() <= TEST_END_DATE, "Right-censored rows > 2025Q2 leaked into features_panel!"

    # Save features_panel.parquet
    feat_df.write_parquet(out_features_path, compression="zstd", compression_level=3)
    size_mb = round(out_features_path.stat().st_size / (1024.0 * 1024.0), 2)

    # Compute split statistics
    split_stats: dict[str, dict[str, Any]] = {}
    for sp in ("dev", "gap", "test"):
        sub = feat_df.filter(pl.col("split") == sp)
        split_stats[sp] = {
            "rows": int(sub.height),
            "distinct_certs": int(sub["CERT"].n_unique()),
            "min_repdte": str(sub["repdte_date"].min()),
            "max_repdte": str(sub["repdte_date"].max()),
            "y_fail_4q_pos_rows": int(sub["y_fail_4q"].sum()),
            "positive_rate_pct": round(float(sub["y_fail_4q"].mean() * 100.0), 4),
            "unique_failed_banks": int(sub.filter(pl.col("y_fail_4q") == 1)["CERT"].n_unique()),
        }

    # Feature catalog with Development-ONLY missingness stats (never computing summary stats on Test!)
    dev_df = feat_df.filter(pl.col("split") == "dev")
    dev_miss_row = dev_df.select([(pl.col(c).is_null().mean() * 100.0).alias(c) for c in FEATURE_COLS]).to_dicts()[0]

    catalog_rows: list[dict[str, Any]] = []
    category_counts: dict[str, int] = {}
    for col, cat, desc, is_bin in FEATURE_CATALOG:
        category_counts[cat] = category_counts.get(cat, 0) + 1
        catalog_rows.append({
            "feature": col,
            "category": cat,
            "definition": desc,
            "is_binary_flag": is_bin,
            "dev_missing_pct": round(float(dev_miss_row[col]), 3),
            "point_in_time_causal": True,
            "uses_future_info": False,
        })

    catalog_csv = fig_dir / "part4_feature_list.csv"
    pl.DataFrame(catalog_rows).write_csv(catalog_csv)

    # Verify QuantileWinsorizer + linear pipeline fit cleanly on Development data only
    X_dev_sample = dev_df.head(5000).select(FEATURE_COLS).to_numpy()
    pipe = build_linear_preprocessor(lower_q=0.005, upper_q=0.995)
    X_trans = pipe.fit_transform(X_dev_sample)
    assert np.isfinite(X_trans).all(), "Transformed sample contains non-finite values!"

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "output_parquet": str(out_features_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        if out_features_path.is_relative_to(PROJECT_ROOT) else str(out_features_path),
        "output_size_mb": size_mb,
        "total_rows": int(feat_df.height),
        "total_features": len(FEATURE_COLS),
        "binary_flag_features": len(BINARY_FLAG_COLS),
        "continuous_features": len(FEATURE_COLS) - len(BINARY_FLAG_COLS),
        "features_by_category": category_counts,
        "locked_temporal_split": split_stats,
        "leakage_audit": {
            "global_imputation_applied": False,
            "global_winsorization_applied": False,
            "global_scaling_applied": False,
            "lags_strictly_within_cert_sorted_asc": True,
            "rolling_windows_strictly_trailing": True,
            "right_censored_post_2025Q2_excluded": True,
            "embargo_gap_quarters": 4,
            "test_unique_failed_banks_ge_50": split_stats["test"]["unique_failed_banks"] >= 50,
            "preprocessor_classes": [
                "QuantileWinsorizer(0.005, 0.995)",
                "SimpleImputer(strategy='median')",
                "StandardScaler()",
            ],
        },
    }
    summary_json = fig_dir / "part4_feature_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Total features engineered : {len(FEATURE_COLS)} ({len(BINARY_FLAG_COLS)} binary flags, {len(FEATURE_COLS) - len(BINARY_FLAG_COLS)} continuous)")
    print(f"Features by category      : {category_counts}")
    for sp in ("dev", "gap", "test"):
        st = split_stats[sp]
        print(
            f"  Split [{sp:<4}] : {st['min_repdte']} -> {st['max_repdte']} | "
            f"{st['rows']:>9,} rows | {st['y_fail_4q_pos_rows']:>6,} pos rows ({st['positive_rate_pct']:.3f}%) | "
            f"{st['unique_failed_banks']:>5,} failed banks"
        )
    print(f"\nSaved Part 4 outputs:")
    print(f"  - {out_features_path} ({size_mb:.2f} MB)")
    print(f"  - {catalog_csv}")
    print(f"  - {summary_json}")
    print("=" * 74)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel-path", type=Path, default=DEFAULT_PANEL_PATH)
    ap.add_argument("--out-path", type=Path, default=DEFAULT_FEATURES_PATH)
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_part4_pipeline(args.panel_path, args.out_path, args.fig_dir)


if __name__ == "__main__":
    main()
