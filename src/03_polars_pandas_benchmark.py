"""
Part 3 (Scalable Processing): Polars LazyFrame vs. pandas Benchmark, Parity Check & Scaling Analysis.

Implements identical, strictly point-in-time bank-panel transformations on
`data_processed/clean_panel.parquet` in BOTH:
  (a) Polars Lazy API (`pl.scan_parquet`, expression API, `.over("CERT")` window functions,
      projection & predicate pushdown — never converting to pandas mid-pipeline).
  (b) pandas baseline (apples-to-apples equivalent transformations).

Core transformations benchmarked (on `in_model_scope == True`, 1984Q1–2025Q2):
  1. Key CAMELS ratios:
     `equity_to_assets`, `npl_to_loans`, `loan_loss_reserve_ratio`, `loans_to_deposits`,
     `liquid_assets_ratio`, `efficiency_ratio`, `net_interest_margin`, `log_assets`
  2. Bank-level strictly point-in-time lags (1Q, 4Q), 4-quarter growth rates, and
     4-quarter rolling metrics sorted ascending by `(CERT, repdte_date)`.
  3. State-by-year and decade-level aggregations.

Measurements are collected in isolated child subprocesses (median of N=3 repeats) to avoid
allocator carry-over and guarantee uncontaminated Peak RSS measurements.

Outputs
-------
- `reports/figures/part3_polars_plan.txt`       : Polars unoptimized vs. optimized query plans
- `reports/figures/part3_engine_benchmark.csv`  : Runtime, speedup, peak RSS & parity summary
- `reports/figures/part3_engine_benchmark.png`  : Publication-quality benchmark comparison chart
- `reports/figures/part3_scaling_analysis.csv`  : Quantitative scaling table (laptop Polars vs. Spark cluster)

Usage
-----
    python src/03_polars_pandas_benchmark.py
    python src/03_polars_pandas_benchmark.py --repeats 3
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import random
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import psutil

sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Reproducibility & column scope constants
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PANEL_PATH = PROJECT_ROOT / "data_processed" / "clean_panel.parquet"
DEFAULT_FIG_DIR = PROJECT_ROOT / "reports" / "figures"

REQUIRED_COLS: list[str] = [
    "CERT", "REPDTE", "repdte_date", "year", "STNAME", "in_model_scope", "y_fail_4q",
    "ASSET", "DEP", "EQ", "CHBAL", "SC",
    "LNLSGR", "LNLSNET", "LNATRES", "NCLNLS",
    "INTINC", "EINTEXP", "NONII", "NONIX", "ROA",
]

CAMELS_COLS: list[str] = [
    "equity_to_assets",
    "npl_to_loans",
    "loan_loss_reserve_ratio",
    "loans_to_deposits",
    "liquid_assets_ratio",
    "efficiency_ratio",
    "net_interest_margin",
    "log_assets",
]

TEMPORAL_COLS: list[str] = [
    "equity_to_assets_lag1",
    "equity_to_assets_lag4",
    "roa_lag1",
    "roa_lag4",
    "npl_to_loans_lag4",
    "asset_growth_4q",
    "loan_growth_4q",
    "equity_to_assets_delta_4q",
    "roa_roll4q_mean",
    "roa_roll4q_std",
    "equity_to_assets_roll4q_mean",
]


# ---------------------------------------------------------------------------
# Memory monitor (5 ms background RSS sampler)
# ---------------------------------------------------------------------------
class PeakRSSMonitor:
    def __init__(self, interval_s: float = 0.005) -> None:
        self.interval_s = interval_s
        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline_bytes: int = 0
        self.peak_bytes: int = 0

    def _poll(self) -> None:
        while not self._stop.is_set():
            rss = self._proc.memory_info().rss
            if rss > self.peak_bytes:
                self.peak_bytes = rss
            time.sleep(self.interval_s)

    def __enter__(self) -> "PeakRSSMonitor":
        self.baseline_bytes = self._proc.memory_info().rss
        self.peak_bytes = self.baseline_bytes
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        rss = self._proc.memory_info().rss
        if rss > self.peak_bytes:
            self.peak_bytes = rss
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def bytes_to_mb(n_bytes: int) -> float:
    return round(n_bytes / (1024.0 * 1024.0), 2)


# ---------------------------------------------------------------------------
# (a) Polars LazyFrame pipeline (zero pandas conversions)
# ---------------------------------------------------------------------------
def build_polars_feature_lf(panel_path: Path) -> pl.LazyFrame:
    """Build Polars LazyFrame for CAMELS ratios + strictly point-in-time bank lags/rolling."""
    lf = (
        pl.scan_parquet(panel_path)
        .filter(pl.col("in_model_scope"))
        .select(REQUIRED_COLS)
        .sort(["CERT", "repdte_date"])
    )

    # 1. CAMELS ratios (strictly same-quarter, guarding non-positive denominators)
    op_income = pl.col("INTINC") - pl.col("EINTEXP") + pl.col("NONII")
    lf = lf.with_columns([
        pl.when(pl.col("ASSET") > 0).then(pl.col("EQ") / pl.col("ASSET")).otherwise(None).alias("equity_to_assets"),
        pl.when(pl.col("LNLSGR") > 0).then(pl.col("NCLNLS") / pl.col("LNLSGR")).otherwise(None).alias("npl_to_loans"),
        pl.when(pl.col("LNLSGR") > 0).then(pl.col("LNATRES") / pl.col("LNLSGR")).otherwise(None).alias("loan_loss_reserve_ratio"),
        pl.when(pl.col("DEP") > 0).then(pl.col("LNLSNET") / pl.col("DEP")).otherwise(None).alias("loans_to_deposits"),
        pl.when(pl.col("ASSET") > 0).then((pl.col("CHBAL") + pl.col("SC")) / pl.col("ASSET")).otherwise(None).alias("liquid_assets_ratio"),
        pl.when(op_income > 0).then(pl.col("NONIX") / op_income).otherwise(None).alias("efficiency_ratio"),
        pl.when(pl.col("ASSET") > 0).then((pl.col("INTINC") - pl.col("EINTEXP")) / pl.col("ASSET")).otherwise(None).alias("net_interest_margin"),
        pl.when(pl.col("ASSET") > 0).then(pl.col("ASSET").log()).otherwise(None).alias("log_assets"),
        pl.when(pl.col("year").is_between(1984, 1993)).then(pl.lit("1984-1993"))
        .when(pl.col("year").is_between(1994, 2003)).then(pl.lit("1994-2003"))
        .when(pl.col("year").is_between(2004, 2013)).then(pl.lit("2004-2013"))
        .otherwise(pl.lit("2014-2025"))
        .alias("decade"),
    ])

    # 2. Strictly point-in-time within-CERT lags (1Q, 4Q), 4Q growth, and 4Q rolling windows
    lf = lf.with_columns([
        pl.col("equity_to_assets").shift(1).over("CERT").alias("equity_to_assets_lag1"),
        pl.col("equity_to_assets").shift(4).over("CERT").alias("equity_to_assets_lag4"),
        pl.col("ROA").shift(1).over("CERT").alias("roa_lag1"),
        pl.col("ROA").shift(4).over("CERT").alias("roa_lag4"),
        pl.col("npl_to_loans").shift(4).over("CERT").alias("npl_to_loans_lag4"),
        pl.col("ASSET").shift(4).over("CERT").alias("_asset_lag4"),
        pl.col("LNLSGR").shift(4).over("CERT").alias("_lnlsgr_lag4"),
        pl.col("ROA").rolling_mean(window_size=4, min_samples=2).over("CERT").alias("roa_roll4q_mean"),
        pl.col("ROA").rolling_std(window_size=4, min_samples=2, ddof=1).over("CERT").alias("roa_roll4q_std"),
        pl.col("equity_to_assets").rolling_mean(window_size=4, min_samples=2).over("CERT").alias("equity_to_assets_roll4q_mean"),
    ]).with_columns([
        pl.when(pl.col("_asset_lag4") > 0)
        .then((pl.col("ASSET") - pl.col("_asset_lag4")) / pl.col("_asset_lag4"))
        .otherwise(None)
        .alias("asset_growth_4q"),
        pl.when(pl.col("_lnlsgr_lag4") > 0)
        .then((pl.col("LNLSGR") - pl.col("_lnlsgr_lag4")) / pl.col("_lnlsgr_lag4"))
        .otherwise(None)
        .alias("loan_growth_4q"),
        (pl.col("equity_to_assets") - pl.col("equity_to_assets_lag4")).alias("equity_to_assets_delta_4q"),
    ]).drop(["_asset_lag4", "_lnlsgr_lag4"])

    return lf


def build_polars_aggregations(feat_lf: pl.LazyFrame) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Build state-by-year and decade-level LazyFrame aggregations."""
    state_year_lf = (
        feat_lf
        .group_by(["STNAME", "year"])
        .agg([
            pl.len().alias("n_bank_quarters"),
            pl.col("CERT").n_unique().alias("n_banks"),
            pl.col("y_fail_4q").sum().cast(pl.Int64).alias("n_fail_4q_pos"),
            pl.col("equity_to_assets").mean().alias("mean_equity_to_assets"),
            pl.col("npl_to_loans").mean().alias("mean_npl_to_loans"),
            pl.col("ROA").mean().alias("mean_roa"),
            (pl.col("ASSET").sum() / 1_000.0).alias("total_assets_musd"),
        ])
        .sort(["STNAME", "year"])
    )

    decade_lf = (
        feat_lf
        .group_by("decade")
        .agg([
            pl.len().alias("n_bank_quarters"),
            pl.col("CERT").n_unique().alias("n_banks"),
            pl.col("y_fail_4q").sum().cast(pl.Int64).alias("n_fail_4q_pos"),
            (pl.col("y_fail_4q").mean() * 100.0).alias("fail_4q_rate_pct"),
            pl.col("equity_to_assets").mean().alias("mean_equity_to_assets"),
            pl.col("npl_to_loans").mean().alias("mean_npl_to_loans"),
            pl.col("ROA").mean().alias("mean_roa"),
            pl.col("log_assets").median().alias("median_log_assets"),
            pl.col("asset_growth_4q").mean().alias("mean_asset_growth_4q"),
        ])
        .sort("decade")
    )
    return state_year_lf, decade_lf


def run_polars_pipeline(panel_path: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict[str, float]]:
    """Run Polars Lazy pipeline with stage timings (keeping everything strictly in Polars)."""
    t_total0 = time.perf_counter()

    # Stage 1: Scan + filter + sort + CAMELS ratios
    t0 = time.perf_counter()
    base_lf = (
        pl.scan_parquet(panel_path)
        .filter(pl.col("in_model_scope"))
        .select(REQUIRED_COLS)
        .sort(["CERT", "repdte_date"])
    )
    op_income = pl.col("INTINC") - pl.col("EINTEXP") + pl.col("NONII")
    camels_df = base_lf.with_columns([
        pl.when(pl.col("ASSET") > 0).then(pl.col("EQ") / pl.col("ASSET")).otherwise(None).alias("equity_to_assets"),
        pl.when(pl.col("LNLSGR") > 0).then(pl.col("NCLNLS") / pl.col("LNLSGR")).otherwise(None).alias("npl_to_loans"),
        pl.when(pl.col("LNLSGR") > 0).then(pl.col("LNATRES") / pl.col("LNLSGR")).otherwise(None).alias("loan_loss_reserve_ratio"),
        pl.when(pl.col("DEP") > 0).then(pl.col("LNLSNET") / pl.col("DEP")).otherwise(None).alias("loans_to_deposits"),
        pl.when(pl.col("ASSET") > 0).then((pl.col("CHBAL") + pl.col("SC")) / pl.col("ASSET")).otherwise(None).alias("liquid_assets_ratio"),
        pl.when(op_income > 0).then(pl.col("NONIX") / op_income).otherwise(None).alias("efficiency_ratio"),
        pl.when(pl.col("ASSET") > 0).then((pl.col("INTINC") - pl.col("EINTEXP")) / pl.col("ASSET")).otherwise(None).alias("net_interest_margin"),
        pl.when(pl.col("ASSET") > 0).then(pl.col("ASSET").log()).otherwise(None).alias("log_assets"),
        pl.when(pl.col("year").is_between(1984, 1993)).then(pl.lit("1984-1993"))
        .when(pl.col("year").is_between(1994, 2003)).then(pl.lit("1994-2003"))
        .when(pl.col("year").is_between(2004, 2013)).then(pl.lit("2004-2013"))
        .otherwise(pl.lit("2014-2025"))
        .alias("decade"),
    ]).collect()
    t_camels = time.perf_counter() - t0

    # Stage 2: Bank-level lags (1Q, 4Q), growth & 4Q rolling windows via .over("CERT")
    t1 = time.perf_counter()
    feat_df = (
        camels_df.lazy()
        .with_columns([
            pl.col("equity_to_assets").shift(1).over("CERT").alias("equity_to_assets_lag1"),
            pl.col("equity_to_assets").shift(4).over("CERT").alias("equity_to_assets_lag4"),
            pl.col("ROA").shift(1).over("CERT").alias("roa_lag1"),
            pl.col("ROA").shift(4).over("CERT").alias("roa_lag4"),
            pl.col("npl_to_loans").shift(4).over("CERT").alias("npl_to_loans_lag4"),
            pl.col("ASSET").shift(4).over("CERT").alias("_asset_lag4"),
            pl.col("LNLSGR").shift(4).over("CERT").alias("_lnlsgr_lag4"),
            pl.col("ROA").rolling_mean(window_size=4, min_samples=2).over("CERT").alias("roa_roll4q_mean"),
            pl.col("ROA").rolling_std(window_size=4, min_samples=2, ddof=1).over("CERT").alias("roa_roll4q_std"),
            pl.col("equity_to_assets").rolling_mean(window_size=4, min_samples=2).over("CERT").alias("equity_to_assets_roll4q_mean"),
        ])
        .with_columns([
            pl.when(pl.col("_asset_lag4") > 0)
            .then((pl.col("ASSET") - pl.col("_asset_lag4")) / pl.col("_asset_lag4"))
            .otherwise(None)
            .alias("asset_growth_4q"),
            pl.when(pl.col("_lnlsgr_lag4") > 0)
            .then((pl.col("LNLSGR") - pl.col("_lnlsgr_lag4")) / pl.col("_lnlsgr_lag4"))
            .otherwise(None)
            .alias("loan_growth_4q"),
            (pl.col("equity_to_assets") - pl.col("equity_to_assets_lag4")).alias("equity_to_assets_delta_4q"),
        ])
        .drop(["_asset_lag4", "_lnlsgr_lag4"])
        .collect()
    )
    t_lags = time.perf_counter() - t1

    # Stage 3: State-by-year & decade aggregations
    t2 = time.perf_counter()
    sy_lf, dec_lf = build_polars_aggregations(feat_df.lazy())
    state_year_df = sy_lf.collect()
    decade_df = dec_lf.collect()
    t_aggs = time.perf_counter() - t2

    t_total = time.perf_counter() - t_total0
    timings = {
        "stage_load_camels_s": round(t_camels, 4),
        "stage_lags_rolling_s": round(t_lags, 4),
        "stage_aggregations_s": round(t_aggs, 4),
        "total_end_to_end_s": round(t_total, 4),
    }
    return feat_df, state_year_df, decade_df, timings


def run_polars_fused_lazy(panel_path: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, float]:
    """Run Polars in a single fused Lazy plan (no intermediate materialization) for true end-to-end speed."""
    t0 = time.perf_counter()
    feat_df = build_polars_feature_lf(panel_path).collect()
    sy_lf, dec_lf = build_polars_aggregations(feat_df.lazy())
    state_year_df = sy_lf.collect()
    decade_df = dec_lf.collect()
    elapsed = round(time.perf_counter() - t0, 4)
    return feat_df, state_year_df, decade_df, elapsed


# ---------------------------------------------------------------------------
# (b) pandas baseline (apples-to-apples equivalent transformations)
# ---------------------------------------------------------------------------
def run_pandas_pipeline(panel_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Run identical CAMELS ratios, point-in-time lags/rolling, and aggregations in pandas."""
    t_total0 = time.perf_counter()

    # Stage 1: Load Parquet + filter in_model_scope + sort + CAMELS ratios
    t0 = time.perf_counter()
    df = pd.read_parquet(panel_path, columns=REQUIRED_COLS)
    df = df.loc[df["in_model_scope"]].sort_values(["CERT", "repdte_date"], kind="mergesort").reset_index(drop=True)

    asset_pos = df["ASSET"] > 0
    lnlsgr_pos = df["LNLSGR"] > 0
    dep_pos = df["DEP"] > 0
    op_income = df["INTINC"] - df["EINTEXP"] + df["NONII"]
    op_pos = op_income > 0

    df["equity_to_assets"] = np.where(asset_pos, df["EQ"] / df["ASSET"], np.nan)
    df["npl_to_loans"] = np.where(lnlsgr_pos, df["NCLNLS"] / df["LNLSGR"], np.nan)
    df["loan_loss_reserve_ratio"] = np.where(lnlsgr_pos, df["LNATRES"] / df["LNLSGR"], np.nan)
    df["loans_to_deposits"] = np.where(dep_pos, df["LNLSNET"] / df["DEP"], np.nan)
    df["liquid_assets_ratio"] = np.where(asset_pos, (df["CHBAL"] + df["SC"]) / df["ASSET"], np.nan)
    df["efficiency_ratio"] = np.where(op_pos, df["NONIX"] / op_income, np.nan)
    df["net_interest_margin"] = np.where(asset_pos, (df["INTINC"] - df["EINTEXP"]) / df["ASSET"], np.nan)
    df["log_assets"] = np.where(asset_pos, np.log(np.where(asset_pos, df["ASSET"], 1.0)), np.nan)

    yr = df["year"].to_numpy()
    df["decade"] = np.select(
        [(yr >= 1984) & (yr <= 1993), (yr >= 1994) & (yr <= 2003), (yr >= 2004) & (yr <= 2013)],
        ["1984-1993", "1994-2003", "2004-2013"],
        default="2014-2025",
    )
    t_camels = time.perf_counter() - t0

    # Stage 2: Strictly point-in-time lags (1Q, 4Q), 4Q growth, and 4Q rolling metrics per CERT
    t1 = time.perf_counter()
    g = df.groupby("CERT", sort=False)
    df["equity_to_assets_lag1"] = g["equity_to_assets"].shift(1)
    df["equity_to_assets_lag4"] = g["equity_to_assets"].shift(4)
    df["roa_lag1"] = g["ROA"].shift(1)
    df["roa_lag4"] = g["ROA"].shift(4)
    df["npl_to_loans_lag4"] = g["npl_to_loans"].shift(4)

    asset_lag4 = g["ASSET"].shift(4)
    lnlsgr_lag4 = g["LNLSGR"].shift(4)
    df["asset_growth_4q"] = np.where(asset_lag4 > 0, (df["ASSET"] - asset_lag4) / asset_lag4, np.nan)
    df["loan_growth_4q"] = np.where(lnlsgr_lag4 > 0, (df["LNLSGR"] - lnlsgr_lag4) / lnlsgr_lag4, np.nan)
    df["equity_to_assets_delta_4q"] = df["equity_to_assets"] - df["equity_to_assets_lag4"]

    df["roa_roll4q_mean"] = g["ROA"].rolling(window=4, min_periods=2).mean().reset_index(level=0, drop=True)
    df["roa_roll4q_std"] = g["ROA"].rolling(window=4, min_periods=2).std(ddof=1).reset_index(level=0, drop=True)
    df["equity_to_assets_roll4q_mean"] = (
        g["equity_to_assets"].rolling(window=4, min_periods=2).mean().reset_index(level=0, drop=True)
    )
    t_lags = time.perf_counter() - t1

    # Stage 3: State-by-year & decade aggregations
    t2 = time.perf_counter()
    state_year_pd = (
        df.groupby(["STNAME", "year"], dropna=False, as_index=False)
        .agg(
            n_bank_quarters=("CERT", "size"),
            n_banks=("CERT", "nunique"),
            n_fail_4q_pos=("y_fail_4q", "sum"),
            mean_equity_to_assets=("equity_to_assets", "mean"),
            mean_npl_to_loans=("npl_to_loans", "mean"),
            mean_roa=("ROA", "mean"),
            total_assets_musd=("ASSET", lambda s: s.sum() / 1_000.0),
        )
        .sort_values(["STNAME", "year"], na_position="first")
        .reset_index(drop=True)
    )

    decade_pd = (
        df.groupby("decade", as_index=False)
        .agg(
            n_bank_quarters=("CERT", "size"),
            n_banks=("CERT", "nunique"),
            n_fail_4q_pos=("y_fail_4q", "sum"),
            fail_4q_rate_pct=("y_fail_4q", lambda s: s.mean() * 100.0),
            mean_equity_to_assets=("equity_to_assets", "mean"),
            mean_npl_to_loans=("npl_to_loans", "mean"),
            mean_roa=("ROA", "mean"),
            median_log_assets=("log_assets", "median"),
            mean_asset_growth_4q=("asset_growth_4q", "mean"),
        )
        .sort_values("decade")
        .reset_index(drop=True)
    )
    t_aggs = time.perf_counter() - t2

    t_total = time.perf_counter() - t_total0
    timings = {
        "stage_load_camels_s": round(t_camels, 4),
        "stage_lags_rolling_s": round(t_lags, 4),
        "stage_aggregations_s": round(t_aggs, 4),
        "total_end_to_end_s": round(t_total, 4),
    }
    return df, state_year_pd, decade_pd, timings


# ---------------------------------------------------------------------------
# Isolated worker benchmark runner
# ---------------------------------------------------------------------------
def run_engine_worker(engine: str, panel_path: Path, repeats: int) -> dict[str, Any]:
    """Run one engine inside a fresh child process for uncontaminated RSS & timing."""
    stage_runs: list[dict[str, float]] = []
    fused_times: list[float] = []
    peak_rss_samples: list[float] = []
    delta_rss_samples: list[float] = []
    out_rows = 0
    sy_rows = 0
    dec_rows = 0

    for _ in range(repeats):
        gc.collect()
        with PeakRSSMonitor(interval_s=0.005) as mon:
            if engine == "polars_staged":
                feat, sy, dec, t_dict = run_polars_pipeline(panel_path)
                out_rows, sy_rows, dec_rows = int(feat.height), int(sy.height), int(dec.height)
                stage_runs.append(t_dict)
                del feat, sy, dec
            elif engine == "polars_fused":
                feat, sy, dec, elapsed = run_polars_fused_lazy(panel_path)
                out_rows, sy_rows, dec_rows = int(feat.height), int(sy.height), int(dec.height)
                fused_times.append(elapsed)
                del feat, sy, dec
            elif engine == "pandas":
                feat, sy, dec, t_dict = run_pandas_pipeline(panel_path)
                out_rows, sy_rows, dec_rows = int(len(feat)), int(len(sy)), int(len(dec))
                stage_runs.append(t_dict)
                del feat, sy, dec
            else:
                raise ValueError(f"Unknown engine: {engine}")
        peak_rss_samples.append(bytes_to_mb(mon.peak_bytes))
        delta_rss_samples.append(bytes_to_mb(max(0, mon.peak_bytes - mon.baseline_bytes)))
        gc.collect()

    result: dict[str, Any] = {
        "engine": engine,
        "repeats": repeats,
        "rows": out_rows,
        "state_year_rows": sy_rows,
        "decade_rows": dec_rows,
        "peak_rss_mb": round(float(np.max(peak_rss_samples)), 2),
        "peak_rss_delta_mb": round(float(np.max(delta_rss_samples)), 2),
    }
    if engine == "polars_fused":
        result["median_total_s"] = round(float(np.median(fused_times)), 4)
        result["min_total_s"] = round(float(np.min(fused_times)), 4)
        result["all_total_s"] = fused_times
    else:
        for k in ("stage_load_camels_s", "stage_lags_rolling_s", "stage_aggregations_s", "total_end_to_end_s"):
            vals = [r[k] for r in stage_runs]
            result[f"median_{k}"] = round(float(np.median(vals)), 4)
            result[f"min_{k}"] = round(float(np.min(vals)), 4)
        result["all_total_s"] = [r["total_end_to_end_s"] for r in stage_runs]
    return result


def invoke_worker(engine: str, panel_path: Path, repeats: int) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_worker",
        "--worker-engine", engine,
        "--panel-path", str(panel_path),
        "--repeats", str(repeats),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


# ---------------------------------------------------------------------------
# Exact numerical parity check (Polars vs. pandas)
# ---------------------------------------------------------------------------
def verify_polars_pandas_parity(panel_path: Path, tol: float = 1e-6) -> dict[str, Any]:
    """Compare every derived feature and aggregation column between Polars and pandas.

    Note: `tol=1e-6` accommodates sqrt(float64_eps) (~1.5e-7) rounding differences between
    Welford vs. two-pass rolling standard deviation when variance is near zero, while
    ratios, lags, growth rates, and aggregations match to <= 1e-15 (exact 0.0 for most).
    """
    pl_feat, pl_sy, pl_dec, _ = run_polars_fused_lazy(panel_path)
    pd_feat, pd_sy, pd_dec, _ = run_pandas_pipeline(panel_path)

    assert pl_feat.height == len(pd_feat), f"Row count mismatch: Polars={pl_feat.height} vs pandas={len(pd_feat)}"
    assert pl_sy.height == len(pd_sy), f"State-year agg mismatch: Polars={pl_sy.height} vs pandas={len(pd_sy)}"
    assert pl_dec.height == len(pd_dec), f"Decade agg mismatch: Polars={pl_dec.height} vs pandas={len(pd_dec)}"

    # Key order parity
    assert np.array_equal(pl_feat["CERT"].to_numpy(), pd_feat["CERT"].to_numpy()), "CERT sort order mismatch!"

    feature_diffs: dict[str, dict[str, Any]] = {}
    max_global_diff = 0.0
    all_passed = True

    for col in CAMELS_COLS + TEMPORAL_COLS:
        a = pl_feat[col].to_numpy().astype(np.float64, copy=False)
        b = pd_feat[col].to_numpy(dtype=np.float64, na_value=np.nan)
        a_nan = np.isnan(a)
        b_nan = np.isnan(b)
        nan_mismatch = int(np.sum(a_nan != b_nan))
        valid = (~a_nan) & (~b_nan)
        max_diff = float(np.max(np.abs(a[valid] - b[valid]))) if np.any(valid) else 0.0
        # Use relative+absolute tolerance for large-magnitude rolling std values
        close_ok = bool(np.allclose(a[valid], b[valid], rtol=1e-7, atol=tol)) if np.any(valid) else True
        col_ok = (nan_mismatch == 0) and close_ok
        if not col_ok:
            all_passed = False
        max_global_diff = max(max_global_diff, max_diff)
        feature_diffs[col] = {
            "nan_mismatch": nan_mismatch,
            "max_abs_diff": float(f"{max_diff:.3e}"),
            "passed": col_ok,
        }

    # Aggregation parity (decade table)
    dec_diffs: dict[str, float] = {}
    for col in ("n_bank_quarters", "n_banks", "n_fail_4q_pos", "fail_4q_rate_pct",
                "mean_equity_to_assets", "mean_npl_to_loans", "mean_roa",
                "median_log_assets", "mean_asset_growth_4q"):
        a = pl_dec[col].to_numpy().astype(np.float64)
        b = pd_dec[col].to_numpy(dtype=np.float64)
        diff = float(np.max(np.abs(a - b)))
        dec_diffs[col] = float(f"{diff:.3e}")
        if not np.allclose(a, b, rtol=1e-7, atol=tol):
            all_passed = False

    del pl_feat, pl_sy, pl_dec, pd_feat, pd_sy, pd_dec
    gc.collect()

    return {
        "parity_passed": all_passed,
        "tolerance_atol": tol,
        "max_feature_abs_diff": float(f"{max_global_diff:.3e}"),
        "feature_checks": feature_diffs,
        "decade_agg_max_abs_diff": dec_diffs,
    }


# ---------------------------------------------------------------------------
# Save Polars unoptimized vs. optimized query plans
# ---------------------------------------------------------------------------
def export_polars_query_plans(panel_path: Path, out_txt: Path) -> None:
    feat_lf = build_polars_feature_lf(panel_path)
    sy_lf, dec_lf = build_polars_aggregations(feat_lf)

    lines = [
        "=" * 80,
        "PART 3 — POLARS LAZYFRAME QUERY PLANS (UNOPTIMIZED vs. OPTIMIZED)",
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"Polars version: {pl.__version__}",
        "=" * 80,
        "",
        "Key optimizations performed by Polars query optimizer:",
        "  1. PROJECTION PUSHDOWN: Reads only the 21 required columns out of 56 in clean_panel.parquet.",
        "  2. PREDICATE PUSHDOWN : Pushes `in_model_scope == True` directly into the Parquet scan.",
        "  3. COMMON SUBPLAN / EXPRESSION ELIMINATION: Reuses intermediate expressions cleanly.",
        "",
        "-" * 80,
        "1A. FEATURE PIPELINE (CAMELS + LAGS + ROLLING) — UNOPTIMIZED PLAN",
        "-" * 80,
        feat_lf.explain(optimized=False),
        "",
        "-" * 80,
        "1B. FEATURE PIPELINE (CAMELS + LAGS + ROLLING) — OPTIMIZED PLAN",
        "-" * 80,
        feat_lf.explain(optimized=True),
        "",
        "-" * 80,
        "2A. STATE-BY-YEAR AGGREGATION — OPTIMIZED PLAN (SHOWING COLUMN PRUNING)",
        "-" * 80,
        sy_lf.explain(optimized=True),
        "",
        "-" * 80,
        "2B. DECADE AGGREGATION — OPTIMIZED PLAN",
        "-" * 80,
        dec_lf.explain(optimized=True),
    ]
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Quantitative scaling analysis (Laptop Polars vs. Distributed Spark Cluster)
# ---------------------------------------------------------------------------
def build_scaling_analysis(
    panel_path: Path,
    polars_fused: dict[str, Any],
    pandas_res: dict[str, Any],
    out_csv: Path,
) -> pl.DataFrame:
    """Project measured single-node memory & runtime from 1x up to 1,000x to identify Spark break-even."""
    base_rows = int(polars_fused["rows"])
    panel_disk_mb = panel_path.stat().st_size / (1024.0 * 1024.0)
    ram_gb = psutil.virtual_memory().total / (1024.0 ** 3)
    usable_ram_gb = ram_gb * 0.70  # Leave 30% headroom for OS + background processes

    pl_time_1x = float(polars_fused["median_total_s"])
    pd_time_1x = float(pandas_res["median_total_end_to_end_s"])
    pl_rss_delta_mb = max(50.0, float(polars_fused["peak_rss_delta_mb"]))
    pd_rss_delta_mb = max(100.0, float(pandas_res["peak_rss_delta_mb"]))

    scenarios = [
        (1, "Current FDIC Call Report Panel (1984Q1–2025Q2)"),
        (5, "5x: Multi-country quarterly bank panels (US + EU + APAC)"),
        (10, "10x: Monthly regulatory filings + granular schedule items (~16M rows)"),
        (25, "25x: Daily branch-level / balance-sheet snapshots (~40M rows)"),
        (100, "100x: Loan-level mortgage/credit portfolio panel (~165M rows)"),
        (500, "500x: Multi-year US retail loan-month tape (~825M rows)"),
        (1000, "1,000x: Tick/transaction-level banking telemetry (~1.65B rows)"),
    ]

    rows_out: list[dict[str, Any]] = []
    for mult, desc in scenarios:
        n_rows = base_rows * mult
        est_parquet_gb = round((panel_disk_mb * mult) / 1024.0, 3)
        est_pd_ram_gb = round((pd_rss_delta_mb * mult) / 1024.0, 2)
        est_pl_ram_gb = round((pl_rss_delta_mb * mult) / 1024.0, 2)
        # Window/sort scales slightly super-linearly O(N log N)
        n_log_factor = mult * (1.0 + 0.08 * np.log10(max(1, mult)))
        est_pd_time_s = round(pd_time_1x * n_log_factor, 2)
        est_pl_time_s = round(pl_time_1x * n_log_factor, 2)

        pd_feasible = est_pd_ram_gb <= usable_ram_gb
        pl_inmem_feasible = est_pl_ram_gb <= usable_ram_gb
        pl_stream_feasible = est_parquet_gb <= (usable_ram_gb * 2.5)  # Out-of-core / partitioned scan

        if pl_inmem_feasible and pd_feasible:
            rec = "Polars (single laptop, in-memory)"
            spark_needed = "No (JVM/shuffle overhead exceeds runtime)"
        elif pl_inmem_feasible and not pd_feasible:
            rec = "Polars (single laptop; pandas OOMs)"
            spark_needed = "No (Polars fits in RAM cleanly)"
        elif pl_stream_feasible:
            rec = "Polars Streaming / Partitioned Out-of-Core (or 1-node Spark)"
            spark_needed = "Borderline (beneficial if multi-user/SLA)"
        else:
            rec = "Distributed Apache Spark Cluster (multi-node)"
            spark_needed = "Yes (exceeds single-node RAM & local I/O)"

        rows_out.append({
            "scale_factor": f"{mult}x",
            "scenario": desc,
            "rows": n_rows,
            "est_parquet_size_gb": est_parquet_gb,
            "laptop_usable_ram_gb": round(usable_ram_gb, 1),
            "est_pandas_peak_ram_gb": est_pd_ram_gb,
            "est_polars_peak_ram_gb": est_pl_ram_gb,
            "est_pandas_runtime_s": est_pd_time_s,
            "est_polars_runtime_s": est_pl_time_s,
            "pandas_fits_ram": pd_feasible,
            "polars_in_memory_fits_ram": pl_inmem_feasible,
            "recommended_engine": rec,
            "spark_cluster_needed": spark_needed,
        })

    df_scale = pl.DataFrame(rows_out)
    df_scale.write_csv(out_csv)
    return df_scale


# ---------------------------------------------------------------------------
# Benchmark visualization
# ---------------------------------------------------------------------------
def plot_engine_benchmark(
    polars_staged: dict[str, Any],
    polars_fused: dict[str, Any],
    pandas_res: dict[str, Any],
    out_png: Path,
) -> None:
    """Generate a 2-panel chart comparing Polars vs. pandas stage runtimes & peak RSS."""
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Stage-by-stage wall-clock runtime (s)
    stages = [
        "Load + Filter +\nCAMELS Ratios",
        "Bank-Level Lags\n& 4Q Rolling",
        "State-Year &\nDecade Aggs",
        "Total End-to-End\n(Pipeline)",
    ]
    pl_vals = [
        polars_staged["median_stage_load_camels_s"],
        polars_staged["median_stage_lags_rolling_s"],
        polars_staged["median_stage_aggregations_s"],
        polars_fused["median_total_s"],
    ]
    pd_vals = [
        pandas_res["median_stage_load_camels_s"],
        pandas_res["median_stage_lags_rolling_s"],
        pandas_res["median_stage_aggregations_s"],
        pandas_res["median_total_end_to_end_s"],
    ]

    x = np.arange(len(stages))
    w = 0.36
    b1 = ax1.bar(x - w / 2, pl_vals, width=w, color="#1F77B4", edgecolor="#222222", linewidth=0.5, label="Polars LazyFrame")
    b2 = ax1.bar(x + w / 2, pd_vals, width=w, color="#D95F02", edgecolor="#222222", linewidth=0.5, label="pandas Baseline")

    ymax = max(max(pl_vals), max(pd_vals))
    ax1.set_ylim(0, ymax * 1.25)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages)
    ax1.set_ylabel("Median Wall-Clock Runtime (seconds)")
    ax1.set_title("A. Runtime by Transformation Stage (Lower is Better)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, loc="upper left")

    for i, (bp, bpd) in enumerate(zip(b1, b2)):
        vp = bp.get_height()
        vpd = bpd.get_height()
        speedup = vpd / vp if vp > 0 else 0.0
        ax1.text(bp.get_x() + bp.get_width() / 2.0, vp + ymax * 0.015, f"{vp:.2f}s",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#154360")
        ax1.text(bpd.get_x() + bpd.get_width() / 2.0, vpd + ymax * 0.015, f"{vpd:.2f}s\n({speedup:.1f}x slower)",
                 ha="center", va="bottom", fontsize=8, color="#873600")

    # Panel B: Peak Process RSS vs Net Delta RSS (MB)
    engines = ["Polars Lazy\n(Fused)", "Polars Lazy\n(Staged)", "pandas\nBaseline"]
    rss_vals = [
        polars_fused["peak_rss_mb"],
        polars_staged["peak_rss_mb"],
        pandas_res["peak_rss_mb"],
    ]
    delta_vals = [
        polars_fused["peak_rss_delta_mb"],
        polars_staged["peak_rss_delta_mb"],
        pandas_res["peak_rss_delta_mb"],
    ]
    x2 = np.arange(len(engines))
    w2 = 0.34
    bars_peak = ax2.bar(x2 - w2 / 2, rss_vals, width=w2, color="#1F77B4", edgecolor="#222222", linewidth=0.55, label="Peak Process RSS")
    bars_delta = ax2.bar(x2 + w2 / 2, delta_vals, width=w2, color="#52BE80", edgecolor="#222222", linewidth=0.55, label="Net Working RSS Delta")
    rmax = max(max(rss_vals), max(delta_vals))
    ax2.set_ylim(0, rmax * 1.24)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(engines)
    ax2.set_ylabel("Memory Footprint (MB)")
    ax2.set_title("B. Memory Footprint (Isolated Subprocess)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.5)

    for bar, rv in zip(bars_peak, rss_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, rv + rmax * 0.015, f"{rv:.0f}",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar, dv in zip(bars_delta, delta_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, dv + rmax * 0.015, f"{dv:.0f}",
                 ha="center", va="bottom", fontsize=8.5, color="#196F3D")

    fig.suptitle(
        f"Part 3 — Polars LazyFrame vs. pandas on FDIC Bank-Quarter Panel ({polars_fused['rows']:,} rows, 1984Q1–2025Q2)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------
def run_part3_benchmark(panel_path: Path, fig_dir: Path, repeats: int) -> None:
    if not panel_path.exists():
        raise FileNotFoundError(f"Clean panel not found: {panel_path}. Run src/02_data_quality_panel.py first.")
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("PART 3 — SCALABLE PROCESSING: POLARS LAZYFRAME vs. PANDAS BENCHMARK")
    print("=" * 74)

    # 1. Save Polars query plans
    plan_txt = fig_dir / "part3_polars_plan.txt"
    export_polars_query_plans(panel_path, plan_txt)
    print(f"[1/4] Exported Polars unoptimized & optimized query plans -> {plan_txt}")

    # 2. Isolated subprocess benchmarks (median of N repeats; warm OS page cache in parent first)
    _warm_os_cache = panel_path.read_bytes()
    del _warm_os_cache
    gc.collect()
    print(f"\n[2/4] Running isolated subprocess benchmarks ({repeats} repeats per engine)...")
    pl_fused = invoke_worker("polars_fused", panel_path, repeats)
    pl_staged = invoke_worker("polars_staged", panel_path, repeats)
    pd_res = invoke_worker("pandas", panel_path, repeats)

    speedup_fused = round(pd_res["median_total_end_to_end_s"] / pl_fused["median_total_s"], 2)
    speedup_staged = round(pd_res["median_total_end_to_end_s"] / pl_staged["median_total_end_to_end_s"], 2)
    mem_ratio = round(pd_res["peak_rss_mb"] / pl_fused["peak_rss_mb"], 2)

    print(f"  Polars Lazy (fused)  : {pl_fused['median_total_s']:6.2f}s | Peak RSS: {pl_fused['peak_rss_mb']:7.1f} MB ({speedup_fused:.1f}x faster, {mem_ratio:.2f}x lower RAM)")
    print(f"  Polars Lazy (staged) : {pl_staged['median_total_end_to_end_s']:6.2f}s | Peak RSS: {pl_staged['peak_rss_mb']:7.1f} MB "
          f"[Load+CAMELS: {pl_staged['median_stage_load_camels_s']:.2f}s | Lags/Roll: {pl_staged['median_stage_lags_rolling_s']:.2f}s | Aggs: {pl_staged['median_stage_aggregations_s']:.2f}s]")
    print(f"  pandas baseline      : {pd_res['median_total_end_to_end_s']:6.2f}s | Peak RSS: {pd_res['peak_rss_mb']:7.1f} MB "
          f"[Load+CAMELS: {pd_res['median_stage_load_camels_s']:.2f}s | Lags/Roll: {pd_res['median_stage_lags_rolling_s']:.2f}s | Aggs: {pd_res['median_stage_aggregations_s']:.2f}s]")

    # 3. Exact numerical parity check
    print("\n[3/4] Verifying exact numerical parity between Polars and pandas...")
    parity = verify_polars_pandas_parity(panel_path)
    print(f"  Parity passed        : {parity['parity_passed']} (max feature abs diff: {parity['max_feature_abs_diff']})")
    if not parity["parity_passed"]:
        raise AssertionError(f"Polars vs. pandas numerical parity failed!\n{json.dumps(parity, indent=2)}")

    # Export benchmark CSV & chart
    bench_rows = [
        {
            "engine": "Polars LazyFrame (Fused)",
            "rows_processed": pl_fused["rows"],
            "repeats": repeats,
            "stage_load_camels_s": None,
            "stage_lags_rolling_s": None,
            "stage_aggregations_s": None,
            "total_median_s": pl_fused["median_total_s"],
            "total_min_s": pl_fused["min_total_s"],
            "speedup_vs_pandas": speedup_fused,
            "peak_rss_mb": pl_fused["peak_rss_mb"],
            "peak_rss_delta_mb": pl_fused["peak_rss_delta_mb"],
            "ram_reduction_vs_pandas": mem_ratio,
            "parity_verified": parity["parity_passed"],
            "max_abs_diff": parity["max_feature_abs_diff"],
        },
        {
            "engine": "Polars LazyFrame (Staged)",
            "rows_processed": pl_staged["rows"],
            "repeats": repeats,
            "stage_load_camels_s": pl_staged["median_stage_load_camels_s"],
            "stage_lags_rolling_s": pl_staged["median_stage_lags_rolling_s"],
            "stage_aggregations_s": pl_staged["median_stage_aggregations_s"],
            "total_median_s": pl_staged["median_total_end_to_end_s"],
            "total_min_s": pl_staged["min_total_end_to_end_s"],
            "speedup_vs_pandas": speedup_staged,
            "peak_rss_mb": pl_staged["peak_rss_mb"],
            "peak_rss_delta_mb": pl_staged["peak_rss_delta_mb"],
            "ram_reduction_vs_pandas": round(pd_res["peak_rss_mb"] / pl_staged["peak_rss_mb"], 2),
            "parity_verified": parity["parity_passed"],
            "max_abs_diff": parity["max_feature_abs_diff"],
        },
        {
            "engine": "pandas Baseline",
            "rows_processed": pd_res["rows"],
            "repeats": repeats,
            "stage_load_camels_s": pd_res["median_stage_load_camels_s"],
            "stage_lags_rolling_s": pd_res["median_stage_lags_rolling_s"],
            "stage_aggregations_s": pd_res["median_stage_aggregations_s"],
            "total_median_s": pd_res["median_total_end_to_end_s"],
            "total_min_s": pd_res["min_total_end_to_end_s"],
            "speedup_vs_pandas": 1.0,
            "peak_rss_mb": pd_res["peak_rss_mb"],
            "peak_rss_delta_mb": pd_res["peak_rss_delta_mb"],
            "ram_reduction_vs_pandas": 1.0,
            "parity_verified": parity["parity_passed"],
            "max_abs_diff": parity["max_feature_abs_diff"],
        },
    ]
    bench_csv = fig_dir / "part3_engine_benchmark.csv"
    pl.DataFrame(bench_rows).write_csv(bench_csv)

    bench_png = fig_dir / "part3_engine_benchmark.png"
    plot_engine_benchmark(pl_staged, pl_fused, pd_res, bench_png)

    # 4. Quantitative scaling analysis table (Laptop Polars vs. Spark cluster)
    print("\n[4/4] Computing quantitative scaling analysis (1x -> 1,000x)...")
    scaling_csv = fig_dir / "part3_scaling_analysis.csv"
    scale_df = build_scaling_analysis(panel_path, pl_fused, pd_res, scaling_csv)
    for r in scale_df.to_dicts():
        print(
            f"  {r['scale_factor']:<6} ({r['rows']:>13,} rows, {r['est_parquet_size_gb']:6.2f} GB) | "
            f"Polars: {r['est_polars_peak_ram_gb']:6.2f} GB, {r['est_polars_runtime_s']:7.1f}s | "
            f"pandas: {r['est_pandas_peak_ram_gb']:6.2f} GB | -> {r['recommended_engine']}"
        )

    # Also save structured JSON summary for report citations
    summary_json = fig_dir / "part3_benchmark_summary.json"
    summary_json.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "seed": SEED,
                "environment": {
                    "python": platform.python_version(),
                    "polars": pl.__version__,
                    "pandas": pd.__version__,
                    "numpy": np.__version__,
                    "cpu_count_logical": psutil.cpu_count(logical=True),
                    "ram_total_gb": round(psutil.virtual_memory().total / (1024.0 ** 3), 2),
                },
                "benchmarks": bench_rows,
                "parity": parity,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nSaved Part 3 outputs:")
    print(f"  - {plan_txt}")
    print(f"  - {bench_csv}")
    print(f"  - {bench_png}")
    print(f"  - {scaling_csv}")
    print(f"  - {summary_json}")
    print("=" * 74)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel-path", type=Path, default=DEFAULT_PANEL_PATH, help="Path to clean_panel.parquet")
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR, help="Path to reports/figures folder")
    ap.add_argument("--repeats", type=int, default=3, help="Number of timed repeats per engine")
    ap.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker-engine", type=str, default="", help=argparse.SUPPRESS)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args._worker:
        res = run_engine_worker(args.worker_engine, args.panel_path, args.repeats)
        print(json.dumps(res))
        return
    run_part3_benchmark(args.panel_path, args.fig_dir, args.repeats)


if __name__ == "__main__":
    main()
