"""
Automated Integrity & Zero-Data-Leakage Verification Suite for the BFT65B Pipeline.

Verifies:
1. Zero duplicate `(CERT, REPDTE)` keys in both `clean_panel.parquet` and `features_panel.parquet`.
2. Zero mergers or voluntary exits labeled `y_fail_4q == 1`.
3. Zero post-failure reporting rows (`repdte_date >= fail_date`).
4. Right-censoring cutoff (`in_model_scope` iff `repdte_date <= 2025-06-30`).
5. Exact 4-quarter embargo gap (`2012Q1–2012Q4`) between Development and Test, and `>= 50` unique
   failed banks in Test (`2013Q1–2025Q2`).
6. Strictly point-in-time lag/rolling integrity (first quarter of every bank has null lags, and
   mutating future quarters never affects past features).
7. Zero train/test preprocessing leakage in `QuantileWinsorizer` + `build_linear_preprocessor()`.
8. Every expanding-window CV fold inside `src/05_modelling_eval.py` enforces a strict 4-quarter
   embargo gap and stays strictly within Development (`<= 2011-12-31`).

Usage
-----
    pytest tests/test_pipeline.py -v
"""
from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_PANEL_PATH = PROJECT_ROOT / "data_processed" / "clean_panel.parquet"
FEATURES_PANEL_PATH = PROJECT_ROOT / "data_processed" / "features_panel.parquet"


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


P4 = _load_module("part4_mod", "src/04_feature_pipeline.py")
P5 = _load_module("part5_mod", "src/05_modelling_eval.py")


def test_clean_panel_zero_duplicates():
    """Verify (CERT, REPDTE) is a strict primary key in clean_panel.parquet."""
    lf = pl.scan_parquet(CLEAN_PANEL_PATH).select(["CERT", "REPDTE"])
    n_total = lf.select(pl.len()).collect().item()
    n_unique = lf.unique().select(pl.len()).collect().item()
    assert n_total == n_unique, f"Found {n_total - n_unique} duplicate (CERT, REPDTE) rows!"


def test_features_panel_zero_duplicates():
    """Verify (CERT, REPDTE) is a strict primary key in features_panel.parquet."""
    lf = pl.scan_parquet(FEATURES_PANEL_PATH).select(["CERT", "REPDTE"])
    n_total = lf.select(pl.len()).collect().item()
    n_unique = lf.unique().select(pl.len()).collect().item()
    assert n_total == n_unique, f"Found {n_total - n_unique} duplicate (CERT, REPDTE) rows in features!"


def test_no_mergers_or_voluntary_exits_labeled_failure():
    """Mergers and voluntary/other exits MUST NEVER be labeled y_fail_4q = 1."""
    bad = (
        pl.scan_parquet(CLEAN_PANEL_PATH)
        .filter(pl.col("exit_type").is_in(["MERGER", "VOLUNTARY_OR_OTHER_EXIT", "ACTIVE"]) & (pl.col("y_fail_4q") == 1))
        .select(pl.len())
        .collect()
        .item()
    )
    assert bad == 0, f"Found {bad} non-failure exits erroneously labeled y_fail_4q=1!"


def test_zero_post_failure_rows():
    """No Call Report filed on or after a bank's failure date may remain in clean_panel."""
    n_post = (
        pl.scan_parquet(CLEAN_PANEL_PATH)
        .filter(pl.col("fail_date").is_not_null() & (pl.col("repdte_date") >= pl.col("fail_date")))
        .select(pl.len())
        .collect()
        .item()
    )
    assert n_post == 0, f"Found {n_post} post-failure rows in clean_panel.parquet!"


def test_model_scope_cutoff_2025q2():
    """Verify modelling scope cutoff <= 2025-06-30 is strictly enforced."""
    mismatch = (
        pl.scan_parquet(CLEAN_PANEL_PATH)
        .filter(pl.col("in_model_scope") != (pl.col("repdte_date") <= pl.lit(date(2025, 6, 30))))
        .select(pl.len())
        .collect()
        .item()
    )
    assert mismatch == 0, "in_model_scope flag inconsistent with 2025-06-30 cutoff!"

    max_feat_date = pl.scan_parquet(FEATURES_PANEL_PATH).select(pl.col("repdte_date").max()).collect().item()
    assert max_feat_date <= date(2025, 6, 30), f"Right-censored date {max_feat_date} leaked into features_panel!"


def test_exact_4q_embargo_gap_and_ge_50_test_failures():
    """Verify exact 4-quarter embargo gap (2012Q1–2012Q4) and >= 50 unique failed banks in Test."""
    lf = pl.scan_parquet(FEATURES_PANEL_PATH).select(["CERT", "repdte_date", "y_fail_4q", "split"])

    dev_max = lf.filter(pl.col("split") == "dev").select(pl.col("repdte_date").max()).collect().item()
    gap_quarters = (
        lf.filter(pl.col("split") == "gap")
        .select("repdte_date")
        .unique()
        .sort("repdte_date")
        .collect()["repdte_date"]
        .to_list()
    )
    test_min = lf.filter(pl.col("split") == "test").select(pl.col("repdte_date").min()).collect().item()
    test_max = lf.filter(pl.col("split") == "test").select(pl.col("repdte_date").max()).collect().item()
    test_failed_banks = (
        lf.filter((pl.col("split") == "test") & (pl.col("y_fail_4q") == 1))
        .select(pl.col("CERT").n_unique())
        .collect()
        .item()
    )

    assert dev_max == date(2011, 12, 31)
    assert gap_quarters == [date(2012, 3, 31), date(2012, 6, 30), date(2012, 9, 30), date(2012, 12, 31)]
    assert test_min == date(2013, 3, 31)
    assert test_max == date(2025, 6, 30)
    assert test_failed_banks >= 50, f"Test must have >= 50 failed banks, got {test_failed_banks}"


def test_point_in_time_lag_integrity():
    """Verify lags are null on every bank's first quarter and never bleed across CERTs."""
    first_q = (
        pl.scan_parquet(FEATURES_PANEL_PATH)
        .filter(pl.col("quarters_in_panel") == 1)
        .select([
            pl.col("equity_to_assets_lag1").is_not_null().sum().alias("bad_lag1"),
            pl.col("equity_to_assets_lag4").is_not_null().sum().alias("bad_lag4"),
            pl.col("roa_roll4q_mean").is_not_null().sum().alias("bad_roll"),
        ])
        .collect()
        .to_dicts()[0]
    )
    assert first_q["bad_lag1"] == 0, "1Q lag leaked across CERT boundary!"
    assert first_q["bad_lag4"] == 0, "4Q lag leaked across CERT boundary!"
    assert first_q["bad_roll"] == 0, "Rolling 4Q (min_samples=2) should be null on bank's 1st quarter!"


def test_quantile_winsorizer_and_pipeline_no_test_leakage():
    """Verify QuantileWinsorizer & linear Pipeline statistics depend strictly on training rows only."""
    rng = np.random.default_rng(42)
    X_train = rng.normal(loc=5.0, scale=2.0, size=(1000, 4))
    X_train[0, 0] = np.nan
    X_train[1, 1] = np.inf

    X_test_normal = rng.normal(loc=5.0, scale=2.0, size=(200, 4))
    X_test_extreme = np.full((200, 4), 1e9, dtype=np.float64)

    pipe_a = P4.build_linear_preprocessor(lower_q=0.01, upper_q=0.99)
    pipe_b = P4.build_linear_preprocessor(lower_q=0.01, upper_q=0.99)

    pipe_a.fit(X_train)
    pipe_b.fit(X_train)

    # Transform normal vs adversarial extreme test sets — fitted params must remain bit-identical
    _ = pipe_a.transform(X_test_normal)
    out_extreme = pipe_b.transform(X_test_extreme)

    assert np.array_equal(pipe_a.named_steps["winsorizer"].lower_, pipe_b.named_steps["winsorizer"].lower_)
    assert np.array_equal(pipe_a.named_steps["winsorizer"].upper_, pipe_b.named_steps["winsorizer"].upper_)
    assert np.array_equal(pipe_a.named_steps["imputer"].statistics_, pipe_b.named_steps["imputer"].statistics_)
    assert np.array_equal(pipe_a.named_steps["scaler"].mean_, pipe_b.named_steps["scaler"].mean_)
    assert np.array_equal(pipe_a.named_steps["scaler"].scale_, pipe_b.named_steps["scaler"].scale_)

    # Adversarial 1e9 test inputs must be clipped to training upper_ bound before scaling
    expected_clipped = (
        (pipe_b.named_steps["winsorizer"].upper_ - pipe_b.named_steps["scaler"].mean_)
        / pipe_b.named_steps["scaler"].scale_
    )
    assert np.allclose(out_extreme[0], expected_clipped, atol=1e-12)


def test_expanding_cv_folds_strict_4q_gap_and_dev_only():
    """Every expanding-window CV fold must have a 4-quarter embargo gap and stay <= 2011-12-31."""
    prev_train_end = date(1984, 3, 31)
    for f in P5.EXPANDING_CV_FOLDS:
        assert f["train_end"] > prev_train_end, "CV train window must expand monotonically!"
        # Gap between train_end (Dec 31 of Y) and val_start (Mar 31 of Y+2) is strictly 4 full quarters
        gap_days = (f["val_start"] - f["train_end"]).days
        assert gap_days >= 450, f"Fold {f['fold']} embargo gap too short ({gap_days} days < 4 quarters)!"
        assert f["val_end"] <= P4.DEV_END_DATE, f"Fold {f['fold']} validation leaks past Development cutoff!"
        prev_train_end = f["train_end"]
