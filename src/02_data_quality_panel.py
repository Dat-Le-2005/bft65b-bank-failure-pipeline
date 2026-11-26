"""
Part 2 (Data Quality & Point-in-Time Panel): Automated Audit & Clean Panel Builder.

1. Performs an automated, vectorized data-quality audit on raw FDIC Financials, Failures,
   and Institutions using Polars Lazy API:
   - Column-level missingness overall and across four decades:
     1984-1993, 1994-2003, 2004-2013, 2014-2026
     highlighting 40-year Call Report schema/reporting regime shifts (e.g., RBC1AAJ,
     RBCRWAJ, NIMY, P3ASSET, BRO).
   - Duplicate (CERT, REPDTE) checks, negative/zero ASSET and EQ checks, accounting
     consistency checks, and extreme ratio outlier diagnostics (ROA, ROE, NIMY).
     NOTE (Zero Data Leakage Gate): Outliers and missing values are ONLY audited here;
     no global clipping, winsorization, or imputation is ever applied before temporal split.
2. Builds a leak-free, point-in-time bank-quarter panel (`data_processed/clean_panel.parquet`):
   - Explicitly classifies bank exits using `failures.parquet` (FAILDATE, COST, QBFASSET,
     RESTYPE) and `institutions.parquet` (ACTIVE, CHANGEC1, ENDEFYMD), separating true
     FDIC failures/assistance from mergers and voluntary/other exits (mergers are NOT failures).
   - Defines `y_fail_4q = 1` iff bank CERT fails strictly in `(REPDTE, REPDTE + 4 quarters]`,
     else `0`.
   - Drops post-failure reporting rows (`REPDTE >= FAILDATE`) and flags `in_model_scope = True`
     for `REPDTE <= 2025-06-30` (2025Q2) to prevent right-censored labels from entering modelling.
3. Exports audit tables, quality summary JSON, missingness heatmap, and failure-by-year
   distribution table & chart (supporting Development/Test split selection with >= 50 test failures).

Usage
-----
    python src/02_data_quality_panel.py
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import polars as pl
import seaborn as sns

sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Reproducibility & domain constants
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data_raw" / "fdic"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data_processed"
DEFAULT_FIG_DIR = PROJECT_ROOT / "reports" / "figures"

MODEL_CUTOFF_DATE = date(2025, 6, 30)  # 2025Q2 (later quarters have right-censored 4Q labels)
PANEL_START_DATE = date(1984, 1, 1)

FIN_FIELDS: list[str] = [
    "CERT", "REPDTE", "STNAME",
    "ASSET", "DEP", "DEPDOM", "EQ", "BRO", "CHBAL", "SC",
    "LNLSGR", "LNLSNET", "LNRE", "LNCI", "LNCON", "LNATRES",
    "NCLNLS", "P3ASSET", "P9ASSET", "NAASSET", "NTLNLS", "ORE",
    "NETINC", "INTINC", "EINTEXP", "NONII", "NONIX", "ELNATR",
    "ROA", "ROE", "NIMY",
    "RBC1AAJ", "RBCRWAJ",
]
NUMERIC_FIN_FIELDS: list[str] = FIN_FIELDS[3:]

CANONICAL_FIN_SCHEMA: dict[str, pl.DataType] = {
    "CERT": pl.Int64,
    "REPDTE": pl.String,
    "STNAME": pl.String,
    **{col: pl.Float64 for col in NUMERIC_FIN_FIELDS},
}

DECADES: list[tuple[str, int, int]] = [
    ("1984-1993", 1984, 1993),
    ("1994-2003", 1994, 2003),
    ("2004-2013", 2004, 2013),
    ("2014-2026", 2014, 2026),
]

# FDIC RIS CHANGEC1 codes corresponding to mergers / consolidations / absorptions (NOT failures)
MERGER_CHANGEC1_CODES: set[int] = {221, 222, 223, 224, 225, 226}

FDIC_CHANGEC1_DESCRIPTIONS: dict[int, str] = {
    211: "Failure / FDIC-assisted closing",
    215: "Insured institution closed with assistance",
    216: "Payout / insured deposit transfer",
    217: "Voluntary liquidation / dissolution",
    221: "Merger / absorption (with FDIC assistance or affiliate)",
    222: "Merger into another institution",
    223: "Merger without government assistance",
    224: "Charter consolidation / reorganization",
    225: "Merger / purchase and assumption",
    235: "Termination of FDIC insurance",
    240: "Charter conversion / inactive",
    510: "Relocation / structural change",
    820: "Charter / class change",
}

SCHEMA_SHIFT_NOTES: dict[str, str] = {
    "RBC1AAJ": "Basel I Tier 1 leverage ratio introduced in Call Reports ~1990s; largely absent in 1984-1993.",
    "RBCRWAJ": "Basel I/III total risk-based capital ratio introduced ~1990s; absent in early 1980s and affected by CBLR opt-in from 2020.",
    "NIMY": "Net Interest Margin (annualized %); reporting coverage shifts across early vs modern Call Report schedules.",
    "P3ASSET": "Assets past due 30-89 days; not uniformly reported in early 1984-1989 Call Reports.",
    "BRO": "Brokered deposits; sparse in early decades before expanded liquidity reporting.",
    "NAASSET": "Nonaccrual assets; reporting standardization increased after late-1980s S&L reforms.",
    "P9ASSET": "Assets past due 90+ days; schedule coverage improved after 1980s.",
    "NCLNLS": "Noncurrent loans & leases; reporting granularity expanded over 1984-1993.",
    "DEPDOM": "Domestic deposits; structural alignment with DEP for domestic-only banks.",
}


# ---------------------------------------------------------------------------
# Helpers: Schema-harmonized LazyFrame scanner
# ---------------------------------------------------------------------------
def scan_raw_financials(fin_dir: Path) -> pl.LazyFrame:
    """Scan per-quarter raw FDIC Parquet files using Polars LazyFrame with harmonized dtypes."""
    files = sorted(fin_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files found in {fin_dir}")
    return (
        pl.scan_parquet(
            files,
            schema=CANONICAL_FIN_SCHEMA,
            missing_columns="insert",
            extra_columns="ignore",
            hive_partitioning=False,
            cast_options=pl.ScanCastOptions(
                integer_cast=["upcast", "allow-float"],
                float_cast="upcast",
            ),
        )
        .with_columns(
            pl.col("REPDTE").str.to_date("%Y%m%d", strict=True).alias("repdte_date"),
        )
        .with_columns(
            pl.col("repdte_date").dt.year().cast(pl.Int32).alias("year"),
            pl.col("repdte_date").dt.quarter().cast(pl.Int8).alias("quarter"),
        )
    )


# ---------------------------------------------------------------------------
# Step 1: Missingness audit overall & by decade
# ---------------------------------------------------------------------------
def audit_missingness_by_decade(lf: pl.LazyFrame) -> pl.DataFrame:
    """Compute missingness (%) per column overall and across the four decades."""
    decade_expr = (
        pl.when(pl.col("year").is_between(1984, 1993)).then(pl.lit("1984-1993"))
        .when(pl.col("year").is_between(1994, 2003)).then(pl.lit("1994-2003"))
        .when(pl.col("year").is_between(2004, 2013)).then(pl.lit("2004-2013"))
        .otherwise(pl.lit("2014-2026"))
        .alias("decade")
    )

    # Overall missingness in one vectorized pass
    overall_row = lf.select(
        [(pl.col(c).is_null().mean() * 100.0).alias(c) for c in FIN_FIELDS]
    ).collect().to_dicts()[0]

    # Decade missingness in one group_by pass
    by_decade_df = (
        lf.with_columns(decade_expr)
        .group_by("decade")
        .agg(
            [pl.len().alias("_n_rows")]
            + [(pl.col(c).is_null().mean() * 100.0).alias(c) for c in FIN_FIELDS]
        )
        .collect()
    )
    decade_map = {row["decade"]: row for row in by_decade_df.to_dicts()}

    # First quarter where each column has >= 5% non-null coverage (detects schema introductions)
    non_key_cov_cols = [c for c in FIN_FIELDS if c != "REPDTE"]
    q_cov = (
        lf.group_by("REPDTE")
        .agg([(pl.col(c).is_not_null().mean() >= 0.05).alias(c) for c in non_key_cov_cols])
        .sort("REPDTE")
        .collect()
    )
    first_populated: dict[str, str | None] = {
        "REPDTE": str(q_cov["REPDTE"][0]) if q_cov.height > 0 else None
    }
    for c in non_key_cov_cols:
        hit = q_cov.filter(pl.col(c))
        first_populated[c] = str(hit["REPDTE"][0]) if hit.height > 0 else None

    records: list[dict[str, Any]] = []
    decade_labels = [d[0] for d in DECADES]
    for col in FIN_FIELDS:
        d_vals = {dl: round(float(decade_map.get(dl, {}).get(col, np.nan)), 3) for dl in decade_labels}
        valid_vals = [v for v in d_vals.values() if not np.isnan(v)]
        swing = round(max(valid_vals) - min(valid_vals), 3) if valid_vals else 0.0
        records.append({
            "column": col,
            "overall_missing_pct": round(float(overall_row[col]), 3),
            **d_vals,
            "max_decade_swing_pp": swing,
            "first_populated_repdte_ge5pct": first_populated[col] or "NEVER",
            "schema_change_note": SCHEMA_SHIFT_NOTES.get(col, ""),
        })

    return pl.DataFrame(records).sort("overall_missing_pct", descending=True)


# ---------------------------------------------------------------------------
# Step 2: Financial anomalies & extreme ratio diagnostics (read-only audit)
# ---------------------------------------------------------------------------
def audit_financial_anomalies(lf: pl.LazyFrame) -> dict[str, Any]:
    """Audit duplicates, invalid balance-sheet values, and extreme ratio outliers (no mutation)."""
    agg = lf.select([
        pl.len().alias("total_rows"),
        pl.col("CERT").n_unique().alias("distinct_certs"),
        pl.col("CERT").is_null().sum().alias("null_cert"),
        pl.col("REPDTE").is_null().sum().alias("null_repdte"),
        # Balance sheet sign anomalies
        (pl.col("ASSET") < 0).sum().alias("asset_negative"),
        (pl.col("ASSET") == 0).sum().alias("asset_zero"),
        (pl.col("ASSET") <= 0).sum().alias("asset_le_zero"),
        (pl.col("EQ") < 0).sum().alias("eq_negative"),
        (pl.col("EQ") == 0).sum().alias("eq_zero"),
        (pl.col("EQ") <= 0).sum().alias("eq_le_zero"),
        (pl.col("EQ") > pl.col("ASSET")).sum().alias("eq_gt_asset"),
        (pl.col("DEP") < 0).sum().alias("dep_negative"),
        (pl.col("LNLSGR") < 0).sum().alias("lnlsgr_negative"),
        (pl.col("CHBAL") < 0).sum().alias("chbal_negative"),
        # Ratio outlier counts (audit only — never clipped globally!)
        (pl.col("ROA").abs() > 20.0).sum().alias("roa_abs_gt_20"),
        (pl.col("ROA").abs() > 50.0).sum().alias("roa_abs_gt_50"),
        (pl.col("ROE").abs() > 100.0).sum().alias("roe_abs_gt_100"),
        (pl.col("ROE").abs() > 500.0).sum().alias("roe_abs_gt_500"),
        (pl.col("NIMY").abs() > 25.0).sum().alias("nimy_abs_gt_25"),
        (pl.col("RBC1AAJ") < 0).sum().alias("rbc1aaj_negative"),
        (pl.col("RBCRWAJ") < 0).sum().alias("rbcrwaj_negative"),
    ]).collect().to_dicts()[0]

    # Duplicate (CERT, REPDTE) check
    n_unique_pairs = lf.select(["CERT", "REPDTE"]).unique().select(pl.len()).collect().item()
    dup_count = int(agg["total_rows"]) - int(n_unique_pairs)

    # Quantile diagnostics for key ratios (observational summary only)
    ratio_stats: dict[str, dict[str, float | None]] = {}
    for col in ("ROA", "ROE", "NIMY", "RBC1AAJ", "RBCRWAJ", "ASSET", "EQ"):
        qdf = lf.select([
            pl.col(col).min().alias("min"),
            pl.col(col).quantile(0.01).alias("p01"),
            pl.col(col).quantile(0.05).alias("p05"),
            pl.col(col).median().alias("p50"),
            pl.col(col).quantile(0.95).alias("p95"),
            pl.col(col).quantile(0.99).alias("p99"),
            pl.col(col).max().alias("max"),
        ]).collect().to_dicts()[0]
        ratio_stats[col] = {
            k: (round(float(v), 4) if v is not None else None) for k, v in qdf.items()
        }

    return {
        "total_raw_rows": int(agg["total_rows"]),
        "distinct_certs": int(agg["distinct_certs"]),
        "duplicate_cert_repdte": dup_count,
        "null_cert": int(agg["null_cert"]),
        "null_repdte": int(agg["null_repdte"]),
        "balance_sheet_anomalies": {
            "asset_negative": int(agg["asset_negative"]),
            "asset_zero": int(agg["asset_zero"]),
            "asset_le_zero": int(agg["asset_le_zero"]),
            "eq_negative": int(agg["eq_negative"]),
            "eq_zero": int(agg["eq_zero"]),
            "eq_le_zero": int(agg["eq_le_zero"]),
            "eq_negative_note": "Negative equity is economically valid for insolvent/failing banks and MUST NOT be dropped.",
            "eq_gt_asset": int(agg["eq_gt_asset"]),
            "dep_negative": int(agg["dep_negative"]),
            "lnlsgr_negative": int(agg["lnlsgr_negative"]),
            "chbal_negative": int(agg["chbal_negative"]),
        },
        "extreme_ratio_outliers": {
            "roa_abs_gt_20_pct": int(agg["roa_abs_gt_20"]),
            "roa_abs_gt_50_pct": int(agg["roa_abs_gt_50"]),
            "roe_abs_gt_100_pct": int(agg["roe_abs_gt_100"]),
            "roe_abs_gt_500_pct": int(agg["roe_abs_gt_500"]),
            "nimy_abs_gt_25_pct": int(agg["nimy_abs_gt_25"]),
            "rbc1aaj_negative": int(agg["rbc1aaj_negative"]),
            "rbcrwaj_negative": int(agg["rbcrwaj_negative"]),
            "leakage_policy": "Audit-only diagnostics; winsorization/clipping thresholds must be fit on Development data only in Part 4.",
        },
        "raw_quantiles_audit_only": ratio_stats,
    }


# ---------------------------------------------------------------------------
# Step 3: Failures & Institutions audit + Exit Classification
# ---------------------------------------------------------------------------
def prepare_failures_and_institutions(
    raw_dir: Path,
    fin_certs: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Audit Failures & Institutions and construct 1-row-per-CERT exit metadata.

    Returns
    -------
    raw_fails_clean : full parsed failures table (for yearly failure statistics)
    fail_per_cert   : 1-row-per-CERT failure table (earliest FDIC event >= 1984-01-01)
    inst_clean      : 1-row-per-CERT institutions table with explicit exit classification
    audit_dict      : structured audit metadata
    """
    # --- Failures ---
    raw_fails = pl.read_parquet(raw_dir / "failures.parquet").with_columns(
        pl.col("FAILDATE").str.to_date("%m/%d/%Y", strict=False).alias("fail_date"),
        pl.col("CERT").cast(pl.Int64).alias("CERT"),
        pl.col("FAILYR").cast(pl.Int32, strict=False).alias("fail_year"),
    )
    unparsed_faildates = int(raw_fails["fail_date"].null_count())
    null_cert_all = int(raw_fails["CERT"].null_count())

    fails_84 = raw_fails.filter(
        pl.col("fail_date").is_not_null() & (pl.col("fail_date") >= PANEL_START_DATE)
    )
    fails_84_valid_cert = fails_84.filter(pl.col("CERT").is_not_null())
    dup_cert_rows_84 = int(fails_84_valid_cert.filter(pl.col("CERT").is_duplicated()).height)
    dup_unique_certs_84 = int(fails_84_valid_cert.filter(pl.col("CERT").is_duplicated())["CERT"].n_unique())

    # Check if any pre-1984 failed CERT appears in 1984+ Financials
    pre_84_certs = raw_fails.filter(
        pl.col("CERT").is_not_null() & (pl.col("fail_date") < PANEL_START_DATE)
    ).select("CERT").unique()
    pre_84_overlap = int(fin_certs.join(pre_84_certs, on="CERT", how="inner").height)

    # Deduplicate to 1 row per CERT (earliest FDIC resolution event >= 1984-01-01;
    # if two events share the exact same date, prioritize FAILURE over ASSISTANCE).
    fail_per_cert = (
        fails_84_valid_cert
        .with_columns(
            pl.when(pl.col("RESTYPE") == "FAILURE").then(0).otherwise(1).alias("_restype_rank")
        )
        .sort(["CERT", "fail_date", "_restype_rank"])
        .group_by("CERT")
        .agg([
            pl.col("fail_date").first().alias("fail_date"),
            pl.col("fail_date").last().alias("last_fail_date"),
            pl.col("fail_year").first().alias("fail_year"),
            pl.col("RESTYPE").first().alias("fail_restype"),
            pl.col("COST").first().alias("fail_cost"),
            pl.col("QBFASSET").first().alias("fail_qbfasset"),
            pl.col("QBFDEP").first().alias("fail_qbfdep"),
            pl.len().cast(pl.Int8).alias("fdic_event_count"),
        ])
    )

    # --- Institutions ---
    raw_inst = pl.read_parquet(raw_dir / "institutions.parquet")
    endefymd_sentinel_9999 = int(raw_inst.filter(pl.col("ENDEFYMD") == "12/31/9999").height)

    inst_clean = (
        raw_inst
        .with_columns(
            pl.col("CERT").cast(pl.Int64).alias("CERT"),
            pl.col("ACTIVE").cast(pl.Int8).alias("ACTIVE"),
            pl.col("CHANGEC1").cast(pl.Int64).alias("CHANGEC1"),
            pl.col("ESTYMD").str.to_date("%m/%d/%Y", strict=False).alias("est_date"),
            pl.col("INSDATE").str.to_date("%m/%d/%Y", strict=False).alias("ins_date"),
            pl.when(pl.col("ENDEFYMD") == "12/31/9999")
            .then(None)
            .otherwise(pl.col("ENDEFYMD").str.to_date("%m/%d/%Y", strict=False))
            .alias("end_date"),
        )
        .select([
            "CERT",
            pl.col("NAME").alias("inst_name"),
            pl.col("STNAME").alias("inst_stname"),
            "BKCLASS",
            "ACTIVE",
            "CHANGEC1",
            "est_date",
            "ins_date",
            "end_date",
        ])
        .unique(subset=["CERT"], keep="first")
    )

    # Audit join coverage of Financials CERTs against Institutions
    n_fin_certs = int(fin_certs.height)
    n_matched_inst = int(fin_certs.join(inst_clean.select("CERT"), on="CERT", how="inner").height)
    n_matched_fail = int(fin_certs.join(fail_per_cert.select("CERT"), on="CERT", how="inner").height)

    # Top CHANGEC1 breakdown in Institutions
    changec1_top = [
        {
            "changec1": (int(r["CHANGEC1"]) if r["CHANGEC1"] is not None else None),
            "description": FDIC_CHANGEC1_DESCRIPTIONS.get(int(r["CHANGEC1"]), "Other/Unspecified")
            if r["CHANGEC1"] is not None else "Null (typically active)",
            "count": int(r["len"]),
        }
        for r in inst_clean.group_by("CHANGEC1").len().sort("len", descending=True).head(15).to_dicts()
    ]

    audit_dict: dict[str, Any] = {
        "failures": {
            "total_rows": int(raw_fails.height),
            "unparsed_faildates": unparsed_faildates,
            "null_cert_rows_all": null_cert_all,
            "rows_since_1984": int(fails_84.height),
            "null_cert_rows_since_1984": int(fails_84["CERT"].null_count()),
            "distinct_certs_since_1984": int(fail_per_cert.height),
            "duplicate_cert_rows_since_1984": dup_cert_rows_84,
            "certs_with_multiple_events_since_1984": dup_unique_certs_84,
            "dedup_policy": "Keep earliest FDIC failure/assistance event >= 1984-01-01 per CERT (breaking same-date ties toward FAILURE); drop subsequent post-event reporting rows.",
            "pre_1984_failed_certs_in_financials": pre_84_overlap,
            "cost_missing_pct_since_1984": round(float(fails_84["COST"].is_null().mean() * 100.0), 2),
            "qbfasset_missing_pct_since_1984": round(float(fails_84["QBFASSET"].is_null().mean() * 100.0), 2),
            "failed_certs_present_in_financials": n_matched_fail,
        },
        "institutions": {
            "total_rows": int(raw_inst.height),
            "distinct_certs": int(inst_clean.height),
            "endefymd_sentinel_9999_count": endefymd_sentinel_9999,
            "financials_certs_matched_in_institutions": n_matched_inst,
            "financials_certs_match_rate_pct": round(100.0 * n_matched_inst / max(1, n_fin_certs), 3),
            "top_changec1_codes": changec1_top,
        },
    }

    return raw_fails, fail_per_cert, inst_clean, audit_dict


# ---------------------------------------------------------------------------
# Step 4: Build clean, point-in-time bank-quarter panel
# ---------------------------------------------------------------------------
def build_clean_panel(
    fin_lf: pl.LazyFrame,
    fail_per_cert: pl.DataFrame,
    inst_clean: pl.DataFrame,
    out_path: Path,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Join Financials, Institutions, and Failures; classify exits; build y_fail_4q; save Parquet."""
    merger_codes_list = sorted(MERGER_CHANGEC1_CODES)

    exit_type_expr = (
        pl.when(pl.col("fail_date").is_not_null())
        .then(pl.lit("FAILURE"))
        .when(pl.col("ACTIVE") == 1)
        .then(pl.lit("ACTIVE"))
        .when((pl.col("ACTIVE") == 0) & pl.col("CHANGEC1").is_in(merger_codes_list))
        .then(pl.lit("MERGER"))
        .when(pl.col("ACTIVE") == 0)
        .then(pl.lit("VOLUNTARY_OR_OTHER_EXIT"))
        .otherwise(pl.lit("UNMATCHED_IN_INSTITUTIONS"))
        .alias("exit_type")
    )

    # Full Lazy join & point-in-time label construction
    joined_lf = (
        fin_lf
        .join(inst_clean.lazy(), on="CERT", how="left")
        .join(fail_per_cert.lazy(), on="CERT", how="left")
        .with_columns([
            exit_type_expr,
            pl.col("fail_date").is_not_null().alias("is_failed_bank"),
            # Point-in-time 4-quarter ahead failure label: strictly in (REPDTE, REPDTE + 4 quarters]
            # Mergers and voluntary/other exits ALWAYS have fail_date == null -> y_fail_4q = 0.
            pl.when(
                pl.col("fail_date").is_not_null()
                & (pl.col("fail_date") > pl.col("repdte_date"))
                & (pl.col("fail_date") <= pl.col("repdte_date").dt.offset_by("1y"))
            )
            .then(1)
            .otherwise(0)
            .cast(pl.Int8)
            .alias("y_fail_4q"),
            # Flag rows on or after failure date for removal
            (
                pl.col("fail_date").is_not_null()
                & (pl.col("repdte_date") > pl.col("fail_date"))
            ).alias("_is_strictly_post_fail"),
            (
                pl.col("fail_date").is_not_null()
                & (pl.col("repdte_date") == pl.col("fail_date"))
            ).alias("_is_on_fail_date"),
            # Modelling scope cutoff: REPDTE <= 2025-06-30 (2025Q2)
            (pl.col("repdte_date") <= pl.lit(MODEL_CUTOFF_DATE)).alias("in_model_scope"),
        ])
    )

    # Count rows dropped due to post-failure reporting before filtering
    drop_counts = joined_lf.select([
        pl.len().alias("pre_filter_rows"),
        pl.col("_is_strictly_post_fail").sum().alias("rows_strictly_after_faildate"),
        pl.col("_is_on_fail_date").sum().alias("rows_on_faildate"),
    ]).collect().to_dicts()[0]

    clean_lf = (
        joined_lf
        .filter(~(pl.col("_is_strictly_post_fail") | pl.col("_is_on_fail_date")))
        .drop(["_is_strictly_post_fail", "_is_on_fail_date"])
        .sort(["CERT", "repdte_date"])
    )

    print("\nPolars LazyFrame query plan for clean_panel construction:")
    explain_str = clean_lf.explain()
    print(explain_str)

    panel_df = clean_lf.collect()

    # Automated integrity assertions (Zero Leakage & Panel Key Gates)
    n_unique_keys = panel_df.unique(subset=["CERT", "REPDTE"]).height
    assert panel_df.height == n_unique_keys, "Duplicate (CERT, REPDTE) detected in clean_panel!"

    n_merger_pos = panel_df.filter((pl.col("exit_type") == "MERGER") & (pl.col("y_fail_4q") == 1)).height
    assert n_merger_pos == 0, f"Leakage/label bug: {n_merger_pos} merger rows labeled y_fail_4q=1!"

    n_vol_pos = panel_df.filter((pl.col("exit_type") == "VOLUNTARY_OR_OTHER_EXIT") & (pl.col("y_fail_4q") == 1)).height
    assert n_vol_pos == 0, f"Leakage/label bug: {n_vol_pos} voluntary-exit rows labeled y_fail_4q=1!"

    n_post_fail = panel_df.filter(
        pl.col("fail_date").is_not_null() & (pl.col("repdte_date") >= pl.col("fail_date"))
    ).height
    assert n_post_fail == 0, f"Post-failure rows remain in clean_panel: {n_post_fail}"

    # Write clean panel to data_processed/clean_panel.parquet
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel_df.write_parquet(out_path, compression="zstd", compression_level=3)
    out_size_mb = round(out_path.stat().st_size / (1024.0 * 1024.0), 2)

    # Summarize exit types at bank level & row level
    exit_bank_counts = {
        str(r["exit_type"]): int(r["n_banks"])
        for r in panel_df.group_by("exit_type").agg(pl.col("CERT").n_unique().alias("n_banks")).sort("n_banks", descending=True).to_dicts()
    }
    exit_row_counts = {
        str(r["exit_type"]): int(r["len"])
        for r in panel_df.group_by("exit_type").len().sort("len", descending=True).to_dicts()
    }

    in_scope_df = panel_df.filter(pl.col("in_model_scope"))
    post_cutoff_df = panel_df.filter(~pl.col("in_model_scope"))

    rel_out = out_path.relative_to(PROJECT_ROOT) if out_path.is_relative_to(PROJECT_ROOT) else out_path
    panel_summary: dict[str, Any] = {
        "output_path": str(rel_out).replace("\\", "/"),
        "disk_size_mb": out_size_mb,
        "pre_filter_rows": int(drop_counts["pre_filter_rows"]),
        "dropped_strictly_post_fail_rows": int(drop_counts["rows_strictly_after_faildate"]),
        "dropped_on_fail_date_rows": int(drop_counts["rows_on_faildate"]),
        "total_dropped_post_fail_rows": int(drop_counts["rows_strictly_after_faildate"] + drop_counts["rows_on_faildate"]),
        "clean_panel_total_rows": int(panel_df.height),
        "clean_panel_columns": int(panel_df.width),
        "distinct_certs": int(panel_df["CERT"].n_unique()),
        "date_range": {
            "min_repdte": str(panel_df["repdte_date"].min()),
            "max_repdte": str(panel_df["repdte_date"].max()),
        },
        "model_scope_cutoff": str(MODEL_CUTOFF_DATE),
        "in_model_scope_rows": int(in_scope_df.height),
        "in_model_scope_distinct_certs": int(in_scope_df["CERT"].n_unique()),
        "in_model_scope_y_fail_4q_positives": int(in_scope_df["y_fail_4q"].sum()),
        "in_model_scope_positive_rate_pct": round(float(in_scope_df["y_fail_4q"].mean() * 100.0), 4),
        "in_model_scope_unique_failed_banks": int(in_scope_df.filter(pl.col("y_fail_4q") == 1)["CERT"].n_unique()),
        "right_censored_rows_after_2025Q2": int(post_cutoff_df.height),
        "exit_classification_by_bank": exit_bank_counts,
        "exit_classification_by_bank_quarter": exit_row_counts,
        "integrity_checks_passed": {
            "zero_duplicate_cert_repdte": True,
            "zero_mergers_labeled_failure": True,
            "zero_voluntary_exits_labeled_failure": True,
            "zero_post_failure_rows": True,
        },
    }

    return panel_df, panel_summary


# ---------------------------------------------------------------------------
# Step 5: Failures by year & temporal split justification
# ---------------------------------------------------------------------------
def compute_failures_by_year(
    raw_fails: pl.DataFrame,
    panel_df: pl.DataFrame,
) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    """Build yearly failure distribution (1984-2026) and candidate temporal splits (>= 50 test failures)."""
    years_df = pl.DataFrame({"year": list(range(1984, 2027))}, schema={"year": pl.Int32})

    # Raw FDIC failures by failure year (unique CERTs per year, and total events)
    f84 = raw_fails.filter(
        pl.col("fail_date").is_not_null() & (pl.col("fail_date") >= PANEL_START_DATE)
    ).with_columns(pl.col("fail_date").dt.year().cast(pl.Int32).alias("year"))

    raw_by_yr = (
        f84.group_by("year")
        .agg([
            pl.len().alias("fdic_events_total"),
            pl.col("CERT").drop_nulls().n_unique().alias("fdic_unique_failed_certs"),
            (pl.col("RESTYPE") == "FAILURE").sum().alias("fdic_restype_failure"),
            (pl.col("RESTYPE") == "ASSISTANCE").sum().alias("fdic_restype_assistance"),
            (pl.col("COST").fill_null(0.0).sum() / 1_000.0).round(2).alias("total_cost_musd"),
            (pl.col("QBFASSET").fill_null(0.0).sum() / 1_000.0).round(2).alias("total_qbfasset_musd"),
        ])
    )

    # Panel reporting activity & y_fail_4q counts by reporting year
    panel_by_yr = (
        panel_df.group_by("year")
        .agg([
            pl.len().alias("panel_bank_quarters"),
            pl.col("CERT").n_unique().alias("active_reporting_banks"),
            pl.col("y_fail_4q").sum().cast(pl.Int64).alias("panel_y_fail_4q_rows"),
            (pl.col("y_fail_4q").mean() * 100.0).round(4).alias("panel_positive_rate_pct"),
        ])
    )

    # Failed banks observed in clean panel (in_model_scope) by their failure year
    in_scope_failed = (
        panel_df
        .filter(pl.col("in_model_scope") & (pl.col("y_fail_4q") == 1))
        .select(["CERT", pl.col("fail_date").dt.year().cast(pl.Int32).alias("year")])
        .unique()
        .group_by("year")
        .agg(pl.len().alias("model_scope_unique_failed_banks"))
    )

    yearly = (
        years_df
        .join(raw_by_yr, on="year", how="left")
        .join(panel_by_yr, on="year", how="left")
        .join(in_scope_failed, on="year", how="left")
        .with_columns([
            pl.col("fdic_events_total").fill_null(0),
            pl.col("fdic_unique_failed_certs").fill_null(0),
            pl.col("fdic_restype_failure").fill_null(0),
            pl.col("fdic_restype_assistance").fill_null(0),
            pl.col("total_cost_musd").fill_null(0.0),
            pl.col("total_qbfasset_musd").fill_null(0.0),
            pl.col("panel_bank_quarters").fill_null(0),
            pl.col("active_reporting_banks").fill_null(0),
            pl.col("panel_y_fail_4q_rows").fill_null(0),
            pl.col("panel_positive_rate_pct").fill_null(0.0),
            pl.col("model_scope_unique_failed_banks").fill_null(0),
        ])
        .sort("year")
    )

    # Reverse cumulative sum of unique failed banks from `year` through 2026 (in model scope)
    rev_cum = (
        yearly["model_scope_unique_failed_banks"]
        .reverse()
        .cum_sum()
        .reverse()
        .alias("cum_model_failed_banks_from_year_onward")
    )
    yearly = yearly.with_columns(rev_cum)

    # Evaluate candidate Development / 4-quarter Gap / Test splits (Test ends 2025Q2)
    in_scope = panel_df.filter(pl.col("in_model_scope"))
    split_candidates: list[dict[str, Any]] = []
    for test_start_year in (2011, 2012, 2013, 2014, 2015, 2016):
        # Strictly >= 4 quarters gap between Dev end and Test start:
        # If Test starts on YYYY-03-31 (YYYYQ1), a 4-quarter embargo gap is (YYYY-1)Q1..(YYYY-1)Q4,
        # so Dev ends at (YYYY-2)-12-31! That guarantees NO Dev label (which looks 4Q ahead)
        # overlaps with any Test quarter!
        dev_end = date(test_start_year - 2, 12, 31)
        gap_start = date(test_start_year - 1, 3, 31)
        gap_end = date(test_start_year - 1, 12, 31)
        test_start = date(test_start_year, 3, 31)

        dev_sub = in_scope.filter(pl.col("repdte_date") <= dev_end)
        test_sub = in_scope.filter(pl.col("repdte_date") >= test_start)

        test_failed_banks = int(test_sub.filter(pl.col("y_fail_4q") == 1)["CERT"].n_unique())
        dev_failed_banks = int(dev_sub.filter(pl.col("y_fail_4q") == 1)["CERT"].n_unique())
        split_candidates.append({
            "dev_period": f"1984Q1–{dev_end.year}Q4",
            "gap_4q": f"{gap_start.year}Q1–{gap_end.year}Q4",
            "test_period": f"{test_start_year}Q1–2025Q2",
            "dev_rows": int(dev_sub.height),
            "dev_y_fail_4q_rows": int(dev_sub["y_fail_4q"].sum()),
            "dev_unique_failed_banks": dev_failed_banks,
            "test_rows": int(test_sub.height),
            "test_y_fail_4q_rows": int(test_sub["y_fail_4q"].sum()),
            "test_unique_failed_banks": test_failed_banks,
            "meets_ge_50_test_failures": test_failed_banks >= 50,
        })

    return yearly, split_candidates


# ---------------------------------------------------------------------------
# Step 6: Visualizations
# ---------------------------------------------------------------------------
def plot_missingness_heatmap(miss_df: pl.DataFrame, out_png: Path) -> None:
    """Plot missingness (%) across the four decades for all 30 financial features + keys."""
    decade_cols = [d[0] for d in DECADES]
    # Show all 30 numeric Call Report fields (plus any key with >0% missing), sorted by overall missingness
    plot_df = miss_df.filter(
        pl.col("column").is_in(NUMERIC_FIN_FIELDS) | (pl.col("overall_missing_pct") > 0)
    ).sort(["overall_missing_pct", "max_decade_swing_pp"], descending=[True, True])

    cols_ordered = plot_df["column"].to_list()
    mat_cols = ["overall_missing_pct"] + decade_cols
    mat = plot_df.select(mat_cols).to_numpy()

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    })

    fig, ax = plt.subplots(figsize=(10.5, 11.0), dpi=300)
    sns.heatmap(
        mat,
        ax=ax,
        cmap="YlOrRd",
        vmin=0.0,
        vmax=100.0,
        annot=True,
        fmt=".1f",
        annot_kws={"size": 8},
        linewidths=0.4,
        linecolor="#E5E5E5",
        cbar_kws={"label": "Missing Rate (%)", "shrink": 0.75},
        xticklabels=["Overall\n(1984–2026)"] + decade_cols,
        yticklabels=cols_ordered,
    )

    # Highlight key schema-shift columns on y-axis
    highlight_fields = {"RBC1AAJ", "RBCRWAJ", "NIMY", "P3ASSET", "BRO"}
    for tick_label in ax.get_yticklabels():
        if tick_label.get_text() in highlight_fields:
            tick_label.set_fontweight("bold")
            tick_label.set_color("#900C3F")

    ax.set_title(
        "FDIC Financials Raw Missingness (%) by Decade — 40-Year Call Report Schema Shifts",
        pad=14,
    )
    ax.set_xlabel("Reporting Period (Highlighted labels mark major Call Report schema/regime changes)")
    ax.set_ylabel("FDIC Call Report Field")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_failures_by_year(
    yearly_df: pl.DataFrame,
    split_candidates: list[dict[str, Any]],
    out_png: Path,
) -> None:
    """Plot annual FDIC bank failures (1984-2026), active bank count, and temporal split window."""
    years = yearly_df["year"].to_numpy()
    n_fail = yearly_df["fdic_restype_failure"].to_numpy()
    n_assist = yearly_df["fdic_restype_assistance"].to_numpy()
    total_events = n_fail + n_assist
    pos_rate = yearly_df["panel_positive_rate_pct"].to_numpy()
    active_banks = yearly_df["active_reporting_banks"].to_numpy()

    # Pick the latest candidate test start year that still satisfies >= 50 test failures
    valid_splits = [s for s in split_candidates if s["meets_ge_50_test_failures"]]
    chosen = valid_splits[-1] if valid_splits else split_candidates[0]
    test_start_yr = int(chosen["test_period"][:4])
    gap_yr = int(chosen["gap_4q"][:4])

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14.0, 8.2), dpi=300, sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]}
    )

    # Top panel: Stacked bars of FDIC failures vs assistance
    ax1.bar(years, n_fail, color="#B03A2E", width=0.76, label="FDIC Failure (RESTYPE = FAILURE)")
    ax1.bar(years, n_assist, bottom=n_fail, color="#E59866", width=0.76, label="FDIC Assistance (RESTYPE = ASSISTANCE)")

    # Shaded candidate Gap (4Q) & Test window (>= 50 failures)
    ax1.axvspan(gap_yr - 0.5, gap_yr + 0.5, color="#F4D03F", alpha=0.28, label=f"4Q Embargo Gap ({gap_yr})")
    ax1.axvspan(test_start_yr - 0.5, 2025.5, color="#2E86C1", alpha=0.14,
                label=f"Candidate Test Window ({chosen['test_period']}: {chosen['test_unique_failed_banks']} failed banks)")
    ax1.axvline(2025.5, color="#555555", linestyle=":", linewidth=1.2, label="Modelling Cutoff (2025Q2)")

    # Peak crisis annotations
    ymax = max(int(total_events.max()), 10)
    ax1.set_ylim(0, ymax * 1.18)
    sl_peak_idx = int(np.argmax(total_events[:15]))
    ax1.annotate(
        f"S&L Crisis Peak\n({years[sl_peak_idx]}: {total_events[sl_peak_idx]})",
        xy=(years[sl_peak_idx], total_events[sl_peak_idx]),
        xytext=(years[sl_peak_idx] + 2.5, total_events[sl_peak_idx] * 0.92),
        arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 0.9},
        fontsize=8.5, fontweight="bold",
    )
    gfc_slice = total_events[23:31]  # 2007-2014
    if len(gfc_slice) > 0 and gfc_slice.max() > 0:
        gfc_idx = 23 + int(np.argmax(gfc_slice))
        ax1.annotate(
            f"GFC Peak\n({years[gfc_idx]}: {total_events[gfc_idx]})",
            xy=(years[gfc_idx], total_events[gfc_idx]),
            xytext=(years[gfc_idx] - 7.5, total_events[gfc_idx] + ymax * 0.14),
            arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 0.9},
            fontsize=8.5, fontweight="bold",
        )

    ax1.set_ylabel("FDIC Failed / Assisted Banks (Count)")
    ax1.set_title("A. Annual US Bank Failures & Assistance Events (1984–2026) and Candidate Temporal Split")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right", fontsize=8.5)

    # Bottom panel: Panel positive label rate (y_fail_4q) and reporting bank consolidation
    ax2.plot(years, pos_rate, color="#1F618D", marker="o", markersize=3.5, linewidth=1.8,
             label="Panel 4Q-Ahead Failure Rate (y_fail_4q = 1, %)")
    ax2.fill_between(years, 0, pos_rate, color="#1F618D", alpha=0.12)
    ax2.axvspan(gap_yr - 0.5, gap_yr + 0.5, color="#F4D03F", alpha=0.22)
    ax2.axvspan(test_start_yr - 0.5, 2025.5, color="#2E86C1", alpha=0.10)
    ax2.axvline(2025.5, color="#555555", linestyle=":", linewidth=1.2)
    ax2.set_ylabel("y_fail_4q Positive Rate (%)", color="#1F618D")
    ax2.tick_params(axis="y", labelcolor="#1F618D")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_xlabel("Calendar Year")
    ax2.set_title("B. Panel 4Q-Ahead Positive Label Rate vs. US Banking Industry Consolidation")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(years, active_banks, color="#2E7D32", linestyle="--", linewidth=1.8,
               label="Reporting Banks in Panel (Right Axis)")
    ax2_r.set_ylabel("Distinct Reporting Banks (Count)", color="#2E7D32")
    ax2_r.tick_params(axis="y", labelcolor="#2E7D32")
    ax2_r.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{int(v):,}"))

    # Combine legends on bottom panel
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.9, loc="upper right", fontsize=8.5)

    ax2.set_xticks(range(1984, 2027, 2))
    plt.xticks(rotation=45)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------
def run_part2_pipeline(raw_dir: Path, processed_dir: Path, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    fin_dir = raw_dir / "financials"
    fin_lf = scan_raw_financials(fin_dir)

    print("=" * 72)
    print("PART 2 — DATA QUALITY AUDIT & POINT-IN-TIME CLEAN PANEL")
    print("=" * 72)

    # 1. Missingness by decade
    print("\n[1/5] Auditing missingness rates overall and by decade (1984–2026)...")
    miss_df = audit_missingness_by_decade(fin_lf)
    miss_csv = fig_dir / "part2_missingness_by_decade.csv"
    miss_df.write_csv(miss_csv)
    print(f"  Saved {miss_csv}")
    print("  Top 10 columns by overall missingness (%):")
    for r in miss_df.head(10).to_dicts():
        print(
            f"    {r['column']:<10} | Overall: {r['overall_missing_pct']:5.1f}% | "
            f"84-93: {r['1984-1993']:5.1f}% | 94-03: {r['1994-2003']:5.1f}% | "
            f"04-13: {r['2004-2013']:5.1f}% | 14-26: {r['2014-2026']:5.1f}% | "
            f"First>=5%: {r['first_populated_repdte_ge5pct']}"
        )

    # 2. Financial anomalies & outliers
    print("\n[2/5] Auditing duplicates, balance-sheet anomalies, and extreme ratios...")
    fin_audit = audit_financial_anomalies(fin_lf)
    print(f"  Duplicate (CERT, REPDTE) : {fin_audit['duplicate_cert_repdte']:,}")
    print(f"  ASSET <= 0               : {fin_audit['balance_sheet_anomalies']['asset_le_zero']:,} "
          f"(neg: {fin_audit['balance_sheet_anomalies']['asset_negative']:,}, zero: {fin_audit['balance_sheet_anomalies']['asset_zero']:,})")
    print(f"  EQ <= 0                  : {fin_audit['balance_sheet_anomalies']['eq_le_zero']:,} "
          f"(neg: {fin_audit['balance_sheet_anomalies']['eq_negative']:,}, zero: {fin_audit['balance_sheet_anomalies']['eq_zero']:,})")
    print(f"  |ROA| > 20% / > 50%      : {fin_audit['extreme_ratio_outliers']['roa_abs_gt_20_pct']:,} / "
          f"{fin_audit['extreme_ratio_outliers']['roa_abs_gt_50_pct']:,}")
    print(f"  |ROE| > 100% / > 500%    : {fin_audit['extreme_ratio_outliers']['roe_abs_gt_100_pct']:,} / "
          f"{fin_audit['extreme_ratio_outliers']['roe_abs_gt_500_pct']:,}")

    # 3. Failures & Institutions audit + exit table
    print("\n[3/5] Auditing Failures & Institutions and classifying bank exits...")
    fin_certs = fin_lf.select("CERT").unique().collect()
    raw_fails, fail_per_cert, inst_clean, ref_audit = prepare_failures_and_institutions(raw_dir, fin_certs)
    del fin_certs
    gc.collect()

    # 4. Build clean point-in-time panel
    print("\n[4/5] Building clean point-in-time panel -> data_processed/clean_panel.parquet...")
    panel_path = processed_dir / "clean_panel.parquet"
    panel_df, panel_summary = build_clean_panel(fin_lf, fail_per_cert, inst_clean, panel_path)

    print(f"  Clean panel rows         : {panel_summary['clean_panel_total_rows']:,} "
          f"(dropped {panel_summary['total_dropped_post_fail_rows']:,} post-failure rows)")
    print(f"  In-model-scope (<=2025Q2): {panel_summary['in_model_scope_rows']:,} rows | "
          f"y_fail_4q=1: {panel_summary['in_model_scope_y_fail_4q_positives']:,} "
          f"({panel_summary['in_model_scope_positive_rate_pct']:.3f}%) | "
          f"unique failed banks: {panel_summary['in_model_scope_unique_failed_banks']:,}")
    print(f"  Exit types (banks)       : {panel_summary['exit_classification_by_bank']}")

    # 5. Failures by year & charts
    print("\n[5/5] Exporting failure-by-year distribution, quality JSON, and charts...")
    yearly_df, split_candidates = compute_failures_by_year(raw_fails, panel_df)
    yearly_csv = fig_dir / "part2_failures_by_year.csv"
    yearly_df.write_csv(yearly_csv)

    print("  Candidate Development / 4Q-Gap / Test splits (Test ends 2025Q2):")
    for sc in split_candidates:
        flag = "OK (>=50)" if sc["meets_ge_50_test_failures"] else "TOO FEW (<50)"
        print(
            f"    Dev {sc['dev_period']} | Gap {sc['gap_4q']} | Test {sc['test_period']} -> "
            f"Test failed banks: {sc['test_unique_failed_banks']:>3} [{flag}]"
        )

    heatmap_png = fig_dir / "part2_missingness_heatmap.png"
    plot_missingness_heatmap(miss_df, heatmap_png)

    failures_png = fig_dir / "part2_failures_by_year.png"
    plot_failures_by_year(yearly_df, split_candidates, failures_png)

    # Disguised zero-coded missingness audit (e.g., FDIC encodes pre-Basel RBCRWAJ & CBLR opt-outs as 0.0 rather than NULL)
    decade_expr = (
        pl.when(pl.col("year").is_between(1984, 1993)).then(pl.lit("1984-1993"))
        .when(pl.col("year").is_between(1994, 2003)).then(pl.lit("1994-2003"))
        .when(pl.col("year").is_between(2004, 2013)).then(pl.lit("2004-2013"))
        .otherwise(pl.lit("2014-2026"))
        .alias("decade")
    )
    zero_sent_cols = ["RBC1AAJ", "RBCRWAJ", "NIMY"]
    zero_by_dec = (
        fin_lf.with_columns(decade_expr)
        .group_by("decade")
        .agg([(pl.col(c) == 0.0).mean().mul(100.0).round(2).alias(f"{c}_zero_pct") for c in zero_sent_cols])
        .sort("decade")
        .collect()
        .to_dicts()
    )
    first_nz: dict[str, str | None] = {}
    for c in zero_sent_cols:
        q_nz = fin_lf.group_by("REPDTE").agg((pl.col(c) != 0.0).mean().alias("nz")).sort("REPDTE").collect()
        hit = q_nz.filter(pl.col("nz") >= 0.05)
        first_nz[c] = str(hit["REPDTE"][0]) if hit.height > 0 else None

    # Save master quality summary JSON
    quality_summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "financials_audit": fin_audit,
        "reference_tables_audit": ref_audit,
        "schema_shift_highlights": miss_df.filter(
            pl.col("column").is_in(["RBC1AAJ", "RBCRWAJ", "NIMY", "P3ASSET", "BRO", "NAASSET", "P9ASSET"])
        ).to_dicts(),
        "disguised_zero_sentinels_by_decade": {
            "note": "FDIC BankFind encodes pre-Basel I capital ratios (1984Q1-1989Q4) and post-2020 CBLR opt-outs as 0.0 instead of NULL.",
            "first_nonzero_repdte_ge5pct": first_nz,
            "by_decade": zero_by_dec,
        },
        "clean_panel_summary": panel_summary,
        "temporal_split_candidates": split_candidates,
    }
    summary_json = fig_dir / "part2_quality_summary.json"
    summary_json.write_text(json.dumps(quality_summary, indent=2), encoding="utf-8")

    print("\nSaved Part 2 outputs:")
    print(f"  - {miss_csv}")
    print(f"  - {summary_json}")
    print(f"  - {heatmap_png}")
    print(f"  - {yearly_csv}")
    print(f"  - {failures_png}")
    print(f"  - {panel_path} ({panel_summary['disk_size_mb']:.2f} MB)")
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Path to raw FDIC data folder")
    ap.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR, help="Path to processed data folder")
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR, help="Path to reports/figures output folder")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_part2_pipeline(args.raw_dir, args.processed_dir, args.fig_dir)


if __name__ == "__main__":
    main()
