"""
Part 1 (Acquisition & Storage): Completeness Verification & Storage Layout Benchmark.

Verifies completeness of raw FDIC BankFind data (`financials/*.parquet`, `failures.parquet`,
`institutions.parquet`, `manifest_financials.json`), exports a Page-1 summary JSON, and
benchmarks four storage layouts on the full Financials panel using Polars & PyArrow:
    (a) Raw CSV (uncompressed)
    (b) Parquet per-quarter (Snappy) — existing layout in data_raw/fdic/financials/
    (c) Parquet partitioned by Year (Snappy)
    (d) Parquet partitioned by Year (Zstd)

Measures disk size (MB), compression ratio vs CSV, full-scan read time (s), selective query
read time (5 columns + year >= 2008 filter with predicate & projection pushdown), and peak
RSS memory (MB) in isolated child processes so memory measurements have zero carry-over.
Temporary benchmark files are always removed after measurement.

Usage
-----
    python src/01b_storage_benchmark.py
    python src/01b_storage_benchmark.py --repeats 3
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import random
import shutil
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
import polars as pl
import psutil
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Reproducibility & canonical schema constants
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data_raw" / "fdic"
DEFAULT_FIG_DIR = PROJECT_ROOT / "reports" / "figures"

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

SELECTIVE_COLS: list[str] = ["CERT", "REPDTE", "ASSET", "EQ", "ROA"]
SELECTIVE_YEAR_MIN: int = 2008
SELECTIVE_REPDTE_MIN: str = f"{SELECTIVE_YEAR_MIN}0101"


# ---------------------------------------------------------------------------
# Helpers: Polars scan, disk size, peak RSS monitor
# ---------------------------------------------------------------------------
def scan_raw_financials(fin_dir: Path) -> pl.LazyFrame:
    """Scan per-quarter raw FDIC Parquet files with schema harmonization across 40+ years.

    Earlier quarters (e.g., 1984) store all-null fields as Arrow `null` and some integer
    columns as `int64` while later quarters store them as `double`. Passing an explicit
    canonical schema with ScanCastOptions enables full predicate and projection pushdown
    without reading files eagerly.
    """
    files = sorted(fin_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files found in {fin_dir}")
    return pl.scan_parquet(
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


def path_size_bytes(path: Path) -> tuple[int, int]:
    """Return (total_bytes, file_count) for a file or directory tree."""
    if path.is_file():
        return path.stat().st_size, 1
    total_bytes = 0
    file_count = 0
    for p in path.rglob("*"):
        if p.is_file():
            total_bytes += p.stat().st_size
            file_count += 1
    return total_bytes, file_count


def bytes_to_mb(n_bytes: int) -> float:
    return round(n_bytes / (1024.0 * 1024.0), 3)


def repdte_to_quarter_label(repdte: str) -> str:
    """Convert 'YYYYMMDD' quarter-end string to 'YYYYQ#' label."""
    year = repdte[:4]
    month = int(repdte[4:6])
    q = (month - 1) // 3 + 1
    return f"{year}Q{q}"


class PeakRSSMonitor:
    """Context manager polling process RSS in a background thread at 5 ms intervals."""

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


# ---------------------------------------------------------------------------
# Step 1: Verify completeness of raw FDIC tables & manifest
# ---------------------------------------------------------------------------
def verify_completeness(raw_dir: Path) -> dict[str, Any]:
    """Audit raw FDIC files and manifest; print exact verification statistics."""
    fin_dir = raw_dir / "financials"
    manifest_path = raw_dir / "manifest_financials.json"
    failures_path = raw_dir / "failures.parquet"
    institutions_path = raw_dir / "institutions.parquet"

    for req in (fin_dir, manifest_path, failures_path, institutions_path):
        if not req.exists():
            raise FileNotFoundError(f"Required FDIC raw input not found: {req}")

    manifest: dict[str, dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8"))
    incomplete_quarters = sorted([q for q, meta in manifest.items() if not meta.get("complete", False)])
    manifest_total_rows = int(sum(int(meta.get("rows", 0)) for meta in manifest.values()))
    manifest_api_total = int(sum(int(meta.get("api_total", 0)) for meta in manifest.values()))

    fin_files = sorted(fin_dir.glob("*.parquet"))
    fin_bytes, fin_file_count = path_size_bytes(fin_dir)

    # Scan only key columns for fast, low-memory completeness verification
    keys_df = scan_raw_financials(fin_dir).select(["CERT", "REPDTE"]).collect()
    total_rows = int(keys_df.height)
    distinct_certs = int(keys_df["CERT"].n_unique())
    distinct_quarters = int(keys_df["REPDTE"].n_unique())
    min_repdte = str(keys_df["REPDTE"].min())
    max_repdte = str(keys_df["REPDTE"].max())
    n_unique_pairs = int(keys_df.unique(subset=["CERT", "REPDTE"]).height)
    duplicate_pairs = total_rows - n_unique_pairs
    null_cert_fin = int(keys_df["CERT"].null_count())
    null_repdte_fin = int(keys_df["REPDTE"].null_count())
    del keys_df
    gc.collect()

    # Check failures.parquet
    fail_bytes, _ = path_size_bytes(failures_path)
    fails_df = pl.read_parquet(failures_path).with_columns(
        pl.col("FAILDATE").str.to_date("%m/%d/%Y", strict=False).alias("fail_date"),
        pl.col("CERT").cast(pl.Int64).alias("CERT_int"),
    )
    fails_since_1984 = fails_df.filter(pl.col("fail_date") >= pl.date(1984, 1, 1))
    restype_counts = {
        str(row["RESTYPE"]): int(row["len"])
        for row in fails_df.group_by("RESTYPE").len().sort("RESTYPE").to_dicts()
    }
    restype_1984_counts = {
        str(row["RESTYPE"]): int(row["len"])
        for row in fails_since_1984.group_by("RESTYPE").len().sort("RESTYPE").to_dicts()
    }

    # Check institutions.parquet
    inst_bytes, _ = path_size_bytes(institutions_path)
    inst_df = pl.read_parquet(institutions_path)
    active_counts = {
        int(row["ACTIVE"]): int(row["len"])
        for row in inst_df.group_by("ACTIVE").len().to_dicts()
        if row["ACTIVE"] is not None
    }

    rows_match_manifest = total_rows == manifest_total_rows == manifest_api_total
    files_match_manifest = len(fin_files) == len(manifest)
    completeness_passed = (
        duplicate_pairs == 0
        and len(incomplete_quarters) == 0
        and rows_match_manifest
        and files_match_manifest
        and null_cert_fin == 0
        and null_repdte_fin == 0
    )

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "polars": pl.__version__,
            "pyarrow": pa.__version__,
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024.0 ** 3), 2),
        },
        "financials": {
            "num_parquet_files": fin_file_count,
            "manifest_quarters": len(manifest),
            "distinct_quarters": distinct_quarters,
            "incomplete_quarters": incomplete_quarters,
            "total_rows": total_rows,
            "manifest_total_rows": manifest_total_rows,
            "manifest_api_total": manifest_api_total,
            "rows_match_manifest": rows_match_manifest,
            "files_match_manifest": files_match_manifest,
            "distinct_certs": distinct_certs,
            "min_repdte": min_repdte,
            "max_repdte": max_repdte,
            "min_quarter": repdte_to_quarter_label(min_repdte),
            "max_quarter": repdte_to_quarter_label(max_repdte),
            "duplicate_cert_repdte": duplicate_pairs,
            "null_cert_rows": null_cert_fin,
            "null_repdte_rows": null_repdte_fin,
            "num_columns": len(FIN_FIELDS),
            "columns": FIN_FIELDS,
            "disk_size_mb": bytes_to_mb(fin_bytes),
        },
        "failures": {
            "total_rows": int(fails_df.height),
            "distinct_non_null_certs": int(fails_df["CERT_int"].drop_nulls().n_unique()),
            "null_cert_rows": int(fails_df["CERT_int"].null_count()),
            "min_faildate": str(fails_df["fail_date"].min()),
            "max_faildate": str(fails_df["fail_date"].max()),
            "restype_counts_all": restype_counts,
            "rows_since_1984": int(fails_since_1984.height),
            "distinct_certs_since_1984": int(fails_since_1984["CERT_int"].drop_nulls().n_unique()),
            "restype_counts_since_1984": restype_1984_counts,
            "disk_size_mb": bytes_to_mb(fail_bytes),
        },
        "institutions": {
            "total_rows": int(inst_df.height),
            "distinct_certs": int(inst_df["CERT"].n_unique()),
            "duplicate_certs": int(inst_df.height - inst_df["CERT"].n_unique()),
            "active_count": active_counts.get(1, 0),
            "inactive_count": active_counts.get(0, 0),
            "num_columns": int(inst_df.width),
            "columns": inst_df.columns,
            "disk_size_mb": bytes_to_mb(inst_bytes),
        },
        "total_raw_disk_size_mb": bytes_to_mb(fin_bytes + fail_bytes + inst_bytes + manifest_path.stat().st_size),
        "completeness_passed": completeness_passed,
    }

    print("=" * 72)
    print("PART 1 — FDIC RAW DATA COMPLETENESS VERIFICATION")
    print("=" * 72)
    print(f"Financials files        : {fin_file_count:,} (manifest entries: {len(manifest):,})")
    print(f"Quarter range           : {min_repdte} ({repdte_to_quarter_label(min_repdte)}) -> "
          f"{max_repdte} ({repdte_to_quarter_label(max_repdte)}) [{distinct_quarters} quarters]")
    print(f"Financials total rows   : {total_rows:,} (manifest sum: {manifest_total_rows:,}, API sum: {manifest_api_total:,})")
    print(f"Distinct banks (CERT)   : {distinct_certs:,}")
    print(f"Duplicate (CERT,REPDTE) : {duplicate_pairs:,}")
    print(f"Incomplete quarters     : {incomplete_quarters if incomplete_quarters else 'None'}")
    print(f"Financials disk size    : {bytes_to_mb(fin_bytes):.2f} MB")
    print("-" * 72)
    print(f"Failures total rows     : {fails_df.height:,} (since 1984: {fails_since_1984.height:,}, "
          f"distinct CERTs >=1984: {summary['failures']['distinct_certs_since_1984']:,})")
    print(f"Failures date range     : {summary['failures']['min_faildate']} -> {summary['failures']['max_faildate']}")
    print(f"Failures null CERTs     : {summary['failures']['null_cert_rows']:,} (historical pre-1984 records)")
    print(f"Institutions total rows : {inst_df.height:,} (distinct CERTs: {summary['institutions']['distinct_certs']:,}, "
          f"active: {summary['institutions']['active_count']:,}, inactive: {summary['institutions']['inactive_count']:,})")
    print(f"Total raw data size     : {summary['total_raw_disk_size_mb']:.2f} MB")
    print(f"Completeness status     : {'PASSED' if completeness_passed else 'FAILED (check details above)'}")
    print("=" * 72)

    return summary


# ---------------------------------------------------------------------------
# Step 2: Materialize benchmark layouts (temporary; never touches data_raw)
# ---------------------------------------------------------------------------
def materialize_layouts(fin_dir: Path, tmp_dir: Path) -> dict[str, dict[str, Any]]:
    """Build temporary CSV and Year-partitioned Parquet (Snappy & Zstd) layouts."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tmp_dir / "financials_uncompressed.csv"
    year_snappy_dir = tmp_dir / "parquet_year_snappy"
    year_zstd_dir = tmp_dir / "parquet_year_zstd"

    print("\nLoading harmonized Financials panel once to materialize temporary benchmark layouts...")
    t_load0 = time.perf_counter()
    full_df = scan_raw_financials(fin_dir).collect()
    print(f"  Loaded {full_df.height:,} rows x {full_df.width} cols in {time.perf_counter() - t_load0:.2f}s")

    # (a) Raw CSV (uncompressed)
    t0 = time.perf_counter()
    full_df.write_csv(csv_path)
    csv_write_s = round(time.perf_counter() - t0, 3)
    print(f"  [a] Wrote Raw CSV (uncompressed)        : {csv_write_s:.2f}s "
          f"({bytes_to_mb(path_size_bytes(csv_path)[0]):.2f} MB)")

    # Prepare Arrow table with YEAR partition column for (c) and (d)
    df_with_year = full_df.with_columns(
        pl.col("REPDTE").str.slice(0, 4).cast(pl.Int32).alias("YEAR")
    )
    arrow_tbl = df_with_year.to_arrow()
    del full_df, df_with_year
    gc.collect()

    hive_part = ds.partitioning(pa.schema([("YEAR", pa.int32())]), flavor="hive")
    pq_format = ds.ParquetFileFormat()

    # (c) Parquet partitioned by Year (Snappy)
    t0 = time.perf_counter()
    ds.write_dataset(
        arrow_tbl,
        base_dir=str(year_snappy_dir),
        format=pq_format,
        file_options=pq_format.make_write_options(compression="snappy"),
        partitioning=hive_part,
        existing_data_behavior="delete_matching",
    )
    year_snappy_write_s = round(time.perf_counter() - t0, 3)
    print(f"  [c] Wrote Parquet Year-Part (Snappy)    : {year_snappy_write_s:.2f}s "
          f"({bytes_to_mb(path_size_bytes(year_snappy_dir)[0]):.2f} MB)")

    # (d) Parquet partitioned by Year (Zstd)
    t0 = time.perf_counter()
    ds.write_dataset(
        arrow_tbl,
        base_dir=str(year_zstd_dir),
        format=pq_format,
        file_options=pq_format.make_write_options(compression="zstd", compression_level=3),
        partitioning=hive_part,
        existing_data_behavior="delete_matching",
    )
    year_zstd_write_s = round(time.perf_counter() - t0, 3)
    print(f"  [d] Wrote Parquet Year-Part (Zstd, L3)  : {year_zstd_write_s:.2f}s "
          f"({bytes_to_mb(path_size_bytes(year_zstd_dir)[0]):.2f} MB)")

    del arrow_tbl
    gc.collect()

    return {
        "csv_uncompressed": {
            "label": "Raw CSV (Uncompressed)",
            "short_label": "CSV\n(Uncomp.)",
            "path": csv_path,
            "write_time_s": csv_write_s,
        },
        "parquet_quarter_snappy": {
            "label": "Parquet per-Quarter (Snappy)",
            "short_label": "Parquet/Qtr\n(Snappy)",
            "path": fin_dir,
            "write_time_s": None,  # Existing downloaded layout
        },
        "parquet_year_snappy": {
            "label": "Parquet by Year (Snappy)",
            "short_label": "Parquet/Year\n(Snappy)",
            "path": year_snappy_dir,
            "write_time_s": year_snappy_write_s,
        },
        "parquet_year_zstd": {
            "label": "Parquet by Year (Zstd)",
            "short_label": "Parquet/Year\n(Zstd)",
            "path": year_zstd_dir,
            "write_time_s": year_zstd_write_s,
        },
    }


# ---------------------------------------------------------------------------
# Step 3: Isolated worker benchmark execution (clean RSS & timings)
# ---------------------------------------------------------------------------
def build_query_lazyframe(layout_key: str, path: Path, mode: str) -> pl.LazyFrame:
    """Construct the exact Polars LazyFrame for a given layout and query mode."""
    if layout_key == "csv_uncompressed":
        lf = pl.scan_csv(path, schema=CANONICAL_FIN_SCHEMA)
        if mode == "selective":
            lf = lf.filter(pl.col("REPDTE") >= SELECTIVE_REPDTE_MIN).select(SELECTIVE_COLS)
        return lf

    if layout_key == "parquet_quarter_snappy":
        lf = scan_raw_financials(path)
        if mode == "selective":
            lf = lf.filter(pl.col("REPDTE") >= SELECTIVE_REPDTE_MIN).select(SELECTIVE_COLS)
        return lf

    if layout_key in ("parquet_year_snappy", "parquet_year_zstd"):
        # Hive-partitioned by YEAR=YYYY; predicate on YEAR prunes 1984-2007 partitions
        lf = pl.scan_parquet(
            str(path / "**" / "*.parquet"),
            hive_partitioning=True,
            hive_schema={"YEAR": pl.Int32},
        )
        if mode == "full":
            lf = lf.select(FIN_FIELDS)
        elif mode == "selective":
            lf = lf.filter(pl.col("YEAR") >= SELECTIVE_YEAR_MIN).select(SELECTIVE_COLS)
        return lf

    raise ValueError(f"Unknown layout_key: {layout_key}")


def run_worker_benchmark(layout_key: str, path: Path, mode: str, repeats: int) -> dict[str, Any]:
    """Run one (layout, mode) benchmark inside a fresh Python process."""
    times: list[float] = []
    peak_rss_samples_mb: list[float] = []
    delta_rss_samples_mb: list[float] = []
    explain_plan = ""
    rows = 0
    cols = 0

    for i in range(repeats):
        gc.collect()
        lf = build_query_lazyframe(layout_key, path, mode)
        if i == 0:
            explain_plan = lf.explain()
        with PeakRSSMonitor(interval_s=0.005) as mon:
            t0 = time.perf_counter()
            df = lf.collect()
            elapsed = time.perf_counter() - t0
            rows, cols = int(df.height), int(df.width)
            del df
        times.append(round(elapsed, 4))
        peak_rss_samples_mb.append(bytes_to_mb(mon.peak_bytes))
        delta_rss_samples_mb.append(bytes_to_mb(max(0, mon.peak_bytes - mon.baseline_bytes)))
        gc.collect()

    return {
        "layout_key": layout_key,
        "mode": mode,
        "repeats": repeats,
        "median_time_s": round(float(np.median(times)), 4),
        "min_time_s": round(float(np.min(times)), 4),
        "max_time_s": round(float(np.max(times)), 4),
        "all_times_s": times,
        "peak_rss_mb": round(float(np.max(peak_rss_samples_mb)), 2),
        "peak_rss_delta_mb": round(float(np.max(delta_rss_samples_mb)), 2),
        "rows": rows,
        "cols": cols,
        "explain_plan": explain_plan,
    }


def invoke_worker_subprocess(layout_key: str, path: Path, mode: str, repeats: int) -> dict[str, Any]:
    """Spawn a clean child process to measure wall-clock runtime and uncontaminated peak RSS."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_worker",
        "--worker-layout", layout_key,
        "--worker-path", str(path),
        "--worker-mode", mode,
        "--repeats", str(repeats),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True)
    # Last non-empty line is the JSON payload
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


# ---------------------------------------------------------------------------
# Step 4: Visualization
# ---------------------------------------------------------------------------
def plot_storage_benchmark(bench_df: pl.DataFrame, out_png: Path) -> None:
    """Create a 3-panel publication-quality comparison chart for Part 1 storage layouts."""
    rows = bench_df.to_dicts()
    labels = [r["short_label"] for r in rows]
    x = np.arange(len(labels))

    disk_mb = [r["disk_size_mb"] for r in rows]
    comp_ratio = [r["compression_ratio_vs_csv"] for r in rows]
    full_s = [r["full_scan_time_s"] for r in rows]
    sel_s = [r["selective_query_time_s"] for r in rows]
    full_rss = [r["full_scan_peak_rss_mb"] for r in rows]
    sel_rss = [r["selective_peak_rss_mb"] for r in rows]

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    bar_colors = ["#8C96A0", "#3B7EA1", "#2CA02C", "#1B4F72"]

    # Panel 1: Disk Size (MB) & Compression Ratio
    ax = axes[0]
    bars = ax.bar(x, disk_mb, width=0.58, color=bar_colors, edgecolor="#222222", linewidth=0.6)
    ax.set_title("A. Disk Footprint & Compression")
    ax.set_ylabel("Total Size on Disk (MB)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(0, max(disk_mb) * 1.22)
    for bar, mb, cr in zip(bars, disk_mb, comp_ratio):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(disk_mb) * 0.02,
            f"{mb:.1f} MB\n({cr:.2f}x)",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold",
        )

    # Panel 2: Read Runtime (Full Scan vs Selective Pushdown Query)
    ax = axes[1]
    w = 0.36
    b1 = ax.bar(x - w / 2, full_s, width=w, label="Full Scan (33 cols)", color="#2E6F9E", edgecolor="#222222", linewidth=0.5)
    b2 = ax.bar(x + w / 2, sel_s, width=w, label="Selective (5 cols, Year>=2008)", color="#E68A00", edgecolor="#222222", linewidth=0.5)
    ax.set_title("B. Read Runtime (Polars Lazy)")
    ax.set_ylabel("Median Wall-Clock Time (seconds)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    max_t = max(max(full_s), max(sel_s))
    ax.set_ylim(0, max_t * 1.25)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    for bar in b1:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + max_t * 0.015, f"{v:.2f}s",
                ha="center", va="bottom", fontsize=8)
    for bar in b2:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + max_t * 0.015, f"{v:.2f}s",
                ha="center", va="bottom", fontsize=8)

    # Panel 3: Peak RSS Memory (MB)
    ax = axes[2]
    b3 = ax.bar(x - w / 2, full_rss, width=w, label="Full Scan", color="#5D6D7E", edgecolor="#222222", linewidth=0.5)
    b4 = ax.bar(x + w / 2, sel_rss, width=w, label="Selective Query", color="#16A085", edgecolor="#222222", linewidth=0.5)
    ax.set_title("C. Peak Process RSS Memory")
    ax.set_ylabel("Peak RSS Memory (MB)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    max_r = max(max(full_rss), max(sel_rss))
    ax.set_ylim(0, max_r * 1.25)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    for bar in b3:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + max_r * 0.015, f"{v:.0f}",
                ha="center", va="bottom", fontsize=8)
    for bar in b4:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + max_r * 0.015, f"{v:.0f}",
                ha="center", va="bottom", fontsize=8)

    fig.suptitle(
        "FDIC Financials Panel (1984Q1–2026Q2): Storage Format & Partitioning Benchmark (Polars + PyArrow)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------
def run_full_benchmark(raw_dir: Path, fig_dir: Path, repeats: int) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify completeness & write Page-1 summary JSON
    summary = verify_completeness(raw_dir)
    summary_path = fig_dir / "part1_data_summary.json"

    # 2. Materialize temporary benchmark layouts and measure cleanly
    tmp_dir = PROJECT_ROOT / "data_processed" / "_tmp_part1_storage_benchmark"
    benchmark_rows: list[dict[str, Any]] = []
    query_plans: dict[str, dict[str, str]] = {}

    try:
        layouts = materialize_layouts(raw_dir / "financials", tmp_dir)

        csv_size_bytes, _ = path_size_bytes(layouts["csv_uncompressed"]["path"])
        csv_size_mb = bytes_to_mb(csv_size_bytes)

        print(f"\nRunning isolated subprocess read benchmarks ({repeats} repeats each)...")
        full_row_counts: set[int] = set()
        sel_row_counts: set[int] = set()

        for key, meta in layouts.items():
            disk_bytes, file_count = path_size_bytes(meta["path"])
            disk_mb = bytes_to_mb(disk_bytes)
            comp_ratio = round(csv_size_bytes / disk_bytes, 3) if disk_bytes > 0 else 0.0

            res_full = invoke_worker_subprocess(key, meta["path"], "full", repeats)
            res_sel = invoke_worker_subprocess(key, meta["path"], "selective", repeats)

            full_row_counts.add(res_full["rows"])
            sel_row_counts.add(res_sel["rows"])
            query_plans[key] = {
                "full": res_full["explain_plan"],
                "selective": res_sel["explain_plan"],
            }

            row = {
                "layout_key": key,
                "layout": meta["label"],
                "short_label": meta["short_label"],
                "file_count": file_count,
                "disk_size_mb": disk_mb,
                "compression_ratio_vs_csv": comp_ratio,
                "write_time_s": meta["write_time_s"],
                "full_scan_time_s": res_full["median_time_s"],
                "full_scan_min_s": res_full["min_time_s"],
                "full_scan_peak_rss_mb": res_full["peak_rss_mb"],
                "full_scan_rss_delta_mb": res_full["peak_rss_delta_mb"],
                "full_scan_rows": res_full["rows"],
                "selective_query_time_s": res_sel["median_time_s"],
                "selective_min_s": res_sel["min_time_s"],
                "selective_peak_rss_mb": res_sel["peak_rss_mb"],
                "selective_rss_delta_mb": res_sel["peak_rss_delta_mb"],
                "selective_rows": res_sel["rows"],
                "selective_speedup_vs_csv": 0.0,  # filled after CSV is known
            }
            benchmark_rows.append(row)

            print(
                f"  {meta['label']:<30} | {disk_mb:7.2f} MB ({comp_ratio:4.2f}x) | "
                f"Full: {res_full['median_time_s']:5.2f}s ({res_full['peak_rss_mb']:6.1f} MB) | "
                f"Sel: {res_sel['median_time_s']:5.2f}s ({res_sel['peak_rss_mb']:6.1f} MB)"
            )

        # Verify exact row-count parity across all 4 layouts
        if len(full_row_counts) != 1:
            raise AssertionError(f"Full-scan row counts diverged across layouts: {full_row_counts}")
        if len(sel_row_counts) != 1:
            raise AssertionError(f"Selective-query row counts diverged across layouts: {sel_row_counts}")

        csv_sel_s = benchmark_rows[0]["selective_query_time_s"]
        csv_full_s = benchmark_rows[0]["full_scan_time_s"]
        for r in benchmark_rows:
            r["selective_speedup_vs_csv"] = round(csv_sel_s / r["selective_query_time_s"], 2) if r["selective_query_time_s"] > 0 else 0.0
            r["full_speedup_vs_csv"] = round(csv_full_s / r["full_scan_time_s"], 2) if r["full_scan_time_s"] > 0 else 0.0

        bench_df = pl.DataFrame(benchmark_rows)
        csv_out = fig_dir / "part1_storage_benchmark.csv"
        bench_df.drop("short_label").write_csv(csv_out)

        png_out = fig_dir / "part1_storage_benchmark.png"
        plot_storage_benchmark(bench_df, png_out)

        # Attach storage benchmark highlights & query plans to Page-1 summary JSON
        summary["storage_benchmark"] = {
            "repeats_per_query": repeats,
            "selective_query_spec": {
                "columns": SELECTIVE_COLS,
                "filter": f"YEAR >= {SELECTIVE_YEAR_MIN} (REPDTE >= '{SELECTIVE_REPDTE_MIN}')",
                "matched_rows": int(next(iter(sel_row_counts))),
            },
            "full_scan_rows": int(next(iter(full_row_counts))),
            "row_count_parity_verified": True,
            "csv_baseline_mb": csv_size_mb,
            "layouts": [
                {k: v for k, v in r.items() if k != "short_label"}
                for r in benchmark_rows
            ],
            "polars_explain_plans": query_plans,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print("\nSaved Part 1 outputs:")
        print(f"  - {summary_path}")
        print(f"  - {csv_out}")
        print(f"  - {png_out}")

    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
            print(f"\nCleaned up temporary benchmark directory: {tmp_dir}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Path to raw FDIC data folder")
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR, help="Path to reports/figures output folder")
    ap.add_argument("--repeats", type=int, default=3, help="Number of timed repeats per query (median reported)")
    # Internal subprocess worker flags
    ap.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker-layout", type=str, default="", help=argparse.SUPPRESS)
    ap.add_argument("--worker-path", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-mode", type=str, default="", help=argparse.SUPPRESS)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args._worker:
        res = run_worker_benchmark(args.worker_layout, args.worker_path, args.worker_mode, args.repeats)
        print(json.dumps(res))
        return
    run_full_benchmark(args.raw_dir, args.fig_dir, args.repeats)


if __name__ == "__main__":
    main()
