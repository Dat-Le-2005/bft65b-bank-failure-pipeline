"""
Part 5 (Modelling, Cost-Sensitive Thresholding & Honest Single-Shot Test Evaluation).

Strict Zero-Data-Leakage Protocol
---------------------------------
1. Locked temporal split (consistent with notebooks/03b_pyspark_parity_and_mllib.ipynb):
   - Development : 1984Q1–2011Q4 (1,354,383 rows, 3,134 unique failed banks)
   - Embargo Gap : 2012Q1–2012Q4 (4 quarters strictly excluded from train and test)
   - Test        : 2013Q1–2025Q2 (277,172 rows, 78 unique failed banks >= 50)
2. Expanding-window time-series cross-validation inside Development ONLY (5 folds), with a
   strict 4-quarter embargo gap between every inner train fold and inner validation fold.
3. All preprocessing (`QuantileWinsorizer`, `SimpleImputer`, `StandardScaler`) is fit strictly
   inside each training fold and never sees validation or Test rows.
4. Models compared on Development CV (primary metric: PR-AUC):
   - Baseline: Logistic Regression (`class_weight="balanced"`) with linear preprocessor
   - Main Model A: LightGBM (`LGBMClassifier`, two regularized Dev-CV candidates)
   - Main Model B: scikit-learn `HistGradientBoostingClassifier`
5. Data-based cost-sensitive alarm threshold:
   - Estimates missed-failure resolution cost ($C_FN) directly from FDIC `COST` and `QBFASSET`
     in the Development period ONLY (zero peek at Test).
   - Derives empirical expected-cost-minimizing threshold `tau*` on out-of-fold Development CV
     predictions and exports a sensitivity table across plausible cost ratios.
6. Single Test Evaluation:
   - Locks winning model + locked threshold `tau*` from Development CV, refits ONCE on full
     Development (`1984Q1–2011Q4`), and evaluates EXACTLY ONCE on Test (`2013Q1–2025Q2`).

Outputs
-------
- `reports/figures/part5_cv_results.csv`
- `reports/figures/part5_cost_threshold.csv`
- `reports/figures/part5_cost_threshold.png`
- `reports/figures/part5_test_results.json`
- `reports/figures/part5_pr_roc_curves.png`
- `reports/figures/part5_feature_importance.png`

Usage
-----
    python src/05_modelling_eval.py
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import random
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

sys.stdout.reconfigure(encoding="utf-8")

# Load reusable Part 4 feature list & leak-free preprocessors cleanly
_SRC_DIR = Path(__file__).resolve().parent
_P4_SPEC = importlib.util.spec_from_file_location("part4_feat", _SRC_DIR / "04_feature_pipeline.py")
_P4 = importlib.util.module_from_spec(_P4_SPEC)
assert _P4_SPEC.loader is not None
_P4_SPEC.loader.exec_module(_P4)

FEATURE_COLS: list[str] = _P4.FEATURE_COLS
DEV_END_DATE: date = _P4.DEV_END_DATE
TEST_START_DATE: date = _P4.TEST_START_DATE
TEST_END_DATE: date = _P4.TEST_END_DATE
build_linear_preprocessor = _P4.build_linear_preprocessor
build_tree_preprocessor = _P4.build_tree_preprocessor

# ---------------------------------------------------------------------------
# Reproducibility & CV Fold Schedule (Strict 4-Quarter Embargo Gap per Fold)
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = _SRC_DIR.parent
DEFAULT_FEATURES_PATH = PROJECT_ROOT / "data_processed" / "features_panel.parquet"
DEFAULT_FIG_DIR = PROJECT_ROOT / "reports" / "figures"

# Expanding-window folds strictly inside Development (1984Q1–2011Q4).
# Every fold has an exact 4-quarter embargo gap between train_end and val_start
# so that 4Q-ahead labels in train never overlap any quarter in validation.
EXPANDING_CV_FOLDS: list[dict[str, Any]] = [
    {
        "fold": 1,
        "label": "Val 1993–1996 (Post-S&L)",
        "train_end": date(1991, 12, 31),
        "gap_start": date(1992, 3, 31),
        "gap_end": date(1992, 12, 31),
        "val_start": date(1993, 3, 31),
        "val_end": date(1996, 12, 31),
    },
    {
        "fold": 2,
        "label": "Val 1997–2000 (Quiet Era I)",
        "train_end": date(1995, 12, 31),
        "gap_start": date(1996, 3, 31),
        "gap_end": date(1996, 12, 31),
        "val_start": date(1997, 3, 31),
        "val_end": date(2000, 12, 31),
    },
    {
        "fold": 3,
        "label": "Val 2001–2004 (Quiet Era II)",
        "train_end": date(1999, 12, 31),
        "gap_start": date(2000, 3, 31),
        "gap_end": date(2000, 12, 31),
        "val_start": date(2001, 3, 31),
        "val_end": date(2004, 12, 31),
    },
    {
        "fold": 4,
        "label": "Val 2005–2007 (Pre-GFC)",
        "train_end": date(2003, 12, 31),
        "gap_start": date(2004, 3, 31),
        "gap_end": date(2004, 12, 31),
        "val_start": date(2005, 3, 31),
        "val_end": date(2007, 12, 31),
    },
    {
        "fold": 5,
        "label": "Val 2008–2011 (GFC Stress)",
        "train_end": date(2006, 12, 31),
        "gap_start": date(2007, 3, 31),
        "gap_end": date(2007, 12, 31),
        "val_start": date(2008, 3, 31),
        "val_end": date(2011, 12, 31),
    },
]


# ---------------------------------------------------------------------------
# Metrics helpers (Imbalanced Time-Series Evaluation)
# ---------------------------------------------------------------------------
def recall_at_top_k(y_true: np.ndarray, y_score: np.ndarray, top_frac: float) -> float:
    """Fraction of positive bank-quarters captured within the highest-risk top_frac share."""
    n_pos = int(np.sum(y_true))
    if n_pos == 0:
        return 0.0
    k = max(1, int(np.floor(len(y_true) * top_frac)))
    top_idx = np.argpartition(y_score, -k)[-k:]
    return float(np.sum(y_true[top_idx]) / n_pos)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute PR-AUC, ROC-AUC, Recall@Top-1%, Recall@Top-5%, and Brier Score."""
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "recall_at_top_1pct": round(recall_at_top_k(y_true, y_prob, 0.01), 5),
        "recall_at_top_5pct": round(recall_at_top_k(y_true, y_prob, 0.05), 5),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 6),
    }


def evaluate_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    certs: np.ndarray,
    threshold: float,
    c_fn_musd: float,
    c_fp_musd: float,
) -> dict[str, Any]:
    """Evaluate classification operating point & expected cost at a fixed alarm threshold."""
    y_pred = (y_prob >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = float(tp / max(1, tp + fp))
    recall = float(tp / max(1, tp + fn))
    fpr = float(fp / max(1, fp + tn))
    alert_rate = float((tp + fp) / len(y_true))
    total_cost_musd = float(c_fn_musd * fn + c_fp_musd * fp)
    exp_cost_per_obs_kusd = float((total_cost_musd * 1000.0) / len(y_true))

    # Bank-level recall: fraction of unique failing CERTs flagged in at least one quarter before failure
    pos_certs = set(certs[y_true == 1].tolist())
    caught_certs = set(certs[(y_true == 1) & (y_pred == 1)].tolist())

    return {
        "threshold": round(float(threshold), 5),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "fpr": round(fpr, 5),
        "alert_rate_pct": round(alert_rate * 100.0, 3),
        "unique_failed_banks_total": len(pos_certs),
        "unique_failed_banks_caught": len(caught_certs),
        "bank_level_recall": round(len(caught_certs) / max(1, len(pos_certs)), 4),
        "total_expected_cost_musd": round(total_cost_musd, 2),
        "expected_cost_per_bank_qtr_kusd": round(exp_cost_per_obs_kusd, 4),
    }


# ---------------------------------------------------------------------------
# Model factory (all preprocessing embedded inside sklearn Pipeline!)
# ---------------------------------------------------------------------------
def build_model_candidates() -> dict[str, Pipeline]:
    """Define baseline and main gradient-boosting candidates with leak-free preprocessors."""
    return {
        "LogisticRegression_Baseline": Pipeline([
            ("prep", build_linear_preprocessor(lower_q=0.005, upper_q=0.995)),
            ("clf", LogisticRegression(
                C=0.1,
                class_weight="balanced",
                max_iter=500,
                random_state=SEED,
            )),
        ]),
        "LightGBM_Regularized": Pipeline([
            ("prep", build_tree_preprocessor(lower_q=0.005, upper_q=0.995, impute_median=False)),
            ("clf", lgb.LGBMClassifier(
                n_estimators=400,
                learning_rate=0.03,
                num_leaves=31,
                max_depth=6,
                min_child_samples=100,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=SEED,
                n_jobs=-1,
                verbose=-1,
            )),
        ]),
        "LightGBM_Shallow": Pipeline([
            ("prep", build_tree_preprocessor(lower_q=0.005, upper_q=0.995, impute_median=False)),
            ("clf", lgb.LGBMClassifier(
                n_estimators=400,
                learning_rate=0.03,
                num_leaves=15,
                max_depth=4,
                min_child_samples=150,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.75,
                reg_alpha=2.0,
                reg_lambda=10.0,
                random_state=SEED,
                n_jobs=-1,
                verbose=-1,
            )),
        ]),
        "HistGradientBoosting": Pipeline([
            ("prep", build_tree_preprocessor(lower_q=0.005, upper_q=0.995, impute_median=True)),
            ("clf", HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.04,
                max_leaf_nodes=31,
                min_samples_leaf=100,
                l2_regularization=5.0,
                early_stopping=False,
                random_state=SEED,
            )),
        ]),
    }


# ---------------------------------------------------------------------------
# Step 1: Expanding-window CV strictly inside Development
# ---------------------------------------------------------------------------
def run_expanding_cv(
    dev_df: pl.DataFrame,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
) -> tuple[pl.DataFrame, dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """Run 5-fold expanding-window CV with 4-quarter embargo gap inside Development."""
    dates = dev_df["repdte_date"].to_numpy()
    models_spec = build_model_candidates()

    cv_records: list[dict[str, Any]] = []
    oof_preds: dict[str, np.ndarray] = {name: np.full(len(y_dev), np.nan, dtype=np.float64) for name in models_spec}

    for f in EXPANDING_CV_FOLDS:
        tr_mask = dates <= np.datetime64(f["train_end"])
        va_mask = (dates >= np.datetime64(f["val_start"])) & (dates <= np.datetime64(f["val_end"]))
        gap_mask = (dates > np.datetime64(f["train_end"])) & (dates < np.datetime64(f["val_start"]))
        assert np.sum(tr_mask & va_mask) == 0, "Train/val overlap detected!"
        assert np.sum(gap_mask) > 0, "4Q embargo gap has zero rows!"

        X_tr, y_tr = X_dev[tr_mask], y_dev[tr_mask]
        X_va, y_va = X_dev[va_mask], y_dev[va_mask]
        n_va_pos = int(np.sum(y_va))

        print(
            f"\n  Fold {f['fold']} [{f['label']}]: "
            f"Train <= {f['train_end']} ({len(y_tr):,} rows, {int(y_tr.sum()):,} pos) | "
            f"Gap {f['gap_start']}..{f['gap_end']} ({int(gap_mask.sum()):,} excluded) | "
            f"Val {f['val_start']}..{f['val_end']} ({len(y_va):,} rows, {n_va_pos:,} pos)"
        )

        # Fresh unfitted pipelines per fold (zero cross-fold state)
        fold_models = build_model_candidates()
        for name, pipe in fold_models.items():
            t0 = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            prob_va = pipe.predict_proba(X_va)[:, 1]
            fit_s = round(time.perf_counter() - t0, 2)

            oof_preds[name][va_mask] = prob_va
            m = evaluate_predictions(y_va, prob_va)
            cv_records.append({
                "model": name,
                "fold": f["fold"],
                "fold_label": f["label"],
                "train_end": str(f["train_end"]),
                "val_start": str(f["val_start"]),
                "val_end": str(f["val_end"]),
                "train_rows": int(len(y_tr)),
                "val_rows": int(len(y_va)),
                "val_pos_rows": n_va_pos,
                "fit_time_s": fit_s,
                **m,
            })
            print(
                f"    {name:<28} | PR-AUC: {m['pr_auc']:.4f} | ROC-AUC: {m['roc_auc']:.4f} | "
                f"R@1%: {m['recall_at_top_1pct']:.3f} | R@5%: {m['recall_at_top_5pct']:.3f} | "
                f"Brier: {m['brier_score']:.5f} ({fit_s:.1f}s)"
            )

    cv_df = pl.DataFrame(cv_records)

    # Aggregate mean across folds AND pooled OOF metrics
    oof_valid_mask = ~np.isnan(next(iter(oof_preds.values())))
    model_summaries: dict[str, dict[str, Any]] = {}
    for name in models_spec:
        sub = cv_df.filter(pl.col("model") == name)
        pooled_m = evaluate_predictions(y_dev[oof_valid_mask], oof_preds[name][oof_valid_mask])
        model_summaries[name] = {
            "mean_cv_pr_auc": round(float(sub["pr_auc"].mean()), 5),
            "std_cv_pr_auc": round(float(sub["pr_auc"].std()), 5),
            "mean_cv_roc_auc": round(float(sub["roc_auc"].mean()), 5),
            "mean_cv_recall_at_top_1pct": round(float(sub["recall_at_top_1pct"].mean()), 5),
            "mean_cv_recall_at_top_5pct": round(float(sub["recall_at_top_5pct"].mean()), 5),
            "mean_cv_brier_score": round(float(sub["brier_score"].mean()), 6),
            "pooled_oof_pr_auc": pooled_m["pr_auc"],
            "pooled_oof_roc_auc": pooled_m["roc_auc"],
            "pooled_oof_recall_at_top_1pct": pooled_m["recall_at_top_1pct"],
            "pooled_oof_recall_at_top_5pct": pooled_m["recall_at_top_5pct"],
            "pooled_oof_brier_score": pooled_m["brier_score"],
            "total_cv_fit_time_s": round(float(sub["fit_time_s"].sum()), 2),
        }

    return cv_df, model_summaries, oof_preds


# ---------------------------------------------------------------------------
# Step 2: FDIC Data-Based Cost-Sensitive Alarm Threshold (Development ONLY)
# ---------------------------------------------------------------------------
def derive_cost_sensitive_threshold(
    dev_df: pl.DataFrame,
    y_oof: np.ndarray,
    prob_oof: np.ndarray,
    certs_oof: np.ndarray,
    fig_dir: Path,
) -> tuple[dict[str, Any], pl.DataFrame, np.ndarray, np.ndarray]:
    """Estimate missed-failure cost strictly from Dev FDIC data and derive optimal tau*."""
    # Extract unique Development failed banks (repdte_date <= 2011-12-31, y_fail_4q == 1)
    dev_fails = (
        dev_df
        .filter(pl.col("y_fail_4q") == 1)
        .select(["CERT", "fail_cost", "fail_qbfasset"])
        .unique(subset=["CERT"])
    )
    med_cost_kusd = float(dev_fails["fail_cost"].drop_nulls().median())
    mean_cost_kusd = float(dev_fails["fail_cost"].drop_nulls().mean())
    med_asset_kusd = float(dev_fails["fail_qbfasset"].drop_nulls().median())
    severity_series = (
        dev_fails.filter((pl.col("fail_qbfasset") > 0) & pl.col("fail_cost").is_not_null())
        .select((pl.col("fail_cost") / pl.col("fail_qbfasset")).alias("sev"))["sev"]
    )
    med_severity = float(severity_series.median())
    mean_severity = float(severity_series.mean())

    # Baseline economic parameters (in millions USD):
    # - Avoidable share alpha = 25% of Development median FDIC resolution cost (~$12.49M -> $3.122M)
    #   from timely Prompt Corrective Action / early intervention.
    # - False-alarm cost C_FP = $0.15M ($150k) for a targeted off-cycle FDIC/OCC bank examination
    #   and management compliance burden.
    avoidable_share = 0.25
    c_fn_base_musd = round((med_cost_kusd / 1000.0) * avoidable_share, 4)
    c_fp_base_musd = 0.15
    base_cost_ratio = round(c_fn_base_musd / c_fp_base_musd, 2)
    full_median_ratio = round((med_cost_kusd / 1000.0) / c_fp_base_musd, 2)

    # Fine threshold grid on Dev OOF predictions
    grid = np.unique(np.concatenate([
        np.linspace(0.002, 0.05, 97),
        np.linspace(0.05, 0.30, 101),
        np.linspace(0.30, 0.70, 41),
    ]))

    def sweep_costs(c_fn: float, c_fp: float) -> tuple[float, np.ndarray]:
        costs = np.empty(len(grid), dtype=np.float64)
        for i, tau in enumerate(grid):
            pred = prob_oof >= tau
            fn = np.sum((y_oof == 1) & (~pred))
            fp = np.sum((y_oof == 0) & pred)
            costs[i] = (c_fn * fn + c_fp * fp) * 1000.0 / len(y_oof)  # kUSD per bank-quarter
        best_idx = int(np.argmin(costs))
        return float(grid[best_idx]), costs

    # Primary baseline sweep
    tau_star_base, base_cost_curve = sweep_costs(c_fn_base_musd, c_fp_base_musd)

    # Sensitivity table across plausible cost ratios R = C_FN / C_FP
    scenarios = [
        ("Low Ratio (5:1)", 5.0 * c_fp_base_musd, c_fp_base_musd),
        ("Conservative (10:1)", 10.0 * c_fp_base_musd, c_fp_base_musd),
        (f"FDIC Baseline (25% Median Cost / $150k = {base_cost_ratio:.1f}:1)", c_fn_base_musd, c_fp_base_musd),
        ("High Avoidance (50:1)", 50.0 * c_fp_base_musd, c_fp_base_musd),
        (f"Full Median FDIC Cost / $150k ({full_median_ratio:.1f}:1)", round(med_cost_kusd / 1000.0, 4), c_fp_base_musd),
        ("Systemic Stress (100:1)", 100.0 * c_fp_base_musd, c_fp_base_musd),
    ]

    sens_rows: list[dict[str, Any]] = []
    for label, c_fn, c_fp in scenarios:
        ratio = round(c_fn / c_fp, 2)
        tau_bayes = round(c_fp / (c_fp + c_fn), 5)
        tau_emp, _ = sweep_costs(c_fn, c_fp)
        op_emp = evaluate_at_threshold(y_oof, prob_oof, certs_oof, tau_emp, c_fn, c_fp)
        op_naive = evaluate_at_threshold(y_oof, prob_oof, certs_oof, 0.50, c_fn, c_fp)
        cost_saving_pct = round(
            100.0 * (op_naive["total_expected_cost_musd"] - op_emp["total_expected_cost_musd"])
            / max(1e-9, op_naive["total_expected_cost_musd"]),
            2,
        )
        sens_rows.append({
            "scenario": label,
            "c_fn_musd": round(c_fn, 4),
            "c_fp_musd": round(c_fp, 4),
            "cost_ratio_fn_to_fp": ratio,
            "tau_bayes_theoretical": tau_bayes,
            "tau_empirical_oof": round(tau_emp, 5),
            "oof_recall": op_emp["recall"],
            "oof_precision": op_emp["precision"],
            "oof_fpr": op_emp["fpr"],
            "oof_alert_rate_pct": op_emp["alert_rate_pct"],
            "oof_bank_level_recall": op_emp["bank_level_recall"],
            "oof_exp_cost_kusd_per_obs": op_emp["expected_cost_per_bank_qtr_kusd"],
            "naive_050_exp_cost_kusd_per_obs": op_naive["expected_cost_per_bank_qtr_kusd"],
            "cost_reduction_vs_050_pct": cost_saving_pct,
        })

    sens_df = pl.DataFrame(sens_rows)
    sens_csv = fig_dir / "part5_cost_threshold.csv"
    sens_df.write_csv(sens_csv)

    cost_info = {
        "dev_fdic_cost_estimates": {
            "dev_unique_failed_banks": int(dev_fails.height),
            "dev_median_cost_musd": round(med_cost_kusd / 1000.0, 4),
            "dev_mean_cost_musd": round(mean_cost_kusd / 1000.0, 4),
            "dev_median_qbfasset_musd": round(med_asset_kusd / 1000.0, 4),
            "dev_median_cost_to_qbfasset_pct": round(med_severity * 100.0, 2),
            "dev_mean_cost_to_qbfasset_pct": round(mean_severity * 100.0, 2),
        },
        "locked_baseline_policy": {
            "avoidable_loss_share": avoidable_share,
            "c_fn_musd": c_fn_base_musd,
            "c_fp_musd": c_fp_base_musd,
            "cost_ratio_fn_to_fp": base_cost_ratio,
            "tau_bayes_theoretical": round(c_fp_base_musd / (c_fp_base_musd + c_fn_base_musd), 5),
            "tau_star_locked": round(tau_star_base, 5),
        },
        "sensitivity_table": sens_rows,
    }
    return cost_info, sens_df, grid, base_cost_curve


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------
def plot_cost_threshold(
    grid: np.ndarray,
    base_cost_curve: np.ndarray,
    cost_info: dict[str, Any],
    sens_df: pl.DataFrame,
    out_png: Path,
) -> None:
    """Plot Expected Cost vs Threshold (Dev OOF) & Cost-Ratio Sensitivity."""
    pol = cost_info["locked_baseline_policy"]
    tau_emp = pol["tau_star_locked"]
    tau_bayes = pol["tau_bayes_theoretical"]

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), dpi=300)

    # Panel A: Expected Cost Curve on Dev OOF
    ax1.plot(grid, base_cost_curve, color="#1F618D", linewidth=2.2, label="OOF Expected Cost ($k / bank-quarter)")
    min_idx = int(np.argmin(base_cost_curve))
    ax1.axvline(tau_emp, color="#B03A2E", linestyle="--", linewidth=1.6,
                label=f"Locked Empirical $\\tau^*$ = {tau_emp:.3f}")
    ax1.axvline(tau_bayes, color="#2E7D32", linestyle=":", linewidth=1.6,
                label=f"Bayes Theoretical $\\tau_B$ = {tau_bayes:.3f}")
    ax1.scatter([tau_emp], [base_cost_curve[min_idx]], color="#B03A2E", s=55, zorder=5)
    ax1.set_xlim(0.0, 0.50)
    ax1.set_xlabel("Alarm Probability Threshold ($\\tau$)")
    ax1.set_ylabel("Expected Cost per Bank-Quarter ($ thousands)")
    ax1.set_title(f"A. Dev OOF Cost Curve ($C_{{FN}}$=${pol['c_fn_musd']:.2f}M, $C_{{FP}}$=${pol['c_fp_musd']:.2f}M)")
    ax1.grid(linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, facecolor="white", fontsize=8.8)

    # Panel B: Sensitivity across Cost Ratios
    ratios = sens_df["cost_ratio_fn_to_fp"].to_numpy()
    recalls = sens_df["oof_recall"].to_numpy() * 100.0
    alerts = sens_df["oof_alert_rate_pct"].to_numpy()
    taus = sens_df["tau_empirical_oof"].to_numpy()

    ax2.plot(ratios, recalls, marker="o", color="#B03A2E", linewidth=2.0, label="OOF Recall (%)")
    ax2.plot(ratios, alerts, marker="s", color="#2E86C1", linewidth=2.0, label="OOF Alert Rate (%)")
    ax2.axvline(pol["cost_ratio_fn_to_fp"], color="#555555", linestyle="--", linewidth=1.2,
                label=f"Locked Baseline Ratio ({pol['cost_ratio_fn_to_fp']:.1f}:1)")
    for r, rec, t in zip(ratios, recalls, taus):
        ax2.annotate(f"$\\tau^*$={t:.3f}", (r, rec), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=7.8, color="#78281F")
    ax2.set_xscale("log")
    ax2.set_xlabel("Cost Ratio $C_{FN} / C_{FP}$ (Log Scale)")
    ax2.set_ylabel("Rate (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("B. Sensitivity of Optimal Threshold, Recall & Alert Rate")
    ax2.grid(linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, facecolor="white", loc="center right", fontsize=8.8)

    fig.suptitle("Part 5 — FDIC Data-Driven Cost-Sensitive Alarm Threshold Calibration (Development OOF Only)",
                 fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pr_roc_curves(
    y_test: np.ndarray,
    winner_name: str,
    winner_prob: np.ndarray,
    base_prob: np.ndarray,
    tau_star: float,
    out_png: Path,
) -> None:
    """Plot single-shot Test PR & ROC curves for Locked Winner vs. Logistic Baseline."""
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=300)

    # PR Curves
    p_w, r_w, _ = precision_recall_curve(y_test, winner_prob)
    p_b, r_b, _ = precision_recall_curve(y_test, base_prob)
    ap_w = average_precision_score(y_test, winner_prob)
    ap_b = average_precision_score(y_test, base_prob)
    base_rate = float(np.mean(y_test))

    ax1.plot(r_w, p_w, color="#1F618D", linewidth=2.2, label=f"{winner_name} (PR-AUC = {ap_w:.4f})")
    ax1.plot(r_b, p_b, color="#D95F02", linewidth=1.8, linestyle="--", label=f"Logistic Baseline (PR-AUC = {ap_b:.4f})")
    ax1.axhline(base_rate, color="#7F8C8D", linestyle=":", linewidth=1.2, label=f"No-Skill Base Rate ({base_rate*100:.3f}%)")

    # Mark locked operating point tau*
    pred_w = (winner_prob >= tau_star).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_test, pred_w, labels=[0, 1]).ravel()
    op_rec = tp / max(1, tp + fn)
    op_prec = tp / max(1, tp + fp)
    op_fpr = fp / max(1, fp + tn)
    ax1.scatter([op_rec], [op_prec], color="#B03A2E", s=70, zorder=6,
                label=f"Locked $\\tau^*$={tau_star:.3f} (Rec={op_rec:.2f}, Prec={op_prec:.2f})")

    ax1.set_xlabel("Recall (Bank-Quarter Failure Detection Rate)")
    ax1.set_ylabel("Precision")
    ax1.set_title("A. Precision–Recall Curve (Test: 2013Q1–2025Q2)")
    ax1.set_xlim(0.0, 1.02)
    ax1.set_ylim(0.0, 1.02)
    ax1.grid(linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, facecolor="white", loc="upper right", fontsize=8.5)

    # ROC Curves
    fpr_w, tpr_w, _ = roc_curve(y_test, winner_prob)
    fpr_b, tpr_b, _ = roc_curve(y_test, base_prob)
    roc_w = roc_auc_score(y_test, winner_prob)
    roc_b = roc_auc_score(y_test, base_prob)

    ax2.plot(fpr_w, tpr_w, color="#1F618D", linewidth=2.2, label=f"{winner_name} (ROC-AUC = {roc_w:.4f})")
    ax2.plot(fpr_b, tpr_b, color="#D95F02", linewidth=1.8, linestyle="--", label=f"Logistic Baseline (ROC-AUC = {roc_b:.4f})")
    ax2.plot([0, 1], [0, 1], color="#7F8C8D", linestyle=":", linewidth=1.2, label="Random (0.500)")
    ax2.scatter([op_fpr], [op_rec], color="#B03A2E", s=70, zorder=6,
                label=f"Locked $\\tau^*$={tau_star:.3f} (FPR={op_fpr*100:.2f}%, TPR={op_rec*100:.1f}%)")

    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate (Recall)")
    ax2.set_title("B. ROC Curve (Test: 2013Q1–2025Q2)")
    ax2.set_xlim(-0.01, 1.01)
    ax2.set_ylim(0.0, 1.02)
    ax2.grid(linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, facecolor="white", loc="lower right", fontsize=8.5)

    fig.suptitle("Part 5 — Out-of-Time Test Performance (Evaluated Once After 4-Quarter Embargo Gap)",
                 fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    winner_name: str,
    winner_pipe: Pipeline,
    out_png: Path,
) -> list[dict[str, Any]]:
    """Plot Top 20 gain/coefficient feature importances from the Dev-fitted winning model."""
    clf = winner_pipe.named_steps["clf"]
    if hasattr(clf, "booster_"):
        raw_imp = clf.booster_.feature_importance(importance_type="gain").astype(np.float64)
        imp_label = "LightGBM Total Split Gain Share (%)"
    elif hasattr(clf, "feature_importances_"):
        raw_imp = np.asarray(clf.feature_importances_, dtype=np.float64)
        imp_label = "Tree Feature Importance Share (%)"
    else:
        raw_imp = np.abs(clf.coef_[0]).astype(np.float64)
        imp_label = "Standardized |Coefficient| Share (%)"

    total = float(np.sum(raw_imp)) or 1.0
    shares = 100.0 * raw_imp / total
    order = np.argsort(shares)[::-1]
    top20 = order[:20]

    top_records = [
        {"rank": idx + 1, "feature": FEATURE_COLS[j], "importance_share_pct": round(float(shares[j]), 3)}
        for idx, j in enumerate(top20)
    ]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(10.0, 6.8), dpi=300)
    names = [FEATURE_COLS[j] for j in top20][::-1]
    vals = [shares[j] for j in top20][::-1]
    colors = plt.cm.Blues(np.linspace(0.40, 0.88, len(names)))
    bars = ax.barh(names, vals, color=colors, edgecolor="#222222", linewidth=0.4)
    ax.set_xlabel(imp_label)
    ax.set_title(f"Top 20 Early-Warning Drivers — {winner_name} (Fit on Development 1984Q1–2011Q4)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    vmax = max(vals) if vals else 1.0
    ax.set_xlim(0, vmax * 1.18)
    for bar, v in zip(bars, vals):
        ax.text(v + vmax * 0.015, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%",
                va="center", ha="left", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return top_records


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------
def run_part5_modelling(features_path: Path, fig_dir: Path) -> None:
    if not features_path.exists():
        raise FileNotFoundError(f"Features panel not found: {features_path}. Run src/04_feature_pipeline.py first.")
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("PART 5 — HONEST TIME-ORDERED MODELLING, COST THRESHOLD & SINGLE TEST EVAL")
    print("=" * 76)

    # Load Development ONLY first (Test is NOT touched until model & threshold are locked!)
    df_all = pl.read_parquet(features_path)
    dev_df = df_all.filter(pl.col("split") == "dev")
    gap_df = df_all.filter(pl.col("split") == "gap")

    assert dev_df["repdte_date"].max() == DEV_END_DATE, "Dev split end date mismatch!"
    assert gap_df.height > 0, "Embargo gap is empty!"

    X_dev = dev_df.select(FEATURE_COLS).to_numpy().astype(np.float64)
    y_dev = dev_df["y_fail_4q"].to_numpy().astype(np.int8)
    certs_dev = dev_df["CERT"].to_numpy()

    print(f"Development (1984Q1–2011Q4): {len(y_dev):,} rows | {int(y_dev.sum()):,} pos rows | "
          f"{dev_df.filter(pl.col('y_fail_4q') == 1)['CERT'].n_unique():,} unique failed banks")
    print(f"Embargo Gap (2012Q1–2012Q4): {gap_df.height:,} rows strictly excluded")

    # 1. Expanding-window CV inside Development ONLY
    print("\n[1/4] Running 5-fold expanding-window CV inside Development (4Q gap per fold)...")
    cv_df, model_summaries, oof_preds = run_expanding_cv(dev_df, X_dev, y_dev)
    cv_csv = fig_dir / "part5_cv_results.csv"
    cv_df.write_csv(cv_csv)

    print("\n  Development CV Summary (ranked by Pooled OOF PR-AUC):")
    ranked = sorted(model_summaries.items(), key=lambda kv: kv[1]["pooled_oof_pr_auc"], reverse=True)
    for name, s in ranked:
        print(
            f"    {name:<28} | Pooled OOF PR-AUC: {s['pooled_oof_pr_auc']:.4f} "
            f"(Mean Fold: {s['mean_cv_pr_auc']:.4f} ± {s['std_cv_pr_auc']:.4f}) | "
            f"ROC-AUC: {s['pooled_oof_roc_auc']:.4f} | R@1%: {s['pooled_oof_recall_at_top_1pct']:.3f} | "
            f"R@5%: {s['pooled_oof_recall_at_top_5pct']:.3f} | Brier: {s['pooled_oof_brier_score']:.5f}"
        )

    winner_name = ranked[0][0]
    print(f"\n  >>> LOCKED WINNING MODEL (from Dev CV): {winner_name}")

    # 2. Data-based cost-sensitive threshold on Development OOF predictions ONLY
    print("\n[2/4] Calibrating cost-sensitive alarm threshold from Development FDIC COST/QBFASSET...")
    oof_mask = ~np.isnan(oof_preds[winner_name])
    cost_info, sens_df, grid, base_cost_curve = derive_cost_sensitive_threshold(
        dev_df,
        y_dev[oof_mask],
        oof_preds[winner_name][oof_mask],
        certs_dev[oof_mask],
        fig_dir,
    )
    pol = cost_info["locked_baseline_policy"]
    tau_star = pol["tau_star_locked"]
    c_fn_musd = pol["c_fn_musd"]
    c_fp_musd = pol["c_fp_musd"]

    print(
        f"  Dev FDIC Median COST: ${cost_info['dev_fdic_cost_estimates']['dev_median_cost_musd']:.3f}M "
        f"(Median COST/QBFASSET: {cost_info['dev_fdic_cost_estimates']['dev_median_cost_to_qbfasset_pct']:.2f}%)"
    )
    print(
        f"  Locked Baseline Policy: C_FN=${c_fn_musd:.3f}M (25% median COST), C_FP=${c_fp_musd:.2f}M "
        f"(Ratio {pol['cost_ratio_fn_to_fp']:.1f}:1) -> Bayes tau={pol['tau_bayes_theoretical']:.4f}, "
        f"Locked Empirical OOF tau*={tau_star:.4f}"
    )

    cost_png = fig_dir / "part5_cost_threshold.png"
    plot_cost_threshold(grid, base_cost_curve, cost_info, sens_df, cost_png)

    # 3. Refit ONCE on full Development (1984Q1–2011Q4)
    print(f"\n[3/4] Refitting locked winner ({winner_name}) and Logistic Baseline ONCE on full Development...")
    final_candidates = build_model_candidates()
    winner_pipe = final_candidates[winner_name]
    baseline_pipe = final_candidates["LogisticRegression_Baseline"]

    t0 = time.perf_counter()
    winner_pipe.fit(X_dev, y_dev)
    winner_fit_s = round(time.perf_counter() - t0, 2)

    t1 = time.perf_counter()
    baseline_pipe.fit(X_dev, y_dev)
    baseline_fit_s = round(time.perf_counter() - t1, 2)
    print(f"  Refit complete: {winner_name} ({winner_fit_s:.1f}s), Logistic Baseline ({baseline_fit_s:.1f}s)")

    fi_png = fig_dir / "part5_feature_importance.png"
    top20_features = plot_feature_importance(winner_name, winner_pipe, fi_png)

    # 4. SINGLE LOCKED EVALUATION ON TEST (2013Q1–2025Q2) — NEVER RE-TUNED!
    print("\n[4/4] Evaluating ONCE on locked Test period (2013Q1–2025Q2)...")
    test_df = df_all.filter(pl.col("split") == "test")
    assert test_df["repdte_date"].min() == TEST_START_DATE, "Test start date mismatch!"
    assert test_df["repdte_date"].max() <= TEST_END_DATE, "Test exceeds 2025Q2 cutoff!"

    X_test = test_df.select(FEATURE_COLS).to_numpy().astype(np.float64)
    y_test = test_df["y_fail_4q"].to_numpy().astype(np.int8)
    certs_test = test_df["CERT"].to_numpy()
    n_test_failed_banks = int(test_df.filter(pl.col("y_fail_4q") == 1)["CERT"].n_unique())
    assert n_test_failed_banks >= 50, f"Test must contain >= 50 failed banks, found {n_test_failed_banks}"

    prob_test_winner = winner_pipe.predict_proba(X_test)[:, 1]
    prob_test_base = baseline_pipe.predict_proba(X_test)[:, 1]

    test_metrics_winner = evaluate_predictions(y_test, prob_test_winner)
    test_metrics_base = evaluate_predictions(y_test, prob_test_base)

    test_op_locked = evaluate_at_threshold(y_test, prob_test_winner, certs_test, tau_star, c_fn_musd, c_fp_musd)
    test_op_naive = evaluate_at_threshold(y_test, prob_test_winner, certs_test, 0.50, c_fn_musd, c_fp_musd)
    test_cost_saving_pct = round(
        100.0 * (test_op_naive["total_expected_cost_musd"] - test_op_locked["total_expected_cost_musd"])
        / max(1e-9, test_op_naive["total_expected_cost_musd"]),
        2,
    )

    # Diagnostic readout of high-profile 2023 regional bank failures in Test (post-hoc descriptive check only)
    notable_2023_certs = {24735: "Silicon Valley Bank", 57053: "Signature Bank", 59017: "First Republic Bank"}
    notable_2023_diag: list[dict[str, Any]] = []
    test_with_prob = test_df.with_columns(pl.Series("p_fail", prob_test_winner))
    for cert_id, bank_label in notable_2023_certs.items():
        sub_b = test_with_prob.filter((pl.col("CERT") == cert_id) & (pl.col("y_fail_4q") == 1)).sort("repdte_date")
        if sub_b.height > 0:
            max_p = float(sub_b["p_fail"].max())
            last_p = float(sub_b["p_fail"][-1])
            notable_2023_diag.append({
                "cert": cert_id,
                "name": bank_label,
                "last_pre_fail_repdte": str(sub_b["repdte_date"][-1]),
                "last_pre_fail_prob": round(last_p, 5),
                "max_4q_pre_fail_prob": round(max_p, 5),
                "flagged_at_locked_tau": bool(max_p >= tau_star),
            })

    pr_roc_png = fig_dir / "part5_pr_roc_curves.png"
    plot_pr_roc_curves(y_test, winner_name, prob_test_winner, prob_test_base, tau_star, pr_roc_png)

    test_results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "locked_split": {
            "dev_period": "1984Q1–2011Q4",
            "gap_4q": "2012Q1–2012Q4",
            "test_period": "2013Q1–2025Q2",
            "dev_rows": int(len(y_dev)),
            "test_rows": int(len(y_test)),
            "test_positive_rows": int(np.sum(y_test)),
            "test_base_rate_pct": round(float(np.mean(y_test) * 100.0), 4),
            "test_unique_failed_banks": n_test_failed_banks,
        },
        "cv_model_summaries": model_summaries,
        "locked_winner_model": winner_name,
        "full_dev_fit_time_s": {
            winner_name: winner_fit_s,
            "LogisticRegression_Baseline": baseline_fit_s,
        },
        "cost_threshold_calibration": cost_info,
        "single_shot_test_evaluation": {
            "evaluated_exactly_once": True,
            "winner_metrics": test_metrics_winner,
            "baseline_logistic_metrics": test_metrics_base,
            "winner_at_locked_tau_star": test_op_locked,
            "winner_at_naive_050": test_op_naive,
            "test_cost_reduction_vs_naive_050_pct": test_cost_saving_pct,
        },
        "top20_feature_importance_dev": top20_features,
        "notable_2023_regional_banks_diagnostic": notable_2023_diag,
    }
    test_json = fig_dir / "part5_test_results.json"
    test_json.write_text(json.dumps(test_results, indent=2), encoding="utf-8")

    print("\n" + "=" * 76)
    print("SINGLE-SHOT LOCKED TEST RESULTS (2013Q1–2025Q2 | 277,172 rows | 78 failed banks)")
    print("=" * 76)
    print(f"  {winner_name:<28} | PR-AUC: {test_metrics_winner['pr_auc']:.4f} | ROC-AUC: {test_metrics_winner['roc_auc']:.4f} | "
          f"R@1%: {test_metrics_winner['recall_at_top_1pct']:.3f} | R@5%: {test_metrics_winner['recall_at_top_5pct']:.3f} | "
          f"Brier: {test_metrics_winner['brier_score']:.5f}")
    print(f"  {'LogisticRegression_Baseline':<28} | PR-AUC: {test_metrics_base['pr_auc']:.4f} | ROC-AUC: {test_metrics_base['roc_auc']:.4f} | "
          f"R@1%: {test_metrics_base['recall_at_top_1pct']:.3f} | R@5%: {test_metrics_base['recall_at_top_5pct']:.3f} | "
          f"Brier: {test_metrics_base['brier_score']:.5f}")
    print("-" * 76)
    print(
        f"  Locked Alarm (tau*={tau_star:.4f}): Recall={test_op_locked['recall']:.3f} "
        f"(Banks caught: {test_op_locked['unique_failed_banks_caught']}/{test_op_locked['unique_failed_banks_total']} = "
        f"{test_op_locked['bank_level_recall']*100:.1f}%), Precision={test_op_locked['precision']:.3f}, "
        f"Alert Rate={test_op_locked['alert_rate_pct']:.2f}%, "
        f"Expected Cost=${test_op_locked['total_expected_cost_musd']:.1f}M "
        f"({test_cost_saving_pct:+.1f}% vs naive tau=0.50: ${test_op_naive['total_expected_cost_musd']:.1f}M)"
    )
    if notable_2023_diag:
        print("  2023 Regional Bank Stress Diagnostic (purely post-hoc):")
        for d in notable_2023_diag:
            print(f"    {d['name']:<22} (CERT {d['cert']}): last pre-fail {d['last_pre_fail_repdte']} "
                  f"p={d['last_pre_fail_prob']:.4f}, max 4Q p={d['max_4q_pre_fail_prob']:.4f} "
                  f"-> {'FLAGGED' if d['flagged_at_locked_tau'] else 'missed (non-CAMELS run risk)'}")
    print("\nSaved Part 5 outputs:")
    print(f"  - {cv_csv}")
    print(f"  - {fig_dir / 'part5_cost_threshold.csv'}")
    print(f"  - {cost_png}")
    print(f"  - {test_json}")
    print(f"  - {pr_roc_png}")
    print(f"  - {fi_png}")
    print("=" * 76)

    del df_all, dev_df, test_df, X_dev, X_test
    gc.collect()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_part5_modelling(args.features_path, args.fig_dir)


if __name__ == "__main__":
    main()
