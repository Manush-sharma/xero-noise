from __future__ import annotations
import math
from typing import Any
import numpy as np
import pandas as pd
from .loader import infer_logical_type


def _safe_num(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return None if (math.isnan(f) or math.isinf(f)) else round(f, 4)


def _has_mixed_types(series: pd.Series) -> bool:
    """Detect object columns mixing numeric-like strings and non-numeric text."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    sample = series.dropna().astype(str).str.strip().head(500)
    if len(sample) < 5:
        return False
    coerced = pd.to_numeric(sample, errors="coerce")
    num_ratio = float(coerced.notna().mean())
    return 0.15 <= num_ratio <= 0.85


def _numeric_stats(series: pd.Series) -> dict[str, Any]:
    clean = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    if clean.empty:
        return {}
    q25, median, q75 = clean.quantile([0.25, 0.50, 0.75]).tolist()
    iqr = q75 - q25
    outliers = int(((clean < q25 - 1.5 * iqr) | (clean > q75 + 1.5 * iqr)).sum())
    return {
        "mean": _safe_num(clean.mean()),
        "median": _safe_num(median),
        "std": _safe_num(clean.std(ddof=1)) if len(clean) > 1 else 0.0,
        "min": _safe_num(clean.min()),
        "q25": _safe_num(q25),
        "q75": _safe_num(q75),
        "max": _safe_num(clean.max()),
        "skewness": _safe_num(clean.skew()) if len(clean) > 2 else 0.0,
        "iqr_outlier_count": outliers,
    }


def _categorical_stats(series: pd.Series) -> dict[str, Any]:
    non_null = series.dropna().astype(str)
    total = len(non_null)
    if total == 0:
        return {"top_values": [], "rare_category_count": 0}
    vc = non_null.value_counts()
    top_values = [
        {"value": str(k), "count": int(v), "pct": round((v / total) * 100, 2)}
        for k, v in vc.head(5).items()
    ]
    rare_count = int((vc / total < 0.01).sum())
    return {"top_values": top_values, "rare_category_count": rare_count}

def profile_dataframe(
    df: pd.DataFrame, exact_row_limit: int = 100_000
) -> dict[str, Any]:
    """Generate overview, per-column profiles, quality flags & quality score."""
    row_count = int(len(df))
    col_count = int(len(df.columns))
    sampled = row_count > exact_row_limit
    work = df.sample(n=exact_row_limit, random_state=42) if sampled else df
    duplicate_rows = int(work.duplicated().sum())
    total_cells = max(len(work) * max(col_count, 1), 1)
    missing_cells = int(work.isna().sum().sum())
    completeness_pct = round((1.0 - missing_cells / total_cells) * 100, 2)
    memory_bytes = int(df.memory_usage(deep=True).sum())
    dataset_flags: list[str] = []
    if duplicate_rows > 0:
        dataset_flags.append(f"duplicate_rows:{duplicate_rows}")
    columns_profile: list[dict[str, Any]] = []
    constant_cols = 0
    mixed_cols = 0
    for col in work.columns:
        s = work[col]
        null_count = int(s.isna().sum())
        null_pct = round((null_count / max(len(work), 1)) * 100, 2)
        distinct_count = int(s.nunique(dropna=True))
        non_null_count = len(work) - null_count
        logical_type = infer_logical_type(s)
        flags: list[str] = []
        if null_pct >= 20.0:
            flags.append("high_missingness")
        if distinct_count <= 1:
            flags.append("constant_column")
            constant_cols += 1
        if logical_type == "identifier":
            flags.append("likely_identifier")
        if logical_type in {"category", "string"} and distinct_count > 50:
            flags.append("high_cardinality")
        if _has_mixed_types(s):
            flags.append("mixed_types")
            mixed_cols += 1
        samples = [
            v.item() if hasattr(v, "item") else str(v)
            for v in s.dropna().head(5).tolist()
        ]
        col_entry: dict[str, Any] = {
            "name": str(col),
            "inferred_type": logical_type,
            "null_count": null_count,
            "null_pct": null_pct,
            "distinct_count": distinct_count,
            "cardinality_ratio": round(distinct_count / max(non_null_count, 1), 4),
            "sample_values": samples,
            "flags": flags,
        }
        if logical_type in {"integer", "float"}:
            col_entry["numeric_stats"] = _numeric_stats(s)
        elif logical_type == "datetime":
            dt = pd.to_datetime(s, errors="coerce").dropna()
            if not dt.empty:
                col_entry["date_stats"] = {
                    "min_date": dt.min().isoformat(),
                    "max_date": dt.max().isoformat(),
                    "span_days": int((dt.max() - dt.min()).days),
                }
        else:
            col_entry["categorical_stats"] = _categorical_stats(s)
        columns_profile.append(col_entry)
    dup_pct = (duplicate_rows / max(len(work), 1)) * 100
    quality_score = round(
        max(0.0, completeness_pct - 0.5 * dup_pct - 2.0 * constant_cols - 3.0 * mixed_cols),
        1,
    )
    return {
        "overview": {
            "row_count": row_count,
            "column_count": col_count,
            "memory_bytes": memory_bytes,
            "duplicate_rows": duplicate_rows,
            "missing_cells": missing_cells,
            "completeness_pct": completeness_pct,
            "quality_score": quality_score,
            "score_formula": "completeness% - 0.5*dup% - 2*constant_cols - 3*mixed_cols",
            "sampled": sampled,
            "dataset_flags": dataset_flags,
        },
        "columns": columns_profile,
    }