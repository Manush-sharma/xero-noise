from __future__ import annotations
from typing import Any, Callable
import numpy as np
import pandas as pd


class CleaningOperationError(ValueError):
    """Raised when a cleaning operation or its parameters are invalid."""


def _op_drop_missing_rows(df: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    cols = params.get("columns")
    new_df = df.dropna(subset=cols).copy()
    removed = len(df) - len(new_df)
    return new_df, f"Dropped {removed} rows with missing values."


def _op_drop_columns(df: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    cols = params.get("columns") or []
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise CleaningOperationError(f"Columns not found: {missing}")
    return df.drop(columns=cols).copy(), f"Dropped columns: {cols}."


def _op_impute_missing(df: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    col = params.get("column")
    strategy = params.get("strategy", "median")
    if col not in df.columns:
        raise CleaningOperationError(f"Column '{col}' not found.")
    new_df = df.copy()
    nulls_before = int(new_df[col].isna().sum())
    if strategy == "mean":
        fill_val = float(pd.to_numeric(new_df[col], errors="raise").mean())
    elif strategy == "median":
        fill_val = float(pd.to_numeric(new_df[col], errors="raise").median())
    elif strategy == "mode":
        modes = new_df[col].dropna().mode()
        if modes.empty:
            raise CleaningOperationError(f"Cannot compute mode for all-null '{col}'.")
        fill_val = modes.iloc[0]
    elif strategy == "constant":
        if "fill_value" not in params:
            raise CleaningOperationError("'fill_value' is required for constant strategy.")
        fill_val = params["fill_value"]
    else:
        raise CleaningOperationError(f"Unsupported imputation strategy '{strategy}'.")
    new_df[col] = new_df[col].fillna(fill_val)
    return new_df, f"Imputed {nulls_before} missing values in '{col}' using {strategy}."


def _op_drop_duplicates(df: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    subset = params.get("subset")
    keep = params.get("keep", "first")
    new_df = df.drop_duplicates(subset=subset, keep=keep).copy()
    removed = len(df) - len(new_df)
    return new_df, f"Removed {removed} duplicate rows."

def _op_cast_type(df: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    col = params.get("column")
    target = params.get("target_type")
    if col not in df.columns:
        raise CleaningOperationError(f"Column '{col}' not found.")
    new_df = df.copy()
    orig_nulls = int(new_df[col].isna().sum())
    if target == "float":
        new_df[col] = pd.to_numeric(new_df[col], errors="coerce")
    elif target == "integer":
        new_df[col] = pd.to_numeric(new_df[col], errors="coerce").round().astype("Int64")
    elif target == "datetime":
        new_df[col] = pd.to_datetime(new_df[col], errors="coerce")
    elif target == "string":
        new_df[col] = new_df[col].astype("string")
    elif target == "boolean":
        mapping = {
            "true": True, "1": True, "yes": True,
            "false": False, "0": False, "no": False,
        }
        new_df[col] = new_df[col].astype(str).str.strip().str.lower().map(mapping)
    else:
        raise CleaningOperationError(f"Unsupported target_type '{target}'.")
    failed = max(0, int(new_df[col].isna().sum()) - orig_nulls)
    return new_df, f"Cast '{col}' to {target} ({failed} values coerced to null)."


def _op_trim_text(df: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    col = params.get("column")
    case = params.get("case", "none")  # none | lower | upper | title
    if col not in df.columns:
        raise CleaningOperationError(f"Column '{col}' not found.")
    new_df = df.copy()
    s = new_df[col].astype("string").str.strip()
    if case == "lower":
        s = s.str.lower()
    elif case == "upper":
        s = s.str.upper()
    elif case == "title":
        s = s.str.title()
    new_df[col] = s
    return new_df, f"Trimmed whitespace on '{col}' (case={case})."


def _op_flag_outliers(df: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    col = params.get("column")
    method = params.get("method", "iqr")  # iqr | zscore
    if col not in df.columns:
        raise CleaningOperationError(f"Column '{col}' not found.")
    new_df = df.copy()
    s = pd.to_numeric(new_df[col], errors="raise")
    if method == "iqr":
        q25, q75 = s.quantile([0.25, 0.75]).tolist()
        iqr = q75 - q25
        mask = (s < q25 - 1.5 * iqr) | (s > q75 + 1.5 * iqr)
    elif method == "zscore":
        std = float(s.std(ddof=1))
        mask = pd.Series(False, index=s.index) if std == 0 else ((s - s.mean()).abs() / std > 3.0)
    else:
        raise CleaningOperationError("method must be 'iqr' or 'zscore'.")
    flag_col = f"{col}_is_outlier"
    new_df[flag_col] = mask.fillna(False).astype(bool)
    flagged = int(new_df[flag_col].sum())
    return new_df, f"Flagged {flagged} outliers in '{flag_col}' ({method}, 0 deleted)."


OPERATIONS: dict[
    str, Callable[[pd.DataFrame, dict[str, Any]], tuple[pd.DataFrame, str]]
] = {
    "drop_missing_rows": _op_drop_missing_rows,
    "drop_columns": _op_drop_columns,
    "impute_missing": _op_impute_missing,
    "drop_duplicates": _op_drop_duplicates,
    "cast_type": _op_cast_type,
    "trim_text": _op_trim_text,
    "flag_outliers": _op_flag_outliers,
}

def apply_cleaning_step(
    df: pd.DataFrame, operation: str, params: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Run a single cleaning step without mutating df; return new df & diff."""
    if operation not in OPERATIONS:
        raise CleaningOperationError(f"Unknown operation '{operation}'.")
    params = params or {}
    rows_before, cols_before = df.shape
    nulls_before = int(df.isna().sum().sum())
    new_df, summary = OPERATIONS[operation](df, params)
    rows_after, cols_after = new_df.shape
    nulls_after = int(new_df.isna().sum().sum())
    return {
        "df": new_df,
        "preview": {
            "rows_before": rows_before,
            "rows_after": rows_after,
            "cols_before": cols_before,
            "cols_after": cols_after,
            "nulls_before": nulls_before,
            "nulls_after": nulls_after,
            "summary": summary,
        },
        "log_entry": {"operation": operation, "params": params, "summary": summary},
    }


def apply_cleaning_pipeline(
    df: pd.DataFrame, steps: list[dict[str, Any]]
) -> dict[str, Any]:
    """Replay a list of transformation steps in order for reproducibility."""
    current = df.copy()
    history: list[dict[str, Any]] = []
    for step in steps:
        res = apply_cleaning_step(current, step["operation"], step.get("params"))
        current = res["df"]
        history.append(res["log_entry"])
    return {"df": current, "history": history}


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_for_csv_export(df: pd.DataFrame) -> pd.DataFrame:
    """Neutralize spreadsheet formula injection in string cells before CSV/XLSX export."""
    safe_df = df.copy()
    for col in safe_df.select_dtypes(include=["object", "string", "category"]).columns:
        safe_df[col] = safe_df[col].map(
            lambda v: f"'{v}" if isinstance(v, str) and v.startswith(_FORMULA_PREFIXES) else v
        )
    return safe_df