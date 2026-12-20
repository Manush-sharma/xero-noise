from __future__ import annotations
import json
import math
from typing import Any
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def _safe_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    val = float(value)
    return None if (math.isnan(val) or math.isinf(val)) else round(val, 4)


def _require_column(df: pd.DataFrame, column: str) -> None:
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in dataset.")


def _fig_to_spec(fig: go.Figure) -> dict[str, Any]:
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=40, r=20, t=50, b=40),
        font=dict(family="Inter, Arial, sans-serif", size=12),
    )
    return json.loads(fig.to_json())


def univariate_numeric(df: pd.DataFrame, column: str) -> dict[str, Any]:
    _require_column(df, column)
    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"Column '{column}' must be numeric.")
    total_rows = int(len(df))
    missing_count = int(df[column].isna().sum())
    clean = df[column].dropna().astype(float)
    if clean.empty:
        raise ValueError(f"Column '{column}' contains only missing values.")
    q25, median, q75 = clean.quantile([0.25, 0.50, 0.75]).tolist()
    iqr = q75 - q25
    lower_fence = q25 - 1.5 * iqr
    upper_fence = q75 + 1.5 * iqr
    outlier_count = int(((clean < lower_fence) | (clean > upper_fence)).sum())
    fig = px.histogram(
        clean.to_frame(name=column),
        x=column,
        marginal="box",
        nbins=min(40, max(10, int(np.sqrt(len(clean))))),
        title=f"Distribution of {column}",
        color_discrete_sequence=["#2563EB"],
    )
    return {
        "column": column,
        "summary": {
            "count": int(len(clean)),
            "missing_count": missing_count,
            "missing_pct": (
                round((missing_count / total_rows) * 100, 2) if total_rows else 0.0
            ),
            "mean": _safe_float(clean.mean()),
            "std": _safe_float(clean.std(ddof=1)) if len(clean) > 1 else 0.0,
            "min": _safe_float(clean.min()),
            "q25": _safe_float(q25),
            "median": _safe_float(median),
            "q75": _safe_float(q75),
            "max": _safe_float(clean.max()),
            "skewness": _safe_float(clean.skew()) if len(clean) > 2 else 0.0,
            "iqr_outlier_count": outlier_count,
        },
        "plotly_spec": _fig_to_spec(fig),
    }


def univariate_categorical(
    df: pd.DataFrame, column: str, top_n: int = 15
) -> dict[str, Any]:
    _require_column(df, column)
    total_rows = int(len(df))
    if total_rows == 0:
        raise ValueError("Dataset is empty.")
    series = df[column].astype("object").where(df[column].notna(), "(Missing)").astype(str)
    counts = series.value_counts()
    unique_count = int(len(counts))
    if len(counts) > top_n:
        top_counts = counts.iloc[:top_n]
        other_sum = int(counts.iloc[top_n:].sum())
        plot_series = pd.concat([top_counts, pd.Series({"Other": other_sum})])
    else:
        plot_series = counts
    chart_df = pd.DataFrame({
        column: plot_series.index.tolist(),
        "count": [int(v) for v in plot_series.values],
    })
    chart_df["pct"] = (chart_df["count"] / total_rows * 100).round(2)
    fig = px.bar(
        chart_df.iloc[::-1],
        x="count",
        y=column,
        orientation="h",
        text="pct",
        title=f"Top Categories in {column}",
        color_discrete_sequence=["#0D9488"],
    )
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    return {
        "column": column,
        "total_rows": total_rows,
        "unique_count": unique_count,
        "truncated_to_top_n": unique_count > top_n,
        "categories": chart_df.to_dict(orient="records"),
        "plotly_spec": _fig_to_spec(fig),
    }


def bivariate_scatter(
    df: pd.DataFrame, x_col: str, y_col: str, max_points: int = 5000
) -> dict[str, Any]:
    _require_column(df, x_col)
    _require_column(df, y_col)
    pair = df[[x_col, y_col]].dropna()
    if len(pair) < 2:
        raise ValueError("Need at least 2 non-null pairs for scatter analysis.")
    total_pairs = int(len(pair))
    sampled = total_pairs > max_points
    plot_df = pair.sample(n=max_points, random_state=42) if sampled else pair
    pearson_r = _safe_float(pair[x_col].corr(pair[y_col], method="pearson"))
    spearman_rho = _safe_float(pair[x_col].corr(pair[y_col], method="spearman"))
    fig = px.scatter(
        plot_df, x=x_col, y=y_col, opacity=0.65,
        title=f"{y_col} vs. {x_col}",
        color_discrete_sequence=["#2563EB"],
    )
    return {
        "x": x_col, "y": y_col,
        "total_pairs": total_pairs,
        "plotted_points": int(len(plot_df)),
        "sampled": sampled,
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "caveat": "Association does not imply causation.",
        "plotly_spec": _fig_to_spec(fig),
    }


def bivariate_grouped_box(
    df: pd.DataFrame, numeric_col: str, group_col: str, max_groups: int = 10
) -> dict[str, Any]:
    _require_column(df, numeric_col)
    _require_column(df, group_col)
    sub = df[[numeric_col, group_col]].dropna()
    top_groups = sub[group_col].astype(str).value_counts().head(max_groups).index
    sub = sub[sub[group_col].astype(str).isin(top_groups)].copy()
    sub[group_col] = sub[group_col].astype(str)
    fig = px.box(
        sub, x=group_col, y=numeric_col,
        title=f"{numeric_col} by {group_col}",
        color=group_col,
    )
    fig.update_layout(showlegend=False)
    return {
        "numeric_col": numeric_col,
        "group_col": group_col,
        "groups_shown": top_groups.tolist(),
        "plotly_spec": _fig_to_spec(fig),
    }


def bivariate_crosstab(
    df: pd.DataFrame, row_col: str, col_col: str, top_n: int = 10
) -> dict[str, Any]:
    _require_column(df, row_col)
    _require_column(df, col_col)
    sub = df[[row_col, col_col]].fillna("(Missing)").astype(str)
    keep_rows = sub[row_col].value_counts().head(top_n).index
    keep_cols = sub[col_col].value_counts().head(top_n).index
    sub = sub[sub[row_col].isin(keep_rows) & sub[col_col].isin(keep_cols)]
    counts = pd.crosstab(sub[row_col], sub[col_col])
    pcts = pd.crosstab(sub[row_col], sub[col_col], normalize="index").round(4) * 100
    long_df = counts.reset_index().melt(id_vars=row_col, var_name=col_col, value_name="count")
    fig = px.bar(
        long_df, x=row_col, y="count", color=col_col, barmode="stack",
        title=f"{row_col} vs. {col_col}",
    )
    return {
        "row_col": row_col, "col_col": col_col,
        "counts": counts.to_dict(),
        "row_percentages": pcts.to_dict(),
        "plotly_spec": _fig_to_spec(fig),
    }
