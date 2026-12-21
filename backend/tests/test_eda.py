import base64
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from app.analytics.eda import (
    _safe_float,
    bivariate_crosstab,
    bivariate_grouped_box,
    bivariate_scatter,
    univariate_categorical,
    univariate_numeric,
)


def _assert_valid_plotly_spec(spec: dict, expected_title: str) -> None:
    assert isinstance(spec, dict)
    assert "data" in spec and len(spec["data"]) >= 1
    assert "layout" in spec
    assert spec["layout"]["title"]["text"] == expected_title
    assert spec["layout"]["margin"] == {"l": 40, "r": 20, "t": 50, "b": 40}
    assert spec["layout"]["font"] == {"family": "Inter, Arial, sans-serif", "size": 12}
    # Ensure strict JSON compatibility (no NaN/Inf values)
    json.dumps(spec, allow_nan=False)


# ---------------------------------------------------------------------------
# _safe_float
# ---------------------------------------------------------------------------


def test_safe_float_handles_special_and_normal_values():
    assert _safe_float(None) is None
    assert _safe_float(np.nan) is None
    assert _safe_float(pd.NA) is None
    assert _safe_float(float("inf")) is None
    assert _safe_float(float("-inf")) is None
    assert _safe_float(3.1415926) == 3.1416
    assert _safe_float(5) == 5.0


# ---------------------------------------------------------------------------
# univariate_numeric
# ---------------------------------------------------------------------------


def test_univariate_numeric_summary_and_outliers():
    df = pd.DataFrame({"amount": [10.0, 12.0, 11.0, 13.0, 12.0, 100.0, np.nan]})

    result = univariate_numeric(df, "amount")

    assert result["column"] == "amount"
    summary = result["summary"]
    assert summary["count"] == 6
    assert summary["missing_count"] == 1
    assert summary["missing_pct"] == 14.29
    assert summary["min"] == 10.0
    assert summary["max"] == 100.0
    assert summary["median"] == 12.0
    assert summary["q25"] == 11.25
    assert summary["q75"] == 12.75
    assert summary["mean"] == round((10 + 12 + 11 + 13 + 12 + 100) / 6, 4)
    assert summary["std"] is not None and summary["std"] > 0
    assert summary["skewness"] is not None and summary["skewness"] > 0
    assert summary["iqr_outlier_count"] == 1

    _assert_valid_plotly_spec(result["plotly_spec"], "Distribution of amount")
    json.dumps(result, allow_nan=False)


def test_univariate_numeric_small_sample_edge_cases():
    single_df = pd.DataFrame({"x": [42.5]})
    single_res = univariate_numeric(single_df, "x")
    assert single_res["summary"]["count"] == 1
    assert single_res["summary"]["missing_count"] == 0
    assert single_res["summary"]["missing_pct"] == 0.0
    assert single_res["summary"]["std"] == 0.0
    assert single_res["summary"]["skewness"] == 0.0
    assert single_res["summary"]["iqr_outlier_count"] == 0

    pair_df = pd.DataFrame({"x": [10.0, 20.0]})
    pair_res = univariate_numeric(pair_df, "x")
    assert pair_res["summary"]["count"] == 2
    assert pair_res["summary"]["std"] > 0
    assert pair_res["summary"]["skewness"] == 0.0


def test_univariate_numeric_errors():
    df = pd.DataFrame(
        {
            "label": ["a", "b", "c"],
            "all_null": [np.nan, np.nan, np.nan],
        }
    )

    with pytest.raises(ValueError, match="not found"):
        univariate_numeric(df, "missing_col")

    with pytest.raises(ValueError, match="must be numeric"):
        univariate_numeric(df, "label")

    with pytest.raises(ValueError, match="only missing values"):
        univariate_numeric(df, "all_null")


# ---------------------------------------------------------------------------
# univariate_categorical
# ---------------------------------------------------------------------------


def test_univariate_categorical_counts_and_missing():
    df = pd.DataFrame({"region": ["North", "North", "South", None]})

    result = univariate_categorical(df, "region")

    assert result["column"] == "region"
    assert result["total_rows"] == 4
    assert result["unique_count"] == 3
    assert result["truncated_to_top_n"] is False

    by_name = {row["region"]: row for row in result["categories"]}
    assert by_name["North"] == {"region": "North", "count": 2, "pct": 50.0}
    assert by_name["South"] == {"region": "South", "count": 1, "pct": 25.0}
    assert by_name["(Missing)"] == {"region": "(Missing)", "count": 1, "pct": 25.0}

    _assert_valid_plotly_spec(result["plotly_spec"], "Top Categories in region")
    json.dumps(result, allow_nan=False)


def test_univariate_categorical_truncates_to_top_n():
    values = ["A"] * 5 + ["B"] * 4 + ["C"] * 3 + ["D"] * 2 + ["E"] * 1
    df = pd.DataFrame({"cat": values})

    result = univariate_categorical(df, "cat", top_n=3)

    assert result["total_rows"] == 15
    assert result["unique_count"] == 5
    assert result["truncated_to_top_n"] is True
    assert len(result["categories"]) == 4

    by_name = {row["cat"]: row for row in result["categories"]}
    assert by_name["A"]["count"] == 5
    assert by_name["B"]["count"] == 4
    assert by_name["C"]["count"] == 3
    assert by_name["Other"] == {"cat": "Other", "count": 3, "pct": 20.0}


def test_univariate_categorical_errors():
    df = pd.DataFrame({"cat": ["a", "b"]})
    with pytest.raises(ValueError, match="not found"):
        univariate_categorical(df, "unknown")

    empty_df = pd.DataFrame({"cat": pd.Series(dtype="object")})
    with pytest.raises(ValueError, match="empty"):
        univariate_categorical(empty_df, "cat")


# ---------------------------------------------------------------------------
# bivariate_scatter
# ---------------------------------------------------------------------------


def test_bivariate_scatter_positive_and_negative_correlation():
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, np.nan],
            "y_pos": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            "y_neg": [10.0, 8.0, 6.0, 4.0, 2.0, 0.0],
        }
    )

    pos = bivariate_scatter(df, "x", "y_pos")
    assert pos["x"] == "x"
    assert pos["y"] == "y_pos"
    assert pos["total_pairs"] == 5
    assert pos["plotted_points"] == 5
    assert pos["sampled"] is False
    assert pos["pearson_r"] == 1.0
    assert pos["spearman_rho"] == 1.0
    assert pos["caveat"] == "Association does not imply causation."
    _assert_valid_plotly_spec(pos["plotly_spec"], "y_pos vs. x")
    json.dumps(pos, allow_nan=False)

    neg = bivariate_scatter(df, "x", "y_neg")
    assert neg["pearson_r"] == -1.0
    assert neg["spearman_rho"] == -1.0


def test_bivariate_scatter_constant_column_returns_none_correlation():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [5.0, 5.0, 5.0]})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.filterwarnings("ignore", message="An input array is constant")
        result = bivariate_scatter(df, "x", "y")

    assert result["pearson_r"] is None
    assert result["spearman_rho"] is None
    json.dumps(result, allow_nan=False)


def _decode_plotly_array(values):
    """Support both Plotly 5 JSON lists and Plotly 6 binary-encoded arrays."""
    if isinstance(values, dict) and "bdata" in values and "dtype" in values:
        raw = base64.b64decode(values["bdata"])
        return np.frombuffer(raw, dtype=np.dtype(values["dtype"])).tolist()
    return list(values)


def test_bivariate_scatter_samples_when_exceeding_max_points():
    n = 100
    df = pd.DataFrame({"x": np.arange(n, dtype=float), "y": np.arange(n, dtype=float) * 2})

    res_1 = bivariate_scatter(df, "x", "y", max_points=25)
    res_2 = bivariate_scatter(df, "x", "y", max_points=25)

    assert res_1["total_pairs"] == n
    assert res_1["plotted_points"] == 25
    assert res_1["sampled"] is True
    x_1 = _decode_plotly_array(res_1["plotly_spec"]["data"][0]["x"])
    x_2 = _decode_plotly_array(res_2["plotly_spec"]["data"][0]["x"])
    assert len(x_1) == 25
    # Deterministic sampling via random_state=42
    assert x_1 == x_2


def test_bivariate_scatter_errors():
    df = pd.DataFrame({"x": [1.0, np.nan], "y": [2.0, 3.0]})

    with pytest.raises(ValueError, match="not found"):
        bivariate_scatter(df, "missing", "y")

    with pytest.raises(ValueError, match="not found"):
        bivariate_scatter(df, "x", "missing")

    with pytest.raises(ValueError, match="at least 2 non-null pairs"):
        bivariate_scatter(df, "x", "y")


# ---------------------------------------------------------------------------
# bivariate_grouped_box
# ---------------------------------------------------------------------------


def test_bivariate_grouped_box_limits_groups_and_drops_nulls():
    df = pd.DataFrame(
        {
            "value": [1, 2, 3, 4, 5, 6, 7, 8, np.nan],
            "group": ["A", "A", "A", "B", "B", "C", "C", "D", "E"],
        }
    )

    result = bivariate_grouped_box(df, "value", "group", max_groups=2)

    assert result["numeric_col"] == "value"
    assert result["group_col"] == "group"
    assert result["groups_shown"] == ["A", "B"]
    assert result["plotly_spec"]["layout"]["showlegend"] is False
    _assert_valid_plotly_spec(result["plotly_spec"], "value by group")
    json.dumps(result, allow_nan=False)


def test_bivariate_grouped_box_errors():
    df = pd.DataFrame({"value": [1, 2], "group": ["A", "B"]})

    with pytest.raises(ValueError, match="not found"):
        bivariate_grouped_box(df, "missing", "group")

    with pytest.raises(ValueError, match="not found"):
        bivariate_grouped_box(df, "value", "missing")


# ---------------------------------------------------------------------------
# bivariate_crosstab
# ---------------------------------------------------------------------------


def test_bivariate_crosstab_counts_percentages_and_missing():
    df = pd.DataFrame(
        {
            "plan": ["Free", "Free", "Pro", "Pro", None],
            "churned": ["Yes", "No", "No", "No", "Yes"],
        }
    )

    result = bivariate_crosstab(df, "plan", "churned")

    assert result["row_col"] == "plan"
    assert result["col_col"] == "churned"
    assert result["counts"]["Yes"]["Free"] == 1
    assert result["counts"]["No"]["Free"] == 1
    assert result["counts"]["Yes"]["Pro"] == 0
    assert result["counts"]["No"]["Pro"] == 2
    assert result["counts"]["Yes"]["(Missing)"] == 1

    # Row percentages sum to 100% for every row
    for row_key in ("Free", "Pro", "(Missing)"):
        row_sum = sum(result["row_percentages"][col][row_key] for col in ("No", "Yes"))
        assert row_sum == pytest.approx(100.0)

    assert result["row_percentages"]["No"]["Free"] == 50.0
    assert result["row_percentages"]["Yes"]["Free"] == 50.0
    assert result["row_percentages"]["No"]["Pro"] == 100.0
    assert result["plotly_spec"]["layout"]["barmode"] == "stack"
    _assert_valid_plotly_spec(result["plotly_spec"], "plan vs. churned")
    json.dumps(result, allow_nan=False)


def test_bivariate_crosstab_respects_top_n():
    df = pd.DataFrame(
        {
            "row_cat": ["R1"] * 4 + ["R2"] * 3 + ["R3"] * 1,
            "col_cat": ["C1"] * 4 + ["C2"] * 3 + ["C3"] * 1,
        }
    )

    result = bivariate_crosstab(df, "row_cat", "col_cat", top_n=2)

    kept_cols = set(result["counts"].keys())
    kept_rows = set(next(iter(result["counts"].values())).keys())
    assert kept_cols == {"C1", "C2"}
    assert kept_rows == {"R1", "R2"}


def test_bivariate_crosstab_errors():
    df = pd.DataFrame({"a": ["x", "y"], "b": ["m", "n"]})

    with pytest.raises(ValueError, match="not found"):
        bivariate_crosstab(df, "missing", "b")

    with pytest.raises(ValueError, match="not found"):
        bivariate_crosstab(df, "a", "missing")
