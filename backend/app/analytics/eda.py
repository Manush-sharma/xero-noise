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
