from io import BytesIO

import pandas as pd
import pytest

from app.data_processing.loader import (
    DatasetValidationError,
    _df_preview_rows,
    infer_logical_type,
    load_dataset,
    validate_file_bytes,
)


def _make_xlsx_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    """Build a real multi-sheet .xlsx file in memory without touching disk."""
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    return buf.getvalue()


def test_load_csv_utf8_and_preview():
    raw = b" name ,age,score\nAlice,30,95.5\nBob,,88.0\n"
    result = load_dataset(raw, "people.csv")
    assert result["row_count"] == 2
    assert result["column_count"] == 3
    assert list(result["df"].columns) == ["name", "age", "score"]
    assert result["delimiter"] == ","
    assert result["encoding"] == "utf-8"
    assert result["warnings"] == []
    assert result["sheet_names"] == []
    assert result["selected_sheet"] is None
    # NaN in Pandas must become JSON-safe None in preview_rows
    assert result["preview_rows"][1]["age"] is None
    assert len(result["inferred_schema"]) == 3


def test_load_tsv_uses_tab_delimiter():
    raw = b"id\tregion\tamount\n1\tNorth\t10.5\n2\tSouth\t20.0\n"
    result = load_dataset(raw, "orders.tsv")
    assert result["delimiter"] == "\t"
    assert result["row_count"] == 2
    assert list(result["df"].columns) == ["id", "region", "amount"]


def test_load_semicolon_csv_and_latin1_warning():
    raw = "city;revenue\nS\xe3o Paulo;1200\nParis;950\n".encode("latin-1")
    result = load_dataset(raw, "sales.csv")
    assert result["delimiter"] == ";"
    assert result["encoding"] == "latin-1"
    assert len(result["warnings"]) == 1
    assert "latin-1" in result["warnings"][0]
    assert result["df"]["city"].iloc[0] == "S\xe3o Paulo"


def test_load_multisheet_xlsx_selects_requested_sheet():
    xlsx = _make_xlsx_bytes(
        {
            "Summary": pd.DataFrame({"k": [1], "v": [10]}),
            "Orders": pd.DataFrame({"order_id": [101, 102], "total": [50.0, 75.5]}),
        }
    )
    result = load_dataset(xlsx, "report.xlsx", sheet_name="Orders")
    assert result["sheet_names"] == ["Summary", "Orders"]
    assert result["selected_sheet"] == "Orders"
    assert result["encoding"] == "binary-xlsx"
    assert result["delimiter"] is None
    assert result["row_count"] == 2
    assert list(result["df"].columns) == ["order_id", "total"]


def test_load_xlsx_defaults_to_first_sheet_and_rejects_missing_sheet():
    xlsx = _make_xlsx_bytes({"SheetA": pd.DataFrame({"a": [1, 2]})})
    result = load_dataset(xlsx, "single.xlsx")
    assert result["selected_sheet"] == "SheetA"
    with pytest.raises(DatasetValidationError, match="not found"):
        load_dataset(xlsx, "single.xlsx", sheet_name="DoesNotExist")


def test_infer_logical_type_variants():
    assert infer_logical_type(pd.Series(range(1, 25))) == "identifier"
    assert infer_logical_type(pd.Series([1, 2, 2, 3, 4])) == "integer"
    assert infer_logical_type(pd.Series([1.5, 2.5, 3.5])) == "float"
    assert infer_logical_type(pd.Series([True, False, True])) == "boolean"
    assert infer_logical_type(pd.Series(["yes", "no", "yes"])) == "boolean"
    assert infer_logical_type(pd.Series(["2026-01-01", "2026-01-02"])) == "datetime"
    assert infer_logical_type(pd.Series(["north", "south", "north"])) == "categorical"
    assert infer_logical_type(pd.Series([f"unique_text_{i}" for i in range(25)])) == "identifier"
    assert infer_logical_type(pd.Series([None, None], dtype="object")) == "string"


def test_df_preview_rows_handles_non_finite_and_dates():
    df = pd.DataFrame(
        {
            "val": [1.0, float("inf"), float("-inf"), None],
            "ts": pd.to_datetime(["2026-01-01", "2026-01-02", None, "2026-01-04"]),
        }
    )
    rows = _df_preview_rows(df, n=4)
    assert rows[0]["val"] == 1.0
    assert rows[1]["val"] is None
    assert rows[2]["val"] is None
    assert rows[3]["val"] is None
    assert rows[0]["ts"].startswith("2026-01-01")
    assert rows[2]["ts"] is None


@pytest.mark.parametrize(
    "raw,name,expected_ext",
    [
        (b"a,b\n1,2\n", "ok.csv", ".csv"),
        (b"a\tb\n1\t2\n", "ok.tsv", ".tsv"),
        (b"PK\x03\x04\x00\x00binaryzip", "ok.xlsx", ".xlsx"),
    ],
)
def test_validate_file_bytes_accepts_valid_inputs(raw: bytes, name: str, expected_ext: str):
    assert validate_file_bytes(raw, name) == expected_ext


@pytest.mark.parametrize(
    "raw,name",
    [
        (b"", "empty.csv"),
        (b"a,b\n1,2", "bad.exe"),
        (b"not-a-zip", "fake.xlsx"),
        (b"a,b\x00\n1,2", "binary.csv"),
    ],
)
def test_validate_file_bytes_rejects_bad_inputs(raw: bytes, name: str):
    with pytest.raises(DatasetValidationError):
        validate_file_bytes(raw, name)


def test_load_dataset_enforces_limits_and_empty_rows():
    raw = b"a,b\n1,2\n3,4\n5,6\n"
    with pytest.raises(DatasetValidationError, match="limit"):
        load_dataset(raw, "small.csv", max_bytes=5)
    with pytest.raises(DatasetValidationError, match="Row count"):
        load_dataset(raw, "rows.csv", max_rows=2)
    with pytest.raises(DatasetValidationError, match="Column count"):
        load_dataset(raw, "cols.csv", max_cols=1)
    with pytest.raises(DatasetValidationError, match="no rows or columns"):
        load_dataset(b"a,b\n", "header_only.csv")
