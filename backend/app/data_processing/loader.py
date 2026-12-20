from __future__ import annotations
import csv
import io
import math
from pathlib import Path
from typing import Any
import pandas as pd

ALLOWED_EXTENSIONS = {".csv", ".tsv", ".xlsx"}
DEFAULT_MAX_BYTES = 25 * 1024 * 1024  # 25 MB
DEFAULT_MAX_ROWS = 200_000
DEFAULT_MAX_COLS = 200

CANDIDATE_ENCODINGS = ("utf-8", "utf-16", "latin-1", "cp1252")


class DatasetValidationError(ValueError):
    """Raised when a dataset fails validation checks."""


def validate_file_bytes(
    file_bytes: bytes,
    filename: str,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> str:
    """Validate upload size, extension, and basic file signature."""
    if not file_bytes:
        raise DatasetValidationError("Uploaded file is empty.")
    if len(file_bytes) > max_bytes:
        mb = round(max_bytes / (1024 * 1024), 1)
        raise DatasetValidationError(f"Uploaded file exceeds {mb} MB limit.")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DatasetValidationError(
            f"Unsupported extension '{ext}'. Allowed extensions are {ALLOWED_EXTENSIONS}."
        )
    if ext == ".xlsx":
        # Modern .xlsx files are ZIP archives starting with PK\x03\x04
        if not file_bytes.startswith(b"PK\x03\x04"):
            raise DatasetValidationError("Invalid .xlsx file header.")
    else:
        # CSV/TSV text files must not contain raw binary NUL bytes
        if b"\x00" in file_bytes[:8192]:
            raise DatasetValidationError("Text dataset contains binary NUL bytes.")
    return ext


def _decode_csv_text(file_bytes: bytes) -> tuple[str, str, list[str]]:
    """Decode CSV bytes with fallback encodings and return warnings."""
    warnings: list[str] = []
    for enc in CANDIDATE_ENCODINGS:
        if enc == "utf-16" and not file_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
            continue
        try:
            text = file_bytes.decode(enc)
            if enc in {"cp1252", "latin-1"}:
                warnings.append(f"Decoded using fallback encoding '{enc}'.")
            return text, enc, warnings
        except UnicodeDecodeError:
            continue
    raise DatasetValidationError("Unable to decode file as UTF-8 or Latin-1.")


def _detect_delimiter(sample_text: str, ext: str) -> str:
    if ext == ".tsv":
        return "\t"
    try:
        dialect = csv.Sniffer().sniff(sample_text[:4096], delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        return ","


def infer_logical_type(series: pd.Series) -> str:
    """Infer a XeroNoise logical type for a column."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        non_null = series.dropna()
        if len(non_null) >= 20 and non_null.nunique() == len(non_null):
            return "identifier"
        return "integer"
    if pd.api.types.is_float_dtype(series):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return "string"
    # Check if text column actually stores booleans or dates
    lowered = set(non_null.str.lower().unique())
    if lowered.issubset({"true", "false", "yes", "no", "0", "1"}) and len(lowered) <= 2:
        return "boolean"
    parsed_dates = pd.to_datetime(non_null.head(100), errors="coerce", format="mixed")
    if parsed_dates.notna().mean() >= 0.85:
        return "datetime"
    n_unique = non_null.nunique()
    if len(non_null) >= 20 and n_unique == len(non_null):
        return "identifier"
    if n_unique <= 30 or (n_unique / max(len(non_null), 1)) <= 0.25:
        return "categorical"
    return "string"


def _df_preview_rows(df: pd.DataFrame, n: int = 20) -> list[dict[str, Any]]:
    """Convert top n rows into JSON-safe Python dicts (NaN/NaT -> None)."""
    records = []
    for raw_row in df.head(n).to_dict(orient="records"):
        clean_row: dict[str, Any] = {}
        for k, v in raw_row.items():
            if v is None or pd.isna(v):
                clean_row[str(k)] = None
            elif isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                clean_row[str(k)] = None
            elif hasattr(v, "isoformat"):
                clean_row[str(k)] = v.isoformat()
            elif hasattr(v, "item"):
                clean_row[str(k)] = v.item()
            else:
                clean_row[str(k)] = v
        records.append(clean_row)
    return records


def load_dataset(
    file_bytes: bytes,
    filename: str,
    sheet_name: str | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_rows: int = DEFAULT_MAX_ROWS,
    max_cols: int = DEFAULT_MAX_COLS,
) -> dict[str, Any]:
    """Validate, parse CSV/TSV/XLSX bytes, infer schema, and return preview."""
    ext = validate_file_bytes(file_bytes, filename, max_bytes=max_bytes)
    warnings: list[str] = []
    sheet_names: list[str] = []
    selected_sheet: str | None = None
    encoding = "binary-xlsx"
    delimiter: str | None = None
    if ext == ".xlsx":
        excel = pd.ExcelFile(io.BytesIO(file_bytes), engine="openpyxl")
        sheet_names = [str(s) for s in excel.sheet_names]
        if not sheet_names:
            raise DatasetValidationError("Workbook contains no sheets.")
        selected_sheet = sheet_name or sheet_names[0]
        if selected_sheet not in sheet_names:
            raise DatasetValidationError(f"Sheet '{selected_sheet}' not found.")
        df = excel.parse(selected_sheet)
    else:
        text, encoding, enc_warnings = _decode_csv_text(file_bytes)
        warnings.extend(enc_warnings)
        delimiter = _detect_delimiter(text, ext)
        df = pd.read_csv(io.StringIO(text), sep=delimiter, on_bad_lines="warn")
    # Normalize column names to trimmed strings
    df.columns = [str(c).strip() or f"column_{i}" for i, c in enumerate(df.columns)]
    if df.empty or len(df.columns) == 0:
        raise DatasetValidationError("Parsed dataset has no rows or columns.")
    if len(df) > max_rows:
        raise DatasetValidationError(f"Row count {len(df)} exceeds {max_rows}.")
    if len(df.columns) > max_cols:
        raise DatasetValidationError(f"Column count {len(df.columns)} > {max_cols}.")
    schema = [
        {"name": c, "logical_type": infer_logical_type(df[c]), "dtype": str(df[c].dtype)}
        for c in df.columns
    ]
    return {
        "df": df,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "sheet_names": sheet_names,
        "selected_sheet": selected_sheet,
        "encoding": encoding,
        "delimiter": delimiter,
        "inferred_schema": schema,
        "preview_rows": _df_preview_rows(df, n=20),
        "warnings": warnings,
    }