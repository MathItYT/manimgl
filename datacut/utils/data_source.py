"""
Tabular data for charts, from whatever a scene has at hand: a CSV, TSV or JSON file, a
pandas or polars DataFrame, a list of dicts, a dict of lists, a dict of label -> value,
or a plain list of numbers. Only the standard library is needed: DataFrames are read
through their own methods, never imported.

    table = load_table("ventas.csv")
    table.columns            # ["mes", "total", ...]
    table.column("total")    # [120.0, 95.5, ...]

`format_number` and `nice_range` are what charts label and scale their axes with.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
from typing import Any, Callable, Iterable, Sequence


__all__ = ["DataTable", "load_table", "format_number", "nice_range", "nice_ticks", "to_number"]


class DataTable(object):
    """Columns and rows of a table: rows are dicts from column name to value."""

    def __init__(self, columns: Sequence[str], rows: Sequence[dict[str, Any]]):
        self.columns = [str(c) for c in columns]
        self.rows = [dict(r) for r in rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __repr__(self) -> str:
        return f"DataTable({len(self.rows)} rows, columns={self.columns!r})"

    def column(self, name: str | int) -> list[Any]:
        if isinstance(name, int):
            name = self.columns[name]
        if name not in self.columns:
            raise KeyError(f"No column {name!r}; the table has {self.columns!r}")
        return [r.get(name) for r in self.rows]

    def numeric_columns(self) -> list[str]:
        """Columns whose every present value is a number."""
        out = []
        for c in self.columns:
            vals = [v for v in self.column(c) if v is not None]
            if vals and all(_is_number(v) for v in vals):
                out.append(c)
        return out

    def is_numeric(self, name: str) -> bool:
        return name in self.numeric_columns()


def _is_number(v: Any) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return not (isinstance(v, float) and math.isnan(v))
    try:
        import numpy as np
        return isinstance(v, np.number) and not np.isnan(v)
    except Exception:
        return False


def to_number(v: Any) -> float | None:
    """A float from a number or a number written as text ("1,234.5", "12%", "$3"); None if none."""
    if v is None or isinstance(v, bool):
        return None
    if _is_number(v):
        return float(v)
    if isinstance(v, str):
        s = v.strip().replace("_", "")
        if not s:
            return None
        percent = s.endswith("%")
        s = s.rstrip("%").lstrip("$€£").replace(",", "")
        try:
            x = float(s)
        except ValueError:
            return None
        return x / 100 if percent else x
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _parse_cell(s: Any) -> Any:
    """A CSV cell as a number when it is plainly one, as text otherwise."""
    if not isinstance(s, str):
        return s
    t = s.strip()
    if t == "":
        return None
    try:
        if t.lstrip("+-").isdigit():
            return int(t)
        return float(t)
    except ValueError:
        return t


def _read_delimited(path: str, delimiter: str | None) -> DataTable:
    with open(path, newline="", encoding="utf-8-sig") as f:
        text = f.read()
    if delimiter is None:
        try:
            delimiter = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    rows = [{k: _parse_cell(v) for k, v in r.items() if k is not None} for r in reader]
    return DataTable(reader.fieldnames or [], rows)


def _from_json_value(obj: Any) -> DataTable:
    if isinstance(obj, dict) and "columns" in obj and "data" in obj:
        cols = list(obj["columns"])
        return DataTable(cols, [dict(zip(cols, r)) for r in obj["data"]])
    if isinstance(obj, dict) and "data" in obj and isinstance(obj["data"], list):
        return load_table(obj["data"])
    return load_table(obj)


def load_table(data: Any, columns: Sequence[str] | None = None) -> DataTable:
    """
    A DataTable from: a path to a .csv, .tsv, .txt or .json file; a pandas or polars
    DataFrame or Series; a list of dicts; a dict of equally long lists; a dict of label
    -> number (columns "label" and "value"); a list of numbers (columns "index" and
    "value"); a list of rows, the first taken as a header when it is all text; or a
    2D numpy array. `columns` names the columns of rows that have none.
    """
    if isinstance(data, DataTable):
        return data
    if isinstance(data, os.PathLike):
        data = os.fspath(data)
    if isinstance(data, str):
        path = data
        ext = os.path.splitext(path)[1].lower()
        if not os.path.exists(path):
            raise FileNotFoundError(f"No data file at {path!r}")
        if ext == ".json":
            with open(path, encoding="utf-8-sig") as f:
                return _from_json_value(json.load(f))
        if ext == ".jsonl":
            with open(path, encoding="utf-8-sig") as f:
                return load_table([json.loads(line) for line in f if line.strip()])
        return _read_delimited(path, "\t" if ext == ".tsv" else None)

    # polars DataFrame
    if hasattr(data, "to_dicts") and hasattr(data, "columns"):
        return DataTable(list(data.columns), data.to_dicts())
    # pandas DataFrame
    if hasattr(data, "to_dict") and hasattr(data, "columns") and hasattr(data, "iterrows"):
        cols = [str(c) for c in data.columns]
        records = data.to_dict(orient="records")
        return DataTable(cols, [{str(k): _clean(v) for k, v in r.items()} for r in records])
    # pandas Series: index -> value
    if hasattr(data, "to_dict") and hasattr(data, "index") and hasattr(data, "dtype"):
        name = str(getattr(data, "name", None) or "value")
        return DataTable(["label", name], [{"label": k, name: _clean(v)} for k, v in data.to_dict().items()])
    # numpy arrays
    if hasattr(data, "ndim") and hasattr(data, "tolist"):
        if data.ndim == 1:
            return load_table(data.tolist(), columns)
        return load_table([list(r) for r in data.tolist()], columns)

    if isinstance(data, dict):
        if not data:
            return DataTable([], [])
        values = list(data.values())
        if all(isinstance(v, (list, tuple)) or hasattr(v, "tolist") for v in values):
            cols = [str(k) for k in data.keys()]
            lists = [list(v.tolist() if hasattr(v, "tolist") else v) for v in values]
            n = max(len(v) for v in lists)
            rows = [{c: (l[i] if i < len(l) else None) for c, l in zip(cols, lists)} for i in range(n)]
            return DataTable(cols, rows)
        return DataTable(["label", "value"], [{"label": k, "value": _clean(v)} for k, v in data.items()])

    if isinstance(data, Iterable):
        items = list(data)
        if not items:
            return DataTable(list(columns or []), [])
        if all(isinstance(r, dict) for r in items):
            cols: list[str] = []
            for r in items:
                for k in r:
                    if str(k) not in cols:
                        cols.append(str(k))
            return DataTable(cols, [{str(k): _clean(v) for k, v in r.items()} for r in items])
        if all(isinstance(r, (list, tuple)) or hasattr(r, "tolist") for r in items):
            rows = [list(r.tolist() if hasattr(r, "tolist") else r) for r in items]
            if columns is None and len(rows) > 1 and all(isinstance(c, str) for c in rows[0]) \
                    and not all(isinstance(c, str) for c in rows[1]):
                columns, rows = rows[0], rows[1:]
            width = max(len(r) for r in rows)
            cols = [str(c) for c in (columns or [str(i) for i in range(width)])]
            return DataTable(cols, [dict(zip(cols, [_clean(v) for v in r])) for r in rows])
        cols = list(columns or ["index", "value"])
        return DataTable(cols, [{cols[0]: i, cols[1]: _clean(v)} for i, v in enumerate(items)])

    raise TypeError(f"Cannot read data from a {type(data).__name__}")


def _clean(v: Any) -> Any:
    """numpy scalars as Python ones, NaN as None."""
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        try:
            v = v.item()
        except Exception:
            pass
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


# ---------------------------------------------------------------------------
# Numbers on axes
# ---------------------------------------------------------------------------

def _plain(v: float, decimals: int = 2, thousands: bool = True) -> str:
    if abs(v - round(v)) < 1e-9 * max(1.0, abs(v)):
        return f"{int(round(v)):,}" if thousands else str(int(round(v)))
    s = f"{v:,.{decimals}f}" if thousands else f"{v:.{decimals}f}"
    return s.rstrip("0").rstrip(".")


def format_number(value: Any, number_format: str | Callable[[float], str] | None = "auto") -> str:
    """
    A number as a chart writes it. `number_format` is one of:
      "auto"      1,234 / 3.14
      "integer"   1,235
      "percent"   0.125 -> 12.5%     (the value is a fraction)
      "percent_value" 12.5 -> 12.5%  (the value already is a percentage)
      "currency"  $1,234.50
      "compact"   1.2k, 3.4M, 5B
      "plain"     1234 (no thousands separators)
    or a format spec (",.1f"), a str.format template ("{:.0f} km"), or a function.
    """
    if value is None:
        return ""
    if callable(number_format):
        return str(number_format(value))
    v = to_number(value)
    if v is None:
        return str(value)
    fmt = number_format or "auto"
    if fmt == "auto":
        return _plain(v, 2 if abs(v) < 100 else 1)
    if fmt == "plain":
        return _plain(v, 2, thousands=False)
    if fmt == "integer":
        return f"{int(round(v)):,}"
    if fmt == "percent":
        return _plain(v * 100, 1) + "%"
    if fmt == "percent_value":
        return _plain(v, 1) + "%"
    if fmt == "currency":
        sign = "-" if v < 0 else ""
        a = abs(v)
        body = f"{int(round(a)):,}" if abs(a - round(a)) < 1e-9 else f"{a:,.2f}"
        return f"{sign}${body}"
    if fmt in ("compact", "thousands"):
        a = abs(v)
        for size, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
            if a >= size:
                return _plain(v / size, 1) + suffix
        return _plain(v, 1)
    if "{" in fmt:
        return fmt.format(v)
    return format(v, fmt)


def _nice_number(x: float, round_: bool) -> float:
    if x <= 0:
        return 1.0
    exp = math.floor(math.log10(x))
    f = x / 10 ** exp
    if round_:
        nf = 1 if f < 1.5 else 2 if f < 3 else 5 if f < 7 else 10
    else:
        nf = 1 if f <= 1 else 2 if f <= 2 else 5 if f <= 5 else 10
    return nf * 10 ** exp


def nice_range(
    low: float,
    high: float,
    n_ticks: int = 5,
    include_zero: bool = True,
) -> tuple[float, float, float]:
    """(start, end, step) of an axis covering [low, high] in about `n_ticks` round steps."""
    low, high = float(low), float(high)
    if include_zero:
        low, high = min(low, 0.0), max(high, 0.0)
    if high < low:
        low, high = high, low
    if math.isclose(high, low):
        pad = abs(high) * 0.5 or 1.0
        low, high = (low - pad, high + pad) if not include_zero else (min(low, 0.0), max(high, 0.0) or 1.0)
        if math.isclose(high, low):
            high = low + 1.0
    span = _nice_number(high - low, False)
    step = _nice_number(span / max(int(n_ticks), 1), True)
    start = math.floor(low / step + 1e-9) * step
    end = math.ceil(high / step - 1e-9) * step
    return _tidy(start), _tidy(end), _tidy(step)


def nice_ticks(start: float, end: float, step: float) -> list[float]:
    n = int(round((end - start) / step))
    return [_tidy(start + i * step) for i in range(n + 1)]


def _tidy(x: float) -> float:
    r = round(x, 10)
    return 0.0 if r == 0 else r
