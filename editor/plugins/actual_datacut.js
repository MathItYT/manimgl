// Official DataCut Plugin: ActualDataCut — Data Science & Machine Learning in the Browser.
// Bundles pandas, scikit-learn, scipy, statsmodels + interactive Pandas DataFrame Explorer UI
// + 8 custom Data Science Mobjects exposed in Visual Mode and Python.

import { injectStyle, el } from "../editor_dialog.js";

const DATA_ICON = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="2.5" width="12" height="11" rx="1.5"/><line x1="2" y1="6" x2="14" y2="6"/><line x1="6" y1="6" x2="6" y2="13.5"/><line x1="10" y1="6" x2="10" y2="13.5"/></svg>`;

const STYLE = `
.adc-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; }
.adc-stat { background: rgba(15, 23, 42, 0.75); border: 1px solid var(--line, #22304a); border-radius: 6px; padding: 5px 7px; }
.adc-stat-k { font: 600 9.5px Inter, system-ui, sans-serif; color: var(--muted, #94a3b8); text-transform: uppercase; letter-spacing: 0.04em; }
.adc-stat-v { font: 700 13px ui-monospace, monospace; color: #5eead4; margin-top: 1px; }
.adc-table-wrap { border: 1px solid var(--line, #22304a); border-radius: 7px; overflow: auto; max-height: 290px; background: rgba(6, 10, 20, 0.85); }
.adc-table { width: 100%; border-collapse: collapse; font: 11px ui-monospace, monospace; color: #e2e8f0; }
.adc-table th { position: sticky; top: 0; background: #131c31; border-bottom: 1px solid #2b3954; padding: 5px 7px; text-align: left; cursor: pointer; white-space: nowrap; user-select: none; }
.adc-table th:hover { background: #1c2944; }
.adc-dtype { display: block; font: 500 9px ui-monospace, monospace; color: #93c5fd; opacity: 0.8; }
.adc-table td { padding: 4px 7px; border-bottom: 1px solid rgba(51, 65, 85, 0.45); white-space: nowrap; max-width: 130px; overflow: hidden; text-overflow: ellipsis; }
.adc-table tr:nth-child(even) td { background: rgba(30, 41, 59, 0.35); }
.adc-table td.num { text-align: right; color: #a5f3fc; }
.adc-table td.na { color: #f87171; font-style: italic; }
.adc-profile { display: flex; flex-direction: column; gap: 4px; }
.adc-col-card { border: 1px solid var(--line, #22304a); border-radius: 6px; padding: 5px 7px; background: rgba(15, 23, 42, 0.65); font: 11px Inter, system-ui, sans-serif; }
.adc-col-head { display: flex; justify-content: space-between; align-items: center; gap: 6px; font-weight: 600; color: #f1f5f9; }
.adc-col-meta { font: 10px ui-monospace, monospace; color: #94a3b8; margin-top: 2px; }
`;

const ACTUAL_DATACUT_PY = `"""ActualDataCut — Official Data Science & Machine Learning Mobjects for DataCut."""
from __future__ import annotations

__editor_category__ = "ActualDataCut"
__all__ = [
    "DataFrameTable",
    "RegressionPlot",
    "ClusterScatterPlot",
    "DistributionPlot",
    "ConfusionMatrixPlot",
    "ROCCurvePlot",
    "CorrelationHeatmap",
]

import inspect
import math
import os
from typing import Annotated, Any
import numpy as np
import pandas as pd
from datacut.typing import Example, Label, ManimColor, Range, Widget, editor_method, init_redirect

TabularData = Annotated[Any, Widget("tabular_data"), Label("Data Table")]
DataFile = Annotated[str, Widget("file", accept=".csv,.tsv,.json,.jsonl,.parquet,.txt"), Label("Data File"), Example('"data.csv"')]
NumericSeries = Annotated[Any, Widget("numeric_series"), Label("Values")]
StringList = Annotated[Any, Widget("string_list"), Label("Labels")]
PointCloud2D = Annotated[Any, Widget("point_cloud_2d"), Label("2D Points")]
from datacut import (
    Axes,
    BLUE,
    DOWN,
    Dot,
    GREEN,
    GREY_A,
    GREY_C,
    LEFT,
    Line,
    ORIGIN,
    PINK,
    Polygon,
    RED,
    Rectangle,
    RIGHT,
    RoundedRectangle,
    TEAL,
    Text,
    Typst,
    UP,
    VGroup,
    VMobject,
    WHITE,
    YELLOW,
)

PALETTE = ["#5EEAD4", "#F472B6", "#FBBF24", "#60A5FA", "#A78BFA", "#34D399", "#FB7185", "#38BDF8"]


def _to_df(data):
    if isinstance(data, pd.DataFrame):
        return data
    if isinstance(data, (str, os.PathLike)):
        path = os.fspath(data)
        low = path.lower()
        if low.endswith(".jsonl") or low.endswith(".ndjson"):
            return pd.read_json(path, lines=True)
        if low.endswith(".json"):
            return pd.read_json(path)
        if low.endswith(".tsv"):
            return pd.read_csv(path, sep="\\t")
        if low.endswith(".parquet"):
            return pd.read_parquet(path)
        return pd.read_csv(path)
    return pd.DataFrame(data)


def _fmt_val(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "NaN"
    if isinstance(v, (float, np.floating)):
        if abs(v) >= 1000 or (0 < abs(v) < 0.01):
            return f"{v:.2e}"
        return f"{v:.2f}"
    s = str(v)
    return s if len(s) <= 14 else s[:12] + "…"


@init_redirect("DataFrameTable.from_csv", label="From a CSV / JSON file", arg_map={"data": "path"})
class DataFrameTable(VGroup):
    """Styled Pandas DataFrame table with column dtype badges and highlight helpers."""

    def __init__(
        self,
        data: TabularData = None,
        max_rows: Annotated[int, Range(2, 12, 1), Label("Max Rows")] = 6,
        max_cols: Annotated[int, Range(2, 8, 1), Label("Max Cols")] = 6,
        title: Annotated[str, Label("Title")] = "Dataset",
        cell_width: Annotated[float, Range(0.8, 2.6, 0.05), Label("Cell Width")] = 1.65,
        cell_height: Annotated[float, Range(0.28, 0.8, 0.02), Label("Cell Height")] = 0.46,
        font_size: Annotated[float, Range(12, 32, 1), Label("Font Size")] = 18,
        header_color: ManimColor = "#1E293B",
        stripe_color: ManimColor = "#0F172A",
        border_color: ManimColor = "#334155",
        **kwargs,
    ):
        super().__init__(**kwargs)
        mob = self
        if data is None:
            df = pd.DataFrame({
                "Feature": ["Alpha", "Beta", "Gamma", "Delta"],
                "Score": [92.4, 87.1, 95.8, 79.3],
                "Delta": [+4.2, -1.5, +6.1, +0.8],
            })
        else:
            df = _to_df(data)
        mob.df = df
        cols = list(df.columns)[:max_cols]
        rows = df.iloc[:max_rows]
        n_cols = max(1, len(cols))
        n_rows = len(rows)
        total_w = n_cols * cell_width
        total_h = (n_rows + 1) * cell_height

        mob.header_cells = VGroup()
        mob.row_groups = VGroup()
        mob.col_cells = {str(c): VGroup() for c in cols}

        bg = RoundedRectangle(
            width=total_w + 0.08,
            height=total_h + 0.08,
            corner_radius=0.1,
            fill_color="#0B1120",
            fill_opacity=0.95,
            stroke_color=border_color,
            stroke_width=1.5,
        )
        mob.add(bg)

        y_top = total_h / 2 - cell_height / 2
        x_left = -total_w / 2 + cell_width / 2

        for j, col in enumerate(cols):
            cx = x_left + j * cell_width
            cell_bg = Rectangle(
                width=cell_width,
                height=cell_height,
                fill_color=header_color,
                fill_opacity=1.0,
                stroke_color=border_color,
                stroke_width=1.0,
            ).move_to([cx, y_top, 0])
            lbl = Text(str(col)[:13], font_size=font_size, color="#5EEAD4", weight="BOLD")
            lbl.move_to([cx, y_top + 0.05, 0])
            dtype_lbl = Text(str(df[col].dtype)[:10], font_size=max(10, font_size * 0.58), color="#94A3B8")
            dtype_lbl.move_to([cx, y_top - 0.13, 0])
            grp = VGroup(cell_bg, lbl, dtype_lbl)
            mob.header_cells.add(grp)
            mob.col_cells[str(col)].add(grp)
        mob.add(mob.header_cells)

        for i in range(n_rows):
            cy = y_top - (i + 1) * cell_height
            row_grp = VGroup()
            fill_c = stripe_color if i % 2 == 1 else "#0B1120"
            for j, col in enumerate(cols):
                cx = x_left + j * cell_width
                val = rows.iloc[i][col]
                cell_bg = Rectangle(
                    width=cell_width,
                    height=cell_height,
                    fill_color=fill_c,
                    fill_opacity=0.95,
                    stroke_color=border_color,
                    stroke_width=0.8,
                ).move_to([cx, cy, 0])
                txt_color = "#A5F3FC" if isinstance(val, (int, float, np.number)) else "#E2E8F0"
                txt = Text(_fmt_val(val), font_size=font_size * 0.92, color=txt_color)
                txt.move_to([cx, cy, 0])
                cell_g = VGroup(cell_bg, txt)
                row_grp.add(cell_g)
                mob.col_cells[str(col)].add(cell_g)
            mob.row_groups.add(row_grp)
        mob.add(mob.row_groups)

        if title:
            t_mob = Text(f"{title} ({len(df)} × {len(df.columns)})", font_size=font_size * 1.1, color=WHITE, weight="BOLD")
            t_mob.next_to(bg, UP, buff=0.18)
            mob.add(t_mob)

    @classmethod
    def from_csv(
        cls,
        path: DataFile,
        **kwargs,
    ):
        """Load a CSV, TSV, JSON, JSONL, or Parquet file into a DataFrameTable."""
        return cls(path, **kwargs)

    from_file = from_csv

    @classmethod
    async def from_csv_async(cls, path, **kwargs):
        create_fn = getattr(cls, "create", cls)
        mob = create_fn(path, **kwargs)
        return await mob if inspect.isawaitable(mob) else mob

    from_file_async = from_csv_async

    @editor_method(category="Highlight", label="Highlight Column")
    def highlight_column(self, col_name: str, color: ManimColor = "#FBBF24"):
        grp = self.col_cells.get(str(col_name))
        if grp is not None:
            for cell in grp:
                cell[0].set_stroke(color, width=2.4)
        return self

    @editor_method(category="Highlight", label="Highlight Row")
    def highlight_row(self, index: Annotated[int, Range(0, 10, 1)] = 0, color: ManimColor = "#5EEAD4"):
        if 0 <= index < len(self.row_groups):
            for cell in self.row_groups[index]:
                cell[0].set_stroke(color, width=2.4)
        return self


def _nice_ticks(vmin: float, vmax: float, target: int = 5):
    span = max(1e-6, float(vmax - vmin))
    raw = span / max(1, target)
    mag = 10.0 ** math.floor(math.log10(raw))
    norm = raw / mag
    step = (1.0 if norm < 1.5 else (2.0 if norm < 3.5 else (5.0 if norm < 7.5 else 10.0))) * mag
    lo = math.floor(vmin / step) * step
    hi = math.ceil(vmax / step) * step
    ticks = []
    v = lo
    while v <= hi + step * 0.01 and len(ticks) < 12:
        ticks.append(0.0 if abs(v) < step * 1e-6 else v)
        v += step
    return lo, hi, ticks


def _fmt_tick(v: float) -> str:
    if abs(v) >= 1000 or (0 < abs(v) < 0.01):
        return f"{v:.1e}"
    if abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    return f"{v:.1f}"


def _typst_var(name: str) -> str:
    import re as _re
    s = str(name).strip()
    if not s:
        return '""'
    # Single variable or subscripted variable: x, y, x_1, t_0
    if _re.fullmatch(r"[A-Za-z](?:_[A-Za-z0-9]+)?", s):
        return s
    tokens = s.split()
    if len(tokens) > 1 and any(_re.fullmatch(r"[A-Za-z](?:_[A-Za-z0-9]+)?", tok) for tok in tokens):
        connectors = {"e", "o", "u", "a", "y", "vs", "de", "en", "and", "or", "of", "in", "to"}
        parts = []
        for idx, tok in enumerate(tokens):
            is_var = bool(_re.fullmatch(r"[A-Za-z](?:_[A-Za-z0-9]+)?", tok))
            # Keep connectors upright unless 'y' is clearly the variable (first/last or after 'e'/'vs')
            if is_var and (tok.lower() not in connectors or (tok.lower() == "y" and (idx == 0 or idx == len(tokens) - 1 or tokens[idx - 1].lower() in {"e", "vs", "and", "or"}))):
                parts.append(tok)
            else:
                parts.append(f'"{tok}"')
        return ' " " '.join(parts)
    return f'bold("{s}")'


def _make_label(text: str, typst_expr: str | None = None, use_typst: bool = False, font_size: float = 20, color: str = WHITE, weight: str | None = None):
    if use_typst:
        expr = typst_expr if typst_expr is not None else f'"{str(text)}"'
        return Typst(expr, font_size=max(20, int(round(font_size * 1.65))), color=color)
    if weight:
        return Text(str(text), font_size=font_size, color=color, weight=weight)
    return Text(str(text), font_size=font_size, color=color)


def _make_plot_frame(xmin: float, xmax: float, ymin: float, ymax: float, width: float, height: float, x_label: str = "", y_label: str = "", use_typst: bool = False):
    """Builds a clean publication-grade L-axes plot frame with gridlines, tick numbers, and axis titles."""
    x0, x1, xticks = _nice_ticks(xmin, xmax, target=5)
    y0, y1, yticks = _nice_ticks(ymin, ymax, target=4)
    frame = VGroup()
    ox, oy = -width / 2.0, -height / 2.0

    def c2p(xv: float, yv: float):
        tx = (float(xv) - x0) / max(1e-9, x1 - x0)
        ty = (float(yv) - y0) / max(1e-9, y1 - y0)
        return np.array([ox + tx * width, oy + ty * height, 0.0], dtype=float)

    card = RoundedRectangle(
        width=width + 1.35,
        height=height + 1.15,
        corner_radius=0.14,
        fill_color="#0F172A",
        fill_opacity=0.88,
        stroke_color="#1E293B",
        stroke_width=1.4,
    ).move_to([-0.15, -0.1, 0.0])
    frame.add(card)

    for xv in xticks:
        px = ox + ((xv - x0) / max(1e-9, x1 - x0)) * width
        frame.add(Line([px, oy, 0], [px, oy + height, 0], stroke_color="#1E293B", stroke_width=1.0))
        frame.add(Line([px, oy - 0.07, 0], [px, oy, 0], stroke_color="#64748B", stroke_width=1.5))
        tick_s = _fmt_tick(xv)
        t = _make_label(tick_s, tick_s, use_typst=use_typst, font_size=13, color="#94A3B8").move_to([px, oy - 0.24, 0])
        frame.add(t)

    for yv in yticks:
        py = oy + ((yv - y0) / max(1e-9, y1 - y0)) * height
        frame.add(Line([ox, py, 0], [ox + width, py, 0], stroke_color="#1E293B", stroke_width=1.0))
        frame.add(Line([ox - 0.07, py, 0], [ox, py, 0], stroke_color="#64748B", stroke_width=1.5))
        tick_s = _fmt_tick(yv)
        t = _make_label(tick_s, tick_s, use_typst=use_typst, font_size=13, color="#94A3B8").move_to([ox - 0.34, py, 0])
        frame.add(t)

    # Crisp L-shaped axes that ALWAYS meet at the bottom-left corner
    frame.add(Line([ox, oy, 0], [ox + width, oy, 0], stroke_color="#94A3B8", stroke_width=2.0))
    frame.add(Line([ox, oy, 0], [ox, oy + height, 0], stroke_color="#94A3B8", stroke_width=2.0))

    if x_label:
        xl = _make_label(str(x_label), _typst_var(x_label), use_typst=use_typst, font_size=15, color="#CBD5E1", weight="BOLD").move_to([0.0, oy - 0.52, 0])
        frame.add(xl)
    if y_label:
        yl = _make_label(str(y_label), _typst_var(y_label), use_typst=use_typst, font_size=15, color="#CBD5E1", weight="BOLD").rotate(math.pi / 2).move_to([ox - 0.68, 0.0, 0])
        frame.add(yl)

    frame.c2p = c2p
    frame.x_bounds = (x0, x1)
    frame.y_bounds = (y0, y1)
    return frame


@init_redirect("RegressionPlot.from_csv", label="From a CSV / JSON file", arg_map={"data": "path"})
class RegressionPlot(VGroup):
    """Regression scatter plot with fitted curve, residuals, numeric ticks, R², and optional Typst labels."""

    def __init__(
        self,
        data: TabularData = None,
        x: Annotated[str | None, Label("X Column")] = None,
        y: Annotated[str | None, Label("Y Column")] = None,
        degree: Annotated[int, Range(1, 5, 1), Label("Polynomial Degree")] = 1,
        show_residuals: Annotated[bool, Label("Show Residuals")] = True,
        width: Annotated[float, Range(3.5, 10.0, 0.2), Label("Width")] = 7.4,
        height: Annotated[float, Range(2.5, 6.5, 0.2), Label("Height")] = 4.2,
        point_color: ManimColor = "#5EEAD4",
        line_color: ManimColor = "#F472B6",
        use_typst: Annotated[bool, Label("Typst Labels")] = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        mob = self
        if data is None:
            rng = np.random.default_rng(42)
            xv = np.linspace(0, 10, 28)
            yv = 1.6 * xv + 2.0 + rng.normal(0, 2.2, size=len(xv))
            x_name, y_name = "x", "y"
        else:
            df = _to_df(data)
            num_cols = list(df.select_dtypes(include=[np.number]).columns)
            x_name = x or (num_cols[0] if num_cols else df.columns[0])
            y_name = y or (num_cols[1] if len(num_cols) > 1 else x_name)
            sub = df[[x_name, y_name]].dropna()
            xv = sub[x_name].to_numpy(dtype=float)
            yv = sub[y_name].to_numpy(dtype=float)

        deg = max(1, int(degree))
        coeffs = np.polyfit(xv, yv, deg)
        poly_fn = np.poly1d(coeffs)
        y_pred = poly_fn(xv)
        ss_res = float(np.sum((yv - y_pred) ** 2))
        ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
        mob.r2 = r2
        mob.coeffs = coeffs

        xmin, xmax = float(np.min(xv)), float(np.max(xv))
        ymin, ymax = float(np.min(yv)), float(np.max(yv))
        xpad = max(0.3, (xmax - xmin) * 0.08)
        ypad = max(0.3, (ymax - ymin) * 0.1)

        axes = _make_plot_frame(xmin - xpad, xmax + xpad, ymin - ypad, ymax + ypad, width=width, height=height, x_label=x_name, y_label=y_name, use_typst=use_typst)
        mob.axes = axes
        mob.add(axes)

        if show_residuals:
            res_grp = VGroup()
            for xi, yi, yp in zip(xv, yv, y_pred):
                res_grp.add(
                    Line(
                        axes.c2p(xi, yi),
                        axes.c2p(xi, yp),
                        stroke_color="#FBBF24",
                        stroke_width=1.6,
                        stroke_opacity=0.72,
                    )
                )
            mob.residuals = res_grp
            mob.add(res_grp)

        dots = VGroup(*[
            Dot(axes.c2p(xi, yi), radius=0.07, fill_color=point_color)
            for xi, yi in zip(xv, yv)
        ])
        mob.dots = dots
        mob.add(dots)

        xs_grid = np.linspace(xmin, xmax, 40)
        ys_grid = poly_fn(xs_grid)
        curve = VMobject(stroke_color=line_color, stroke_width=3.6)
        curve.set_points_as_corners([axes.c2p(float(gx), float(gy)) for gx, gy in zip(xs_grid, ys_grid)])
        mob.curve = curve
        mob.add(curve)

        badge = _make_label(
            f"{y_name} vs {x_name}  ·  R² = {r2:.3f}",
            f'{_typst_var(y_name)} " vs " {_typst_var(x_name)} quad dot.c quad R^2 = {r2:.3f}',
            use_typst=use_typst,
            font_size=22,
            color=WHITE,
            weight="BOLD",
        )
        badge.next_to(axes, UP, buff=0.16)
        mob.add(badge)

    @classmethod
    def from_csv(cls, path: DataFile, **kwargs):
        return cls(path, **kwargs)

    @classmethod
    async def from_csv_async(cls, path, **kwargs):
        create_fn = getattr(cls, "create", cls)
        mob = create_fn(path, **kwargs)
        return await mob if inspect.isawaitable(mob) else mob


@init_redirect("ClusterScatterPlot.from_csv", label="From a CSV / JSON file", arg_map={"X": "path"})
class ClusterScatterPlot(VGroup):
    """Fast vectorized K-Means clustering scatter plot on any 2D array, DataFrame, or CSV file."""

    def __init__(
        self,
        X: PointCloud2D = None,
        x: Annotated[str | None, Label("X Column")] = None,
        y: Annotated[str | None, Label("Y Column")] = None,
        n_clusters: Annotated[int, Range(2, 6, 1), Label("Clusters (k)")] = 3,
        width: Annotated[float, Range(3.5, 10.0, 0.2), Label("Width")] = 7.2,
        height: Annotated[float, Range(2.5, 6.5, 0.2), Label("Height")] = 4.2,
        use_typst: Annotated[bool, Label("Typst Labels")] = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        mob = self
        k = max(2, int(n_clusters))
        rng = np.random.default_rng(7)
        x_label, y_label = "Feature 1", "Feature 2"
        if X is None:
            centers = np.array([[-2.2, -1.2], [2.0, 1.8], [-1.5, 2.3], [2.4, -1.6], [0.0, 0.0], [-2.5, 0.5]])[:k]
            X = np.vstack([c + rng.normal(0, 0.72, size=(18, 2)) for c in centers])
        elif isinstance(X, (pd.DataFrame, dict, str, os.PathLike)):
            df = _to_df(X)
            num_cols = list(df.select_dtypes(include=[np.number]).columns)
            x_label = x or (num_cols[0] if num_cols else str(df.columns[0]))
            y_label = y or (num_cols[1] if len(num_cols) > 1 else x_label)
            X = df[[x_label, y_label]].dropna().to_numpy(dtype=float)
        else:
            X = np.asarray(X, dtype=float)

        init_idx = rng.choice(len(X), size=min(k, len(X)), replace=False)
        centroids = X[init_idx].copy()
        labels = np.zeros(len(X), dtype=int)
        for _ in range(15):
            dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for ci in range(len(centroids)):
                pts_c = X[labels == ci]
                if len(pts_c) > 0:
                    centroids[ci] = pts_c.mean(axis=0)
        mob.labels_ = labels
        mob.centroids_ = centroids

        xmin, xmax = float(X[:, 0].min()) - 0.6, float(X[:, 0].max()) + 0.6
        ymin, ymax = float(X[:, 1].min()) - 0.6, float(X[:, 1].max()) + 0.6
        axes = _make_plot_frame(xmin, xmax, ymin, ymax, width=width, height=height, x_label=x_label, y_label=y_label, use_typst=use_typst)
        mob.axes = axes
        mob.add(axes)

        pts = VGroup()
        for pt, lbl in zip(X, labels):
            col = PALETTE[int(lbl) % len(PALETTE)]
            pts.add(Dot(axes.c2p(float(pt[0]), float(pt[1])), radius=0.072, fill_color=col))
        mob.points_group = pts
        mob.add(pts)

        cents = VGroup()
        for idx, c in enumerate(centroids):
            p = axes.c2p(float(c[0]), float(c[1]))
            col = PALETTE[idx % len(PALETTE)]
            ring = Dot(p, radius=0.16, fill_color=col, fill_opacity=0.28)
            core = Dot(p, radius=0.085, fill_color="#FFFFFF")
            cross1 = Line(p + np.array([-0.08, -0.08, 0]), p + np.array([0.08, 0.08, 0]), stroke_color=col, stroke_width=2.2)
            cross2 = Line(p + np.array([-0.08, 0.08, 0]), p + np.array([0.08, -0.08, 0]), stroke_color=col, stroke_width=2.2)
            cents.add(VGroup(ring, core, cross1, cross2))
        mob.centroids_group = cents
        mob.add(cents)

        title = _make_label(
            f"K-Means Clustering (k={k})",
            f'bold("K-Means Clustering") quad (k = {k})',
            use_typst=use_typst,
            font_size=22,
            color=WHITE,
            weight="BOLD",
        )
        title.next_to(axes, UP, buff=0.16)
        mob.add(title)

    @classmethod
    def from_csv(cls, path: DataFile, **kwargs):
        return cls(path, **kwargs)

    @classmethod
    async def from_csv_async(cls, path, **kwargs):
        create_fn = getattr(cls, "create", cls)
        mob = create_fn(path, **kwargs)
        return await mob if inspect.isawaitable(mob) else mob


class DistributionPlot(VGroup):
    """Histogram + scipy.stats gaussian_kde smooth curve + mean line + optional Typst labels."""

    def __init__(
        self,
        values: NumericSeries = None,
        bins: Annotated[int, Range(4, 30, 1), Label("Bins")] = 14,
        show_kde: Annotated[bool, Label("Show KDE Curve")] = True,
        title: Annotated[str, Label("Title")] = "Distribution",
        width: Annotated[float, Range(3.5, 10.0, 0.2), Label("Width")] = 7.2,
        height: Annotated[float, Range(2.5, 6.5, 0.2), Label("Height")] = 4.0,
        bar_color: ManimColor = "#5EEAD4",
        kde_color: ManimColor = "#F472B6",
        use_typst: Annotated[bool, Label("Typst Labels")] = False,
        **kwargs,
    ):
        from scipy.stats import gaussian_kde
        super().__init__(**kwargs)
        mob = self
        if values is None:
            rng = np.random.default_rng(12)
            arr = np.concatenate([rng.normal(-1.2, 0.7, 120), rng.normal(1.5, 0.9, 100)])
        else:
            arr = np.asarray(values, dtype=float)
            arr = arr[~np.isnan(arr)]

        counts, edges = np.histogram(arr, bins=max(4, int(bins)), density=True)
        xmin, xmax = float(edges[0]), float(edges[-1])
        ymax = max(0.05, float(np.max(counts)) * 1.2)

        axes = _make_plot_frame(xmin, xmax, 0.0, ymax, width=width, height=height, x_label="Value", y_label="Density", use_typst=use_typst)
        mob.axes = axes
        mob.add(axes)

        bars = VGroup()
        for c, e0, e1 in zip(counts, edges[:-1], edges[1:]):
            p0 = axes.c2p(float(e0), 0.0)
            p1 = axes.c2p(float(e1), float(c))
            bw = max(0.02, abs(p1[0] - p0[0]) * 0.9)
            bh = max(0.01, abs(p1[1] - p0[1]))
            rect = Rectangle(
                width=bw,
                height=bh,
                fill_color=bar_color,
                fill_opacity=0.45,
                stroke_color=bar_color,
                stroke_width=1.2,
            )
            rect.move_to([(p0[0] + p1[0]) / 2, p0[1] + bh / 2, 0])
            bars.add(rect)
        mob.bars = bars
        mob.add(bars)

        if show_kde and len(arr) > 3 and np.std(arr) > 1e-8:
            kde = gaussian_kde(arr)
            xs = np.linspace(xmin, xmax, 60)
            ys = kde(xs)
            curve = VMobject(stroke_color=kde_color, stroke_width=3.2)
            curve.set_points_as_corners([axes.c2p(float(gx), float(min(gy, axes.y_bounds[1]))) for gx, gy in zip(xs, ys)])
            mob.kde_curve = curve
            mob.add(curve)

        mean_v = float(np.mean(arr))
        std_v = float(np.std(arr))
        mean_line = Line(axes.c2p(mean_v, 0), axes.c2p(mean_v, axes.y_bounds[1] * 0.96), stroke_color="#FBBF24", stroke_width=2.2)
        mob.add(mean_line)

        hdr = _make_label(
            f"{title}  (mean={mean_v:.2f}, std={std_v:.2f})",
            f'bold("{title}") quad (mu = {mean_v:.2f}, space sigma = {std_v:.2f})',
            use_typst=use_typst,
            font_size=21,
            color=WHITE,
            weight="BOLD",
        )
        hdr.next_to(axes, UP, buff=0.16)
        mob.add(hdr)


class ConfusionMatrixPlot(VGroup):
    """Annotated scikit-learn confusion matrix with accuracy readout and optional Typst labels."""

    def __init__(
        self,
        y_true: NumericSeries = None,
        y_pred: NumericSeries = None,
        labels: StringList = None,
        title: Annotated[str, Label("Title")] = "Confusion Matrix",
        cell_size: Annotated[float, Range(0.5, 1.6, 0.05), Label("Cell Size")] = 0.95,
        use_typst: Annotated[bool, Label("Typst Labels")] = False,
        **kwargs,
    ):
        from sklearn.metrics import confusion_matrix, accuracy_score
        super().__init__(**kwargs)
        mob = self
        if y_true is None or y_pred is None:
            y_true = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]
            y_pred = [0, 0, 0, 1, 1, 1, 1, 2, 0, 2, 2, 2]
            labels = labels or ["Cat", "Dog", "Fox"]

        cm = confusion_matrix(y_true, y_pred)
        acc = float(accuracy_score(y_true, y_pred))
        n = cm.shape[0]
        labels = labels or [f"C{i}" for i in range(n)]
        vmax = max(1, int(cm.max()))

        grid = VGroup()
        for i in range(n):
            for j in range(n):
                val = int(cm[i, j])
                alpha = 0.15 + 0.78 * (val / vmax)
                col = "#14B8A6" if i == j else "#F43F5E"
                sq = Rectangle(
                    width=cell_size,
                    height=cell_size,
                    fill_color=col,
                    fill_opacity=alpha,
                    stroke_color="#334155",
                    stroke_width=1.4,
                ).move_to([(j - (n - 1) / 2) * cell_size, ((n - 1) / 2 - i) * cell_size, 0])
                txt = Text(str(val), font_size=24, color=WHITE, weight="BOLD").move_to(sq)
                grid.add(VGroup(sq, txt))
        mob.add(grid)

        for idx, lbl in enumerate(labels[:n]):
            t_col = Text(str(lbl)[:8], font_size=16, color="#94A3B8")
            t_col.move_to([(idx - (n - 1) / 2) * cell_size, -(n / 2) * cell_size - 0.25, 0])
            t_row = Text(str(lbl)[:8], font_size=16, color="#94A3B8")
            t_row.move_to([-(n / 2) * cell_size - 0.45, ((n - 1) / 2 - idx) * cell_size, 0])
            mob.add(t_col, t_row)

        hdr = _make_label(
            f"{title}  |  Acc = {acc * 100:.1f}%",
            f'bold("{title}") quad | quad "Acc" = {acc * 100:.1f}%',
            use_typst=use_typst,
            font_size=22,
            color=WHITE,
            weight="BOLD",
        )
        hdr.next_to(grid, UP, buff=0.25)
        mob.add(hdr)


class ROCCurvePlot(VGroup):
    """scikit-learn ROC Curve with AUC area fill, diagonal baseline, and optional Typst labels."""

    def __init__(
        self,
        y_true: NumericSeries = None,
        y_score: NumericSeries = None,
        title: Annotated[str, Label("Title")] = "ROC Curve",
        width: Annotated[float, Range(3.0, 8.0, 0.2), Label("Width")] = 4.6,
        height: Annotated[float, Range(2.5, 6.0, 0.2), Label("Height")] = 4.0,
        use_typst: Annotated[bool, Label("Typst Labels")] = False,
        **kwargs,
    ):
        from sklearn.metrics import roc_curve, roc_auc_score
        super().__init__(**kwargs)
        mob = self
        if y_true is None or y_score is None:
            rng = np.random.default_rng(5)
            y_true = np.array([0] * 30 + [1] * 30)
            y_score = np.concatenate([rng.normal(0.3, 0.25, 30), rng.normal(0.75, 0.22, 30)])

        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = float(roc_auc_score(y_true, y_score))
        mob.auc = auc

        axes = _make_plot_frame(0.0, 1.0, 0.0, 1.0, width=width, height=height, x_label="FPR", y_label="TPR", use_typst=use_typst)
        mob.axes = axes
        mob.add(axes)

        diag = Line(axes.c2p(0, 0), axes.c2p(1, 1), stroke_color="#64748B", stroke_width=1.6)
        mob.add(diag)

        pts = [axes.c2p(float(x), float(y)) for x, y in zip(fpr, tpr)]
        poly_pts = [axes.c2p(0, 0), *pts, axes.c2p(1, 0)]
        area = Polygon(*poly_pts, fill_color="#5EEAD4", fill_opacity=0.22, stroke_width=0)
        curve = VMobject(stroke_color="#5EEAD4", stroke_width=3.5)
        curve.set_points_as_corners(pts)
        mob.add(area, curve)

        hdr = _make_label(
            f"{title}  ·  AUC = {auc:.3f}",
            f'bold("{title}") quad dot.c quad "AUC" = {auc:.3f}',
            use_typst=use_typst,
            font_size=22,
            color=WHITE,
            weight="BOLD",
        )
        hdr.next_to(axes, UP, buff=0.2)
        mob.add(hdr)


@init_redirect("CorrelationHeatmap.from_csv", label="From a CSV / JSON file", arg_map={"data": "path"})
class CorrelationHeatmap(VGroup):
    """Diverging correlation heatmap computed directly from any Pandas DataFrame or CSV file."""

    def __init__(
        self,
        data: TabularData = None,
        title: Annotated[str, Label("Title")] = "Correlation Matrix",
        cell_size: Annotated[float, Range(0.5, 1.5, 0.05), Label("Cell Size")] = 0.85,
        use_typst: Annotated[bool, Label("Typst Labels")] = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        mob = self
        if data is None:
            rng = np.random.default_rng(3)
            x1 = rng.normal(0, 1, 50)
            df = pd.DataFrame({
                "Sales": x1 * 10 + 50,
                "Ads": x1 * 3 + rng.normal(0, 1.2, 50),
                "Churn": -x1 * 2 + rng.normal(0, 1.5, 50),
                "NPS": x1 * 4 + rng.normal(0, 2.0, 50),
            })
        else:
            df = _to_df(data)

        corr = df.corr(numeric_only=True)
        cols = list(corr.columns)[:6]
        n = max(1, len(cols))
        grid = VGroup()
        for i in range(n):
            for j in range(n):
                v = float(corr.iloc[i, j])
                col = "#14B8A6" if v >= 0 else "#F43F5E"
                sq = Rectangle(
                    width=cell_size,
                    height=cell_size,
                    fill_color=col,
                    fill_opacity=0.12 + 0.78 * min(1.0, abs(v)),
                    stroke_color="#334155",
                    stroke_width=1.2,
                ).move_to([(j - (n - 1) / 2) * cell_size, ((n - 1) / 2 - i) * cell_size, 0])
                txt = Text(f"{v:.2f}", font_size=17, color=WHITE).move_to(sq)
                grid.add(VGroup(sq, txt))
        mob.add(grid)

        for idx, name in enumerate(cols):
            c_lbl = Text(str(name)[:8], font_size=15, color="#94A3B8")
            c_lbl.move_to([(idx - (n - 1) / 2) * cell_size, -(n / 2) * cell_size - 0.24, 0])
            r_lbl = Text(str(name)[:8], font_size=15, color="#94A3B8")
            r_lbl.move_to([-(n / 2) * cell_size - 0.52, ((n - 1) / 2 - idx) * cell_size, 0])
            mob.add(c_lbl, r_lbl)

        hdr = _make_label(title, f'bold("{title}")', use_typst=use_typst, font_size=22, color=WHITE, weight="BOLD")
        hdr.next_to(grid, UP, buff=0.22)
        mob.add(hdr)

    @classmethod
    def from_csv(cls, path: DataFile, **kwargs):
        return cls(path, **kwargs)

    @classmethod
    async def from_csv_async(cls, path, **kwargs):
        create_fn = getattr(cls, "create", cls)
        mob = create_fn(path, **kwargs)
        return await mob if inspect.isawaitable(mob) else mob
`;

const EXAMPLE_SCENE = `from datacut import *
import pandas as pd
import numpy as np
from actual_datacut import (
    DataFrameTable,
    RegressionPlot,
    ClusterScatterPlot,
    CorrelationHeatmap,
)

class DataScienceDemo(Scene):
    def construct(self):
        rng = np.random.default_rng(42)
        hours = np.linspace(1, 10, 24)
        score = 6.2 * hours + 28 + rng.normal(0, 5.5, size=len(hours))
        df = pd.DataFrame({
            "Hours": np.round(hours, 1),
            "Score": np.round(score, 1),
            "Practice": np.round(hours * 1.4 + rng.normal(0, 1.1, len(hours)), 1),
        })

        title = Text("ActualDataCut · Data Science", font_size=40, color="#5EEAD4")
        title.to_edge(UP, buff=0.4)
        self.play(Write(title))

        table = DataFrameTable(df, max_rows=5, title="Study Dataset")
        table.scale(0.88).shift(DOWN * 0.3)
        self.play(FadeIn(table), run_time=0.7)
        self.wait(1.0)

        reg = RegressionPlot(df, x="Hours", y="Score", degree=1, show_residuals=True)
        reg.scale(0.88).shift(DOWN * 0.35)
        self.play(FadeOut(table), run_time=0.4)
        self.play(FadeIn(reg), run_time=0.7)
        self.wait(1.2)

        clusters = ClusterScatterPlot(n_clusters=3)
        clusters.scale(0.88).shift(DOWN * 0.35)
        self.play(FadeOut(reg), run_time=0.4)
        self.play(FadeIn(clusters), run_time=0.7)
        self.wait(1.2)
`;

const PY_INSPECT_DATASETS = `
import json, os
import pandas as pd

def _adc_list_sources():
    out = []
    # 1. Live pandas DataFrames in the last executed scene / globals
    for k, v in list(globals().items()):
        if not k.startswith("_") and isinstance(v, pd.DataFrame):
            out.append({"kind": "var", "id": f"var:{k}", "label": f"df · {k} ({len(v)}×{len(v.columns)})", "name": k})
    # 2. CSV / TSV / JSON files in /assets
    if os.path.isdir("/assets"):
        for root, dirs, files in os.walk("/assets"):
            dirs[:] = [d for d in dirs if not d.startswith("_datacut_")]
            for f in sorted(files):
                if f.lower().endswith((".csv", ".tsv", ".json")):
                    rel = os.path.relpath(os.path.join(root, f), "/assets").replace("\\\\", "/")
                    out.append({"kind": "file", "id": f"file:{rel}", "label": f"file · {rel}", "name": rel})
    return json.dumps(out)

def _adc_load_table(source_id, max_rows=50):
    if source_id.startswith("var:"):
        df = globals().get(source_id[4:])
        if not isinstance(df, pd.DataFrame):
            return json.dumps({"ok": False, "error": "DataFrame variable not in memory (run scene first)."})
        name = source_id[4:]
    elif source_id.startswith("file:"):
        rel = source_id[5:]
        path = os.path.join("/assets", rel)
        low = rel.lower()
        df = pd.read_json(path) if low.endswith(".json") else (pd.read_csv(path, sep="\\t") if low.endswith(".tsv") else pd.read_csv(path))
        name = rel
    elif source_id == "sample:iris":
        from sklearn.datasets import load_iris
        iris = load_iris(as_frame=True)
        df = iris.frame
        name = "iris_sample"
    else:
        return json.dumps({"ok": False, "error": "Unknown dataset source."})

    cols = []
    for c in df.columns:
        s = df[c]
        is_num = bool(pd.api.types.is_numeric_dtype(s))
        info = {
            "name": str(c),
            "dtype": str(s.dtype),
            "is_num": is_num,
            "nulls": int(s.isna().sum()),
            "unique": int(s.nunique(dropna=True)),
        }
        if is_num and len(s.dropna()) > 0:
            info["min"] = round(float(s.min()), 3)
            info["mean"] = round(float(s.mean()), 3)
            info["max"] = round(float(s.max()), 3)
        cols.append(info)

    head = df.head(max_rows)
    rows = []
    for _, row in head.iterrows():
        r = []
        for c in df.columns:
            v = row[c]
            if pd.isna(v):
                r.append(None)
            elif isinstance(v, (int, float)):
                r.append(round(float(v), 4) if isinstance(v, float) else int(v))
            else:
                r.append(str(v))
        rows.append(r)

    return json.dumps({
        "ok": True,
        "name": name,
        "source_id": source_id,
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "memory_kb": round(float(df.memory_usage(deep=True).sum()) / 1024.0, 1),
        "columns": cols,
        "rows": rows,
    })
`;

const THUMB_TABLE = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><rect x="4" y="3" width="40" height="18" rx="2" fill="#0f172a" stroke="#5eead4" stroke-width="1.2"/><line x1="4" y1="8" x2="44" y2="8" stroke="#5eead4" stroke-width="1"/><line x1="18" y1="8" x2="18" y2="21" stroke="#334155"/><line x1="31" y1="8" x2="31" y2="21" stroke="#334155"/></svg>`;
const THUMB_REG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><line x1="6" y1="19" x2="42" y2="19" stroke="#64748b"/><line x1="6" y1="4" x2="6" y2="19" stroke="#64748b"/><circle cx="12" cy="16" r="1.7" fill="#5eead4"/><circle cx="20" cy="12" r="1.7" fill="#5eead4"/><circle cx="28" cy="10" r="1.7" fill="#5eead4"/><circle cx="37" cy="6" r="1.7" fill="#5eead4"/><line x1="9" y1="17" x2="40" y2="5" stroke="#f472b6" stroke-width="1.6"/></svg>`;
const THUMB_CLUST = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><circle cx="13" cy="9" r="2" fill="#5eead4"/><circle cx="17" cy="12" r="2" fill="#5eead4"/><circle cx="33" cy="8" r="2" fill="#f472b6"/><circle cx="36" cy="12" r="2" fill="#f472b6"/><circle cx="24" cy="18" r="2" fill="#fbbf24"/><circle cx="28" cy="17" r="2" fill="#fbbf24"/></svg>`;
const THUMB_DIST = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><rect x="10" y="14" width="5" height="6" fill="#5eead4" fill-opacity="0.5"/><rect x="16" y="8" width="5" height="12" fill="#5eead4" fill-opacity="0.65"/><rect x="22" y="5" width="5" height="15" fill="#5eead4" fill-opacity="0.8"/><rect x="28" y="10" width="5" height="10" fill="#5eead4" fill-opacity="0.65"/><rect x="34" y="15" width="5" height="5" fill="#5eead4" fill-opacity="0.5"/><path d="M8 20 Q24 2 40 20" fill="none" stroke="#f472b6" stroke-width="1.5"/></svg>`;
const THUMB_HEAT = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><rect x="12" y="3" width="8" height="8" fill="#14b8a6"/><rect x="20" y="3" width="8" height="8" fill="#14b8a6" fill-opacity="0.35"/><rect x="28" y="3" width="8" height="8" fill="#f43f5e" fill-opacity="0.7"/><rect x="12" y="11" width="8" height="8" fill="#14b8a6" fill-opacity="0.35"/><rect x="20" y="11" width="8" height="8" fill="#14b8a6"/><rect x="28" y="11" width="8" height="8" fill="#14b8a6" fill-opacity="0.55"/></svg>`;

export const actualDataCutPlugin = {
  id: "actual-datacut",
  name: "ActualDataCut",
  version: "0.4.0",
  official: true,
  icon: DATA_ICON,
  category: "Data Science",
  description: "Full Data Science & ML suite in the browser: Pandas, scikit-learn, SciPy, Statsmodels, interactive DataFrame Table Explorer in the UI, and 8 custom ML/Stats Mobjects.",
  pythonPackages: ["pandas", "scikit-learn", "scipy", "statsmodels"],
  pythonModule: {
    name: "actual_datacut",
    code: ACTUAL_DATACUT_PY,
  },
  mobjects: [
    { name: "DataFrameTable", category: "ActualDataCut", positional: ['{"A": [1, 2, 3], "B": [4, 5, 6]}'], defaults: { max_rows: "5" }, desc: "Styled Pandas DataFrame table with dtypes", is_vmobject: true, thumbnail: THUMB_TABLE },
    { name: "RegressionPlot", category: "ActualDataCut", positional: [], defaults: { degree: "1", show_residuals: "True" }, desc: "scikit-learn Regression scatter + residuals + R²", is_vmobject: true, thumbnail: THUMB_REG },
    { name: "ClusterScatterPlot", category: "ActualDataCut", positional: [], defaults: { n_clusters: "3" }, desc: "scikit-learn K-Means clustering scatter plot", is_vmobject: true, thumbnail: THUMB_CLUST },
    { name: "DistributionPlot", category: "ActualDataCut", positional: [], defaults: { bins: "14", show_kde: "True" }, desc: "Histogram + SciPy KDE density curve", is_vmobject: true, thumbnail: THUMB_DIST },
    { name: "ConfusionMatrixPlot", category: "ActualDataCut", positional: [], defaults: {}, desc: "Annotated sklearn confusion matrix + accuracy", is_vmobject: true, thumbnail: THUMB_HEAT },
    { name: "ROCCurvePlot", category: "ActualDataCut", positional: [], defaults: {}, desc: "sklearn ROC curve + AUC area fill", is_vmobject: true, thumbnail: THUMB_REG },
    { name: "CorrelationHeatmap", category: "ActualDataCut", positional: [], defaults: {}, desc: "Pandas df.corr() diverging heatmap (DataFrame or CSV)", is_vmobject: true, thumbnail: THUMB_HEAT },
  ],
  animations: [],
  exampleScene: EXAMPLE_SCENE,

  async setup(api) {
    injectStyle("actual-datacut-ui-style", STYLE);

    // ---- Custom Visual Inspector Param Widgets for ActualDataCut types ----
    const parsePyDictTable = (src) => {
      const s = String(src || "").trim();
      if (!s || s === "None") return { cols: ["X", "Y"], rows: [["1", "2.5"], ["2", "4.1"], ["3", "6.2"]] };
      try {
        const jsonLike = s
          .replace(/'/g, '"')
          .replace(/\bTrue\b/g, "true")
          .replace(/\bFalse\b/g, "false")
          .replace(/\bNone\b/g, "null");
        const obj = JSON.parse(jsonLike);
        if (obj && typeof obj === "object" && !Array.isArray(obj)) {
          const cols = Object.keys(obj);
          if (cols.length && Array.isArray(obj[cols[0]])) {
            const nRows = Math.max(1, ...cols.map(c => (Array.isArray(obj[c]) ? obj[c].length : 0)));
            const rows = [];
            for (let r = 0; r < nRows; r++) {
              rows.push(cols.map(c => {
                const v = Array.isArray(obj[c]) ? obj[c][r] : "";
                return v === null || v === undefined ? "" : String(v);
              }));
            }
            return { cols, rows };
          }
        }
      } catch (_) {}
      return null;
    };

    const serializePyTable = (cols, rows) => {
      const fmtCell = (raw) => {
        const t = String(raw ?? "").trim();
        if (t === "") return "0";
        if (/^-?\d+(?:\.\d+)?$/.test(t)) return t;
        return JSON.stringify(t);
      };
      const entries = cols.map((c, ci) => {
        const vals = rows.map(r => fmtCell(r[ci]));
        return `${JSON.stringify(c || `C${ci + 1}`)}: [${vals.join(", ")}]`;
      });
      return `{${entries.join(", ")}}`;
    };

    // 1. TabularData -> Interactive Editable Mini-Table Widget
    api.registerParamWidget("tabular_data", (container, { value, commit }) => {
      let model = parsePyDictTable(value);
      const renderTableWidget = () => {
        container.replaceChildren();
        if (!model) {
          const rawIn = el("input", { class: "adc-input", value: String(value || ""), placeholder: "DataFrame var or CSV path" });
          rawIn.addEventListener("change", () => commit(rawIn.value));
          const toTbl = el("button", { class: "adc-btn", type: "button", text: "Edit as Table" });
          toTbl.addEventListener("click", () => {
            model = { cols: ["X", "Y"], rows: [["1", "2.5"], ["2", "4.1"], ["3", "6.2"]] };
            commit(serializePyTable(model.cols, model.rows));
            renderTableWidget();
          });
          container.append(el("div", { class: "adc-bar" }, rawIn, toTbl));
          return;
        }
        const wrap = el("div", { class: "adc-table-wrap", style: "max-height:170px;" });
        const tbl = el("table", { class: "adc-table" });
        const thead = el("thead");
        const hr = el("tr");
        model.cols.forEach((c, ci) => {
          const hIn = el("input", {
            value: c,
            style: "width:54px;background:transparent;border:none;color:#5eead4;font:600 11px ui-monospace,monospace;outline:none;",
          });
          hIn.addEventListener("change", () => {
            model.cols[ci] = hIn.value.trim() || `C${ci + 1}`;
            commit(serializePyTable(model.cols, model.rows));
          });
          const delCol = el("button", {
            type: "button",
            text: "×",
            title: "Delete column",
            style: `background:none;border:none;color:#f87171;cursor:${model.cols.length > 1 ? "pointer" : "not-allowed"};opacity:${model.cols.length > 1 ? "0.85" : "0.25"};font-size:12px;padding:0 2px;line-height:1;`,
          });
          delCol.addEventListener("click", () => {
            if (model.cols.length <= 1) return;
            model.cols.splice(ci, 1);
            model.rows.forEach(r => r.splice(ci, 1));
            commit(serializePyTable(model.cols, model.rows));
            renderTableWidget();
          });
          hr.append(el("th", {}, el("div", { style: "display:flex;align-items:center;justify-content:space-between;gap:2px;" }, hIn, delCol)));
        });
        hr.append(el("th", { style: "width:22px;" }));
        thead.append(hr);
        const tbody = el("tbody");
        model.rows.forEach((row, ri) => {
          const tr = el("tr");
          model.cols.forEach((_, ci) => {
            const cIn = el("input", {
              value: row[ci] ?? "",
              style: "width:64px;background:transparent;border:none;color:#e2e8f0;font:11px ui-monospace,monospace;outline:none;",
            });
            cIn.addEventListener("change", () => {
              model.rows[ri][ci] = cIn.value;
              commit(serializePyTable(model.cols, model.rows));
            });
            tr.append(el("td", {}, cIn));
          });
          const delRow = el("button", { type: "button", text: "×", title: "Delete row", style: "background:none;border:none;color:#f87171;cursor:pointer;font-size:13px;padding:0 4px;" });
          delRow.addEventListener("click", () => {
            if (model.rows.length <= 1) return;
            model.rows.splice(ri, 1);
            commit(serializePyTable(model.cols, model.rows));
            renderTableWidget();
          });
          tr.append(el("td", {}, delRow));
          tbody.append(tr);
        });
        tbl.append(thead, tbody);
        wrap.append(tbl);

        const addRow = el("button", { class: "adc-btn", type: "button", text: "+ Row" });
        addRow.addEventListener("click", () => {
          model.rows.push(model.cols.map(() => "0"));
          commit(serializePyTable(model.cols, model.rows));
          renderTableWidget();
        });
        const addCol = el("button", { class: "adc-btn", type: "button", text: "+ Col" });
        addCol.addEventListener("click", () => {
          model.cols.push(`C${model.cols.length + 1}`);
          model.rows.forEach(r => r.push("0"));
          commit(serializePyTable(model.cols, model.rows));
          renderTableWidget();
        });
        container.append(wrap, el("div", { class: "adc-actions", style: "margin-top:4px;" }, addRow, addCol));
      };
      renderTableWidget();
    });

    // 2. NumericSeries -> Interactive Number List Editor
    api.registerParamWidget("numeric_series", (container, { value, commit }) => {
      const clean = String(value || "").replace(/^\[|\]$/g, "").trim();
      const inp = el("input", { class: "adc-input", value: clean === "None" ? "" : clean, placeholder: "e.g. 1, 2.5, 4, 7.2" });
      const apply = () => {
        const nums = inp.value.split(",").map(s => s.trim()).filter(s => /^-?\d+(?:\.\d+)?$/.test(s));
        commit(nums.length ? `[${nums.join(", ")}]` : "None");
      };
      inp.addEventListener("change", apply);
      const preset = el("button", { class: "adc-btn", type: "button", text: "Sample" });
      preset.addEventListener("click", () => {
        inp.value = "1.2, 2.4, 3.1, 4.8, 5.5, 6.2";
        apply();
      });
      container.append(el("div", { class: "adc-bar" }, inp, preset));
    });

    // 3. StringList -> Interactive Tag/Label Chip Editor
    api.registerParamWidget("string_list", (container, { value, commit }) => {
      let items = [];
      try {
        const parsed = JSON.parse(String(value || "[]").replace(/'/g, '"'));
        if (Array.isArray(parsed)) items = parsed.map(String);
      } catch (_) {}
      const renderChips = () => {
        container.replaceChildren();
        const row = el("div", { class: "adc-actions" });
        items.forEach((txt, idx) => {
          const rm = el("button", { type: "button", text: "×", style: "background:none;border:none;color:#fca5a5;cursor:pointer;margin-left:4px;" });
          rm.addEventListener("click", () => {
            items.splice(idx, 1);
            commit(items.length ? JSON.stringify(items) : "None");
            renderChips();
          });
          row.append(el("span", { class: "plg-pkg", style: "display:inline-flex;align-items:center;" }, el("span", { text: txt }), rm));
        });
        const addIn = el("input", { class: "adc-input", placeholder: "Add label + Enter", style: "height:26px;font-size:11px;" });
        addIn.addEventListener("keydown", (e) => {
          if (e.key === "Enter" && addIn.value.trim()) {
            e.preventDefault();
            items.push(addIn.value.trim());
            commit(JSON.stringify(items));
            renderChips();
          }
        });
        container.append(row, addIn);
      };
      renderChips();
    });

    // 4. PointCloud2D -> Interactive (x, y) Coordinate Table Editor
    api.registerParamWidget("point_cloud_2d", (container, { value, commit }) => {
      let pts = [];
      try {
        const parsed = JSON.parse(String(value || "[]").replace(/\(/g, "[").replace(/\)/g, "]"));
        if (Array.isArray(parsed)) pts = parsed.filter(p => Array.isArray(p) && p.length >= 2).map(p => [Number(p[0]) || 0, Number(p[1]) || 0]);
      } catch (_) {}
      const renderPts = () => {
        container.replaceChildren();
        const list = el("div", { style: "display:flex;flex-direction:column;gap:4px;max-height:140px;overflow:auto;" });
        pts.forEach((pt, idx) => {
          const xi = el("input", { class: "adc-input", type: "number", step: "0.2", value: String(pt[0]), style: "height:26px;" });
          const yi = el("input", { class: "adc-input", type: "number", step: "0.2", value: String(pt[1]), style: "height:26px;" });
          const sync = () => {
            pts[idx] = [Number(xi.value) || 0, Number(yi.value) || 0];
            commit(JSON.stringify(pts));
          };
          xi.addEventListener("change", sync);
          yi.addEventListener("change", sync);
          const del = el("button", { class: "adc-btn", type: "button", text: "×", style: "padding:2px 6px;" });
          del.addEventListener("click", () => {
            pts.splice(idx, 1);
            commit(pts.length ? JSON.stringify(pts) : "None");
            renderPts();
          });
          list.append(el("div", { class: "adc-bar" }, xi, yi, del));
        });
        const addBtn = el("button", { class: "adc-btn", type: "button", text: "+ Point" });
        addBtn.addEventListener("click", () => {
          pts.push([0, 0]);
          commit(JSON.stringify(pts));
          renderPts();
        });
        const sampleBtn = el("button", { class: "adc-btn", type: "button", text: "Clusters" });
        sampleBtn.addEventListener("click", () => {
          pts = [[-2, -1], [-1.5, -1.4], [2, 1.8], [2.3, 1.2], [-1.4, 2.2], [-1.8, 1.9]];
          commit(JSON.stringify(pts));
          renderPts();
        });
        container.append(list, el("div", { class: "adc-actions", style: "margin-top:4px;" }, addBtn, sampleBtn));
      };
      renderPts();
    });

    let currentTable = null;
    let sortCol = -1;
    let sortAsc = true;
    let filterQuery = "";

    const renderExplorer = async (root) => {
      root.replaceChildren();
      const sourceSel = el("select", { class: "adc-select", "aria-label": "Select dataset" });
      const refreshBtn = el("button", { class: "adc-btn", type: "button", text: "Refresh" });
      const demoBtn = el("button", { class: "adc-btn primary", type: "button", text: "Demo Scene" });
      const filterIn = el("input", { class: "adc-input", type: "search", placeholder: "Filter rows…", value: filterQuery, "aria-label": "Filter table rows" });
      const statsEl = el("div", { class: "adc-stats" });
      const tableWrap = el("div", { class: "adc-table-wrap" });
      const actionsEl = el("div", { class: "adc-actions" });
      const profileEl = el("div", { class: "adc-profile" });
      const statusEl = el("div", { class: "plg-status" });

      const typstChk = el("input", { type: "checkbox", id: "adc-use-typst" });
      const typstToggle = el(
        "label",
        { style: "display:flex;align-items:center;gap:6px;font:500 11.5px Inter,system-ui,sans-serif;color:#cbd5e1;cursor:pointer;" },
        typstChk,
        el("span", { text: "Use Typst math labels (use_typst=True)" }),
      );

      root.append(
        el("div", { class: "adc-bar" }, sourceSel, refreshBtn, demoBtn),
        statsEl,
        filterIn,
        tableWrap,
        el("div", { class: "adc-section-h", text: "Insert into Scene" }),
        typstToggle,
        actionsEl,
        el("div", { class: "adc-section-h", text: "Column Profiler (df.describe)" }),
        profileEl,
        statusEl,
      );

      demoBtn.addEventListener("click", () => {
        api.setSceneCode(EXAMPLE_SCENE, { run: true, title: "ActualDataCut Demo" });
      });

      const drawTable = () => {
        tableWrap.replaceChildren();
        statsEl.replaceChildren();
        actionsEl.replaceChildren();
        profileEl.replaceChildren();
        if (!currentTable || !currentTable.ok) {
          tableWrap.append(el("div", { class: "plg-desc", style: "padding:10px;", text: currentTable?.error || "Pick a CSV/JSON file, a live DataFrame, or Sample Iris." }));
          return;
        }
        statsEl.append(
          el("div", { class: "adc-stat" }, el("div", { class: "adc-stat-k", text: "Rows" }), el("div", { class: "adc-stat-v", text: String(currentTable.shape[0]) })),
          el("div", { class: "adc-stat" }, el("div", { class: "adc-stat-k", text: "Cols" }), el("div", { class: "adc-stat-v", text: String(currentTable.shape[1]) })),
          el("div", { class: "adc-stat" }, el("div", { class: "adc-stat-k", text: "Memory" }), el("div", { class: "adc-stat-v", text: `${currentTable.memory_kb} KB` })),
        );

        let rows = currentTable.rows.slice();
        if (filterQuery) {
          const q = filterQuery.toLowerCase();
          rows = rows.filter(r => r.some(v => v !== null && String(v).toLowerCase().includes(q)));
        }
        if (sortCol >= 0) {
          rows.sort((a, b) => {
            const va = a[sortCol], vb = b[sortCol];
            if (va === vb) return 0;
            if (va === null) return 1;
            if (vb === null) return -1;
            const cmp = typeof va === "number" && typeof vb === "number" ? va - vb : String(va).localeCompare(String(vb));
            return sortAsc ? cmp : -cmp;
          });
        }

        const tbl = el("table", { class: "adc-table" });
        const thead = el("thead");
        const htr = el("tr");
        currentTable.columns.forEach((col, ci) => {
          const arrow = sortCol === ci ? (sortAsc ? " ▲" : " ▼") : "";
          const th = el("th", {}, document.createTextNode(col.name + arrow), el("span", { class: "adc-dtype", text: col.dtype }));
          th.addEventListener("click", () => {
            if (sortCol === ci) sortAsc = !sortAsc;
            else { sortCol = ci; sortAsc = true; }
            drawTable();
          });
          htr.append(th);
        });
        thead.append(htr);
        const tbody = el("tbody");
        for (const r of rows) {
          const tr = el("tr");
          r.forEach((val, ci) => {
            const isNum = currentTable.columns[ci]?.is_num;
            const td = el("td", { class: val === null ? "na" : (isNum ? "num" : ""), text: val === null ? "NaN" : String(val) });
            tr.append(td);
          });
          tbody.append(tr);
        }
        tbl.append(thead, tbody);
        tableWrap.append(tbl);

        // Quick-insert buttons for this dataset
        const srcExpr = currentTable.source_id.startsWith("file:")
          ? JSON.stringify(currentTable.source_id.slice(5))
          : (currentTable.source_id.startsWith("var:") ? currentTable.source_id.slice(4) : "load_iris(as_frame=True).frame");
        const numCols = currentTable.columns.filter(c => c.is_num).map(c => c.name);
        const mkBtn = (label, snippetFn) => {
          const b = el("button", { class: "adc-btn", type: "button", text: label });
          b.addEventListener("click", () => {
            const snippet = typeof snippetFn === "function" ? snippetFn(typstChk.checked) : snippetFn;
            api.insertCode(snippet);
            api.showToast(`Inserted ${label} code.`, 2000);
          });
          actionsEl.append(b);
        };
        mkBtn("+ DataFrameTable", `from actual_datacut import DataFrameTable\ndf_table = DataFrameTable(${srcExpr}, max_rows=6)\nself.play(FadeIn(df_table))`);
        if (numCols.length >= 2) {
          mkBtn("+ RegressionPlot", (t) => `from actual_datacut import RegressionPlot\nreg = RegressionPlot(${srcExpr}, x=${JSON.stringify(numCols[0])}, y=${JSON.stringify(numCols[1])}${t ? ", use_typst=True" : ""})\nself.play(FadeIn(reg))`);
          mkBtn("+ CorrelationHeatmap", `from actual_datacut import CorrelationHeatmap\ncorr_map = CorrelationHeatmap(${srcExpr})\nself.play(FadeIn(corr_map))`);
        }
        if (numCols.length >= 1) {
          mkBtn("+ DistributionPlot", (t) => `from actual_datacut import DistributionPlot\nimport pandas as pd\ndist = DistributionPlot(pd.read_csv(${srcExpr})[${JSON.stringify(numCols[0])}]${t ? ", use_typst=True" : ""})\nself.play(FadeIn(dist))`);
        }

        // Column profiler cards
        for (const col of currentTable.columns) {
          const meta = col.is_num
            ? `min=${col.min ?? "—"} · mean=${col.mean ?? "—"} · max=${col.max ?? "—"} · nulls=${col.nulls}`
            : `unique=${col.unique} · nulls=${col.nulls}`;
          profileEl.append(
            el(
              "div",
              { class: "adc-col-card" },
              el("div", { class: "adc-col-head" }, el("span", { text: col.name }), el("span", { class: "plg-pkg", text: col.dtype })),
              el("div", { class: "adc-col-meta", text: meta }),
            ),
          );
        }
      };

      const loadSelected = async () => {
        const val = sourceSel.value;
        if (!val) return;
        statusEl.textContent = "Loading DataFrame…";
        try {
          const raw = await api.runPython(`${PY_INSPECT_DATASETS}\n_adc_load_table(${JSON.stringify(val)})`);
          currentTable = JSON.parse(String(raw));
          sortCol = -1;
          statusEl.textContent = "";
          drawTable();
        } catch (err) {
          statusEl.className = "plg-status err";
          statusEl.textContent = String(err?.message || err);
        }
      };

      const populateSources = async () => {
        statusEl.textContent = "Scanning DataFrames & files…";
        try {
          const raw = await api.runPython(`${PY_INSPECT_DATASETS}\n_adc_list_sources()`);
          const items = JSON.parse(String(raw));
          items.push({ kind: "sample", id: "sample:iris", label: "sample · Iris (sklearn)", name: "iris" });
          const prev = sourceSel.value;
          sourceSel.replaceChildren();
          for (const it of items) {
            sourceSel.append(el("option", { value: it.id, text: it.label }));
          }
          if (prev && items.some(i => i.id === prev)) sourceSel.value = prev;
          statusEl.textContent = "";
          await loadSelected();
        } catch (err) {
          statusEl.className = "plg-status err";
          statusEl.textContent = String(err?.message || err);
        }
      };

      sourceSel.addEventListener("change", loadSelected);
      refreshBtn.addEventListener("click", populateSources);
      filterIn.addEventListener("input", () => { filterQuery = filterIn.value; drawTable(); });

      await populateSources();
    };

    api.registerSidebarPanel({
      id: "data-explorer",
      title: "Data Explorer",
      icon: DATA_ICON,
      description: "Inspect live Pandas DataFrames and CSV/JSON datasets, profile columns, and insert ActualDataCut visualizations.",
      mount: (body) => { renderExplorer(body); },
      onOpen: (body) => { renderExplorer(body); },
    });
  },
};
