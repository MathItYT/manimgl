"""
Charts from data, see datacut/mobject/charts.py and datacut/utils/data_source.py: reading
tables of every kind, round axes, number formats, each chart's parts, update_data in place and
animated, sorting bars into a race, following a State, and building in the browser.
"""
from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

from datacut.constants import RIGHT, UP
from datacut.mobject.charts import (
    AreaChart, BarChart, ChartTransition, DonutChart, DrawChart, Heatmap, Histogram,
    LineChart, PieChart, ScatterPlot, Table,
)
from datacut.reactive import State
from datacut.utils.color import color_to_rgb
from datacut.utils.data_source import format_number, load_table, nice_range, to_number


ROWS = [
    {"mes": "Ene", "ventas": 120, "costos": 80},
    {"mes": "Feb", "ventas": 95, "costos": 70},
    {"mes": "Mar", "ventas": 150, "costos": 90},
]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def test_load_table_from_every_shape(tmp_path):
    csv_path = tmp_path / "ventas.csv"
    csv_path.write_text("mes,ventas\nEne,120\nFeb,95.5\n", encoding="utf-8")
    t = load_table(str(csv_path))
    assert t.columns == ["mes", "ventas"] and t.column("ventas") == [120, 95.5]

    tsv_path = tmp_path / "v.tsv"
    tsv_path.write_text("a\tb\n1\t2\n", encoding="utf-8")
    assert load_table(tsv_path).column("b") == [2]

    json_path = tmp_path / "v.json"
    json_path.write_text(json.dumps(ROWS), encoding="utf-8")
    assert load_table(str(json_path)).columns == ["mes", "ventas", "costos"]

    assert load_table(ROWS).column("costos") == [80, 70, 90]
    assert load_table({"x": [1, 2], "y": [3, 4]}).rows == [{"x": 1, "y": 3}, {"x": 2, "y": 4}]
    assert load_table({"A": 3, "B": 5}).columns == ["label", "value"]
    assert load_table([4, 5]).column("value") == [4, 5]
    t = load_table([["name", "score"], ["Ana", 9.5]])
    assert t.columns == ["name", "score"] and t.column("score") == [9.5]
    assert load_table(np.arange(6).reshape(2, 3)).columns == ["0", "1", "2"]


def test_load_table_from_dataframes():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(ROWS)
    t = load_table(df)
    assert t.columns == ["mes", "ventas", "costos"] and t.numeric_columns() == ["ventas", "costos"]
    chart = BarChart.from_data(df, x="mes", y="ventas")
    assert len(chart.bars) == 3


def test_numbers_and_axes():
    assert format_number(1234) == "1,234"
    assert format_number(3.14159) == "3.14"
    assert format_number(0.125, "percent") == "12.5%"
    assert format_number(1234.5, "currency") == "$1,234.50"
    assert format_number(-50, "currency") == "-$50"
    assert format_number(2_500_000, "compact") == "2.5M"
    assert format_number(7, "{:.1f} km") == "7.0 km"
    assert format_number(0.5, lambda v: f"<{v}>") == "<0.5>"
    assert to_number("1,234") == 1234 and to_number("12%") == 0.12 and to_number("abc") is None
    assert nice_range(0, 9.3, 5) == (0, 10, 2)
    start, end, step = nice_range(13, 87, 5, include_zero=False)
    assert start <= 13 and end >= 87 and step == 20
    start, end, step = nice_range(-3, 7, 5)
    assert start <= -3 and end >= 7 and step == 2


# ---------------------------------------------------------------------------
# Bars
# ---------------------------------------------------------------------------

def test_bar_chart_keeps_its_old_interface():
    chart = BarChart([0.3, 0.7, 0.5, 0.9], max_value=1, n_ticks=4, bar_names=["a", "b", "c", "d"])
    assert len(chart.bars) == 4 and len(chart.bar_labels) == 4
    assert chart.value_range == (0.0, 1)
    assert len(chart.y_axis_labels) == 5
    h = [b.get_height() for b in chart.bars]
    assert h[3] / h[0] == pytest.approx(3.0, rel=1e-3)
    chart.change_bar_values([0.9, 0.3, 0.5, 0.7])
    h2 = [b.get_height() for b in chart.bars]
    assert h2[0] / h2[1] == pytest.approx(3.0, rel=1e-3)
    assert chart.x_axis is not None and chart.y_axis is not None


def test_grouped_and_stacked_bars():
    grouped = BarChart.from_data(ROWS, x="mes", y=["ventas", "costos"])
    assert len(grouped.bars) == 6 and len(grouped.legend) == 2
    assert [t.get_center()[0] for t in grouped.bar_labels] == sorted(t.get_center()[0] for t in grouped.bar_labels)

    stacked = BarChart(ROWS, x="mes", y=["ventas", "costos"], stacked=True)
    low, high = stacked.bars[0], stacked.bars[1]
    assert high.get_bottom()[1] == pytest.approx(low.get_top()[1], abs=1e-3)
    assert stacked.value_range[1] >= 240


def test_sorted_bars_race_keep_their_slots():
    chart = BarChart({"A": 1, "B": 5, "C": 3}, orientation="horizontal", sort=True, show_values=True)
    a, b, c = chart.bars
    assert b.get_center()[1] > c.get_center()[1] > a.get_center()[1]
    # Categories come back in another order: each keeps its bar, which moves to its rank
    chart.update_data({"C": 9, "A": 2, "B": 4})
    a2, b2, c2 = chart.bars
    assert c2.get_center()[1] > b2.get_center()[1] > a2.get_center()[1]
    assert chart.get_bar("C") is chart.bars[2]


def test_max_bars_hides_the_rest():
    chart = BarChart({"A": 1, "B": 5, "C": 3, "D": 4}, sort=True, max_bars=2)
    visible = [bar.get_fill_opacity() > 0 for bar in chart.bars]
    assert visible == [False, True, False, True]


# ---------------------------------------------------------------------------
# update_data, animated or reactive
# ---------------------------------------------------------------------------

def test_update_data_redraws_where_the_chart_is():
    chart = BarChart([1, 2, 3])
    chart.scale(0.5).shift(2 * RIGHT + UP)
    origin = chart.anchor_points[0].get_center().copy()
    axis_len = chart.x_axis.get_length()
    chart.update_data([3, 2, 1, 5])
    assert np.allclose(chart.anchor_points[0].get_center(), origin)
    assert chart.x_axis.get_length() == pytest.approx(axis_len)
    assert len(chart.bars) == 4
    with pytest.raises(TypeError):
        chart.update_data([1], nonsense=3)


def _run(animation):
    animation.begin()
    for alpha in (0.0, 0.5, 1.0):
        animation.interpolate(alpha)
    animation.finish()


def test_animate_update_data_is_a_chart_transition():
    chart = BarChart([1, 2, 3])
    anim = chart.animate.update_data([3, 2, 1], sort=True).build()
    assert isinstance(anim, ChartTransition)
    _run(anim)
    assert chart.sort is True
    heights = [b.get_height() for b in chart.bars]
    assert heights[0] > heights[1] > heights[2]
    assert chart.bars[0].get_center()[0] < chart.bars[2].get_center()[0]
    assert all(sm in chart.submobjects for sm in (chart.bars, chart.anchor_points))


def test_chart_follows_a_state():
    values = State([1, 2, 3])
    chart = BarChart(values)
    assert len(chart.bars) == 3
    values.set([4, 1, 2, 8])
    assert len(chart.bars) == 4
    chart.dispose()
    values.set([1])
    assert len(chart.bars) == 4


# ---------------------------------------------------------------------------
# The other charts
# ---------------------------------------------------------------------------

def test_line_and_area_charts():
    line = LineChart(ROWS, x="mes", y=["ventas", "costos"])
    assert len(line.lines) == 2 and len(line.dots[0]) == 3
    assert len(line.legend) == 2
    numeric = LineChart({"year": [2020, 2021, 2023], "v": [1, 2, 4]}, x="year")
    xs = [d.get_center()[0] for d in numeric.dots[0]]
    assert (xs[2] - xs[1]) == pytest.approx(2 * (xs[1] - xs[0]))
    assert "2020" in [lab.text for lab in numeric.x_tick_labels if hasattr(lab, "text")] or len(numeric.x_tick_labels)

    area = AreaChart(ROWS, x="mes", y=["ventas", "costos"], stacked=True)
    assert len(area.areas) == 2
    assert area.value_range[1] >= 240


def test_scatter_plot():
    pts = [(1, 2), (2, 4), (3, 6), (4, 8)]
    chart = ScatterPlot(pts, trendline=True)
    assert len(chart.dots) == 4
    assert chart.trend[0] == pytest.approx(2.0)
    sized = ScatterPlot({"x": [1, 2, 3], "y": [1, 2, 3], "pop": [1, 10, 100], "g": ["a", "b", "a"]},
                        x="x", y="y", size="pop", color_by="g")
    r = [d.get_width() for d in sized.dots]
    assert r[0] < r[1] < r[2]
    assert len(sized.legend) == 2


def test_histogram():
    values = [1, 2, 2, 3, 3, 3, 4, 4, 5, 6]
    chart = Histogram(values, bins=5)
    assert chart.counts.sum() == len(values)
    assert len(chart.bars) == 5
    density = Histogram(values, bins=5, density=True)
    widths = np.diff(density.bin_edges)
    assert (density.counts * widths).sum() == pytest.approx(1.0)


def test_pie_and_donut():
    pie = PieChart({"A": 1, "B": 3})
    assert len(pie.slices) == 2 and pie.fractions == [0.25, 0.75]
    donut = DonutChart.from_data([{"k": "x", "v": 2}, {"k": "y", "v": 2}], x="k", y="v", center_text="Total")
    assert len(donut.slices) == 2 and donut.center_label.get_width() > 0
    assert donut.inner_radius == pytest.approx(donut.radius * donut.hole)
    donut.update_data(None, hole=0.3)
    assert donut.inner_radius == pytest.approx(donut.radius * 0.3)


def test_heatmap():
    hm = Heatmap([[1, 2], [3, 4]])
    assert hm.shape == (2, 2) and len(hm.cells) == 4
    assert np.allclose(color_to_rgb(hm.get_cell(1, 1).get_fill_color()), color_to_rgb("#FFE873"), atol=0.01)
    assert np.allclose(color_to_rgb(Heatmap.color_at(1, 1, 4, ["#000000", "#FFFFFF"])), 0)
    long = Heatmap([{"d": "Lun", "h": "9", "n": 3}, {"d": "Mar", "h": "9", "n": 5}, {"d": "Lun", "h": "10", "n": 1}],
                   x="h", y="d", value="n")
    assert long.shape == (2, 2)


def test_table():
    table = Table(ROWS, number_format="currency")
    assert table.shape == (3, 3) and len(table.header) == 3
    right = table.backgrounds[0].get_right()[0]
    assert all(h.get_right()[0] <= right + 1e-6 for h in table.header)
    # Header cells do not overlap
    lefts = [h.get_left()[0] for h in table.header]
    rights = [h.get_right()[0] for h in table.header]
    assert all(rights[i] < lefts[i + 1] for i in range(2))
    assert table.get_cell(0, 1).get_right()[0] == pytest.approx(table.get_column(1)[1].get_right()[0])
    small = Table(ROWS, columns=["mes"], max_rows=2)
    assert small.shape == (2, 1)


def test_draw_chart_plays_for_every_chart():
    charts = [
        BarChart([1, 2]), LineChart([1, 3, 2]), AreaChart([1, 2]), ScatterPlot([(1, 1), (2, 2)]),
        Histogram([1, 2, 2]), PieChart([1, 2]), DonutChart([1, 2]), Heatmap([[1]]), Table(ROWS),
    ]
    for chart in charts:
        anim = DrawChart(chart)
        assert anim.mobject is chart
        _run(anim)


def test_from_csv(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("name,value\nA,3\nB,5\n", encoding="utf-8")
    assert len(BarChart.from_csv(str(path), x="name", y="value").bars) == 2
    assert Table.from_csv(str(path)).shape == (2, 2)


# ---------------------------------------------------------------------------
# The browser
# ---------------------------------------------------------------------------

def test_browser_construction_preloads_its_labels(monkeypatch):
    from datacut.mobject import charts
    from datacut.mobject.svg.text_mobject import Text

    made = []

    async def fake_create(text, **kwargs):
        made.append(text)
        return Text(text, **kwargs)

    monkeypatch.setattr(charts.Text, "create", staticmethod(fake_create))
    charts._LABEL_CACHE.clear()
    chart = asyncio.run(BarChart._create_browser({"Uno": 1, "Dos": 2}, title="Hola"))
    assert len(chart.bars) == 2
    assert {"Uno", "Dos", "Hola"} <= set(made)
    chart = asyncio.run(LineChart.from_data_async([1, 2, 3]))
    assert len(chart.lines) == 1


def test_browser_transform_awaits_charts():
    from datacut.utils.browser_code_transform import transform_browser_source
    src = (
        "from datacut import *\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        a = LineChart([1, 2])\n"
        "        b = BarChart.from_data([1, 2])\n"
        "        self.play(DrawChart(a))\n"
    )
    out = transform_browser_source(src)
    assert "await LineChart.create(" in out
    assert "_browser_call_async(BarChart, 'from_data'" in out


def test_update_data_of_another_shape_finds_its_columns_again():
    rows = [{"m": "Jan", "a": 3, "b": 5}, {"m": "Feb", "a": 6, "b": 2}, {"m": "Mar", "a": 4, "b": 7}]
    line = LineChart.from_data(rows, x="m", y=["a", "b"])
    line.update_data({"Jan": 9, "Feb": 1, "Mar": 5})
    assert line.get_table().columns and line.x != "m"
    bars = BarChart.from_data(rows, x="m", y="a")
    bars.update_data([{"m": "Apr", "a": 1}], )          # same columns: kept
    assert bars.x == "m" and bars.y == "a"
