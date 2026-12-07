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
    AreaChart, BarChart, BarChartRace, ChartTransition, DonutChart, DrawChart, GrowLineChart,
    Heatmap, Histogram, LineChart, PieChart, Race, ScatterPlot, Table, interpolate_data,
)
from datacut.mobject.value_tracker import ValueTracker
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


# ---------------------------------------------------------------------------
# Data over time: races, lines drawn as time goes by, following a value
# ---------------------------------------------------------------------------

RACE = {
    2000: {"A": 3, "B": 5, "C": 2},
    2010: {"A": 8, "B": 6, "C": 7},
    2020: {"A": 4, "B": 9, "C": 12},
}


def _order(race):
    """The categories shown, top to bottom"""
    cats = race.get_categories()
    seen = [j for j in range(len(cats)) if race.bars[j].get_fill_opacity() > 0.5]
    return [cats[j] for j in sorted(seen, key=lambda j: -race.bars[j].get_y())]


def test_race_reads_long_wide_and_nested_data(tmp_path):
    nested = BarChartRace(RACE)
    long_rows = [{"year": y, "name": c, "v": v} for y, d in RACE.items() for c, v in d.items()]
    long = BarChartRace.from_data(long_rows[::-1], time="year", category="name", value="v")
    wide = BarChartRace.from_data([{"year": y, **d} for y, d in RACE.items()], time="year")
    path = tmp_path / "race.csv"
    path.write_text("year,name,v\n" + "\n".join(f"{r['year']},{r['name']},{r['v']}" for r in long_rows))
    from_csv = BarChartRace.from_csv(str(path), time="year", category="name", value="v")
    for race in (nested, long, wide, from_csv):
        assert race.get_periods() == [2000, 2010, 2020]     # numbers sorted, whatever the order
        assert sorted(race.get_categories()) == ["A", "B", "C"]
        assert race.values_at(1) == {"A": 8, "B": 6, "C": 7}
    # Columns guessed: time first, the text column the category, the number the value
    guessed = BarChartRace.from_data(long_rows)
    assert guessed.values_at(2)["C"] == 12
    # A category missing from a period keeps its value from the one before
    gaps = BarChartRace({1: {"A": 4, "B": 1}, 2: {"B": 2}, 3: {"A": 6}})
    assert gaps.values_at(1) == {"A": 4, "B": 2} and gaps.values_at(2) == {"A": 6, "B": 2}


def test_race_blends_values_and_places_between_periods():
    race = BarChartRace(RACE, max_bars=2)
    assert race.values_at(0.5) == {"A": 5.5, "B": 5.5, "C": 4.5}
    race.set_period(2000)
    assert _order(race) == ["B", "A"]                       # C is third: hidden by max_bars
    assert race.bars[2].get_fill_opacity() == pytest.approx(0)
    race.set_period(2020)
    assert _order(race) == ["C", "B"]
    assert race.get_period() == 2020
    race.set_period(2015)
    assert race.get_progress() == pytest.approx(1.5)
    assert race.get_period() == 2010
    # The leader's bar is the longest, the others in proportion
    race.set_progress(2)
    lengths = [b.get_width() for b in race.bars]
    assert lengths[2] > lengths[1] > lengths[0]
    assert lengths[1] / lengths[2] == pytest.approx(9 / 12, rel=1e-3)


def test_race_values_count_and_the_period_counts():
    race = BarChartRace(RACE, number_format="integer")
    race.set_progress(0.5)
    assert race.shown_values == ("6", "6", "4")              # 5.5, 5.5, 4.5 rounded
    assert race.shown_period == "2005"
    race.set_progress(2)
    assert race.shown_values == ("4", "9", "12")
    assert race.shown_period == "2020"
    # A number is made of glyphs, after a point marking where it starts
    assert len(race.value_labels[2].submobjects) == 3
    text = BarChartRace({"Q1": {"A": 1}, "Q2": {"A": 2}})
    text.set_progress(1)
    assert text.shown_period == "Q2"


def test_race_keeps_each_categorys_color():
    race = BarChartRace(RACE, colors={"C": "#FF0000"})
    before = [b.get_fill_color() for b in race.bars]
    race.set_progress(2)
    assert [b.get_fill_color() for b in race.bars] == before
    assert race.bars[2].get_fill_color().lower() == "#ff0000"


def test_race_moves_with_the_chart():
    race = BarChartRace(RACE)
    race.set_progress(0)
    race.scale(0.5).shift(2 * RIGHT + UP)
    before = race.bars[1].get_center()
    race.set_progress(2)
    race.set_progress(0)
    assert race.bars[1].get_center() == pytest.approx(before, abs=1e-6)
    assert race.axis.get_height() == pytest.approx(0.5 * race.height, rel=1e-3)


def test_race_animation():
    race = BarChartRace(RACE)
    anim = race.race(time_per_period=1.5)
    assert isinstance(anim, Race) and anim.run_time == pytest.approx(3)
    anim.begin()
    anim.interpolate(0.5)
    assert race.get_progress() == pytest.approx(1)
    anim.finish()
    assert race.get_progress() == pytest.approx(2)
    part = Race(race, start=2010, end=2020, run_time=2)
    assert (part.start_progress, part.end_progress, part.run_time) == (1, 2, 2)
    _run(DrawChart(race))
    race.update_data({2000: {"X": 1, "Y": 2}, 2001: {"X": 3, "Y": 1}})
    assert race.get_categories() == ["X", "Y"] and len(race.bars) == 2


def test_grow_line_chart_draws_left_to_right():
    chart = LineChart([0, 10, 0, 10, 0])
    full = chart.lines[0].copy()
    anim = GrowLineChart(chart, run_time=2, draw_frame=False)
    anim.begin()
    anim.interpolate(0)
    assert chart.lines[0].get_end()[0] == pytest.approx(chart.lines[0].get_start()[0])
    anim.interpolate(0.375)                                   # 1.5 points in: half way down to 0
    x0, x1 = full.get_start()[0], full.get_end()[0]
    assert chart.lines[0].get_end()[0] == pytest.approx(x0 + 0.375 * (x1 - x0), abs=1e-4)
    dot, number = chart.tips[0]
    assert dot.get_center() == pytest.approx(chart.lines[0].get_end(), abs=1e-6)
    assert number.shown_text == "5"
    assert [d.get_fill_opacity() for d in chart.dots[0]] == [1, 1, 0, 0, 0]
    anim.finish()
    assert np.allclose(chart.lines[0].get_points(), full.get_points())
    assert chart.tips[0][1].shown_text == "0"
    # Its axes drawn first, and the tip gone at the end when asked
    chart = AreaChart([1, 3, 2])
    _run(GrowLineChart(chart, keep_tip=False))
    assert chart.tips not in chart.submobjects


def test_interpolate_data():
    assert interpolate_data({"A": 0, "B": 10}, {"A": 10, "C": 4}, 0.5) == {"A": 5, "B": 5, "C": 2}
    assert interpolate_data([1, 2], [3, 6], 0.25) == [1.5, 3]
    rows_a = [{"m": "Jan", "v": 0}, {"m": "Feb", "v": 4}]
    rows_b = [{"m": "Jan", "v": 10}, {"m": "Feb", "v": 0}]
    assert interpolate_data(rows_a, rows_b, 0.5) == [{"m": "Jan", "v": 5}, {"m": "Feb", "v": 2}]


def test_charts_follow_a_tracker():
    year = ValueTracker(2000)
    bars = BarChart({"A": 1})
    bars.follow(year, {2000: {"A": 2, "B": 4}, 2010: {"A": 6, "B": 0}})
    assert bars.get_data() == {"A": 2, "B": 4}
    year.set_value(2005)
    bars.update(0)
    assert bars.get_data() == {"A": 4, "B": 2}
    year.set_value(3000)
    bars.update(0)
    assert bars.get_data() == {"A": 6, "B": 0}
    bars.unfollow()
    year.set_value(2000)
    bars.update(0)
    assert bars.get_data() == {"A": 6, "B": 0}
    # A function of the value
    line = LineChart([1, 2])
    n = ValueTracker(3)
    line.follow(n, lambda v: list(range(int(v))))
    assert line.get_data() == [0, 1, 2]
    # A race follows the period itself
    race = BarChartRace(RACE)
    race.follow(year)
    year.set_value(2015)
    race.update(0)
    assert race.get_progress() == pytest.approx(1.5)


def test_charts_follow_a_state_through_a_function():
    month = State(0)
    chart = BarChart([1])
    chart.follow(month, [{"A": 0}, {"A": 10}])
    month.set(0.5)
    assert chart.get_data() == {"A": 5}
    chart.follow(month, lambda m: [m, m * 2])
    month.set(2)
    assert chart.get_data() == [2, 4]
    chart.unfollow()
    month.set(3)
    assert chart.get_data() == [2, 4]
    with pytest.raises(TypeError):
        chart.follow(42)
    # A race follows a State holding the period
    period = State(2000)
    race = BarChartRace(RACE)
    race.follow(period)
    period.set(2020)
    assert race.get_progress() == pytest.approx(2)


def test_race_in_the_browser_preloads_its_labels_and_glyphs(monkeypatch):
    from datacut.mobject import charts

    monkeypatch.setattr(charts, "Text", _NoSyncText)
    _NoSyncText.made = []
    charts._LABEL_CACHE.clear()
    charts._GLYPHS.clear()
    data = {"Q1": {"Norte": 1500, "Sur": 20}, "Q2": {"Norte": 30, "Sur": 4000}}
    race = asyncio.run(BarChartRace._create_browser(data, title="Ventas"))
    assert {"Norte", "Sur", "Ventas", "Q1", "Q2", "80", "81", "8,"} <= set(_NoSyncText.made)
    # Every frame after is made from what was loaded: _NoSyncText fails if a Text is made
    for t in np.linspace(0, 1, 7):
        race.set_progress(t)
    assert race.shown_values[1] == "4,000"
    from datacut.utils.browser_code_transform import ASYNC_CREATE_MOBJECTS
    assert "BarChartRace" in ASYNC_CREATE_MOBJECTS


class _NoSyncText:
    """Text as it is in the browser: made only by awaiting create"""

    def __init__(self, *args, **kwargs):
        raise AssertionError(f"Text{args} made without awaiting it")

    @staticmethod
    async def create(text, **kwargs):
        from datacut.mobject.svg.text_mobject import Text
        _NoSyncText.made.append(text)
        return Text(text, **kwargs)

    made: list = []
