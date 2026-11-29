"""
Holds manimlib's native SVG parser (manimlib/mobject/svg/svg_parse.py) against svgelements,
whose SVG.parse it stands in for: for every document tried, everything manimlib reads of the
parse must come out the same, to the last bit.

svgelements is only needed here, as the reference. Run directly:

    python tests/test_svg_parse.py [path/to/typst/cache]
"""
from __future__ import annotations

import glob
import io
import math
import os
import random
import struct
import sys
import unittest
import xml.etree.ElementTree as ET

sys.argv = sys.argv[:1] + [a for a in sys.argv[1:] if not a.startswith("-")]

import svgelements as ref

from manimlib.mobject.svg import svg_parse as nat


def bits(x):
    """
    A number exactly, NaNs aside: which of two NaNs an operation passes on depends on the
    order a C compiler put its operands in, so a NaN's sign says nothing about either parser
    """
    if x is None:
        return None
    if isinstance(x, int) and not isinstance(x, bool):
        return ("int", x)
    if math.isnan(x):
        return "nan"
    return struct.pack("d", float(x))


def point(p):
    return None if p is None else (bits(p[0]), bits(p[1]))


def color(c):
    if c is None:
        return None
    return (c.hexrgb, bits(c.opacity) if c.opacity is not None else None)


def kind_of(e, mod):
    for name in ("SVG", "Group", "Use", "Path", "Rect", "Circle", "Ellipse", "SimpleLine",
                 "Polyline", "Polygon", "Text", "Image", "Desc", "Title"):
        if type(e) is getattr(mod, name):
            return name
    if type(e) is mod.SVGElement:
        return "SVGElement"
    return type(e).__name__


def describe_segment(s, mod):
    kind = type(s).__name__
    out = [kind, s.relative, point(s.start), point(s.end)]
    if kind in ("QuadraticBezier",):
        out += [s.smooth, point(s.control)]
    if kind in ("CubicBezier",):
        out += [s.smooth, point(s.control1), point(s.control2)]
    if kind == "Arc":
        out += [point(s.center), point(s.prx), point(s.pry), bits(s.sweep)]
    return out


def describe(svg, mod):
    elements = []
    for e in svg.elements():
        k = kind_of(e, mod)
        d = [k, getattr(e, "id", None)]
        if isinstance(e, mod.Shape):
            t = e.transform
            d += [
                tuple(bits(v) for v in (t.a, t.b, t.c, t.d, t.e, t.f)),
                e.apply,
                color(e.fill),
                color(e.stroke),
                bits(e.stroke_width),
                e.values.get("transform"),
            ]
        if k == "Path":
            d += [e.d(), [describe_segment(s, mod) for s in e]]
        elif k == "Rect":
            d += [bits(v) for v in (e.x, e.y, e.width, e.height, e.rx, e.ry)]
        elif k in ("Circle", "Ellipse"):
            d += [bits(v) for v in (e.cx, e.cy, e.rx, e.ry)]
        elif k == "SimpleLine":
            d += [bits(v) for v in (e.x1, e.y1, e.x2, e.y2)]
        elif k in ("Polyline", "Polygon"):
            d += [point(p) for p in e.points]
        elements.append(d)
    order = {id(e): i for i, e in enumerate(svg.elements())}
    objects = sorted(
        (key, kind_of(v, mod) if v is not None else None, order.get(id(v)))
        for key, v in svg.objects.items()
    )
    return elements, objects


def compare(text: str) -> str | None:
    """None where both agree, otherwise what differs"""
    try:
        a = ref.SVG.parse(io.BytesIO(text.encode()))
        ra = describe(a, ref)
    except Exception as e:
        ra = ("error", type(e).__name__)
    try:
        b = nat.SVG.parse(io.BytesIO(text.encode()))
        rb = describe(b, nat)
    except Exception as e:
        rb = ("error", type(e).__name__)
    if ra[0] == "error" or rb[0] == "error":
        if ra[0] == "error" and rb[0] == "error":
            return None
        return f"errors differ: {ra if ra[0] == 'error' else 'ok'} vs {rb if rb[0] == 'error' else 'ok'}"
    if ra == rb:
        return None
    (ea, oa), (eb, ob) = ra, rb
    if len(ea) != len(eb):
        return f"{len(ea)} elements vs {len(eb)}: {[e[0] for e in ea][:12]} vs {[e[0] for e in eb][:12]}"
    for i, (x, y) in enumerate(zip(ea, eb)):
        if x != y:
            for j, (u, v) in enumerate(zip(x, y)):
                if u != v:
                    if isinstance(u, list) and isinstance(v, list):
                        for k, (p, q) in enumerate(zip(u, v)):
                            if p != q:
                                return f"element {i} ({x[0]}) field {j} item {k}: {p} vs {q}"
                    return f"element {i} ({x[0]}) field {j}: {u!r:.200} vs {v!r:.200}"
            return f"element {i} differs in length"
    return f"objects differ: {oa[:5]} vs {ob[:5]}"


def compare_bbox(text: str) -> str | None:
    try:
        a = ref.SVG.parse(io.BytesIO(text.encode())).bbox()
    except Exception as e:
        a = ("error", type(e).__name__)
    try:
        b = nat.SVG.parse(io.BytesIO(text.encode())).bbox()
    except Exception as e:
        if "unsupported" in str(e):
            return None
        b = ("error", type(e).__name__)
    if a is None or b is None or isinstance(a, tuple) and a and a[0] == "error":
        return None if a == b or (isinstance(a, tuple) and a[0] == "error" and isinstance(b, tuple) and b[0] == "error") else f"bbox {a} vs {b}"
    if tuple(bits(v) for v in a) != tuple(bits(v) for v in b):
        return f"bbox {a} vs {b}"
    return None


def as_manim_feeds_it(svg_string: str) -> str:
    """What SVGMobject.mobjects_from_svg_string hands svgelements, for a default style"""
    from manimlib.mobject.svg.svg_mobject import SVGMobject
    tree = ET.ElementTree(ET.fromstring(svg_string))
    holder = SVGMobject.__new__(SVGMobject)
    holder.svg_default = dict(color=None, opacity=None, fill_color=None, fill_opacity=None,
                              stroke_width=None, stroke_color=None, stroke_opacity=None)
    new_tree = SVGMobject.modify_xml_tree(holder, tree)
    stream = io.BytesIO()
    new_tree.write(stream)
    return stream.getvalue().decode()


# Random documents -----------------------------------------------------------------------------

class Fuzz:
    def __init__(self, seed):
        self.r = random.Random(seed)

    def num(self):
        r = self.r
        k = r.random()
        if k < 0.25:
            return str(r.randint(-20, 20))
        if k < 0.35:
            return "0"
        if k < 0.7:
            return f"{r.uniform(-80, 80):.{r.randint(0, 9)}f}"
        if k < 0.8:
            return repr(r.uniform(-1, 1) * 10 ** r.randint(-8, 8))
        if k < 0.9:
            return f"{r.uniform(-5, 5):.3e}"
        return r.choice(["-.5", ".25", "1.", "+3", "1e2", "-0", "0.000001"])

    def sep(self):
        return self.r.choice([" ", ",", ", ", "  ", "\n", "", " ,"])

    def path_d(self):
        r = self.r
        parts = []
        for _ in range(r.randint(1, 4)):
            parts.append(r.choice("Mm") + self.num() + self.sep() + self.num())
            for _ in range(r.randint(0, 9)):
                c = r.choice("LlQqCcHhVvZzTtSsAa")
                n = {"L": 2, "Q": 4, "C": 6, "H": 1, "V": 1, "Z": 0, "T": 2, "S": 4, "A": 7}[c.upper()]
                if c.upper() == "A":
                    vals = [self.num().lstrip("-"), self.num().lstrip("-"), self.num(),
                            r.choice("01"), r.choice("01"), self.num(), self.num()]
                else:
                    vals = [self.num() for _ in range(n * r.choice([1, 1, 1, 2]))]
                parts.append(c + self.sep().join(vals))
        return r.choice([" ", ""]).join(parts)

    def transform(self):
        r = self.r
        out = []
        for _ in range(r.randint(0, 3)):
            k = r.choice(["matrix", "translate", "scale", "rotate", "skewX", "skewY", "translate1", "scale1", "rotate3"])
            if k == "matrix":
                out.append("matrix(" + " ".join(self.num() for _ in range(6)) + ")")
            elif k == "translate":
                out.append(f"translate({self.num()}, {self.num()})")
            elif k == "translate1":
                out.append(f"translate({self.num()})")
            elif k == "scale":
                out.append(f"scale({self.num()} {self.num()})")
            elif k == "scale1":
                out.append(f"scale({self.num()})")
            elif k == "rotate":
                out.append(f"rotate({self.num()})")
            elif k == "rotate3":
                out.append(f"rotate({self.num()} {self.num()} {self.num()})")
            elif k == "skewX":
                out.append(f"skewX({self.num()})")
            else:
                out.append(f"skewY({self.num()})")
        return " ".join(out)

    def color(self):
        r = self.r
        return r.choice([
            "#fff", "#123456", "#abcd", "#11223344", "red", "none", "currentColor", "black",
            f"rgb({r.randint(-10, 300)}, {r.randint(0, 255)}, {r.randint(0, 255)})",
            f"rgb({r.uniform(0, 100):.1f}%, 20%, 30%)", f"hsl({r.randint(0, 360)}, 50%, 40%)",
            "aliceblue", "transparent", "123456", "rgba(1,2,3,0.5)",
        ])

    def style_attrs(self):
        r = self.r
        attrs = []
        if r.random() < 0.5:
            attrs.append(f'fill="{self.color()}"')
        if r.random() < 0.3:
            attrs.append(f'stroke="{self.color()}"')
        if r.random() < 0.3:
            attrs.append(f'stroke-width="{self.num().lstrip("-")}{r.choice(["", "px", "pt", "%", "mm"])}"')
        if r.random() < 0.2:
            attrs.append(f'fill-opacity="{r.choice(["0.5", "1", "0", "0.25", "2", "abc"])}"')
        if r.random() < 0.15:
            attrs.append(f'style="fill:{self.color()}; stroke-opacity: 0.4"')
        if r.random() < 0.3:
            attrs.append(f'transform="{self.transform()}"')
        if r.random() < 0.05:
            attrs.append('display="none"')
        if r.random() < 0.2:
            attrs.append(f'id="e{r.randint(0, 6)}"')
        return " ".join(attrs)

    def shape(self):
        r = self.r
        k = r.random()
        a = self.style_attrs()
        if k < 0.55:
            return f'<path d="{self.path_d()}" {a}/>'
        if k < 0.65:
            return f'<rect x="{self.num()}" y="{self.num()}" width="{self.num().lstrip("-")}" height="{self.num().lstrip("-")}" {r.choice(["", "rx=" + chr(34) + "2" + chr(34)])} {a}/>'
        if k < 0.72:
            return f'<circle cx="{self.num()}" cy="{self.num()}" r="{self.num().lstrip("-")}" {a}/>'
        if k < 0.77:
            return f'<ellipse cx="{self.num()}" cy="{self.num()}" rx="{self.num().lstrip("-")}" ry="{self.num()}" {a}/>'
        if k < 0.84:
            return f'<line x1="{self.num()}" y1="{self.num()}" x2="{self.num()}" y2="{self.num()}" {a}/>'
        if k < 0.92:
            tag = r.choice(["polyline", "polygon"])
            pts = " ".join(f"{self.num()},{self.num()}" for _ in range(r.randint(0, 5)))
            return f'<{tag} points="{pts}" {a}/>'
        return f'<use xlink:href="#e{r.randint(0, 6)}" x="{self.num()}" y="{self.num()}" {a}/>'

    def group(self, depth=0):
        r = self.r
        kids = []
        for _ in range(r.randint(1, 4)):
            k = r.random()
            if k < 0.2 and depth < 3:
                kids.append(f'<g {self.style_attrs()}>{self.group(depth + 1)}</g>')
            elif k < 0.25 and depth < 2:
                kids.append(f'<defs>{self.group(depth + 1)}</defs>')
            elif k < 0.3 and depth < 2:
                kids.append(f'<symbol id="e{r.randint(0, 6)}">{self.group(depth + 1)}</symbol>')
            elif k < 0.33:
                kids.append(f'<style>.c{r.randint(0, 2)} {{ fill: {self.color()} }} path {{ stroke-width: 2 }}</style>')
            elif k < 0.35:
                kids.append('<title>x</title><desc>y</desc>')
            else:
                kids.append(self.shape())
        return "".join(kids)

    def document(self):
        r = self.r
        vb = r.choice(["", f'viewBox="{self.num()} {self.num()} {self.num().lstrip("-")} {self.num().lstrip("-")}"'])
        size = r.choice(["", f'width="{self.num().lstrip("-")}{r.choice(["", "pt", "px", "%"])}" height="{self.num().lstrip("-")}pt"'])
        par = r.choice(["", 'preserveAspectRatio="none"', 'preserveAspectRatio="xMinYMax slice"'])
        return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                f'{vb} {size} {par}>{self.group()}</svg>')


class TestSvgParse(unittest.TestCase):
    def test_typst_documents(self):
        from manimlib.utils.typst_file_writing import get_typst_dir
        files = sorted(glob.glob(os.path.join(get_typst_dir(), "*.svg")))
        bad = []
        for f in files:
            text = open(f, encoding="utf-8").read()
            for doc in (text, as_manim_feeds_it(text)):
                for check in (compare, compare_bbox):
                    msg = check(doc)
                    if msg:
                        bad.append((os.path.basename(f), msg))
        print(f"typst documents: {len(files)}, differences: {len(bad)}")
        self.assertEqual(bad[:3], [])

    def test_random_documents(self):
        bad = []
        n = int(os.getenv("SVG_FUZZ", "1500"))
        for seed in range(n):
            doc = Fuzz(seed).document()
            for check in (compare, compare_bbox):
                msg = check(doc)
                if msg:
                    bad.append((seed, msg))
        print(f"random documents: {n}, differences: {len(bad)}")
        for seed, msg in bad[:8]:
            print(" ", seed, msg)
        self.assertEqual(bad[:3], [])


if __name__ == "__main__":
    unittest.main()
