from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Media & Shaders'

from xml.etree import ElementTree as ET

import numpy as np
from datacut.mobject.svg import svg_parse as se
import copy
import io
from pathlib import Path

from datacut.constants import RIGHT
from datacut.constants import TAU
from datacut.logger import log
from datacut.mobject.geometry import Circle
from datacut.mobject.svg import path_cache
from datacut.utils import native
from datacut.mobject.geometry import Line
from datacut.mobject.geometry import Polygon
from datacut.mobject.geometry import Polyline
from datacut.mobject.geometry import Rectangle
from datacut.mobject.geometry import RoundedRectangle
from datacut.mobject.types.vectorized_mobject import VMobject
from datacut.utils.bezier import quadratic_bezier_points_for_arc
from datacut.utils.images import get_full_vector_image_path
from datacut.utils.iterables import hash_obj
from datacut.utils.space_ops import rotation_about_z
from datacut.typing import UnsignedFloat

from typing import TYPE_CHECKING
from datacut.typing import Annotated, CompilableText, OneOf
if TYPE_CHECKING:
    from datacut.typing import Opacity, SVGPath, StrokeWidth
    from datacut.typing import ManimColor, Vect3Array


# A stroke_width of 100 spans one unit of a default scale frame, see
# STROKE_WIDTH_CONVERSION in shaders/stroke.wgsl
STROKE_WIDTHS_PER_UNIT: float = 100.0

SVG_HASH_TO_MOB_MAP: dict[int, list[VMobject]] = {}
PATH_TO_POINTS: dict[str, Vect3Array] = {}


def get_svg_content_height(svg_string: str) -> float:
    root = ET.fromstring(svg_string)
    # The browser Pango backend already measured the ink extents before
    # writing its SVG. Reuse that exact measurement instead of reparsing all
    # glyph paths through svgelements.
    measured_height = root.attrib.get("data-manim-content-height")
    if measured_height is not None:
        try:
            value = float(measured_height)
            if np.isfinite(value) and value > 0:
                return value
        except (TypeError, ValueError):
            pass

    # Strip root attributes to match SVGMobject.modify_xml_tree,
    # which avoids viewBox unit conversions (e.g. pt to px for dvisvgm)
    root = ET.fromstring(svg_string)
    root.attrib.clear()
    SVGMobject._convert_svg_images(root, include_patterns=False)
    data_stream = io.BytesIO()
    ET.ElementTree(root).write(data_stream)
    data_stream.seek(0)
    svg = se.SVG.parse(data_stream)
    bbox = svg.bbox()
    if bbox is None:
        raise ValueError("SVG has no content to measure")
    return bbox[3] - bbox[1]


def _convert_point_to_3d(x: float, y: float) -> np.ndarray:
    return np.array([x, y, 0.0])


class SVGMobject(VMobject):
    file_name: str = ""
    height: float | None = None
    width: float | None = None

    def __init__(
        self,
        file_name: Annotated[SVGPath, OneOf("source")] = "",
        svg_string: Annotated[CompilableText, OneOf("source")] = "",
        should_center: bool = True,
        height: UnsignedFloat | None = 2.0,
        width: UnsignedFloat | None = None,
        # Style that overrides the original svg
        color: ManimColor = None,
        fill_color: ManimColor = None,
        fill_opacity: Opacity | None = None,
        stroke_width: StrokeWidth | None = None,
        stroke_color: ManimColor = None,
        stroke_opacity: Opacity | None = None,
        # Style that fills only when not specified
        # If None, regarded as default values from svg standard
        svg_default: dict = dict(
            color=None,
            opacity=None,
            fill_color=None,
            fill_opacity=None,
            stroke_width=None,
            stroke_color=None,
            stroke_opacity=None,
        ),
        path_string_config: dict = dict(),
        **kwargs
    ):
        if svg_string != "":
            self.svg_string = svg_string
        elif file_name != "":
            self.svg_string = self.file_name_to_svg_string(file_name)
        elif self.file_name != "":
            self.svg_string = self.file_name_to_svg_string(self.file_name)
        else:
            raise Exception("Must specify either a file_name or svg_string SVGMobject")

        self.svg_default = dict(svg_default)
        self.path_string_config = dict(path_string_config)

        super().__init__(**kwargs)
        self.init_svg_mobject()
        self.ensure_positive_orientation()
        # Capture ShaderFill 3D UV frames after flip(RIGHT) and ensure_positive_orientation()
        from datacut.css.shader_fill import get_shader_fill, _capture_uv_frame
        for sm in self.get_family():
            sf = get_shader_fill(sm)
            if sf is not None:
                sf._uv_frame = _capture_uv_frame(sm, y_down=False)

        # Initialize position
        height = height or self.height
        width = width or self.width

        initial_height = self.get_height()

        if should_center:
            self.center()
        if height is not None:
            self.set_height(height)
        if width is not None:
            self.set_width(width)

        # Widths read from the file are in the svg's own user units, while the geometry
        # above has just been resized to the requested height or width. Converting them
        # keeps a stroke the thickness it looks in the file, whatever units that file
        # happens to be drawn in.
        if initial_height > 0:
            units_per_user_unit = self.get_height() / initial_height
            self.scale_stroke_widths(STROKE_WIDTHS_PER_UNIT * units_per_user_unit)

        # Rather than passing style into super().__init__
        # do it after svg has been taken in. Left until last so that a width asked for
        # here is the width drawn, rather than something the resizing above has scaled.
        self.set_style(
            fill_color=color or fill_color,
            fill_opacity=fill_opacity,
            stroke_color=color or stroke_color,
            stroke_width=stroke_width,
            stroke_opacity=stroke_opacity,
        )

    def init_svg_mobject(self) -> None:
        hash_val = hash_obj(self.hash_seed)
        if hash_val in SVG_HASH_TO_MOB_MAP:
            submobs = [sm.copy() for sm in SVG_HASH_TO_MOB_MAP[hash_val]]
        else:
            submobs = self.mobjects_from_svg_string(self.svg_string)
            SVG_HASH_TO_MOB_MAP[hash_val] = [sm.copy() for sm in submobs]

        self.add(*submobs)
        self.flip(RIGHT)  # Flip y

    @property
    def hash_seed(self) -> tuple:
        # Returns data which can uniquely represent the result of `init_points`.
        # The hashed value of it is stored as a key in `SVG_HASH_TO_MOB_MAP`.
        return (
            self.__class__.__name__,
            self.svg_default,
            self.path_string_config,
            self.svg_string
        )

    def mobjects_from_svg_string(self, svg_string: str) -> list[VMobject]:
        element_tree = ET.ElementTree(ET.fromstring(svg_string))
        new_tree = self.modify_xml_tree(element_tree)

        # New svg based on tree contents
        data_stream = io.BytesIO()
        new_tree.write(data_stream)
        data_stream.seek(0)
        svg = se.SVG.parse(data_stream)
        data_stream.close()

        self._svg_gradients = self._build_svg_gradients(getattr(svg, "gradients", None))

        with path_cache.bundle_for(svg_string):
            return self.mobjects_from_svg(svg)

    @staticmethod
    def _build_svg_gradients(raw_gradients: dict | None) -> dict:
        if not raw_gradients:
            return {}
        from datacut.css.gradients import (
            BackgroundImage,
            ColorStop,
            LinearGradient,
            RadialGradient,
            parse_css_color,
        )

        out: dict = {}
        for gid, spec in raw_gradients.items():
            if len(spec) >= 9:
                _, kind, angle_deg, cx, cy, r, repeating, raw_stops, image_href = spec[:9]
            else:
                _, kind, angle_deg, cx, cy, r, repeating, raw_stops = spec[:8]
                image_href = None
            if kind == "pattern_image" and image_href:
                if gid.startswith("__dc_svg_img_"):
                    out[gid] = BackgroundImage(source=str(image_href), size="stretch", repeat="no-repeat")
                else:
                    out[gid] = BackgroundImage(source=str(image_href), size="cover", repeat="repeat")
                continue
            stops = []
            for offset, hexrgb, op in raw_stops:
                rgba = parse_css_color(hexrgb).copy()
                rgba[3] *= float(op)
                stops.append(ColorStop(rgba, float(offset)))
            if not stops:
                continue
            if kind == "linear":
                out[gid] = LinearGradient(stops=stops, angle=float(angle_deg), repeating=bool(repeating))
            else:
                out[gid] = RadialGradient(
                    stops=stops,
                    shape="circle",
                    center=(float(cx), float(cy)),
                    radius=(max(float(r), 1e-4), max(float(r), 1e-4)),
                    repeating=bool(repeating),
                )
        return out

    def file_name_to_svg_string(self, file_name: str) -> str:
        return Path(get_full_vector_image_path(file_name)).read_text()

    def modify_xml_tree(self, element_tree: ET.ElementTree) -> ET.ElementTree:
        config_style_attrs = self.generate_config_style_dict()
        style_keys = (
            "fill",
            "fill-opacity",
            "stroke",
            "stroke-opacity",
            "stroke-width",
            "style"
        )
        root = element_tree.getroot()
        style_attrs = {
            k: v
            for k, v in root.attrib.items()
            if k in style_keys
        }

        # Ignore other attributes in case that svgelements cannot parse them
        SVG_XMLNS = "{http://www.w3.org/2000/svg}"
        new_root = ET.Element("svg")
        config_style_node = ET.SubElement(new_root, f"{SVG_XMLNS}g", config_style_attrs)
        root_style_node = ET.SubElement(config_style_node, f"{SVG_XMLNS}g", style_attrs)
        root_style_node.extend(root)
        self._convert_svg_images(new_root)
        return ET.ElementTree(new_root)

    @staticmethod
    def _convert_svg_images(root: ET.Element, include_patterns: bool = True) -> None:
        """
        Convert SVG `<image>` elements into renderable SVG nodes:
        - Embedded `data:image/svg+xml` images are inlined as `<g>` subtrees with
          scoped IDs so their vector paths and gradients parse natively.
        - Raster images (`data:image/png;base64,...`, JPEG, WebP, file paths) are
          converted into `<rect fill="url(#__dc_svg_img_N)">` backed by a
          `<pattern><image href="..."/></pattern>` in `<defs>`, which `SVGMobject`
          renders with GPU `set_image_fill`.
        """
        import base64
        import re
        import urllib.parse

        SVG_NS = "{http://www.w3.org/2000/svg}"
        XLINK_HREF = "{http://www.w3.org/1999/xlink}href"

        def _local_tag(el: ET.Element) -> str:
            t = el.tag
            return t.rsplit("}", 1)[-1] if "}" in t else t

        def _parse_len(val: str | None) -> float | None:
            if not val:
                return None
            m = re.match(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)", val)
            return float(m.group(1)) if m else None

        def _decode_data_uri(uri: str) -> bytes | None:
            try:
                header, payload = uri.split(",", 1)
                if ";base64" in header.lower():
                    return base64.b64decode(payload)
                return urllib.parse.unquote_to_bytes(payload)
            except Exception:
                return None

        def _infer_raster_size(href: str) -> tuple[float, float]:
            try:
                from PIL import Image
                if href.lstrip().startswith("data:"):
                    raw = _decode_data_uri(href.lstrip())
                    if raw:
                        with Image.open(io.BytesIO(raw)) as im:
                            return float(im.width), float(im.height)
                else:
                    from datacut.utils.images import get_full_raster_image_path
                    try:
                        p = get_full_raster_image_path(href)
                    except Exception:
                        p = href
                    with Image.open(p) as im:
                        return float(im.width), float(im.height)
            except Exception:
                pass
            return 1.0, 1.0

        def _inline_svg_image(img_el: ET.Element, href: str, idx: int) -> ET.Element | None:
            raw = _decode_data_uri(href.lstrip())
            if not raw:
                return None
            try:
                inner_root = ET.fromstring(raw.decode("utf-8", errors="replace"))
            except Exception:
                return None

            prefix = f"__dc_esvg_{idx}_"
            # Collect all internal IDs so we only rewrite local references
            local_ids: set[str] = set()
            for node in inner_root.iter():
                nid = node.attrib.get("id")
                if nid:
                    local_ids.add(nid)
            if local_ids:
                url_re = re.compile(r"url\(\s*#([^)\s]+)\s*\)")
                for node in inner_root.iter():
                    nid = node.attrib.get("id")
                    if nid in local_ids:
                        node.attrib["id"] = prefix + nid
                    for attr_k, attr_v in list(node.attrib.items()):
                        if attr_k in ("href", XLINK_HREF) and attr_v.startswith("#"):
                            ref = attr_v[1:]
                            if ref in local_ids:
                                node.attrib[attr_k] = "#" + prefix + ref
                        elif "url(#" in attr_v:
                            node.attrib[attr_k] = url_re.sub(
                                lambda m: f"url(#{prefix}{m.group(1)})" if m.group(1) in local_ids else m.group(0),
                                attr_v,
                            )

            transforms: list[str] = []
            if img_el.attrib.get("transform"):
                transforms.append(img_el.attrib["transform"])
            ix = _parse_len(img_el.attrib.get("x")) or 0.0
            iy = _parse_len(img_el.attrib.get("y")) or 0.0
            if ix != 0.0 or iy != 0.0:
                transforms.append(f"translate({ix} {iy})")

            # Match explicit <image width height> to embedded SVG's viewBox/size
            iw = _parse_len(img_el.attrib.get("width"))
            ih = _parse_len(img_el.attrib.get("height"))
            vb = inner_root.attrib.get("viewBox")
            vx = vy = 0.0
            vw = _parse_len(inner_root.attrib.get("width"))
            vh = _parse_len(inner_root.attrib.get("height"))
            if vb:
                parts = [float(p) for p in re.split(r"[\s,]+", vb.strip()) if p]
                if len(parts) == 4:
                    vx, vy, vw, vh = parts
            if iw and ih and vw and vh and vw > 0 and vh > 0:
                sx, sy = iw / vw, ih / vh
                if abs(sx - 1.0) > 1e-6 or abs(sy - 1.0) > 1e-6:
                    transforms.append(f"scale({sx} {sy})")
            if vx != 0.0 or vy != 0.0:
                transforms.append(f"translate({-vx} {-vy})")

            g_attrib: dict[str, str] = {}
            if img_el.attrib.get("id"):
                g_attrib["id"] = img_el.attrib["id"]
            if img_el.attrib.get("opacity"):
                g_attrib["opacity"] = img_el.attrib["opacity"]
            if transforms:
                g_attrib["transform"] = " ".join(transforms)

            g = ET.Element(f"{SVG_NS}g", g_attrib)
            for child in list(inner_root):
                g.append(child)
            return g

        defs_el: ET.Element | None = None
        for el in root.iter():
            if _local_tag(el) == "defs":
                defs_el = el
                break

        counter = 0

        def _walk(parent: ET.Element) -> None:
            nonlocal counter, defs_el
            if _local_tag(parent) == "pattern":
                return
            for i, child in enumerate(list(parent)):
                tag = _local_tag(child)
                if tag == "image":
                    href = (child.attrib.get("href") or child.attrib.get(XLINK_HREF) or "").strip()
                    if not href:
                        continue
                    idx = counter
                    counter += 1
                    if href.lower().startswith("data:image/svg+xml"):
                        inlined = _inline_svg_image(child, href, idx)
                        if inlined is not None:
                            parent[i] = inlined
                            _walk(inlined)
                            continue
                    # Raster image -> <pattern><image href="..."/></pattern> + <rect fill="url(#...)">
                    if include_patterns:
                        if defs_el is None:
                            defs_el = ET.Element(f"{SVG_NS}defs")
                            root.insert(0, defs_el)
                        pat_id = f"__dc_svg_img_{idx}"
                        pat = ET.SubElement(
                            defs_el,
                            f"{SVG_NS}pattern",
                            {"id": pat_id, "patternUnits": "objectBoundingBox", "width": "1", "height": "1"},
                        )
                        ET.SubElement(pat, f"{SVG_NS}image", {"href": href})
                    else:
                        pat_id = None

                    w_val = _parse_len(child.attrib.get("width"))
                    h_val = _parse_len(child.attrib.get("height"))
                    if w_val is None or h_val is None:
                        iw, ih = _infer_raster_size(href)
                        if w_val is None:
                            w_val = iw
                        if h_val is None:
                            h_val = ih

                    rect_attrib: dict[str, str] = {
                        "x": child.attrib.get("x", "0"),
                        "y": child.attrib.get("y", "0"),
                        "width": str(w_val),
                        "height": str(h_val),
                        "fill": f"url(#{pat_id})" if pat_id else "#ffffff",
                        "stroke": "none",
                    }
                    for keep in ("id", "transform", "opacity", "fill-opacity"):
                        if keep in child.attrib:
                            rect_attrib[keep] = child.attrib[keep]
                    parent[i] = ET.Element(f"{SVG_NS}rect", rect_attrib)
                else:
                    _walk(child)

        _walk(root)

    def generate_config_style_dict(self) -> dict[str, str]:
        keys_converting_dict = {
            "fill": ("color", "fill_color"),
            "fill-opacity": ("opacity", "fill_opacity"),
            "stroke": ("color", "stroke_color"),
            "stroke-opacity": ("opacity", "stroke_opacity"),
            "stroke-width": ("stroke_width",)
        }
        svg_default_dict = self.svg_default
        result = {}
        for svg_key, style_keys in keys_converting_dict.items():
            for style_key in style_keys:
                if svg_default_dict[style_key] is None:
                    continue
                result[svg_key] = str(svg_default_dict[style_key])
        return result

    def mobjects_from_svg(self, svg: se.SVG) -> list[VMobject]:
        result = []
        for shape in svg.elements():
            if isinstance(shape, (se.Group, se.Use)):
                continue
            elif isinstance(shape, se.Path):
                mob = self.path_to_mobject(shape, svg)
            elif isinstance(shape, se.SimpleLine):
                mob = self.line_to_mobject(shape)
            elif isinstance(shape, se.Rect):
                mob = self.rect_to_mobject(shape)
            elif isinstance(shape, (se.Circle, se.Ellipse)):
                mob = self.ellipse_to_mobject(shape)
            elif isinstance(shape, se.Polygon):
                mob = self.polygon_to_mobject(shape)
            elif isinstance(shape, se.Polyline):
                mob = self.polyline_to_mobject(shape)
            # elif isinstance(shape, se.Text):
            #     mob = self.text_to_mobject(shape)
            elif type(shape) == se.SVGElement:
                continue
            else:
                log.warning("Unsupported element type: %s", type(shape))
                continue
            if not mob.has_points():
                continue
            if isinstance(shape, se.GraphicObject):
                self.apply_style_to_mobject(mob, shape)
            if isinstance(shape, se.Transformable) and shape.apply:
                self.handle_transform(mob, shape.transform)
            result.append(mob)
        return result

    @staticmethod
    def handle_transform(mob: VMobject, matrix: se.Matrix) -> VMobject:
        mat = np.array([
            [matrix.a, matrix.c],
            [matrix.b, matrix.d]
        ])
        vec = np.array([matrix.e, matrix.f, 0.0])
        mob.apply_matrix(mat)
        mob.shift(vec)
        return mob

    def apply_style_to_mobject(
        self,
        mob: VMobject,
        shape: se.GraphicObject
    ) -> VMobject:
        # svgelements hands back a stroke width of 1.0 even for a shape painted with
        # `stroke: none`, so the width is only taken when a stroke color came with it.
        # Otherwise it is zeroed, which is what an unstroked shape should draw as.
        has_stroke = shape.stroke is not None and shape.stroke.hexrgb is not None
        mob.set_style(
            stroke_width=shape.stroke_width if has_stroke else 0.0,
            stroke_color=shape.stroke.hexrgb if has_stroke else None,
            stroke_opacity=shape.stroke.opacity if has_stroke else None,
            fill_color=shape.fill.hexrgb,
            fill_opacity=shape.fill.opacity
        )

        # Resolve Rust-parsed SVG `fill="url(#gradId)"` (gradient or pattern image) to GPU ShaderFill
        fill_url = getattr(shape, "fill_url", None)
        svg_grads = getattr(self, "_svg_gradients", None)
        if fill_url and svg_grads and fill_url in svg_grads:
            from datacut.css.gradients import BackgroundImage
            paint = svg_grads[fill_url]
            fill_op = float(shape.fill.opacity) if (shape.fill is not None and shape.fill.opacity is not None) else 1.0
            mob.set_fill(color="#FFFFFF", opacity=1.0, recurse=False)
            if fill_url.startswith("__dc_svg_img_"):
                mob.set_stroke(width=0.0, opacity=0.0, recurse=False)
            if isinstance(paint, BackgroundImage):
                mob.set_image_fill(paint, opacity=fill_op)
            else:
                mob.set_gradient_fill(paint, opacity=fill_op)

        return mob

    def path_to_mobject(self, path: se.Path, svg: se.SVG) -> VMobjectFromSVGPath:
        if path.id in svg.objects:
            # If this path reuses a referenced definition (<use>), build the mobject from
            # the original geometry.
            # We apply the transform ourselves so we (1) keep the full precision of the 
            # reference and (2) only store one entry in PATH_TO_POINTS.
            ref_path = svg.objects[path.id]
            mob = VMobjectFromSVGPath(ref_path, **self.path_string_config)
            if 'transform' in path.values:
                matrix = se.Matrix(path.values['transform'])
                rotation = np.array([[matrix.a, matrix.b],
                                     [matrix.c, matrix.d]])
                translation = np.array([[matrix.e, matrix.f]])
                mob.apply_points_function(
                    lambda points: np.concatenate([points[:, :2] @ rotation + translation,
                                                   points[:, [2]]],
                                                  axis=1),
                    about_point=None,
                    about_edge=None,
                    works_on_bounding_box=False)
            return mob
        else:
            return VMobjectFromSVGPath(path, **self.path_string_config)

    def line_to_mobject(self, line: se.SimpleLine) -> Line:
        return Line(
            start=_convert_point_to_3d(line.x1, line.y1),
            end=_convert_point_to_3d(line.x2, line.y2)
        )

    def rect_to_mobject(self, rect: se.Rect) -> Rectangle:
        if rect.rx == 0 or rect.ry == 0:
            mob = Rectangle(
                width=rect.width,
                height=rect.height,
            )
        else:
            mob = RoundedRectangle(
                width=rect.width,
                height=rect.height * rect.rx / rect.ry,
                corner_radius=rect.rx
            )
            mob.stretch_to_fit_height(rect.height)
        mob.shift(_convert_point_to_3d(
            rect.x + rect.width / 2,
            rect.y + rect.height / 2
        ))
        return mob

    def ellipse_to_mobject(self, ellipse: se.Circle | se.Ellipse) -> Circle:
        mob = Circle(radius=ellipse.rx)
        mob.stretch_to_fit_height(2 * ellipse.ry)
        mob.shift(_convert_point_to_3d(
            ellipse.cx, ellipse.cy
        ))
        return mob

    def polygon_to_mobject(self, polygon: se.Polygon) -> Polygon:
        points = [
            _convert_point_to_3d(*point)
            for point in polygon
        ]
        return Polygon(*points)

    def polyline_to_mobject(self, polyline: se.Polyline) -> Polyline:
        points = [
            _convert_point_to_3d(*point)
            for point in polyline
        ]
        return Polyline(*points)

    def text_to_mobject(self, text: se.Text):
        pass

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M5 2.5H14.5L19.5 7.5V21.5H5Z" fill="#1E293B" stroke="#94A3B8" stroke-width="1.3" stroke-linejoin="round"/>'
        '<path d="M14.5 2.5V7.5H19.5" stroke="#94A3B8" stroke-width="1.1" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<polygon points="12.5,10 13.6,12.5 16.3,12.8 14.2,14.6 14.9,17.2 12.5,15.8 10.1,17.2 10.8,14.6 8.7,12.8 11.4,12.5" fill="#58C4DD"/>'
        '</svg>'
    )


# The segments the native tracer takes, by its code for each and the points it reads off
# them, see native/src/trace.rs
NATIVE_SEGMENT_CODES = {
    se.Move: (0, ("end",)),
    se.Close: (1, ()),
    se.Line: (2, ("end",)),
    se.QuadraticBezier: (3, ("control", "end")),
    se.CubicBezier: (4, ("control1", "control2", "end")),
}
# What the native tracer mirrors, so that a class doing any of it otherwise is left alone
NATIVE_TRACE_METHODS = (
    "start_new_path", "add_line_to", "add_quadratic_bezier_curve_to",
    "add_cubic_bezier_curve_to", "close_path", "is_closed", "has_new_path_started",
    "append_points", "set_points", "consider_points_equal", "resize_points",
    "set_subpath_range", "get_subpath_range", "get_last_point",
)
# How many paths in a run are traced both ways and compared, see trace_natively
_native_trace_checks = 3


class VMobjectFromSVGPath(VMobject):
    def __init__(
        self,
        path_obj: se.Path,
        **kwargs
    ):
        # caches (transform.inverse(), rot, shift)
        self.transform_cache: tuple[se.Matrix, np.ndarray, np.ndarray] | None = None

        self.path_obj = path_obj
        super().__init__(**kwargs)

    def init_points(self) -> None:
        # After a given svg_path has been converted into points, the result
        # will be saved so that future calls for the same pathdon't need to
        # retrace the same computation.
        path_string = self.path_obj.d()
        if path_string not in PATH_TO_POINTS:
            self.trace_or_restore()
            # Save for future use
            PATH_TO_POINTS[path_string] = self.get_points().copy()
        else:
            points = PATH_TO_POINTS[path_string]
            self.set_points(points)

    def trace_or_restore(self) -> None:
        """
        handle_commands, or, where an earlier run traced exactly this path into exactly this
        data, what it left behind then, see path_cache
        """
        bundle = path_cache.active_bundle()
        key = path_cache.trace_key(self.path_obj, self.data) if bundle is not None else None
        if key is not None:
            entry = bundle.entries.get(key)
            if entry is not None and path_cache.restore(self.data, entry):
                return
        self.handle_commands()
        if key is not None:
            bundle.entries[key] = path_cache.take(self.data)
            bundle.dirty = True

    def handle_commands(self) -> None:
        if not self.trace_natively():
            self.handle_commands_in_python()

    def native_trace(self):
        """
        What the native tracer makes of this path, see native/src/trace.rs, or None where it
        cannot stand in for handle_commands_in_python
        """
        if (
            native.trace_path is None
            or len(self.data) != 0
            or self.use_simple_quadratic_approx
            or self.long_lines
            or self.tolerance_for_point_equality != 1e-8
            or any(
                getattr(type(self), name) is not getattr(VMobject, name)
                for name in NATIVE_TRACE_METHODS
            )
        ):
            return None
        given = getattr(self.path_obj, "native_trace_input", None)
        if given is not None:
            return native.trace_path(*given)
        codes = []
        coords = []
        for segment in self.path_obj:
            code = NATIVE_SEGMENT_CODES.get(segment.__class__)
            if code is None:
                return None
            codes.append(code[0])
            for name in code[1]:
                x, y = segment.__getattribute__(name)
                coords.append(float(x))
                coords.append(float(y))
        return native.trace_path(codes, coords)

    def trace_natively(self) -> bool:
        """
        handle_commands done by the native tracer, writing the data exactly as the Python
        tracing would: every point record a copy of the defaults but for its point and
        subpath range, and the write count raised by as much. Of the first paths in a run,
        each is traced both ways and compared, and the native tracer set aside on any
        difference.
        """
        global _native_trace_checks
        try:
            traced = self.native_trace()
        except Exception:
            traced = None
        if traced is None:
            return False
        points, ranges, n_set, n_append, trimmed = traced
        data = self.data
        array = np.repeat(data.defaults[:1], len(points))
        array["point"] = points
        array["subpath_range"] = ranges
        version = data.version + 3 * n_set + 4 * n_append + int(trimmed)

        if _native_trace_checks > 0:
            _native_trace_checks -= 1
            checked = VMobjectFromSVGPath.__new__(VMobjectFromSVGPath)
            checked.__dict__.update(self.__dict__)
            # As it stands, write count and all, which StructuredArray.copy would raise
            checked.data = copy.copy(data)
            checked.data.set_array(data.array.copy())
            checked.data.defaults = data.defaults.copy()
            checked.handle_commands_in_python()
            if (
                checked.data.array.tobytes() != array.tobytes()
                or checked.data.version != version
            ):
                log.warning("Native svg path tracing disagrees with Python's, so it is set aside")
                native.trace_path = None
                return False

        if len(points) > 0:
            data.set_array(array)
            data.version = version
            self.refresh_bounding_box()
            self.refresh_unit_normal()
        return True

    def handle_commands_in_python(self) -> None:
        segment_class_to_func_map = {
            se.Move: (self.start_new_path, ("end",)),
            se.Close: (self.close_path, ()),
            se.Line: (lambda p: self.add_line_to(p, allow_null_line=False), ("end",)),
            se.QuadraticBezier: (lambda c, e: self.add_quadratic_bezier_curve_to(c, e, allow_null_curve=False), ("control", "end")),
            se.CubicBezier: (self.add_cubic_bezier_curve_to, ("control1", "control2", "end"))
        }
        for segment in self.path_obj:
            segment_class = segment.__class__
            if segment_class is se.Arc:
                self.handle_arc(segment)
            else:
                func, attr_names = segment_class_to_func_map[segment_class]
                points = [
                    _convert_point_to_3d(*segment.__getattribute__(attr_name))
                    for attr_name in attr_names
                ]
                func(*points)

        # Get rid of the side effect of trailing "Z M" commands.
        if self.has_new_path_started():
            self.resize_points(self.get_num_points() - 2)

    def handle_arc(self, arc: se.Arc) -> None:
        if self.transform_cache is not None:
            transform, rot, shift = self.transform_cache
        else:
            # The transform obtained in this way considers the combined effect
            # of all parent group transforms in the SVG.
            # Therefore, the arc can be transformed inversely using this transform
            # to correctly compute the arc path before transforming it back.
            transform = se.Matrix(self.path_obj.values.get('transform', ''))
            rot = np.array([
                [transform.a, transform.c],
                [transform.b, transform.d]
            ])
            shift = np.array([transform.e, transform.f, 0])
            transform.inverse()
            self.transform_cache = (transform, rot, shift)

        # Apply inverse transformation to the arc so that its path can be correctly computed
        arc *= transform

        # The value of n_components is chosen based on the implementation of VMobject.arc_to
        n_components = int(np.ceil(8 * abs(arc.sweep) / TAU))

        # Obtain the required angular segments on the unit circle
        arc_points = quadratic_bezier_points_for_arc(arc.sweep, n_components)
        arc_points @= np.array(rotation_about_z(arc.get_start_t())).T

        # Transform to an ellipse, considering rotation and translating the ellipse center
        arc_points[:, 0] *= arc.rx
        arc_points[:, 1] *= arc.ry
        arc_points @= np.array(rotation_about_z(arc.get_rotation().as_radians)).T
        arc_points += [*arc.center, 0]

        # Transform back
        arc_points[:, :2] @= rot.T
        arc_points += shift

        self.append_points(arc_points[1:])

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3 17C3 6 12 6 12 12S21 18 21 7" stroke="#58C4DD" stroke-width="1.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<rect x="1.6" y="15.6" width="2.8" height="2.8" fill="#DDDDDD"/>'
        '<rect x="10.6" y="10.6" width="2.8" height="2.8" fill="#DDDDDD"/>'
        '<rect x="19.6" y="5.6" width="2.8" height="2.8" fill="#DDDDDD"/>'
        '</svg>'
    )
