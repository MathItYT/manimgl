"""Lossless AST-backed Visual Editor bridge for ManimGL.

Code is always the single source of truth:
- `parse_scene_visual_model(source, scene_name)` inspects any valid Python file
  (including arbitrary external libraries such as pandas, numpy, custom helpers,
  loops, and comments) and returns a structured JSON-serializable visual model.
- `apply_visual_operation(source, op)` performs surgical line-span edits that
  preserve surrounding code, comments, imports, and external dependencies intact,
  and validates syntax with `ast.parse` before returning.
"""
from __future__ import annotations

import ast
import json
import re
from typing import Any


# ---------------------------------------------------------------------------
# Complete ManimGL Visual Editor Catalog (built from full manimlib/ audit)
# ---------------------------------------------------------------------------

MANIM_COLOR_PALETTE: list[tuple[str, str]] = [
    ("WHITE", "#FFFFFF"),
    ("BLACK", "#000000"),
    ("BLUE", "#58C4DD"),
    ("BLUE_A", "#C7E9F1"),
    ("BLUE_B", "#9CDCEB"),
    ("BLUE_C", "#58C4DD"),
    ("BLUE_D", "#29ABCA"),
    ("BLUE_E", "#1C758A"),
    ("TEAL", "#5CD0B3"),
    ("TEAL_A", "#ACEAD7"),
    ("TEAL_B", "#76DDC0"),
    ("TEAL_D", "#55C1A7"),
    ("TEAL_E", "#49A88F"),
    ("GREEN", "#83C167"),
    ("GREEN_A", "#C9E2AE"),
    ("GREEN_B", "#A6CF8C"),
    ("GREEN_D", "#77B05D"),
    ("GREEN_E", "#699C52"),
    ("YELLOW", "#FFFF00"),
    ("YELLOW_A", "#FFF1B6"),
    ("YELLOW_B", "#FFEA94"),
    ("YELLOW_D", "#F4D345"),
    ("YELLOW_E", "#E8C11C"),
    ("GOLD", "#F0AC5F"),
    ("GOLD_A", "#F7C797"),
    ("GOLD_B", "#F9B775"),
    ("GOLD_D", "#E1A158"),
    ("GOLD_E", "#C78D46"),
    ("RED", "#FC6255"),
    ("RED_A", "#F7A1A3"),
    ("RED_B", "#FF8080"),
    ("RED_D", "#E65A4C"),
    ("RED_E", "#CF5044"),
    ("MAROON", "#C55F73"),
    ("PURPLE", "#9A72AC"),
    ("PURPLE_A", "#CAA3E8"),
    ("PURPLE_B", "#B189C6"),
    ("PURPLE_D", "#715582"),
    ("PURPLE_E", "#644172"),
    ("PINK", "#D147BD"),
    ("LIGHT_PINK", "#DC75CD"),
    ("ORANGE", "#FF862F"),
    ("GREY", "#888888"),
    ("GREY_A", "#DDDDDD"),
    ("GREY_B", "#BBBBBB"),
    ("GREY_D", "#444444"),
    ("GREY_E", "#222222"),
    ("GREEN_SCREEN", "#00FF00"),
]

DIRECTIONS: list[str] = [
    "ORIGIN", "UP", "DOWN", "LEFT", "RIGHT",
    "UL", "UR", "DL", "DR", "IN", "OUT",
]

RATE_FUNCTIONS: list[dict[str, Any]] = [
    {"name": "smooth", "group": "Standard", "desc": "Smooth 5th-order Hermite ease-in-out"},
    {"name": "linear", "group": "Standard", "desc": "Constant velocity"},
    {"name": "rush_into", "group": "Standard", "desc": "Accelerates in"},
    {"name": "rush_from", "group": "Standard", "desc": "Decelerates out"},
    {"name": "slow_into", "group": "Standard", "desc": "Slow arrival"},
    {"name": "double_smooth", "group": "Standard", "desc": "Double S-curve"},
    {"name": "there_and_back", "group": "Standard", "desc": "0 -> 1 -> 0"},
    {"name": "there_and_back_with_pause", "group": "Standard", "desc": "0 -> 1 (pause) -> 0"},
    {"name": "running_start", "group": "Standard", "desc": "Anticipation pull-back"},
    {"name": "overshoot", "group": "Standard", "desc": "Overshoots target"},
    {"name": "wiggle", "group": "Standard", "desc": "Oscillating wiggle"},
    {"name": "lingering", "group": "Standard", "desc": "Reaches 1 at 80% then holds"},
    {"name": "exponential_decay", "group": "Standard", "desc": "Exponential ease-out"},
    {"name": "spring", "group": "Spring Physics", "desc": "Balanced spring (k=180, d=18)"},
    {"name": "bouncy_spring", "group": "Spring Physics", "desc": "Playful overshoot (k=220, d=11)"},
    {"name": "snappy_spring", "group": "Spring Physics", "desc": "Crisp UI snap (k=340, d=26)"},
    {"name": "gentle_spring", "group": "Spring Physics", "desc": "Soft slow spring (k=110, d=16)"},
    {"name": "stiff_spring", "group": "Spring Physics", "desc": "Very fast tight spring (k=420, d=32)"},
    {"name": "critically_damped_spring", "group": "Spring Physics", "desc": "Zero overshoot critical spring"},
]

MOBJECT_CATALOG: list[dict[str, Any]] = [
    # 2D Geometry
    {"name": "Circle", "category": "2D Geometry", "defaults": {"radius": "1.0", "color": "BLUE", "fill_opacity": "0.35"}},
    {"name": "Square", "category": "2D Geometry", "defaults": {"side_length": "2.0", "color": "TEAL", "fill_opacity": "0.35"}},
    {"name": "Rectangle", "category": "2D Geometry", "defaults": {"width": "4.0", "height": "2.0", "color": "BLUE", "fill_opacity": "0.3"}},
    {"name": "RoundedRectangle", "category": "2D Geometry", "defaults": {"width": "4.0", "height": "2.0", "corner_radius": "0.3", "color": "BLUE", "fill_opacity": "0.3"}},
    {"name": "Triangle", "category": "2D Geometry", "defaults": {"color": "GREEN", "fill_opacity": "0.35"}},
    {"name": "RegularPolygon", "category": "2D Geometry", "defaults": {"n": "6", "radius": "1.2", "color": "PURPLE", "fill_opacity": "0.35"}},
    {"name": "Polygon", "category": "2D Geometry", "positional": ["[-1, -1, 0]", "[1, -1, 0]", "[0, 1.2, 0]"], "defaults": {"color": "GOLD", "fill_opacity": "0.35"}},
    {"name": "Ellipse", "category": "2D Geometry", "defaults": {"width": "3.0", "height": "1.5", "color": "PINK", "fill_opacity": "0.3"}},
    {"name": "Dot", "category": "2D Geometry", "defaults": {"point": "ORIGIN", "radius": "0.1", "color": "YELLOW"}},
    {"name": "Line", "category": "2D Geometry", "defaults": {"start": "LEFT * 2", "end": "RIGHT * 2", "color": "WHITE"}},
    {"name": "DashedLine", "category": "2D Geometry", "defaults": {"start": "LEFT * 2", "end": "RIGHT * 2", "color": "GREY_A"}},
    {"name": "Arrow", "category": "2D Geometry", "defaults": {"start": "LEFT * 2", "end": "RIGHT * 2", "color": "YELLOW"}},
    {"name": "Vector", "category": "2D Geometry", "positional": ["RIGHT * 2"], "defaults": {"color": "YELLOW"}},
    {"name": "CurvedArrow", "category": "2D Geometry", "positional": ["LEFT * 2", "RIGHT * 2"], "defaults": {"color": "ORANGE"}},
    {"name": "Arc", "category": "2D Geometry", "defaults": {"start_angle": "0", "angle": "PI / 2", "radius": "1.5", "color": "TEAL"}},
    {"name": "Sector", "category": "2D Geometry", "defaults": {"angle": "PI / 2", "radius": "1.5", "color": "GOLD"}},
    {"name": "Annulus", "category": "2D Geometry", "defaults": {"inner_radius": "0.8", "outer_radius": "1.5", "color": "BLUE"}},
    {"name": "SurroundingRectangle", "category": "2D Geometry", "positional": ["mob"], "defaults": {"color": "YELLOW", "buff": "0.15"}},
    {"name": "Cross", "category": "2D Geometry", "positional": ["mob"], "defaults": {"stroke_color": "RED"}},
    {"name": "Underline", "category": "2D Geometry", "positional": ["mob"], "defaults": {"stroke_color": "YELLOW"}},
    # Text / Math / Code
    {"name": "Text", "category": "Text & Math", "positional": ['"Hello ManimGL"'], "defaults": {"font_size": "48", "color": "WHITE"}},
    {"name": "MarkupText", "category": "Text & Math", "positional": ['"<b>Bold</b> &amp; <i>Italic</i>"'], "defaults": {"font_size": "44"}},
    {"name": "Tex", "category": "Text & Math", "positional": ['r"E = mc^2"'], "defaults": {"font_size": "60"}},
    {"name": "TexText", "category": "Text & Math", "positional": ['r"Equation: $a^2 + b^2 = c^2$"'], "defaults": {"font_size": "48"}},
    {"name": "Typst", "category": "Text & Math", "positional": ['"integral_0^infinity e^(-x^2) dif x = sqrt(pi)/2"'], "defaults": {"font_size": "48"}},
    {"name": "TypstText", "category": "Text & Math", "positional": ['"Typst paragraph"'], "defaults": {"font_size": "44"}},
    {"name": "Code", "category": "Text & Math", "positional": ['"print(42)"'], "defaults": {"language": '"python"', "font_size": "28"}},
    {"name": "Title", "category": "Text & Math", "positional": ['"Scene Title"'], "defaults": {"font_size": "64"}},
    {"name": "BulletedList", "category": "Text & Math", "positional": ['"First item"', '"Second item"'], "defaults": {}},
    {"name": "DecimalNumber", "category": "Text & Math", "positional": ["0.0"], "defaults": {"num_decimal_places": "2", "font_size": "48"}},
    {"name": "Integer", "category": "Text & Math", "positional": ["0"], "defaults": {"font_size": "48"}},
    {"name": "Brace", "category": "Text & Math", "positional": ["mob"], "defaults": {"direction": "DOWN"}},
    {"name": "BraceLabel", "category": "Text & Math", "positional": ["mob", 'r"x"'], "defaults": {"brace_direction": "DOWN"}},
    {"name": "Matrix", "category": "Text & Math", "positional": ["[[1, 0], [0, 1]]"], "defaults": {}},
    # 3D & Meshes
    {"name": "Cube", "category": "3D & Meshes", "defaults": {"side_length": "2.0", "color": "BLUE", "opacity": "0.9"}},
    {"name": "Prism", "category": "3D & Meshes", "defaults": {"width": "2.5", "height": "1.5", "depth": "1.2", "color": "TEAL"}},
    {"name": "Sphere", "category": "3D & Meshes", "defaults": {"radius": "1.2", "color": "BLUE_D"}},
    {"name": "Torus", "category": "3D & Meshes", "defaults": {"r1": "2.0", "r2": "0.5", "color": "PURPLE"}},
    {"name": "Cylinder", "category": "3D & Meshes", "defaults": {"radius": "0.8", "height": "2.0", "color": "GOLD"}},
    {"name": "Cone", "category": "3D & Meshes", "defaults": {"radius": "1.0", "height": "2.0", "color": "RED"}},
    {"name": "Line3D", "category": "3D & Meshes", "positional": ["LEFT * 2", "RIGHT * 2"], "defaults": {"width": "0.06", "color": "YELLOW"}},
    {"name": "Dodecahedron", "category": "3D & Meshes", "defaults": {"fill_color": "BLUE_E"}},
    {"name": "Mesh3D", "category": "3D & Meshes", "positional": ["Sphere(radius=1.2)"], "defaults": {"material": "PBRMaterial(color=BLUE, roughness=0.3, metallic=0.5)"}},
    {"name": "ParametricSurface", "category": "3D & Meshes", "positional": ["lambda u, v: np.array([u, v, np.sin(u) * np.cos(v)])"], "defaults": {"u_range": "(-3, 3)", "v_range": "(-3, 3)"}},
    {"name": "SurfaceMesh", "category": "3D & Meshes", "positional": ["surface"], "defaults": {"resolution": "(21, 11)"}},
    {"name": "load_model", "category": "3D & Meshes", "positional": ['"model.glb"'], "defaults": {"height": "3.0"}},
    # Lights
    {"name": "PointLight", "category": "Lights", "defaults": {"position": "np.array([3.0, 3.0, 4.0])", "color": "WHITE", "intensity": "2.0", "radius": "6.0"}},
    {"name": "SpotLight", "category": "Lights", "defaults": {"position": "np.array([0.0, 4.0, 4.0])", "target": "ORIGIN", "color": "WHITE", "intensity": "2.5", "cast_shadows": "True"}},
    {"name": "DirectionalLight", "category": "Lights", "defaults": {"direction": "np.array([-1.0, -1.0, -2.0])", "color": "WHITE", "intensity": "1.5", "cast_shadows": "True"}},
    {"name": "AmbientLight", "category": "Lights", "defaults": {"color": "WHITE", "intensity": "0.25"}},
    # Axes / Graphs
    {"name": "Axes", "category": "Axes & Graphs", "defaults": {"x_range": "(-5, 5, 1)", "y_range": "(-3, 3, 1)"}},
    {"name": "ThreeDAxes", "category": "Axes & Graphs", "defaults": {"x_range": "(-4, 4, 1)", "y_range": "(-4, 4, 1)", "z_range": "(-3, 3, 1)"}},
    {"name": "NumberPlane", "category": "Axes & Graphs", "defaults": {"x_range": "(-7, 7, 1)", "y_range": "(-4, 4, 1)"}},
    {"name": "ComplexPlane", "category": "Axes & Graphs", "defaults": {"x_range": "(-5, 5, 1)", "y_range": "(-3, 3, 1)"}},
    {"name": "NumberLine", "category": "Axes & Graphs", "defaults": {"x_range": "(-5, 5, 1)", "include_numbers": "True"}},
    {"name": "FunctionGraph", "category": "Axes & Graphs", "positional": ["lambda x: np.sin(x)"], "defaults": {"x_range": "(-5, 5, 0.1)", "color": "YELLOW"}},
    {"name": "ParametricCurve", "category": "Axes & Graphs", "positional": ["lambda t: np.array([np.cos(t), np.sin(t), 0])"], "defaults": {"t_range": "(0, TAU, 0.05)"}},
    {"name": "BarChart", "category": "Axes & Graphs", "positional": ["[0.3, 0.7, 0.5, 0.9]"], "defaults": {"height": "4", "width": "6"}},
    {"name": "VectorField", "category": "Axes & Graphs", "positional": ["lambda p: np.array([-p[1], p[0], 0])", "plane"], "defaults": {"density": "1.5"}},
    {"name": "StreamLines", "category": "Axes & Graphs", "positional": ["lambda p: np.array([-p[1], p[0], 0])", "plane"], "defaults": {"density": "1.0"}},
    # Layout & CSS
    {"name": "HStack", "category": "Layout & CSS", "positional": [], "defaults": {"gap": "0.3", "padding": "0.2"}},
    {"name": "VStack", "category": "Layout & CSS", "positional": [], "defaults": {"gap": "0.3", "padding": "0.2"}},
    {"name": "ZStack", "category": "Layout & CSS", "positional": [], "defaults": {}},
    {"name": "Grid", "category": "Layout & CSS", "positional": [], "defaults": {"columns": "2", "gap": "0.3"}},
    {"name": "Card", "category": "Layout & CSS", "positional": [], "defaults": {"padding": "0.35", "gap": "0.2", "border_radius": "0.2"}},
    {"name": "Box", "category": "Layout & CSS", "positional": [], "defaults": {"padding": "0.25", "border_radius": "0.15"}},
    {"name": "FlexBox", "category": "Layout & CSS", "positional": [], "defaults": {"flex_direction": '"row"', "gap": "0.25"}},
    {"name": "Spacer", "category": "Layout & CSS", "defaults": {"min_size": "0.2", "flex_grow": "1.0"}},
    # Media, Clouds & Shaders
    {"name": "ImageMobject", "category": "Media & Shaders", "positional": ['"image.png"'], "defaults": {"height": "4.0"}},
    {"name": "VideoMobject", "category": "Media & Shaders", "positional": ['"video.mp4"'], "defaults": {"height": "4.0", "loop": "True"}},
    {"name": "SVGMobject", "category": "Media & Shaders", "positional": ['"icon.svg"'], "defaults": {"height": "2.0"}},
    {"name": "GlowDot", "category": "Media & Shaders", "defaults": {"center": "ORIGIN", "color": "YELLOW", "radius": "0.25", "glow_factor": "2.0"}},
    {"name": "DotCloud", "category": "Media & Shaders", "defaults": {"color": "BLUE", "radius": "0.06"}},
    {"name": "ShaderMobject", "category": "Media & Shaders", "positional": ['"return vec4f(uv * 0.5 + 0.5, 0.5, 1.0);"'], "defaults": {}},
    {"name": "TracedPath", "category": "Media & Shaders", "positional": ["mob.get_center"], "defaults": {"stroke_color": "YELLOW", "stroke_width": "3.0"}},
    {"name": "TracingTail", "category": "Media & Shaders", "positional": ["mob"], "defaults": {"time_traced": "1.0", "stroke_color": "BLUE"}},
    # Groups, Boolean & Trackers
    {"name": "VGroup", "category": "Groups & Trackers", "positional": [], "defaults": {}},
    {"name": "Group", "category": "Groups & Trackers", "positional": [], "defaults": {}},
    {"name": "ValueTracker", "category": "Groups & Trackers", "positional": ["0.0"], "defaults": {}},
    {"name": "SpringTracker", "category": "Groups & Trackers", "positional": ["0.0"], "defaults": {"stiffness": "180.0", "damping": "18.0"}},
    {"name": "Union", "category": "Groups & Trackers", "positional": ["a", "b"], "defaults": {"color": "BLUE", "fill_opacity": "0.5"}},
    {"name": "Difference", "category": "Groups & Trackers", "positional": ["a", "b"], "defaults": {"color": "RED", "fill_opacity": "0.5"}},
    {"name": "Intersection", "category": "Groups & Trackers", "positional": ["a", "b"], "defaults": {"color": "GREEN", "fill_opacity": "0.5"}},
    {"name": "Exclusion", "category": "Groups & Trackers", "positional": ["a", "b"], "defaults": {"color": "PURPLE", "fill_opacity": "0.5"}},
]

ANIMATION_CATALOG: list[dict[str, Any]] = [
    # Creation & Growing
    {"name": "ShowCreation", "category": "Creation", "target": "mob", "defaults": {"run_time": "1.0", "rate_func": "smooth"}},
    {"name": "Write", "category": "Creation", "target": "mob", "defaults": {"run_time": "1.5"}},
    {"name": "DrawBorderThenFill", "category": "Creation", "target": "mob", "defaults": {"run_time": "2.0"}},
    {"name": "Uncreate", "category": "Creation", "target": "mob", "defaults": {"run_time": "1.0"}},
    {"name": "GrowFromCenter", "category": "Creation", "target": "mob", "defaults": {"run_time": "1.0", "rate_func": "smooth"}},
    {"name": "GrowFromEdge", "category": "Creation", "target": "mob", "extra_args": ["DOWN"], "defaults": {"run_time": "1.0"}},
    {"name": "GrowFromPoint", "category": "Creation", "target": "mob", "extra_args": ["ORIGIN"], "defaults": {"run_time": "1.0"}},
    {"name": "GrowArrow", "category": "Creation", "target": "mob", "defaults": {"run_time": "1.0"}},
    {"name": "AddTextWordByWord", "category": "Creation", "target": "mob", "defaults": {"time_per_word": "0.2"}},
    {"name": "ShowIncreasingSubsets", "category": "Creation", "target": "mob", "defaults": {"run_time": "1.5"}},
    # Fading
    {"name": "FadeIn", "category": "Fading", "target": "mob", "defaults": {"shift": "ORIGIN", "scale": "1.0", "run_time": "1.0", "rate_func": "smooth"}},
    {"name": "FadeOut", "category": "Fading", "target": "mob", "defaults": {"shift": "ORIGIN", "scale": "1.0", "run_time": "1.0", "rate_func": "smooth"}},
    {"name": "VFadeIn", "category": "Fading", "target": "mob", "defaults": {"run_time": "1.0"}},
    {"name": "VFadeOut", "category": "Fading", "target": "mob", "defaults": {"run_time": "1.0"}},
    {"name": "VFadeInThenOut", "category": "Fading", "target": "mob", "defaults": {"run_time": "1.0"}},
    {"name": "FadeTransform", "category": "Fading", "target": "mob", "extra_args": ["target"], "defaults": {"run_time": "1.0"}},
    {"name": "FlashyFadeIn", "category": "Fading", "target": "mob", "defaults": {"run_time": "1.0"}},
    # Transform
    {"name": "Transform", "category": "Transform", "target": "mob", "extra_args": ["target"], "defaults": {"path_arc": "0.0", "run_time": "1.0"}},
    {"name": "ReplacementTransform", "category": "Transform", "target": "mob", "extra_args": ["target"], "defaults": {"path_arc": "0.0", "run_time": "1.0"}},
    {"name": "TransformFromCopy", "category": "Transform", "target": "mob", "extra_args": ["target"], "defaults": {"run_time": "1.0"}},
    {"name": "TransformMatchingShapes", "category": "Transform", "target": "mob", "extra_args": ["target"], "defaults": {"run_time": "1.5"}},
    {"name": "TransformMatchingTex", "category": "Transform", "target": "mob", "extra_args": ["target"], "defaults": {"run_time": "1.5"}},
    {"name": "FadeToColor", "category": "Transform", "target": "mob", "extra_args": ["YELLOW"], "defaults": {"run_time": "1.0"}},
    {"name": "ScaleInPlace", "category": "Transform", "target": "mob", "extra_args": ["1.5"], "defaults": {"run_time": "1.0"}},
    {"name": "ShrinkToCenter", "category": "Transform", "target": "mob", "defaults": {"run_time": "1.0"}},
    {"name": "Restore", "category": "Transform", "target": "mob", "defaults": {"run_time": "1.0"}},
    {"name": "SpringAnimation", "category": "Transform", "target": "mob", "extra_args": ["target"], "defaults": {"stiffness": "180.0", "damping": "18.0"}},
    # Indication
    {"name": "Indicate", "category": "Indication", "target": "mob", "defaults": {"scale_factor": "1.2", "color": "YELLOW", "run_time": "1.0"}},
    {"name": "Flash", "category": "Indication", "target": "mob", "defaults": {"color": "YELLOW", "num_lines": "12", "run_time": "1.0"}},
    {"name": "CircleIndicate", "category": "Indication", "target": "mob", "defaults": {"stroke_color": "YELLOW", "run_time": "1.0"}},
    {"name": "FlashAround", "category": "Indication", "target": "mob", "defaults": {"color": "YELLOW", "run_time": "1.0"}},
    {"name": "FlashUnder", "category": "Indication", "target": "mob", "defaults": {"color": "YELLOW", "run_time": "1.0"}},
    {"name": "FocusOn", "category": "Indication", "target": "mob", "defaults": {"color": "GREY", "run_time": "1.5"}},
    {"name": "WiggleOutThenIn", "category": "Indication", "target": "mob", "defaults": {"scale_value": "1.1", "n_wiggles": "6", "run_time": "1.5"}},
    {"name": "ApplyWave", "category": "Indication", "target": "mob", "defaults": {"direction": "UP", "amplitude": "0.2"}},
    {"name": "ShowPassingFlash", "category": "Indication", "target": "mob", "defaults": {"time_width": "0.2", "run_time": "1.0"}},
    {"name": "ShowCreationThenFadeOut", "category": "Indication", "target": "mob", "defaults": {"run_time": "1.5"}},
    {"name": "Broadcast", "category": "Indication", "target": "point", "defaults": {"color": "WHITE", "n_circles": "5", "run_time": "2.0"}},
    # Movement & Rotation
    {"name": "Rotate", "category": "Movement & Rotation", "target": "mob", "defaults": {"angle": "PI", "axis": "OUT", "run_time": "1.0", "rate_func": "smooth"}},
    {"name": "Rotating", "category": "Movement & Rotation", "target": "mob", "defaults": {"angle": "TAU", "axis": "OUT", "run_time": "4.0", "rate_func": "linear"}},
    {"name": "MoveAlongPath", "category": "Movement & Rotation", "target": "mob", "extra_args": ["path"], "defaults": {"run_time": "2.0"}},
    {"name": "KeyframePath", "category": "Movement & Rotation", "target": "mob", "extra_args": ["[(0, ORIGIN), (1, RIGHT * 2)]"], "defaults": {"run_time": "2.0"}},
    # Animate property builder shortcuts
    {"name": "animate.shift", "category": "Animate Builder", "target": "mob", "extra_args": ["RIGHT * 2"], "defaults": {"run_time": "1.0", "rate_func": "smooth"}},
    {"name": "animate.move_to", "category": "Animate Builder", "target": "mob", "extra_args": ["ORIGIN"], "defaults": {"run_time": "1.0", "rate_func": "smooth"}},
    {"name": "animate.scale", "category": "Animate Builder", "target": "mob", "extra_args": ["1.5"], "defaults": {"run_time": "1.0", "rate_func": "smooth"}},
    {"name": "animate.rotate", "category": "Animate Builder", "target": "mob", "extra_args": ["PI / 2"], "defaults": {"run_time": "1.0", "rate_func": "smooth"}},
    {"name": "animate.set_color", "category": "Animate Builder", "target": "mob", "extra_args": ["YELLOW"], "defaults": {"run_time": "1.0"}},
    {"name": "animate.set_opacity", "category": "Animate Builder", "target": "mob", "extra_args": ["0.3"], "defaults": {"run_time": "1.0"}},
    # Numbers & Camera
    {"name": "ChangeDecimalToValue", "category": "Numbers & Camera", "target": "mob", "extra_args": ["100"], "defaults": {"run_time": "1.5"}},
    {"name": "CameraShake", "category": "Numbers & Camera", "target": "frame", "defaults": {"intensity": "0.2", "roll_degrees": "1.5", "run_time": "0.6"}},
    {"name": "CameraPath", "category": "Numbers & Camera", "target": "frame", "extra_args": ["[(0, ORIGIN, (0, 0, 0), 8), (2, RIGHT, (30, 50, 0), 6)]"], "defaults": {"run_time": "2.0"}},
]

VFX_CATALOG: list[dict[str, Any]] = [
    {
        "name": "Glow", "category": "Bloom & Light", "frame_safe": True,
        "params": [
            {"name": "radius", "type": "float", "default": 30.0, "min": 0.0, "max": 120.0, "step": 1.0},
            {"name": "intensity", "type": "float", "default": 1.5, "min": 0.0, "max": 6.0, "step": 0.05},
            {"name": "threshold", "type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.02},
            {"name": "softness", "type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05},
            {"name": "color", "type": "color_opt", "default": None},
        ],
    },
    {
        "name": "Halation", "category": "Bloom & Light", "frame_safe": True,
        "params": [
            {"name": "threshold", "type": "float", "default": 0.7, "min": 0.0, "max": 1.0, "step": 0.02},
            {"name": "intensity", "type": "float", "default": 1.2, "min": 0.0, "max": 5.0, "step": 0.05},
            {"name": "radius", "type": "float", "default": 14.0, "min": 0.0, "max": 64.0, "step": 1.0},
            {"name": "tint", "type": "color", "default": "(1.0, 0.24, 0.08)"},
        ],
    },
    {
        "name": "AnamorphicLensFlare", "category": "Bloom & Light", "frame_safe": True,
        "params": [
            {"name": "threshold", "type": "float", "default": 0.75, "min": 0.0, "max": 1.0, "step": 0.02},
            {"name": "intensity", "type": "float", "default": 1.4, "min": 0.0, "max": 5.0, "step": 0.05},
            {"name": "streak_length", "type": "float", "default": 0.28, "min": 0.02, "max": 1.0, "step": 0.02},
            {"name": "angle", "type": "float", "default": 0.0, "min": -3.14, "max": 3.14, "step": 0.05},
            {"name": "samples", "type": "int", "default": 20, "min": 4, "max": 32, "step": 1},
            {"name": "tint", "type": "color", "default": "(0.55, 0.78, 1.0)"},
        ],
    },
    {
        "name": "GaussianBlur", "category": "Blur", "frame_safe": True,
        "params": [
            {"name": "radius", "type": "float", "default": 12.0, "min": 0.0, "max": 120.0, "step": 0.5},
            {"name": "downscale", "type": "float", "default": 1.0, "min": 0.1, "max": 1.0, "step": 0.05},
        ],
    },
    {
        "name": "MotionBlur", "category": "Blur", "frame_safe": True,
        "params": [
            {"name": "strength", "type": "float", "default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05},
            {"name": "max_blur", "type": "float", "default": 0.25, "min": 0.01, "max": 1.0, "step": 0.02},
            {"name": "auto_direction", "type": "bool", "default": True},
        ],
    },
    {
        "name": "ZoomBlur", "category": "Blur", "frame_safe": True,
        "params": [
            {"name": "strength", "type": "float", "default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05},
            {"name": "decay", "type": "float", "default": 0.98, "min": 0.8, "max": 1.0, "step": 0.005},
            {"name": "mode", "type": "enum", "default": "auto", "options": ["auto", "outward", "inward", "both"]},
            {"name": "auto_scale", "type": "bool", "default": True},
            {"name": "max_blur", "type": "float", "default": 0.45, "min": 0.05, "max": 1.0, "step": 0.02},
        ],
    },
    {
        "name": "DepthOfField", "category": "Cinematography", "frame_safe": True, "frame_only": True,
        "params": [
            {"name": "focus", "type": "expr", "default": "None"},
            {"name": "aperture", "type": "float", "default": 1.0, "min": 0.0, "max": 5.0, "step": 0.05},
            {"name": "max_radius", "type": "float", "default": 14.0, "min": 1.0, "max": 48.0, "step": 1.0},
        ],
    },
    {
        "name": "Haze", "category": "Cinematography", "frame_safe": True, "frame_only": True,
        "params": [
            {"name": "color", "type": "color", "default": '"#c9d6e3"'},
            {"name": "density", "type": "float", "default": 0.0012, "min": 0.0, "max": 0.05, "step": 0.0005},
            {"name": "falloff", "type": "float", "default": 120.0, "min": 1.0, "max": 1000.0, "step": 5.0},
            {"name": "reach", "type": "float", "default": 6000.0, "min": 10.0, "max": 20000.0, "step": 100.0},
        ],
    },
    {
        "name": "Glitch", "category": "Distortion", "frame_safe": True,
        "params": [
            {"name": "intensity", "type": "float", "default": 0.6, "min": 0.0, "max": 2.0, "step": 0.05},
            {"name": "speed", "type": "float", "default": 8.0, "min": 0.0, "max": 30.0, "step": 0.5},
            {"name": "slice_height", "type": "float", "default": 16.0, "min": 2.0, "max": 128.0, "step": 1.0},
        ],
    },
    {
        "name": "ChromaticAberration", "category": "Distortion", "frame_safe": True,
        "params": [
            {"name": "offset", "type": "float", "default": 0.02, "min": -0.1, "max": 0.1, "step": 0.002},
        ],
    },
    {
        "name": "LiquidGlass", "category": "Refraction", "frame_safe": False,
        "params": [
            {"name": "opacity", "type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05},
            {"name": "zoom", "type": "float", "default": 1.1, "min": 0.5, "max": 2.5, "step": 0.05},
            {"name": "blur_radius", "type": "float", "default": 2.0, "min": 0.0, "max": 30.0, "step": 0.5},
            {"name": "blur_iterations", "type": "int", "default": 1, "min": 0, "max": 6, "step": 1},
            {"name": "power", "type": "float", "default": 3.0, "min": 1.1, "max": 10.0, "step": 0.1},
            {"name": "refraction_power", "type": "float", "default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05},
            {"name": "noise", "type": "float", "default": 0.06, "min": 0.0, "max": 0.5, "step": 0.01},
            {"name": "highlight", "type": "float", "default": 0.08, "min": 0.0, "max": 1.0, "step": 0.02},
            {"name": "show_mobject", "type": "bool", "default": False},
            {"name": "clip_to_layer", "type": "bool", "default": False},
        ],
    },
    {
        "name": "ColorGrading", "category": "Color & Film", "frame_safe": True,
        "params": [
            {"name": "exposure", "type": "float", "default": 0.0, "min": -3.0, "max": 3.0, "step": 0.05},
            {"name": "contrast", "type": "float", "default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05},
            {"name": "saturation", "type": "float", "default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05},
            {"name": "vibrance", "type": "float", "default": 0.0, "min": -1.0, "max": 1.0, "step": 0.05},
            {"name": "temperature", "type": "float", "default": 0.0, "min": -1.0, "max": 1.0, "step": 0.05},
            {"name": "tint", "type": "float", "default": 0.0, "min": -1.0, "max": 1.0, "step": 0.05},
            {"name": "gamma", "type": "float", "default": 1.0, "min": 0.2, "max": 3.0, "step": 0.05},
            {"name": "tone_mapping", "type": "enum", "default": "none", "options": ["none", "aces", "reinhard"]},
            {"name": "intensity", "type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05},
        ],
    },
    {
        "name": "Vignette", "category": "Color & Film", "frame_safe": True,
        "params": [
            {"name": "radius", "type": "float", "default": 0.5, "min": 0.0, "max": 1.5, "step": 0.02},
            {"name": "softness", "type": "float", "default": 0.45, "min": 0.01, "max": 1.5, "step": 0.02},
            {"name": "intensity", "type": "float", "default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05},
            {"name": "keep_circular", "type": "bool", "default": True},
        ],
    },
    {
        "name": "Grain", "category": "Color & Film", "frame_safe": True,
        "params": [
            {"name": "intensity", "type": "float", "default": 0.08, "min": 0.0, "max": 0.5, "step": 0.01},
            {"name": "speed", "type": "float", "default": 24.0, "min": 0.0, "max": 60.0, "step": 1.0},
            {"name": "colored", "type": "bool", "default": False},
        ],
    },
    {
        "name": "Letterbox", "category": "Color & Film", "frame_safe": True,
        "params": [
            {"name": "aspect", "type": "float", "default": 2.39, "min": 1.0, "max": 3.5, "step": 0.05},
            {"name": "amount", "type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05},
            {"name": "softness", "type": "float", "default": 0.002, "min": 0.0, "max": 0.05, "step": 0.001},
            {"name": "opacity", "type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05},
        ],
    },
    {
        "name": "DropShadow", "category": "Shadow", "frame_safe": False,
        "params": [
            {"name": "offset", "type": "vec2", "default": "(6.0, -6.0)"},
            {"name": "radius", "type": "float", "default": 12.0, "min": 0.0, "max": 64.0, "step": 1.0},
            {"name": "opacity", "type": "float", "default": 0.75, "min": 0.0, "max": 1.0, "step": 0.05},
            {"name": "color", "type": "color_opt", "default": None},
            {"name": "shadow_only", "type": "bool", "default": False},
        ],
    },
    {
        "name": "Mask", "category": "Mask & Key", "frame_safe": True,
        "params": [
            {"name": "mask", "type": "expr", "default": "mask_mob"},
            {"name": "invert", "type": "bool", "default": False},
            {"name": "use_luminance", "type": "bool", "default": False},
            {"name": "mode", "type": "enum", "default": "intersect", "options": ["intersect", "subtract"]},
        ],
    },
    {
        "name": "ChromaKey", "category": "Mask & Key", "frame_safe": True,
        "params": [
            {"name": "color", "type": "color", "default": '"#00FF00"'},
            {"name": "similarity", "type": "float", "default": 0.3, "min": 0.0, "max": 1.0, "step": 0.02},
            {"name": "smoothness", "type": "float", "default": 0.1, "min": 0.0, "max": 1.0, "step": 0.02},
            {"name": "spill", "type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05},
        ],
    },
    {
        "name": "CustomVFX", "category": "Custom Shader", "frame_safe": True,
        "params": [
            {"name": "fragment_wgsl", "type": "code", "default": '"return vec4f(1.0 - color.rgb, color.a);"'},
            {"name": "order", "type": "int", "default": 50, "min": 0, "max": 200, "step": 5},
            {"name": "needs_bg", "type": "bool", "default": False},
        ],
    },
]

PBR_MATERIAL_PARAMS: list[dict[str, Any]] = [
    {"name": "color", "type": "color_opt", "default": "BLUE"},
    {"name": "roughness", "type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.02},
    {"name": "metallic", "type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.02},
    {"name": "emissive", "type": "color", "default": "BLACK"},
    {"name": "emissive_strength", "type": "float", "default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1},
    {"name": "opacity", "type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.02},
    {"name": "normal_strength", "type": "float", "default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05},
    {"name": "bump_strength", "type": "float", "default": 2.0, "min": 0.0, "max": 8.0, "step": 0.1},
    {"name": "alpha_cutoff", "type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.02},
    {"name": "screen_reflections", "type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05},
    {"name": "uv_scale", "type": "vec2", "default": "(1.0, 1.0)"},
    {"name": "uv_offset", "type": "vec2", "default": "(0.0, 0.0)"},
]

MESH_MODIFIERS_CATALOG: list[dict[str, Any]] = [
    {"name": "Extrude", "params": {"depth": "0.5", "offset": "0.0"}},
    {"name": "Displace", "params": {"map": "Noise(scale=4.0, speed=0.5)", "strength": "0.25", "side": '"front"'}},
    {"name": "Twist", "params": {"angle": "PI / 2", "axis": "RIGHT"}},
    {"name": "Bend", "params": {"angle": "PI / 2", "axis": "RIGHT", "toward": "OUT"}},
    {"name": "Taper", "params": {"factor": "0.5", "axis": "UP"}},
]

UPDATER_PRESETS: list[dict[str, Any]] = [
    {
        "id": "spin",
        "label": "Continuous Spin",
        "desc": "Rotate continuously at constant angular speed",
        "template": "always_rotate({mob}, rate={speed} * DEG)",
        "params": [{"name": "speed", "label": "Deg/sec", "default": "45"}],
    },
    {
        "id": "orbit",
        "label": "Orbit Around Point",
        "desc": "Orbit around ORIGIN or another mobject",
        "template": "{mob}.add_updater(lambda m, dt: m.rotate(dt * {speed}, about_point={pivot}))",
        "params": [
            {"name": "speed", "label": "Rad/sec", "default": "1.2"},
            {"name": "pivot", "label": "Pivot", "default": "ORIGIN"},
        ],
    },
    {
        "id": "bob_y",
        "label": "Sine Wave Float (Y)",
        "desc": "Smooth vertical sinusoidal floating motion",
        "template": "{mob}.add_updater(lambda m, dt: m.set_y({base} + {amp} * np.sin({freq} * self.time + {phase})))",
        "params": [
            {"name": "base", "label": "Center Y", "default": "0.0"},
            {"name": "amp", "label": "Amplitude", "default": "0.4"},
            {"name": "freq", "label": "Frequency", "default": "3.0"},
            {"name": "phase", "label": "Phase", "default": "0.0"},
        ],
    },
    {
        "id": "pulse_scale",
        "label": "Pulse / Breathing",
        "desc": "Oscillating scale pulse expression",
        "template": "{mob}.add_updater(lambda m, dt: m.set_height({base} * (1.0 + {amp} * np.sin({freq} * self.time))))",
        "params": [
            {"name": "base", "label": "Base Height", "default": "2.0"},
            {"name": "amp", "label": "Amplitude", "default": "0.12"},
            {"name": "freq", "label": "Frequency", "default": "4.0"},
        ],
    },
    {
        "id": "drift",
        "label": "Linear Drift",
        "desc": "Shift continuously in a direction",
        "template": "always_shift({mob}, direction={direction}, rate={rate})",
        "params": [
            {"name": "direction", "label": "Direction", "default": "RIGHT"},
            {"name": "rate", "label": "Units/sec", "default": "0.5"},
        ],
    },
    {
        "id": "follow_next_to",
        "label": "Stick Next To Target",
        "desc": "Keep positioned next to another mobject every frame",
        "template": "{mob}.always.next_to({target}, {direction}, buff={buff})",
        "params": [
            {"name": "target", "label": "Target", "default": "target"},
            {"name": "direction", "label": "Direction", "default": "UP"},
            {"name": "buff", "label": "Buff", "default": "0.25"},
        ],
    },
    {
        "id": "spring_follow",
        "label": "Spring Physics Follow",
        "desc": "Attach damped spring following a target mobject or point",
        "template": "attach_spring({mob}, {target}, stiffness={stiffness}, damping={damping}, offset={offset})",
        "params": [
            {"name": "target", "label": "Target", "default": "target"},
            {"name": "stiffness", "label": "Stiffness", "default": "180.0"},
            {"name": "damping", "label": "Damping", "default": "16.0"},
            {"name": "offset", "label": "Offset", "default": "ORIGIN"},
        ],
    },
    {
        "id": "gravity_bounce",
        "label": "Gravity & Floor Bounce",
        "desc": "2D rigid-body gravity & restitution bounce",
        "template": "attach_gravity_bounce({mob}, velocity={velocity}, gravity=DOWN * {gravity}, floor_y={floor_y}, restitution={restitution})",
        "params": [
            {"name": "velocity", "label": "Initial Velocity", "default": "RIGHT * 2.0"},
            {"name": "gravity", "label": "Gravity", "default": "9.8"},
            {"name": "floor_y", "label": "Floor Y", "default": "-3.2"},
            {"name": "restitution", "label": "Bounce", "default": "0.78"},
        ],
    },
    {
        "id": "custom",
        "label": "Custom Python Expression",
        "desc": "Write any updater lambda (m, dt) expression",
        "template": "{mob}.add_updater(lambda m, dt: {expr})",
        "params": [
            {"name": "expr", "label": "Expression (m, dt, self, np)", "default": "m.rotate(dt * 0.5)"},
        ],
    },
]

_MOBJECT_NAMES = {item["name"]: item["category"] for item in MOBJECT_CATALOG}
_VFX_NAMES = {item["name"] for item in VFX_CATALOG} | {"GlowEffect", "Blur", "RadialBlur", "RadialBlurEffect", "FilmGrain", "Shadow", "ShadowEffect", "PostProcessShader", "ShaderVFX", "CustomPostProcess", "ShaderFill", "RotationalBlur"}
_REACTIVE_NAMES = {"State", "Signal", "Computed", "ReactiveStore", "ValueTracker", "ExponentialValueTracker", "ComplexValueTracker", "SpringTracker"}
_LIGHT_NAMES = {"PointLight", "SpotLight", "DirectionalLight", "AmbientLight"}
_NON_VMOBJECT_NAMES = {
    "Sphere", "Torus", "Cylinder", "Cone", "Cube", "Prism", "Dodecahedron",
    "Disk3D", "Square3D", "Surface", "ParametricSurface", "TexturedSurface",
    "SurfaceMesh", "Mesh3D", "ImageMobject", "VideoMobject", "DotCloud",
    "GlowDot", "GlowDots", "TrueDot", "PMobject", "Mobject3D",
}
_VMOBJECT_ONLY_ANIMS = {
    "ShowCreation", "Uncreate", "Write", "DrawBorderThenFill",
    "ShowPassingFlash", "VShowPassingFlash", "ShowCreationThenDestruction",
}
_SCENE_BASES = {"Scene", "ThreeDScene", "InteractiveScene", "PresentationScene"}


def get_visual_catalog() -> dict[str, Any]:
    """Return the complete catalog of ManimGL visual editor capabilities."""
    return {
        "colors": MANIM_COLOR_PALETTE,
        "directions": DIRECTIONS,
        "rate_funcs": RATE_FUNCTIONS,
        "mobjects": MOBJECT_CATALOG,
        "animations": ANIMATION_CATALOG,
        "vfx": VFX_CATALOG,
        "pbr_material": PBR_MATERIAL_PARAMS,
        "modifiers": MESH_MODIFIERS_CATALOG,
        "updaters": UPDATER_PRESETS,
    }


# ---------------------------------------------------------------------------
# AST Helpers
# ---------------------------------------------------------------------------

def _unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        parts = []
        cur: ast.AST = func
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return _unparse(func)


def _call_args_dict(call: ast.Call) -> tuple[list[str], dict[str, str]]:
    pos = [_unparse(a) for a in call.args]
    kw = {k.arg: _unparse(k.value) for k in call.keywords if k.arg is not None}
    return pos, kw


def _get_source_slice(lines: list[str], lineno: int, end_lineno: int) -> str:
    lo = max(0, lineno - 1)
    hi = min(len(lines), end_lineno)
    return "\n".join(lines[lo:hi])


def _get_indent(lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        m = re.match(r"^([ \t]*)", lines[lineno - 1])
        return m.group(1) if m else ""
    return ""


def _find_scenes(tree: ast.Module) -> list[dict[str, Any]]:
    scenes: list[dict[str, Any]] = []
    known = set(_SCENE_BASES)
    # Two passes so subclasses of user Scene subclasses are also found
    for _ in range(2):
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            if any(s["name"] == node.name for s in scenes):
                continue
            bases = [_unparse(b) for b in node.bases]
            base_leafs = [b.split(".")[-1] for b in bases]
            if any(bl in known or bl.endswith("Scene") for bl in base_leafs):
                known.add(node.name)
                construct_node = None
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "construct":
                        construct_node = item
                        break
                scenes.append({
                    "name": node.name,
                    "bases": bases,
                    "lineno": node.lineno,
                    "end_lineno": node.end_lineno or node.lineno,
                    "has_construct": construct_node is not None,
                    "construct_lineno": construct_node.lineno if construct_node else None,
                    "construct_end_lineno": (construct_node.end_lineno or construct_node.lineno) if construct_node else None,
                })
    return scenes


def _find_construct_node(tree: ast.Module, scene_name: str | None) -> tuple[ast.ClassDef | None, ast.FunctionDef | ast.AsyncFunctionDef | None]:
    scenes = _find_scenes(tree)
    if not scenes:
        return None, None
    target_name = scene_name if any(s["name"] == scene_name for s in scenes) else scenes[0]["name"]
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == target_name:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "construct":
                    return node, item
            return node, None
    return None, None


def _parse_vfx_call(call: ast.Call) -> dict[str, Any] | None:
    name = _call_name(call)
    leaf = name.split(".")[-1]
    base = name.split(".")[0] if "." in name else ""
    if leaf in _VFX_NAMES:
        pos, kw = _call_args_dict(call)
        return {"preset": leaf, "call": name, "args": pos, "kwargs": kw}
    if base == "ColorGrading" and leaf in ("cinematic", "teal_orange", "noir", "vintage"):
        pos, kw = _call_args_dict(call)
        return {"preset": f"ColorGrading.{leaf}", "call": name, "args": pos, "kwargs": kw}
    return None


def _parse_play_item(arg: ast.AST) -> dict[str, Any]:
    if isinstance(arg, ast.Call):
        name = _call_name(arg)
        pos, kw = _call_args_dict(arg)
        # Detect mob.animate.method(...)
        if ".animate." in name:
            parts = name.split(".animate.", 1)
            return {
                "kind": "animate",
                "target": parts[0],
                "animation": f"animate.{parts[1]}",
                "args": pos,
                "kwargs": kw,
                "expr": _unparse(arg),
            }
        # Detect state.animate_to(...)
        if name.endswith(".animate_to"):
            return {
                "kind": "state_animate",
                "target": name[:-len(".animate_to")],
                "animation": "animate_to",
                "args": pos,
                "kwargs": kw,
                "expr": _unparse(arg),
            }
        target = pos[0] if pos else ""
        return {
            "kind": "animation",
            "target": target,
            "animation": name,
            "args": pos,
            "kwargs": kw,
            "expr": _unparse(arg),
        }
    return {
        "kind": "expr",
        "target": "",
        "animation": _unparse(arg),
        "args": [],
        "kwargs": {},
        "expr": _unparse(arg),
    }


def _classify_object_call(call: ast.Call) -> tuple[str, str]:
    """Return (class_name, category) for a constructor/factory call."""
    full_name = _call_name(call)
    leaf = full_name.split(".")[-1]
    if leaf == "get_graph" and "." in full_name:
        return "FunctionGraph", "Plots & Fields"
    if leaf == "get_parametric_curve" and "." in full_name:
        return "ParametricCurve", "Plots & Fields"
    if leaf in _MOBJECT_NAMES:
        return leaf, _MOBJECT_NAMES[leaf]
    if leaf in _REACTIVE_NAMES:
        return leaf, "Reactive"
    if leaf in _VFX_NAMES:
        return leaf, "VFX"
    if leaf == "PBRMaterial":
        return leaf, "Material"
    if leaf == "StyleSheet":
        return leaf, "CSS"
    # Method chain on a known constructor e.g. Circle().shift(LEFT)
    cur: ast.AST = call
    while isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
        cur = cur.func.value
    if isinstance(cur, ast.Call):
        root_name = _call_name(cur).split(".")[-1]
        if root_name in _MOBJECT_NAMES:
            return root_name, _MOBJECT_NAMES[root_name]
    return full_name, "External / Custom"


def _root_constructor_call(expr: ast.AST) -> ast.Call | None:
    cur = expr
    while isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
        if isinstance(cur.func.value, ast.Call):
            cur = cur.func.value
        else:
            break
    return cur if isinstance(cur, ast.Call) else None


# ---------------------------------------------------------------------------
# Main AST -> Visual Model Parser
# ---------------------------------------------------------------------------

def parse_scene_visual_model(source: str, scene_name: str | None = None) -> dict[str, Any]:
    """Parse Python source into a lossless Visual Editor scene graph.

    Never mutates source. Arbitrary Python (pandas, loops, helpers, etc.) is
    preserved as `custom_code` / `External / Custom` items with exact line spans.
    """
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {
            "ok": False,
            "error": f"SyntaxError (line {exc.lineno}): {exc.msg}",
            "scenes": [],
            "active_scene": None,
            "objects": [],
            "steps": [],
            "vfx": [],
            "reactive": [],
            "camera": [],
            "imports": [],
        }

    imports: list[dict[str, Any]] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append({
                "lineno": node.lineno,
                "end_lineno": node.end_lineno or node.lineno,
                "source": _get_source_slice(lines, node.lineno, node.end_lineno or node.lineno),
            })

    scenes = _find_scenes(tree)
    scene_cls, construct_fn = _find_construct_node(tree, scene_name)
    active_scene_name = scene_cls.name if scene_cls else None

    objects: list[dict[str, Any]] = []
    objects_by_var: dict[str, dict[str, Any]] = {}
    steps: list[dict[str, Any]] = []
    vfx_entries: list[dict[str, Any]] = []
    reactive_entries: list[dict[str, Any]] = []
    camera_ops: list[dict[str, Any]] = []

    def ensure_object(var_name: str) -> dict[str, Any] | None:
        return objects_by_var.get(var_name)

    body_stmts = construct_fn.body if construct_fn else []
    for idx, stmt in enumerate(body_stmts):
        lineno = stmt.lineno
        end_lineno = stmt.end_lineno or lineno
        src_text = _get_source_slice(lines, lineno, end_lineno)
        step_id = f"step_{idx}_{lineno}"

        # 1. Assignment: var = ... or mob.hidden = True/False
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            # mob.hidden = True / False
            if (
                isinstance(target, ast.Attribute)
                and target.attr == "hidden"
                and isinstance(target.value, ast.Name)
            ):
                var = target.value.id
                val_str = _unparse(stmt.value)
                is_hidden = val_str == "True"
                obj = ensure_object(var)
                if obj is not None:
                    obj["hidden"] = is_hidden
                steps.append({
                    "id": step_id,
                    "kind": "visibility",
                    "label": f"{'Hide' if is_hidden else 'Show'} {var}",
                    "target": var,
                    "hidden": is_hidden,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # Simple variable assignment: x = ...
            if isinstance(target, ast.Name):
                var = target.id
                val = stmt.value
                if isinstance(val, ast.Call):
                    full_val = _call_name(val)
                    pos_v, kw_v = _call_args_dict(val)
                    if full_val == "self.play_background":
                        anims = [_parse_play_item(a) for a in val.args]
                        label = ", ".join(
                            f"{a['animation']}({a['target']})" if a["target"] else a["animation"]
                            for a in anims
                        )
                        steps.append({
                            "id": step_id,
                            "kind": "play_bg",
                            "label": f"BG ({var}): {label}",
                            "task_var": var,
                            "animations": anims,
                            "run_time": kw_v.get("run_time"),
                            "rate_func": kw_v.get("rate_func"),
                            "lag_ratio": kw_v.get("lag_ratio"),
                            "at": kw_v.get("at"),
                            "is_background": True,
                            "lineno": lineno,
                            "end_lineno": end_lineno,
                            "source": src_text,
                        })
                        continue
                    if full_val == "self.schedule":
                        at_expr = pos_v[0] if pos_v else kw_v.get("time")
                        fn_expr = pos_v[1] if len(pos_v) > 1 else kw_v.get("function", "")
                        sched_target = None
                        for v_name in objects_by_var:
                            if re.search(rf"\b{re.escape(v_name)}\b", fn_expr):
                                sched_target = v_name
                                break
                        steps.append({
                            "id": step_id,
                            "kind": "schedule",
                            "label": f"@{at_expr}s ({var}): {fn_expr.replace('lambda:', '').strip()[:30]}",
                            "task_var": var,
                            "target": sched_target,
                            "at": at_expr,
                            "args": pos_v,
                            "kwargs": kw_v,
                            "is_background": True,
                            "lineno": lineno,
                            "end_lineno": end_lineno,
                            "source": src_text,
                        })
                        continue

                    cls_name, category = _classify_object_call(val)
                    root_call = _root_constructor_call(val) or val
                    pos_args, kw_args = _call_args_dict(root_call)
                    root_full = _call_name(root_call)
                    parent_axis_detected = None
                    if "." in root_full and root_full.split(".")[-1] in ("get_graph", "get_parametric_curve"):
                        parent_axis_detected = root_full.rsplit(".", 1)[0]
                    obj_entry = {
                        "var": var,
                        "class_name": cls_name,
                        "category": category,
                        "parent_axis": parent_axis_detected,
                        "args": pos_args,
                        "kwargs": kw_args,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                        "hidden": False,
                        "in_scene": False,
                        "vfx": [],
                        "updaters": [],
                        "modifiers": [],
                        "bindings": [],
                        "material": kw_args.get("material"),
                        "is_external": category == "External / Custom",
                    }
                    objects.append(obj_entry)
                    objects_by_var[var] = obj_entry

                    if category == "Reactive":
                        reactive_entries.append({
                            "var": var,
                            "kind": cls_name,
                            "args": pos_args,
                            "kwargs": kw_args,
                            "lineno": lineno,
                            "end_lineno": end_lineno,
                            "source": src_text,
                        })
                    if category == "VFX":
                        vfx_info = _parse_vfx_call(root_call)
                        if vfx_info:
                            vfx_entries.append({
                                "id": f"vfx_{lineno}",
                                "var": var,
                                "target": None,
                                **vfx_info,
                                "lineno": lineno,
                                "end_lineno": end_lineno,
                                "source": src_text,
                            })

                    steps.append({
                        "id": step_id,
                        "kind": "reactive" if category == "Reactive" else ("create" if category != "External / Custom" else "custom_code"),
                        "label": f"{var} = {cls_name}(...)",
                        "target": var,
                        "class_name": cls_name,
                        "category": category,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue

                # Non-call assignment (e.g. list comprehension, constant, CSS string, dict)
                obj_entry = {
                    "var": var,
                    "class_name": type(val).__name__,
                    "category": "External / Custom",
                    "args": [],
                    "kwargs": {},
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                    "hidden": False,
                    "in_scene": False,
                    "vfx": [],
                    "updaters": [],
                    "modifiers": [],
                    "bindings": [],
                    "material": None,
                    "is_external": True,
                }
                objects.append(obj_entry)
                objects_by_var[var] = obj_entry
                steps.append({
                    "id": step_id,
                    "kind": "custom_code",
                    "label": f"{var} = ...",
                    "target": var,
                    "assign_var": var,
                    "assign_expr": _unparse(val),
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

        # 2. Expression statement (self.play, self.wait, self.add, mob.add_vfx, etc.)
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            full = _call_name(call)
            pos, kw = _call_args_dict(call)

            # self.play(...)
            if full in ("self.play", "self.play_async"):
                anims = [_parse_play_item(a) for a in call.args]
                label = kw.get("name") or ", ".join(a["animation"] for a in anims[:3])
                if len(anims) > 3:
                    label += f" (+{len(anims) - 3})"
                for a in anims:
                    if a["target"] in objects_by_var and a["animation"] in (
                        "FadeIn", "ShowCreation", "Write", "DrawBorderThenFill",
                        "GrowFromCenter", "GrowFromEdge", "GrowFromPoint", "GrowArrow",
                    ):
                        objects_by_var[a["target"]]["in_scene"] = True
                    elif a["target"] in objects_by_var and a["animation"] in ("FadeOut", "Uncreate", "VFadeOut"):
                        objects_by_var[a["target"]]["in_scene"] = False
                steps.append({
                    "id": step_id,
                    "kind": "play",
                    "label": f"Play: {label}",
                    "animations": anims,
                    "run_time": kw.get("run_time"),
                    "rate_func": kw.get("rate_func"),
                    "lag_ratio": kw.get("lag_ratio"),
                    "name": kw.get("name"),
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # self.wait(...) / self.wait_until(...)
            if full in ("self.wait", "self.wait_async", "self.wait_until", "self.wait_until_async"):
                dur = pos[0] if pos else kw.get("duration", "1.0")
                steps.append({
                    "id": step_id,
                    "kind": "wait",
                    "label": f"Wait ({dur}s)",
                    "duration": dur,
                    "name": kw.get("name"),
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # self.add(...)
            if full == "self.add":
                for p in pos:
                    if p in objects_by_var:
                        objects_by_var[p]["in_scene"] = True
                at_expr = kw.get("at")
                steps.append({
                    "id": step_id,
                    "kind": "add",
                    "label": f"Add {', '.join(pos)}" + (f" @{at_expr}s" if at_expr else ""),
                    "targets": pos,
                    "at": at_expr,
                    "is_background": bool(at_expr),
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # self.remove(...) / self.clear()
            if full in ("self.remove", "self.clear"):
                for p in pos:
                    if p in objects_by_var:
                        objects_by_var[p]["in_scene"] = False
                at_expr = kw.get("at")
                steps.append({
                    "id": step_id,
                    "kind": "remove",
                    "label": (f"{'Clear Scene' if full == 'self.clear' else 'Remove ' + ', '.join(pos)}") + (f" @{at_expr}s" if at_expr else ""),
                    "targets": pos,
                    "at": at_expr,
                    "is_background": bool(at_expr),
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # self.add_sound / self.add_sfx
            if full in ("self.add_sound", "self.add_sfx"):
                steps.append({
                    "id": step_id,
                    "kind": "audio",
                    "label": f"{'SFX' if full.endswith('sfx') else 'Sound'}: {pos[0] if pos else ''}",
                    "method": full,
                    "args": pos,
                    "kwargs": kw,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # self.play_background / self.schedule (continuous parallel timeline tasks)
            if full == "self.play_background":
                anims = [_parse_play_item(a) for a in call.args]
                label = ", ".join(
                    f"{a['animation']}({a['target']})" if a["target"] else a["animation"]
                    for a in anims
                )
                steps.append({
                    "id": step_id,
                    "kind": "play_bg",
                    "label": f"BG: {label}",
                    "animations": anims,
                    "run_time": kw.get("run_time"),
                    "rate_func": kw.get("rate_func"),
                    "lag_ratio": kw.get("lag_ratio"),
                    "at": kw.get("at"),
                    "is_background": True,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            if full == "self.schedule":
                at_expr = pos[0] if pos else kw.get("time")
                fn_expr = pos[1] if len(pos) > 1 else kw.get("function", "")
                sched_target = None
                for v_name in objects_by_var:
                    if re.search(rf"\b{re.escape(v_name)}\b", fn_expr):
                        sched_target = v_name
                        break
                steps.append({
                    "id": step_id,
                    "kind": "schedule",
                    "label": f"@{at_expr}s: {fn_expr.replace('lambda:', '').strip()[:36]}",
                    "target": sched_target,
                    "at": at_expr,
                    "args": pos,
                    "kwargs": kw,
                    "is_background": True,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            if full == "self.tasks.append" and call.args:
                arg0 = call.args[0]
                t_at = None
                t_dur = None
                t_label = _unparse(arg0)[:40]
                if isinstance(arg0, ast.Call):
                    tp, tkw = _call_args_dict(arg0)
                    t_at = tkw.get("at") or tkw.get("start") or tkw.get("time") or (tp[1] if len(tp) > 1 else None)
                    t_dur = tkw.get("duration") or tkw.get("run_time") or (tp[2] if len(tp) > 2 else None)
                steps.append({
                    "id": step_id,
                    "kind": "play_bg",
                    "label": f"Task: {t_label}",
                    "at": t_at,
                    "run_time": t_dur,
                    "is_background": True,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # Camera / Scene environment / safe zones / frame VFX
            if (
                full.startswith("self.frame.")
                or full.startswith("self.camera.frame.")
                or full in ("self.set_background_color", "self.set_environment", "self.set_safe_zones", "self.set_shadow_map_size")
            ):
                method = full.split(".")[-1]
                if method in ("add_vfx", "add_post_process") and call.args:
                    for v_arg in call.args:
                        v_info = _parse_vfx_call(v_arg) if isinstance(v_arg, ast.Call) else {"preset": _unparse(v_arg), "call": _unparse(v_arg), "args": [], "kwargs": {}}
                        if v_info:
                            vfx_entries.append({
                                "id": f"vfx_{lineno}_{len(vfx_entries)}",
                                "var": None,
                                "target": "self.frame",
                                **v_info,
                                "lineno": lineno,
                                "end_lineno": end_lineno,
                                "source": src_text,
                            })
                    steps.append({
                        "id": step_id,
                        "kind": "vfx_add",
                        "label": f"Camera VFX: {', '.join(pos)}",
                        "target": "self.frame",
                        "args": pos,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue
                if method in ("remove_vfx", "clear_vfx", "remove_post_process", "clear_post_process"):
                    steps.append({
                        "id": step_id,
                        "kind": "vfx_remove",
                        "label": f"Camera {method}({', '.join(pos)})",
                        "target": "self.frame",
                        "method": method,
                        "args": pos,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue
                cam_entry = {
                    "method": method,
                    "full": full,
                    "args": pos,
                    "kwargs": kw,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                }
                camera_ops.append(cam_entry)
                steps.append({
                    "id": step_id,
                    "kind": "camera",
                    "label": f"Camera: {method}({', '.join(pos[:2])})",
                    **cam_entry,
                })
                continue

            # bind(mob, prop=state, ...)
            if full == "bind" and pos:
                target_var = pos[0]
                if target_var in objects_by_var:
                    objects_by_var[target_var]["bindings"].append({"kwargs": kw, "lineno": lineno})
                reactive_entries.append({
                    "var": target_var,
                    "kind": "bind",
                    "args": pos,
                    "kwargs": kw,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                steps.append({
                    "id": step_id,
                    "kind": "reactive",
                    "label": f"Bind {target_var}: {', '.join(kw.keys())}",
                    "target": target_var,
                    "kwargs": kw,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # apply_css(root, css)
            if full == "apply_css":
                steps.append({
                    "id": step_id,
                    "kind": "css",
                    "label": f"Apply CSS -> {pos[0] if pos else ''}",
                    "args": pos,
                    "kwargs": kw,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # Updater helper calls: always_rotate(mob, ...), always_shift(mob, ...), attach_spring(mob, ...), attach_gravity_bounce(mob, ...)
            if full in ("always_rotate", "always_shift", "attach_spring", "detach_spring", "attach_gravity_bounce", "always", "f_always"):
                t_var = pos[0] if pos else ""
                if t_var in objects_by_var:
                    objects_by_var[t_var]["updaters"].append({
                        "kind": full, "args": pos, "kwargs": kw,
                        "lineno": lineno, "end_lineno": end_lineno, "source": src_text,
                    })
                steps.append({
                    "id": step_id,
                    "kind": "updater",
                    "label": f"{full}({t_var})",
                    "target": t_var,
                    "method": full,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # Method call on a known mobject variable: mob.<method>(...)
            if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
                t_var = call.func.value.id
                method = call.func.attr
                obj = ensure_object(t_var)

                if method == "set_hidden":
                    is_hidden = (pos[0] != "False") if pos else (kw.get("hidden", "True") != "False")
                    if obj is not None:
                        obj["hidden"] = is_hidden
                    steps.append({
                        "id": step_id,
                        "kind": "visibility",
                        "label": f"{'Hide' if is_hidden else 'Show'} {t_var}",
                        "target": t_var,
                        "hidden": is_hidden,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue

                if method in ("add_vfx", "add_post_process"):
                    for v_arg in call.args:
                        v_info = _parse_vfx_call(v_arg) if isinstance(v_arg, ast.Call) else {"preset": _unparse(v_arg), "call": _unparse(v_arg), "args": [], "kwargs": {}}
                        if v_info:
                            entry = {
                                "id": f"vfx_{lineno}_{len(vfx_entries)}",
                                "var": None,
                                "target": t_var,
                                **v_info,
                                "lineno": lineno,
                                "end_lineno": end_lineno,
                                "source": src_text,
                            }
                            vfx_entries.append(entry)
                            if obj is not None:
                                obj["vfx"].append(entry)
                    steps.append({
                        "id": step_id,
                        "kind": "vfx_add",
                        "label": f"VFX on {t_var}: {', '.join(pos)}",
                        "target": t_var,
                        "args": pos,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue

                if method in ("remove_vfx", "clear_vfx", "remove_post_process", "clear_post_process"):
                    steps.append({
                        "id": step_id,
                        "kind": "vfx_remove",
                        "label": f"{t_var}.{method}({', '.join(pos)})",
                        "target": t_var,
                        "method": method,
                        "args": pos,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue

                if method in ("add_updater", "remove_updater", "clear_updaters", "suspend_updating", "resume_updating"):
                    if obj is not None:
                        obj["updaters"].append({
                            "kind": method, "args": pos, "kwargs": kw,
                            "lineno": lineno, "end_lineno": end_lineno, "source": src_text,
                        })
                    steps.append({
                        "id": step_id,
                        "kind": "updater",
                        "label": f"{t_var}.{method}(...)",
                        "target": t_var,
                        "method": method,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue

                if method == "set_material":
                    if obj is not None:
                        obj["material"] = pos[0] if pos else f"PBRMaterial({', '.join(f'{k}={v}' for k, v in kw.items())})"
                    steps.append({
                        "id": step_id,
                        "kind": "material",
                        "label": f"Material on {t_var}",
                        "target": t_var,
                        "args": pos,
                        "kwargs": kw,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue

                if method in ("add_modifier", "remove_modifier"):
                    if obj is not None and method == "add_modifier":
                        obj["modifiers"].append({"args": pos, "lineno": lineno, "source": src_text})
                    steps.append({
                        "id": step_id,
                        "kind": "modifier",
                        "label": f"{t_var}.{method}({', '.join(pos)})",
                        "target": t_var,
                        "method": method,
                        "args": pos,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue

                steps.append({
                    "id": step_id,
                    "kind": "method_call",
                    "label": f"{t_var}.{method}({', '.join(pos[:2])})",
                    "target": t_var,
                    "method": method,
                    "args": pos,
                    "kwargs": kw,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

        # 3. Any other statement (for/if/with/try/custom function/pandas/etc.) — preserved untouched!
        first_line = src_text.splitlines()[0].strip() if src_text else ""
        if len(first_line) > 56:
            first_line = first_line[:53] + "..."
        steps.append({
            "id": step_id,
            "kind": "custom_code",
            "label": first_line or type(stmt).__name__,
            "stmt_type": type(stmt).__name__,
            "lineno": lineno,
            "end_lineno": end_lineno,
            "source": src_text,
        })

    # Helper to evaluate symbolic timing expressions like `self.get_time() + 1.2`, `t_event`, `at=2.5`
    def _eval_time_expr(expr_str: Any, current_t: float, env: dict[str, float]) -> float | None:
        if expr_str is None:
            return None
        if isinstance(expr_str, (int, float)):
            return float(expr_str)
        try:
            return float(expr_str)
        except (TypeError, ValueError):
            pass
        try:
            node = ast.parse(str(expr_str), mode="eval").body
        except SyntaxError:
            return None

        def _ev(n: ast.AST) -> float | None:
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return float(n.value)
            if isinstance(n, ast.Name) and n.id in env:
                return env[n.id]
            if isinstance(n, ast.Call) and _call_name(n) == "self.get_time":
                return current_t
            if isinstance(n, ast.Attribute) and _unparse(n) == "self.time":
                return current_t
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
                v = _ev(n.operand)
                if v is None:
                    return None
                return v if isinstance(n.op, ast.UAdd) else -v
            if isinstance(n, ast.BinOp):
                lv, rv = _ev(n.left), _ev(n.right)
                if lv is None or rv is None:
                    return None
                if isinstance(n.op, ast.Add):
                    return lv + rv
                if isinstance(n.op, ast.Sub):
                    return lv - rv
                if isinstance(n.op, ast.Mult):
                    return lv * rv
                if isinstance(n.op, ast.Div) and abs(rv) > 1e-9:
                    return lv / rv
            return None

        return _ev(node)

    # Compute cumulative timeline timing for horizontal multi-track display
    cur_t = 0.0
    max_end = 0.0
    time_vars: dict[str, float] = {}
    task_ends: dict[str, float] = {}

    for st in steps:
        if st.get("assign_var") and st.get("assign_expr"):
            val_t = _eval_time_expr(st["assign_expr"], cur_t, time_vars)
            if val_t is not None:
                time_vars[st["assign_var"]] = val_t

        if st["kind"] == "play_bg":
            ev_at = _eval_time_expr(st.get("at"), cur_t, time_vars)
            s_t = max(cur_t, ev_at) if ev_at is not None else cur_t
            raw_rt = st.get("run_time")
            if raw_rt is None:
                for a in st.get("animations") or []:
                    if a.get("kwargs", {}).get("run_time"):
                        raw_rt = a["kwargs"]["run_time"]
                        break
            ev_dur = _eval_time_expr(raw_rt, cur_t, time_vars)
            dur = max(0.05, ev_dur if ev_dur is not None else 1.0)
            st["start_time"] = round(s_t, 3)
            st["duration"] = round(dur, 3)
            st["end_time"] = round(s_t + dur, 3)
            if st.get("task_var"):
                task_ends[st["task_var"]] = s_t + dur
            max_end = max(max_end, s_t + dur)
            continue

        if st["kind"] in ("add", "remove") and st.get("at") is not None:
            ev_at = _eval_time_expr(st.get("at"), cur_t, time_vars)
            s_t = max(cur_t, ev_at) if ev_at is not None else cur_t
            st["start_time"] = round(s_t, 3)
            st["duration"] = 0.0
            st["end_time"] = round(s_t, 3)
            max_end = max(max_end, s_t)
            continue

        if st["kind"] == "schedule":
            ev_at = _eval_time_expr(st.get("at"), cur_t, time_vars)
            s_t = max(cur_t, ev_at) if ev_at is not None else cur_t
            st["start_time"] = round(s_t, 3)
            st["duration"] = 0.0
            st["end_time"] = round(s_t, 3)
            if st.get("task_var"):
                task_ends[st["task_var"]] = s_t
            max_end = max(max_end, s_t)
            continue

        st["start_time"] = round(cur_t, 3)
        dur = 0.0
        if st["kind"] == "play":
            raw_rt = st.get("run_time")
            if raw_rt is None:
                for a in st.get("animations") or []:
                    if a.get("kwargs", {}).get("run_time"):
                        raw_rt = a["kwargs"]["run_time"]
                        break
            ev_dur = _eval_time_expr(raw_rt, cur_t, time_vars)
            dur = max(0.05, ev_dur if ev_dur is not None else 1.0)
        elif st["kind"] == "wait":
            ev_dur = _eval_time_expr(st.get("duration", 1.0), cur_t, time_vars)
            dur = max(0.05, ev_dur if ev_dur is not None else 1.0)
        elif st["kind"] == "method_call" and st.get("method") == "wait" and st.get("target") in task_ends:
            # e.g. `spin.wait()` waits until the background task finishes!
            dur = max(0.0, task_ends[st["target"]] - cur_t)
            st["kind"] = "wait"
            st["label"] = f"{st['target']}.wait() ({dur:.1f}s)"
        st["duration"] = round(dur, 3)
        cur_t += dur
        st["end_time"] = round(cur_t, 3)
        max_end = max(max_end, cur_t)

    # Sync each object's `create` clip start_time with its actual entry time on screen
    first_entry_time: dict[str, float] = {}
    for st in steps:
        k = st.get("kind")
        if k == "schedule":
            t_var = st.get("target")
            src_s = st.get("source", "")
            if t_var and t_var not in first_entry_time and "self.add(" in src_s:
                first_entry_time[t_var] = st.get("start_time", 0.0)
        elif k == "add":
            for t_var in st.get("targets") or []:
                if t_var not in first_entry_time:
                    first_entry_time[t_var] = st.get("start_time", 0.0)
        elif k in ("play", "play_bg"):
            for a in st.get("animations") or []:
                t_var = a.get("target")
                if t_var and t_var not in first_entry_time:
                    first_entry_time[t_var] = st.get("start_time", 0.0)

    for st in steps:
        if st.get("kind") in ("create", "custom_code", "reactive"):
            t_var = st.get("target") or st.get("assign_var")
            if t_var and t_var in first_entry_time:
                st["start_time"] = first_entry_time[t_var]
                st["end_time"] = first_entry_time[t_var]

    custom_rate_funcs: list[str] = []
    for node in list(tree.body) + (list(construct_fn.body) if construct_fn else []):
        if isinstance(node, ast.FunctionDef) and len(node.args.args) == 1 and not node.name.startswith("_"):
            if node.name not in custom_rate_funcs:
                custom_rate_funcs.append(node.name)

    return {
        "ok": True,
        "scenes": scenes,
        "active_scene": active_scene_name,
        "construct_lineno": construct_fn.lineno if construct_fn else None,
        "construct_end_lineno": (construct_fn.end_lineno or construct_fn.lineno) if construct_fn else None,
        "objects": objects,
        "steps": steps,
        "vfx": vfx_entries,
        "reactive": reactive_entries,
        "camera": camera_ops,
        "imports": imports,
        "custom_rate_funcs": custom_rate_funcs,
        "line_count": len(lines),
        "total_duration": round(max(cur_t, max_end, 1.0), 3),
    }


# ---------------------------------------------------------------------------
# Surgical, Source-Preserving Code Patcher
# ---------------------------------------------------------------------------

def _ensure_construct_indent_and_insert_line(
    lines: list[str],
    tree: ast.Module,
    scene_name: str | None,
    after_lineno: int | None = None,
) -> tuple[int, str]:
    """Return (0-based insertion index in `lines`, indent_str) inside construct()."""
    scene_cls, construct_fn = _find_construct_node(tree, scene_name)
    if construct_fn is None:
        return len(lines), "        "
    if construct_fn.body:
        first_stmt = construct_fn.body[0]
        indent = _get_indent(lines, first_stmt.lineno) or (_get_indent(lines, construct_fn.lineno) + "    ")
        if after_lineno is not None:
            # Clamp inside construct body
            clamped = max(construct_fn.lineno, min(after_lineno, construct_fn.end_lineno or construct_fn.lineno))
            return clamped, indent
        last_end = construct_fn.body[-1].end_lineno or construct_fn.body[-1].lineno
        return last_end, indent
    indent = _get_indent(lines, construct_fn.lineno) + "    "
    return construct_fn.lineno, indent


def _indent_block(code: str, indent: str) -> list[str]:
    out = []
    for ln in code.splitlines():
        out.append((indent + ln) if ln.strip() else "")
    return out


def _unique_var_name(base: str, existing: set[str]) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_]", "_", base).lower().strip("_") or "mob"
    if clean[0].isdigit():
        clean = "m_" + clean
    if clean not in existing:
        return clean
    n = 2
    while f"{clean}_{n}" in existing:
        n += 1
    return f"{clean}_{n}"


def _format_call(name: str, pos_args: list[str], kw_args: dict[str, str]) -> str:
    parts = [a for a in pos_args if a != ""]
    for k, v in kw_args.items():
        if v is not None and v != "":
            parts.append(f"{k}={v}")
    return f"{name}({', '.join(parts)})"


def apply_visual_operation(source: str, op: dict[str, Any]) -> dict[str, Any]:
    """Apply a surgical visual-editor edit to `source` without disturbing unrelated code.

    Validates the resulting Python with `ast.parse` before returning.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"ok": False, "error": f"Cannot apply visual edit: SyntaxError on line {exc.lineno}: {exc.msg}"}

    lines = source.splitlines()
    had_trailing_nl = source.endswith("\n")
    scene_name = op.get("scene_name")
    kind = op.get("op", "")

    scene_cls, construct_fn = _find_construct_node(tree, scene_name)
    if construct_fn is None and kind != "create_scene":
        return {"ok": False, "error": "No Scene with construct(self) found in this file."}

    existing_vars = set()
    if construct_fn is not None:
        for st in construct_fn.body:
            if isinstance(st, ast.Assign):
                for t in st.targets:
                    if isinstance(t, ast.Name):
                        existing_vars.add(t.id)

    after_lineno = op.get("after_lineno")
    insert_at_time = op.get("insert_at_time")
    continuous = op.get("continuous", True)
    parsed_now: dict[str, Any] | None = None
    t_req: float | None = None
    blocking_dur: float = 0.0
    in_middle_of_blocking: bool = False

    if after_lineno is None and insert_at_time is not None and construct_fn is not None:
        try:
            t_req = round(max(0.0, float(insert_at_time)), 2)
        except (TypeError, ValueError):
            t_req = None
        if t_req is not None:
            parsed_now = parse_scene_visual_model(source, scene_name)
            cur_steps = parsed_now.get("steps") or []
            # Compute blocking clock (only non-background steps advance scene clock)
            blocking_dur = 0.0
            for st in cur_steps:
                if not st.get("is_background"):
                    blocking_dur = max(blocking_dur, float(st.get("end_time") or 0.0))

            if t_req <= 0.01:
                after_lineno = construct_fn.lineno
            else:
                # Find the last line where the blocking scene clock is <= t_req
                chosen_line = construct_fn.lineno
                for st in cur_steps:
                    if st.get("is_background"):
                        continue
                    s0 = float(st.get("start_time") or 0.0)
                    s1 = float(st.get("end_time") or s0)
                    if s1 <= t_req + 0.02:
                        chosen_line = int(st["end_lineno"])
                    elif s0 < t_req < s1:
                        in_middle_of_blocking = True
                        break
                    else:
                        break
                after_lineno = chosen_line

    insert_idx, indent = _ensure_construct_indent_and_insert_line(lines, tree, scene_name, after_lineno)

    # Never insert an operation referencing any mobject (`target`, `source`, `src`, `dst`, etc.)
    # before the lines that define and immediately configure those mobjects!
    # Supports both top-level names (`gear`) and indexed submobjects (`eq[0][2]`).
    ref_vars: list[str] = []
    for key in ("target", "target_mob", "target_var", "source", "source_var", "src", "dst", "other", "parent_axis"):
        v = op.get(key)
        if v and v != "self.frame":
            root_v = re.split(r"[\[\.]", str(v), maxsplit=1)[0].strip()
            if root_v and root_v not in ref_vars:
                ref_vars.append(root_v)
    for v in (op.get("targets") or []):
        if v and v != "self.frame":
            root_v = re.split(r"[\[\.]", str(v), maxsplit=1)[0].strip()
            if root_v and root_v not in ref_vars:
                ref_vars.append(root_v)

    if ref_vars and construct_fn is not None:
        max_def_end: int | None = None
        for idx_b, st in enumerate(construct_fn.body):
            if isinstance(st, ast.Assign):
                assigned = [t.id for t in st.targets if isinstance(t, ast.Name) and t.id in ref_vars]
                if assigned:
                    end_l = st.end_lineno or st.lineno
                    # Also stay after immediate chained setup calls (`var.move_to(...)`, `var.scale(...)`, etc.)
                    for nxt in construct_fn.body[idx_b + 1:]:
                        if (
                            isinstance(nxt, ast.Expr)
                            and isinstance(nxt.value, ast.Call)
                            and isinstance(nxt.value.func, ast.Attribute)
                            and isinstance(nxt.value.func.value, ast.Name)
                            and nxt.value.func.value.id in assigned
                        ):
                            end_l = nxt.end_lineno or nxt.lineno
                        else:
                            break
                    if max_def_end is None or end_l > max_def_end:
                        max_def_end = end_l
        if max_def_end is not None and insert_idx < max_def_end:
            insert_idx = max_def_end
            if after_lineno is not None and after_lineno < max_def_end:
                after_lineno = max_def_end

    # Replace single `pass` placeholder when inserting into an empty construct()
    replace_pass = False
    if (
        construct_fn is not None
        and len(construct_fn.body) == 1
        and isinstance(construct_fn.body[0], ast.Pass)
        and after_lineno is None
    ):
        replace_pass = True
        pass_idx = construct_fn.body[0].lineno - 1

    # Optional auto-import when inserting a custom class defined in another project module
    import_from = op.get("import_from")
    import_name = op.get("import_name")
    auto_import_stmt: str | None = None
    if import_from and import_name:
        already_imported = False
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == import_from:
                if any(alias.name in (import_name, "*") for alias in node.names):
                    already_imported = True
                    break
        if not already_imported:
            auto_import_stmt = f"from {import_from} import {import_name}"

    def commit_insert(code_lines: list[str], ensure_end_time: float | None = None) -> list[str]:
        indented = _indent_block("\n".join(code_lines), indent)
        if replace_pass:
            out = lines[:pass_idx] + indented + lines[pass_idx + 1:]
        else:
            out = lines[:insert_idx] + indented + lines[insert_idx:]
        if ensure_end_time is not None and construct_fn is not None and ensure_end_time > blocking_dur + 0.05:
            extra_wait = round(ensure_end_time - blocking_dur, 2)
            # Append self.wait(extra_wait) at the end of construct() so background/scheduled tasks finish
            end_delta = len(out) - len(lines)
            end_idx = (construct_fn.end_lineno or construct_fn.lineno) + end_delta
            out = out[:end_idx] + _indent_block(f"self.wait({extra_wait})", indent) + out[end_idx:]
        if auto_import_stmt:
            # Insert right after the last top-level import statement (or at line 0)
            imp_idx = 0
            for node in tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    imp_idx = max(imp_idx, node.end_lineno or node.lineno)
            out = out[:imp_idx] + [auto_import_stmt] + out[imp_idx:]
        return out

    new_lines: list[str]

    if kind == "add_object":
        cls_name = op["class_name"]
        var = op.get("var") or _unique_var_name(cls_name, existing_vars)
        pos_args = list(op.get("args") or [])
        kw_args = dict(op.get("kwargs") or {})
        parent_axis = str(op.get("parent_axis") or "").strip()
        parent_axis_cls = str(op.get("parent_axis_class") or "").strip()
        graph_expr = str(op.get("graph_expr") or "").strip()
        graph_range = str(op.get("graph_range") or "").strip()
        if parent_axis and cls_name in ("FunctionGraph", "ParametricCurve", "ImplicitFunction"):
            if cls_name == "FunctionGraph":
                if parent_axis_cls == "ThreeDAxes":
                    expr = graph_expr or "np.sin(u) * np.cos(v)"
                    fn_arg = expr if expr.startswith("lambda") else f"lambda u, v: {expr}"
                    g_kw = {"color": kw_args.get("color", "BLUE")}
                    ctor = _format_call(f"{parent_axis}.get_graph", [fn_arg], g_kw)
                else:
                    expr = graph_expr or "np.sin(x)"
                    fn_arg = expr if expr.startswith("lambda") else f"lambda x: {expr}"
                    g_kw = {"color": kw_args.get("color", "BLUE")}
                    if graph_range:
                        g_kw["x_range"] = graph_range
                    ctor = _format_call(f"{parent_axis}.get_graph", [fn_arg], g_kw)
            elif cls_name == "ParametricCurve":
                expr = graph_expr or "[np.cos(t), np.sin(t), 0]"
                fn_arg = expr if expr.startswith("lambda") else f"lambda t: {expr}"
                g_kw = {
                    "t_range": graph_range or "[0, TAU, 0.05]",
                    "color": kw_args.get("color", "YELLOW"),
                }
                ctor = _format_call(f"{parent_axis}.get_parametric_curve", [fn_arg], g_kw)
            else:
                expr = graph_expr or "x**2 + y**2 - 4"
                fn_arg = expr if expr.startswith("lambda") else f"lambda x, y: {expr}"
                g_kw = {"color": kw_args.get("color", "GREEN")}
                ctor = f"{_format_call('ImplicitFunction', [fn_arg], g_kw)}.move_to({parent_axis}.c2p(0, 0))"
        else:
            ctor = _format_call(cls_name, pos_args, kw_args)
            position = op.get("position")
            if position and len(position) >= 2 and cls_name not in _LIGHT_NAMES and cls_name not in _REACTIVE_NAMES:
                px = round(float(position[0]), 2)
                py = round(float(position[1]), 2)
                pz = round(float(position[2]), 2) if len(position) > 2 else 0.0
                if abs(px) > 1e-3 or abs(py) > 1e-3 or abs(pz) > 1e-3:
                    ctor = f"{ctor}.move_to([{px}, {py}, {pz}])"
        code_lines = [f"{var} = {ctor}"]
        add_mode = op.get("add_mode", "add")  # "add" | "fade_in" | "show_creation" | "write" | "none"
        # Safe compatibility fallback: lights/reactive/non-VMobjects (built-in or custom) cannot use VMobject-only animations
        is_custom_non_vmob = op.get("is_vmobject") is False
        if cls_name in _REACTIVE_NAMES:
            add_mode = "none"
        elif cls_name in _LIGHT_NAMES and add_mode in ("fade_in", "show_creation", "write"):
            add_mode = "add"
        elif (cls_name in _NON_VMOBJECT_NAMES or is_custom_non_vmob) and add_mode in ("show_creation", "write"):
            add_mode = "fade_in"
        use_bg = bool(continuous and t_req is not None and t_req > 0.01)
        ensure_t: float | None = None
        if use_bg:
            if add_mode == "add":
                code_lines.append(f"self.add({var}, at={t_req})")
                ensure_t = t_req + 0.1
            elif add_mode == "fade_in":
                code_lines.append(f"self.play_background(FadeIn({var}), at={t_req})")
                ensure_t = t_req + 1.0
            elif add_mode == "show_creation":
                code_lines.append(f"self.play_background(ShowCreation({var}), at={t_req})")
                ensure_t = t_req + 1.0
            elif add_mode == "write":
                code_lines.append(f"self.play_background(Write({var}), at={t_req})")
                ensure_t = t_req + 1.0
        else:
            if add_mode == "add":
                code_lines.append(f"self.add({var})")
            elif add_mode == "fade_in":
                code_lines.append(f"self.play_background(FadeIn({var}))" if op.get("background") else f"self.play(FadeIn({var}))")
            elif add_mode == "show_creation":
                code_lines.append(f"self.play_background(ShowCreation({var}))" if op.get("background") else f"self.play(ShowCreation({var}))")
            elif add_mode == "write":
                code_lines.append(f"self.play_background(Write({var}))" if op.get("background") else f"self.play(Write({var}))")
        new_lines = commit_insert(code_lines, ensure_end_time=ensure_t)

    elif kind == "set_object_position":
        target = op["target"]
        pos = op["position"]
        px = round(float(pos[0]), 2)
        py = round(float(pos[1]), 2)
        pz = round(float(pos[2]), 2) if len(pos) > 2 else 0.0
        _POS_METHODS = {
            "move_to", "to_edge", "to_corner", "next_to", "align_to",
            "shift", "center", "set_x", "set_y", "set_z",
        }
        # Compute upper & lower line bounds of the current instantaneous block (between blocking play/wait)
        block_start_lineno = construct_fn.lineno
        block_end_lineno = construct_fn.end_lineno or construct_fn.lineno
        if after_lineno is not None:
            for st in construct_fn.body:
                if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                    fn = _call_name(st.value)
                    if fn in ("self.play", "self.play_async", "self.wait", "self.wait_async", "self.wait_until"):
                        if (st.end_lineno or st.lineno) <= after_lineno:
                            block_start_lineno = st.end_lineno or st.lineno
                        elif st.lineno > after_lineno:
                            block_end_lineno = st.lineno - 1
                            break

        # 1. Find all standalone positioning calls on `target` in this instantaneous block
        pos_stmts = []
        for st in construct_fn.body:
            if st.lineno <= block_start_lineno or st.lineno > block_end_lineno:
                continue
            if (
                isinstance(st, ast.Expr)
                and isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Attribute)
                and _unparse(st.value.func.value) == target
                and st.value.func.attr in _POS_METHODS
            ):
                pos_stmts.append(st)

        updated_in_place = False
        if pos_stmts:
            # Replace the last positioning call with `target.move_to([...])` and drop earlier ones in the same block
            last_st = pos_stmts[-1]
            edits_list: list[tuple[int, int, list[str]]] = []
            for st in pos_stmts[:-1]:
                edits_list.append((st.lineno, st.end_lineno or st.lineno, []))
            li = _get_indent(lines, last_st.lineno)
            edits_list.append((last_st.lineno, last_st.end_lineno or last_st.lineno, [f"{li}{target}.move_to([{px}, {py}, {pz}])"]))
            edits_list.sort(key=lambda item: item[0], reverse=True)
            new_lines = list(lines)
            for lo, hi, repl_lines in edits_list:
                new_lines = new_lines[:lo - 1] + repl_lines + new_lines[hi:]
            updated_in_place = True

        # 2. Or replace a chained positioning call on `target = Ctor(...).to_edge(...)` / `.move_to(...)`
        if not updated_in_place:
            for st in reversed(construct_fn.body):
                if st.lineno <= block_start_lineno or st.lineno > block_end_lineno:
                    continue
                if (
                    isinstance(st, ast.Assign)
                    and len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Name)
                    and st.targets[0].id == target
                    and isinstance(st.value, ast.Call)
                    and isinstance(st.value.func, ast.Attribute)
                    and st.value.func.attr in _POS_METHODS
                ):
                    st.value.func.attr = "move_to"
                    st.value.args = [ast.parse(f"[{px}, {py}, {pz}]", mode="eval").body]
                    st.value.keywords = []
                    li = _get_indent(lines, st.lineno)
                    new_lines = lines[:st.lineno - 1] + [f"{li}{ast.unparse(st)}"] + lines[(st.end_lineno or st.lineno):]
                    updated_in_place = True
                    break
        if not updated_in_place:
            new_lines = commit_insert([f"{target}.move_to([{px}, {py}, {pz}])"])

    elif kind == "set_object_scale":
        target = op["target"]
        factor = max(0.05, float(op.get("factor", 1.0)))
        block_end_lineno = construct_fn.end_lineno or construct_fn.lineno
        if after_lineno is not None:
            for st in construct_fn.body:
                if st.lineno <= after_lineno:
                    continue
                if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                    fn = _call_name(st.value)
                    if fn in ("self.play", "self.play_async", "self.wait", "self.wait_async", "self.wait_until"):
                        block_end_lineno = st.lineno - 1
                        break
        updated_in_place = False
        for st in reversed(construct_fn.body):
            if st.lineno > block_end_lineno:
                continue
            if (
                isinstance(st, ast.Expr)
                and isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Attribute)
                and _unparse(st.value.func.value) == target
                and st.value.func.attr == "scale"
                and len(st.value.args) == 1
                and isinstance(st.value.args[0], ast.Constant)
                and isinstance(st.value.args[0].value, (int, float))
            ):
                prev_f = float(st.value.args[0].value)
                next_f = round(max(0.05, prev_f * factor), 3)
                if abs(next_f - 1.0) < 0.005:
                    # .scale(1) is a no-op -> remove the line cleanly
                    new_lines = lines[:st.lineno - 1] + lines[(st.end_lineno or st.lineno):]
                else:
                    li = _get_indent(lines, st.lineno)
                    new_lines = lines[:st.lineno - 1] + [f"{li}{target}.scale({next_f})"] + lines[(st.end_lineno or st.lineno):]
                updated_in_place = True
                break
        if not updated_in_place:
            f_round = round(factor, 3)
            if abs(f_round - 1.0) < 0.005:
                new_lines = list(lines)
            else:
                new_lines = commit_insert([f"{target}.scale({f_round})"])

    elif kind == "set_object_rotation":
        target = op["target"]
        delta_deg = float(op.get("delta_deg", 0.0))
        axis = str(op.get("axis", "Z")).upper()
        if axis not in ("X", "Y", "Z"):
            axis = "Z"
        _AXIS_CONST = {"X": "RIGHT", "Y": "UP", "Z": "OUT"}
        block_end_lineno = construct_fn.end_lineno or construct_fn.lineno
        if after_lineno is not None:
            for st in construct_fn.body:
                if st.lineno <= after_lineno:
                    continue
                if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                    fn = _call_name(st.value)
                    if fn in ("self.play", "self.play_async", "self.wait", "self.wait_async", "self.wait_until"):
                        block_end_lineno = st.lineno - 1
                        break

        def _parse_rot_deg(arg_node: ast.AST) -> float | None:
            src_a = _unparse(arg_node)
            try:
                import math
                env = {"PI": math.pi, "TAU": math.tau, "DEGREES": math.pi / 180.0}
                val = eval(src_a, {"__builtins__": {}}, env)
                if isinstance(val, (int, float)):
                    return math.degrees(float(val))
            except Exception:
                return None
            return None

        def _call_axis(c: ast.Call) -> str | None:
            axis_node = None
            if len(c.args) >= 2:
                axis_node = c.args[1]
            for kw in c.keywords:
                if kw.arg == "axis":
                    axis_node = kw.value
                elif kw.arg is not None:
                    return None  # Other kwargs (e.g. about_point) -> don't overwrite
            if axis_node is None:
                return "Z"
            s = _unparse(axis_node).replace(" ", "")
            if s in ("RIGHT", "X_AXIS", "[1,0,0]", "(1,0,0)"):
                return "X"
            if s in ("UP", "Y_AXIS", "[0,1,0]", "(0,1,0)"):
                return "Y"
            if s in ("OUT", "Z_AXIS", "[0,0,1]", "(0,0,1)"):
                return "Z"
            return None

        def _format_rot_call(deg: float) -> str:
            d = ((deg + 180.0) % 360.0) - 180.0
            if abs(d + 180.0) < 1e-3:
                d = 180.0
            notable = {
                30.0: "PI / 6", -30.0: "-PI / 6",
                45.0: "PI / 4", -45.0: "-PI / 4",
                60.0: "PI / 3", -60.0: "-PI / 3",
                90.0: "PI / 2", -90.0: "-PI / 2",
                120.0: "2 * PI / 3", -120.0: "-2 * PI / 3",
                135.0: "3 * PI / 4", -135.0: "-3 * PI / 4",
                150.0: "5 * PI / 6", -150.0: "-5 * PI / 6",
                180.0: "PI",
            }
            angle_expr = f"{round(d, 1)} * DEGREES"
            for k, expr in notable.items():
                if abs(d - k) < 0.05:
                    angle_expr = expr
                    break
            if axis == "Z":
                return f"{target}.rotate({angle_expr})"
            return f"{target}.rotate({angle_expr}, axis={_AXIS_CONST[axis]})"

        updated_in_place = False
        for st in reversed(construct_fn.body):
            if st.lineno > block_end_lineno:
                continue
            if (
                isinstance(st, ast.Expr)
                and isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Attribute)
                and _unparse(st.value.func.value) == target
                and st.value.func.attr == "rotate"
                and len(st.value.args) >= 1
                and _call_axis(st.value) == axis
            ):
                prev_deg = _parse_rot_deg(st.value.args[0])
                if prev_deg is not None:
                    next_deg = ((prev_deg + delta_deg + 180.0) % 360.0) - 180.0
                    if abs(next_deg) < 0.05:
                        new_lines = lines[:st.lineno - 1] + lines[(st.end_lineno or st.lineno):]
                    else:
                        li = _get_indent(lines, st.lineno)
                        new_lines = lines[:st.lineno - 1] + [f"{li}{_format_rot_call(next_deg)}"] + lines[(st.end_lineno or st.lineno):]
                    updated_in_place = True
                    break
        if not updated_in_place:
            norm_deg = ((delta_deg + 180.0) % 360.0) - 180.0
            if abs(norm_deg) < 0.05:
                new_lines = list(lines)
            else:
                new_lines = commit_insert([_format_rot_call(norm_deg)])

    elif kind == "set_play_duration":
        lineno = int(op["lineno"])
        end_lineno = int(op["end_lineno"])
        new_dur = round(max(0.05, float(op["duration"])), 2)
        stmt_src = _get_source_slice(lines, lineno, end_lineno)
        li = _get_indent(lines, lineno)
        try:
            st_node = ast.parse(stmt_src.lstrip()).body[0]
        except Exception:
            return {"ok": False, "error": "Could not parse step for duration update."}
        if isinstance(st_node, ast.Expr) and isinstance(st_node.value, ast.Call):
            call = st_node.value
            assign_prefix = ""
        elif isinstance(st_node, ast.Assign) and isinstance(st_node.value, ast.Call):
            call = st_node.value
            assign_prefix = " = ".join(ast.unparse(t) for t in st_node.targets) + " = "
        else:
            return {"ok": False, "error": "Step is not a play/wait call."}
        full = _call_name(call)
        if full in ("self.wait", "self.wait_async"):
            if call.args:
                call.args[0] = ast.Constant(value=new_dur)
            else:
                replaced = False
                for kw in call.keywords:
                    if kw.arg == "duration":
                        kw.value = ast.Constant(value=new_dur)
                        replaced = True
                if not replaced:
                    call.args.insert(0, ast.Constant(value=new_dur))
        elif full in ("self.play", "self.play_async", "self.play_background"):
            replaced = False
            for kw in call.keywords:
                if kw.arg == "run_time":
                    kw.value = ast.Constant(value=new_dur)
                    replaced = True
            if not replaced:
                call.keywords.append(ast.keyword(arg="run_time", value=ast.Constant(value=new_dur)))
        else:
            return {"ok": False, "error": "Duration can only be resized on play/play_background/wait clips."}
        new_stmt = li + assign_prefix + ast.unparse(call)
        new_lines = lines[:lineno - 1] + [new_stmt] + lines[end_lineno:]

    elif kind == "set_clip_start_time":
        lineno = int(op["lineno"])
        end_lineno = int(op["end_lineno"])
        new_t = round(max(0.0, float(op["start_time"])), 2)
        stmt_src = _get_source_slice(lines, lineno, end_lineno)
        li = _get_indent(lines, lineno)
        try:
            st_node = ast.parse(stmt_src.lstrip()).body[0]
        except Exception:
            return {"ok": False, "error": "Could not parse clip for start-time update."}

        def _blocking_dur_of(src_lines: list[str]) -> tuple[float, ast.FunctionDef | None]:
            try:
                t_mod = ast.parse("\n".join(src_lines))
            except SyntaxError:
                return blocking_dur, None
            _, c_fn = _find_construct_node(t_mod, scene_name)
            if c_fn is None:
                return blocking_dur, None
            tot = 0.0
            for b in c_fn.body:
                if isinstance(b, ast.Expr) and isinstance(b.value, ast.Call):
                    fn = _call_name(b.value)
                    if fn == "self.play":
                        rt = 1.0
                        for kw in b.value.keywords:
                            if kw.arg == "run_time" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)):
                                rt = max(0.05, float(kw.value.value))
                        tot += rt
                    elif fn == "self.wait":
                        wt = 1.0
                        if b.value.args and isinstance(b.value.args[0], ast.Constant) and isinstance(b.value.args[0].value, (int, float)):
                            wt = max(0.05, float(b.value.args[0].value))
                        tot += wt
            return tot, c_fn

        def _ensure_wait_covers(out_lines: list[str], req_end: float) -> list[str]:
            cur_blocking, c_fn = _blocking_dur_of(out_lines)
            if c_fn is None or req_end <= cur_blocking + 0.05:
                return out_lines
            extra = round(req_end - cur_blocking, 2)
            # If last statement in construct() is a numeric self.wait(w), extend it in place
            if c_fn.body:
                last_st = c_fn.body[-1]
                if (
                    isinstance(last_st, ast.Expr)
                    and isinstance(last_st.value, ast.Call)
                    and _call_name(last_st.value) == "self.wait"
                ):
                    w_val = 1.0
                    if last_st.value.args and isinstance(last_st.value.args[0], ast.Constant) and isinstance(last_st.value.args[0].value, (int, float)):
                        w_val = float(last_st.value.args[0].value)
                    elif not last_st.value.args:
                        w_val = 1.0
                    else:
                        w_val = -1.0
                    if w_val >= 0:
                        l_s = last_st.lineno
                        l_e = last_st.end_lineno or last_st.lineno
                        w_indent = _get_indent(out_lines, l_s)
                        new_w = round(w_val + extra, 2)
                        return out_lines[:l_s - 1] + [f"{w_indent}self.wait({new_w})"] + out_lines[l_e:]
            end_idx = c_fn.end_lineno or c_fn.lineno
            return out_lines[:end_idx] + _indent_block(f"self.wait({extra})", indent) + out_lines[end_idx:]

        def _hoist_earlier_if_needed(out_lines: list[str], var_name: str, target_t: float) -> list[str]:
            """If `var_name`'s declaration/entry sits after blocking plays/waits whose cumulative time > target_t,
            hoist the declaration + its immediate setup + its entry statement earlier so `at=target_t` actually fires at `target_t`."""
            _, c_fn = _blocking_dur_of(out_lines)
            if c_fn is None or not c_fn.body:
                return out_lines
            # Find declaration index and immediate block [decl_i .. block_end_i]
            decl_i = None
            for idx, b in enumerate(c_fn.body):
                if isinstance(b, ast.Assign) and len(b.targets) == 1 and isinstance(b.targets[0], ast.Name) and b.targets[0].id == var_name:
                    decl_i = idx
                    break
            if decl_i is None or decl_i == 0:
                return out_lines
            # Compute cumulative blocking time before each statement
            cum_t: list[float] = []
            t_acc = 0.0
            for b in c_fn.body:
                cum_t.append(t_acc)
                if isinstance(b, ast.Expr) and isinstance(b.value, ast.Call):
                    fn = _call_name(b.value)
                    if fn == "self.play":
                        rt = 1.0
                        for kw in b.value.keywords:
                            if kw.arg == "run_time" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)):
                                rt = max(0.05, float(kw.value.value))
                        t_acc += rt
                    elif fn == "self.wait":
                        wt = 1.0
                        if b.value.args and isinstance(b.value.args[0], ast.Constant) and isinstance(b.value.args[0].value, (int, float)):
                            wt = max(0.05, float(b.value.args[0].value))
                        t_acc += wt
            if cum_t[decl_i] <= target_t + 0.01:
                return out_lines
            # Collect contiguous block starting at decl_i: decl + var.* setup + var's entry schedule/add/play_background
            end_i = decl_i
            for idx in range(decl_i + 1, len(c_fn.body)):
                b = c_fn.body[idx]
                b_src = _get_source_slice(out_lines, b.lineno, b.end_lineno or b.lineno)
                is_setup = (
                    isinstance(b, ast.Expr)
                    and isinstance(b.value, ast.Call)
                    and isinstance(b.value.func, ast.Attribute)
                    and isinstance(b.value.func.value, ast.Name)
                    and b.value.func.value.id == var_name
                )
                is_entry = (
                    isinstance(b, ast.Expr)
                    and isinstance(b.value, ast.Call)
                    and _call_name(b.value) in ("self.schedule", "self.add", "self.play_background")
                    and bool(re.search(rf"\b{re.escape(var_name)}\b", b_src))
                )
                if is_setup or is_entry:
                    end_i = idx
                    if is_entry:
                        break
                else:
                    break
            # Find local variables referenced by the block (other than var_name & self)
            block_nodes = c_fn.body[decl_i:end_i + 1]
            referenced: set[str] = set()
            for bn in block_nodes:
                for sub in ast.walk(bn):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                        if sub.id not in (var_name, "self"):
                            referenced.add(sub.id)
            # Earliest index after any local assignment of a referenced variable
            min_idx = 0
            for idx in range(decl_i):
                b = c_fn.body[idx]
                if isinstance(b, ast.Assign):
                    for tgt in b.targets:
                        if isinstance(tgt, ast.Name) and tgt.id in referenced:
                            min_idx = max(min_idx, idx + 1)
            # Target insertion index: first statement >= min_idx where cum_t[idx] <= target_t + 0.01
            # and the next statement's cum_t exceeds target_t (or just min_idx if all before decl_i exceed)
            dest_i = min_idx
            while dest_i < decl_i and cum_t[dest_i] <= target_t + 0.01:
                if dest_i + 1 < decl_i and cum_t[dest_i + 1] <= target_t + 0.01:
                    dest_i += 1
                else:
                    break
            if dest_i >= decl_i or cum_t[dest_i] > target_t + 0.01:
                return out_lines
            # Splice lines [b_start .. b_end] before c_fn.body[dest_i].lineno
            b_start = c_fn.body[decl_i].lineno
            b_end = c_fn.body[end_i].end_lineno or c_fn.body[end_i].lineno
            dest_line = c_fn.body[dest_i].lineno
            moved_chunk = out_lines[b_start - 1:b_end]
            without_chunk = out_lines[:b_start - 1] + out_lines[b_end:]
            return without_chunk[:dest_line - 1] + moved_chunk + without_chunk[dest_line - 1:]

        def _extract_run_time(call_node: ast.Call) -> float:
            for kw in call_node.keywords:
                if kw.arg == "run_time" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)):
                    return max(0.05, float(kw.value.value))
            return 1.0

        def _set_kw_at(call_node: ast.Call, t_val: float) -> None:
            for kw in call_node.keywords:
                if kw.arg == "at":
                    kw.value = ast.Constant(value=t_val)
                    return
            call_node.keywords.append(ast.keyword(arg="at", value=ast.Constant(value=t_val)))

        def _retime_call_stmt(c_node: ast.Call, c_lineno: int, c_end: int, c_prefix: str) -> tuple[list[str], float] | None:
            c_indent = _get_indent(lines, c_lineno)
            c_full = _call_name(c_node)
            if c_full == "self.play_background":
                _set_kw_at(c_node, new_t)
                stmt_out = c_indent + c_prefix + ast.unparse(c_node)
                return lines[:c_lineno - 1] + [stmt_out] + lines[c_end:], new_t + _extract_run_time(c_node)
            if c_full == "self.schedule":
                if c_node.args:
                    c_node.args[0] = ast.Constant(value=new_t)
                else:
                    c_node.args.insert(0, ast.Constant(value=new_t))
                stmt_out = c_indent + c_prefix + ast.unparse(c_node)
                return lines[:c_lineno - 1] + [stmt_out] + lines[c_end:], new_t + 0.1
            if c_full in ("self.add", "self.remove"):
                if new_t <= 0.01:
                    c_node.keywords = [kw for kw in c_node.keywords if kw.arg != "at"]
                else:
                    _set_kw_at(c_node, new_t)
                stmt_out = c_indent + c_prefix + ast.unparse(c_node)
                return lines[:c_lineno - 1] + [stmt_out] + lines[c_end:], (new_t + 0.1 if new_t > 0.01 else 0.0)
            if c_full == "self.play" and isinstance(c_node.func, ast.Attribute):
                c_node.func.attr = "play_background"
                _set_kw_at(c_node, new_t)
                stmt_out = c_indent + c_prefix + ast.unparse(c_node)
                return lines[:c_lineno - 1] + [stmt_out] + lines[c_end:], new_t + _extract_run_time(c_node)
            return None

        if isinstance(st_node, ast.Expr) and isinstance(st_node.value, ast.Call):
            res = _retime_call_stmt(st_node.value, lineno, end_lineno, "")
            if res is None:
                return {"ok": False, "error": "This clip cannot be dragged horizontally."}
            new_lines = _ensure_wait_covers(res[0], res[1])
        elif isinstance(st_node, ast.Assign) and len(st_node.targets) == 1:
            call_val = st_node.value if isinstance(st_node.value, ast.Call) else None
            full_val = _call_name(call_val) if call_val is not None else ""
            if call_val is not None and full_val in ("self.play_background", "self.schedule"):
                assign_prefix = " = ".join(ast.unparse(t) for t in st_node.targets) + " = "
                res = _retime_call_stmt(call_val, lineno, end_lineno, assign_prefix)
                if res is None:
                    return {"ok": False, "error": "Could not retime clip."}
                new_lines = _ensure_wait_covers(res[0], res[1])
            elif isinstance(st_node.targets[0], ast.Name) and construct_fn is not None:
                # Declaration `mob = ...`: retime when `mob` enters the scene!
                var = st_node.targets[0].id
                matched = False
                req_end = new_t + 0.1
                new_lines = list(lines)
                for b_st in construct_fn.body:
                    if b_st.lineno <= lineno:
                        continue
                    b_s = b_st.lineno
                    b_e = b_st.end_lineno or b_s
                    b_indent = _get_indent(lines, b_s)
                    b_call: ast.Call | None = None
                    b_prefix = ""
                    if isinstance(b_st, ast.Expr) and isinstance(b_st.value, ast.Call):
                        b_call = b_st.value
                    elif isinstance(b_st, ast.Assign) and isinstance(b_st.value, ast.Call):
                        b_call = b_st.value
                        b_prefix = " = ".join(ast.unparse(t) for t in b_st.targets) + " = "
                    if b_call is None:
                        continue
                    b_full = _call_name(b_call)
                    if b_full == "self.schedule":
                        fn_src = ast.unparse(b_call.args[1]) if len(b_call.args) > 1 else ""
                        if "self.add(" in fn_src and re.search(rf"\b{re.escape(var)}\b", fn_src):
                            if b_call.args:
                                b_call.args[0] = ast.Constant(value=new_t)
                            else:
                                b_call.args.insert(0, ast.Constant(value=new_t))
                            new_lines = lines[:b_s - 1] + [b_indent + b_prefix + ast.unparse(b_call)] + lines[b_e:]
                            matched = True
                            break
                    elif b_full == "self.add":
                        arg_names = [ast.unparse(a) for a in b_call.args]
                        if var in arg_names:
                            if len(b_call.args) == 1:
                                if new_t <= 0.01:
                                    b_call.keywords = [kw for kw in b_call.keywords if kw.arg != "at"]
                                else:
                                    _set_kw_at(b_call, new_t)
                                new_lines = lines[:b_s - 1] + [b_indent + ast.unparse(b_call)] + lines[b_e:]
                            else:
                                rem_args = [a for a in b_call.args if ast.unparse(a) != var]
                                b_call.args = rem_args
                                repl = [b_indent + ast.unparse(b_call)]
                                if new_t <= 0.01:
                                    repl.append(f"{b_indent}self.add({var})")
                                else:
                                    repl.append(f"{b_indent}self.add({var}, at={new_t})")
                                new_lines = lines[:b_s - 1] + repl + lines[b_e:]
                            matched = True
                            break
                    elif b_full in ("self.play_background", "self.play"):
                        targets_in_play = [_parse_play_item(a).get("target") for a in b_call.args]
                        b_call_src = ast.unparse(b_call)
                        if var in targets_in_play or re.search(rf"\b{re.escape(var)}\b", b_call_src):
                            if b_full == "self.play" and isinstance(b_call.func, ast.Attribute):
                                b_call.func.attr = "play_background"
                            _set_kw_at(b_call, new_t)
                            req_end = new_t + _extract_run_time(b_call)
                            new_lines = lines[:b_s - 1] + [b_indent + b_prefix + ast.unparse(b_call)] + lines[b_e:]
                            matched = True
                            break
                if not matched:
                    # Not added yet — schedule its appearance right after its setup calls
                    ins_after = end_lineno
                    for b_st in construct_fn.body:
                        if b_st.lineno <= end_lineno:
                            continue
                        if (
                            isinstance(b_st, ast.Expr)
                            and isinstance(b_st.value, ast.Call)
                            and isinstance(b_st.value.func, ast.Attribute)
                            and isinstance(b_st.value.func.value, ast.Name)
                            and b_st.value.func.value.id == var
                        ):
                            ins_after = b_st.end_lineno or b_st.lineno
                        else:
                            break
                    entry_line = f"{li}self.add({var})" if new_t <= 0.01 else f"{li}self.add({var}, at={new_t})"
                    new_lines = lines[:ins_after] + [entry_line] + lines[ins_after:]
                new_lines = _hoist_earlier_if_needed(new_lines, var, new_t)
                new_lines = _ensure_wait_covers(new_lines, req_end)
            else:
                return {"ok": False, "error": "Clip is not a movable declaration or call."}
        else:
            return {"ok": False, "error": "Clip cannot be dragged horizontally."}

    elif kind == "set_graph_axis":
        lineno = int(op["lineno"])
        end_lineno = int(op["end_lineno"])
        var = op["var"]
        cls_name = str(op.get("class_name") or "FunctionGraph")
        parent_axis = str(op.get("parent_axis") or "").strip()
        parent_axis_cls = str(op.get("parent_axis_class") or "").strip()
        fn_expr = str(op.get("graph_expr") or "").strip()
        kw_args = dict(op.get("kwargs") or {})
        line_indent = _get_indent(lines, lineno)
        if cls_name == "FunctionGraph":
            if parent_axis:
                if parent_axis_cls == "ThreeDAxes":
                    expr = fn_expr or "lambda u, v: np.sin(u) * np.cos(v)"
                    fn_arg = expr if expr.startswith("lambda") else f"lambda u, v: {expr}"
                else:
                    expr = fn_expr or "lambda x: np.sin(x)"
                    fn_arg = expr if expr.startswith("lambda") else f"lambda x: {expr}"
                ctor = _format_call(f"{parent_axis}.get_graph", [fn_arg], kw_args)
            else:
                expr = fn_expr or "lambda x: np.sin(x)"
                fn_arg = expr if expr.startswith("lambda") else f"lambda x: {expr}"
                ctor = _format_call("FunctionGraph", [fn_arg], kw_args)
        elif cls_name == "ParametricCurve":
            expr = fn_expr or "lambda t: [np.cos(t), np.sin(t), 0]"
            fn_arg = expr if expr.startswith("lambda") else f"lambda t: {expr}"
            if parent_axis:
                ctor = _format_call(f"{parent_axis}.get_parametric_curve", [fn_arg], kw_args)
            else:
                ctor = _format_call("ParametricCurve", [fn_arg], kw_args)
        else:
            expr = fn_expr or "lambda x, y: x**2 + y**2 - 4"
            fn_arg = expr if expr.startswith("lambda") else f"lambda x, y: {expr}"
            ctor = _format_call("ImplicitFunction", [fn_arg], kw_args)
            if parent_axis:
                ctor = f"{ctor}.move_to({parent_axis}.c2p(0, 0))"
        new_stmt = f"{line_indent}{var} = {ctor}"
        # If switching to a `parent_axis` that is defined AFTER `lineno`, relocate `var` after `parent_axis`
        axis_def_end: int | None = None
        if parent_axis and construct_fn is not None:
            for idx_b, st in enumerate(construct_fn.body):
                if isinstance(st, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == parent_axis for t in st.targets
                ):
                    axis_def_end = st.end_lineno or st.lineno
                    for nxt in construct_fn.body[idx_b + 1:]:
                        if (
                            isinstance(nxt, ast.Expr)
                            and isinstance(nxt.value, ast.Call)
                            and isinstance(nxt.value.func, ast.Attribute)
                            and isinstance(nxt.value.func.value, ast.Name)
                            and nxt.value.func.value.id == parent_axis
                        ):
                            axis_def_end = nxt.end_lineno or nxt.lineno
                        else:
                            break
                    break
        if axis_def_end is not None and lineno < axis_def_end:
            # Remove old declaration and insert after `parent_axis` (+ split/relocate any early `self.add(var)`)
            removed_span = end_lineno - lineno + 1
            without_old = lines[:lineno - 1] + lines[end_lineno:]
            ins_pos = axis_def_end - removed_span
            new_lines = without_old[:ins_pos] + [new_stmt] + without_old[ins_pos:]
            # If an earlier `self.add(...)` before `ins_pos` references `var`, move `self.add(var)` right after `new_stmt`
            try:
                t_tmp = ast.parse("\n".join(new_lines))
                _, c_tmp = _find_construct_node(t_tmp, scene_name)
                if c_tmp is not None:
                    new_decl_line = ins_pos + 1
                    for b_st in c_tmp.body:
                        if b_st.lineno >= new_decl_line:
                            break
                        if isinstance(b_st, ast.Expr) and isinstance(b_st.value, ast.Call) and _call_name(b_st.value) == "self.add":
                            arg_names = [ast.unparse(a) for a in b_st.value.args]
                            if var in arg_names:
                                b_s, b_e = b_st.lineno, (b_st.end_lineno or b_st.lineno)
                                b_ind = _get_indent(new_lines, b_s)
                                at_kw = [kw for kw in b_st.value.keywords if kw.arg == "at"]
                                at_suffix = f", at={ast.unparse(at_kw[0].value)}" if at_kw else ""
                                if len(b_st.value.args) == 1:
                                    new_lines = new_lines[:b_s - 1] + new_lines[b_e:]
                                    adj = b_e - b_s + 1
                                    new_lines = new_lines[:new_decl_line - adj] + [f"{b_ind}self.add({var}{at_suffix})"] + new_lines[new_decl_line - adj:]
                                else:
                                    b_st.value.args = [a for a in b_st.value.args if ast.unparse(a) != var]
                                    new_lines = new_lines[:b_s - 1] + [b_ind + ast.unparse(b_st.value)] + new_lines[b_e:]
                                    new_lines = new_lines[:new_decl_line] + [f"{b_ind}self.add({var}{at_suffix})"] + new_lines[new_decl_line:]
                                break
            except SyntaxError:
                pass
        else:
            new_lines = lines[:lineno - 1] + [new_stmt] + lines[end_lineno:]

    elif kind == "update_object_args":
        lineno = int(op["lineno"])
        end_lineno = int(op["end_lineno"])
        var = op["var"]
        cls_name = op["class_name"]
        pos_args = list(op.get("args") or [])
        kw_args = dict(op.get("kwargs") or {})
        line_indent = _get_indent(lines, lineno)
        new_stmt = f"{line_indent}{var} = {_format_call(cls_name, pos_args, kw_args)}"
        new_lines = lines[:lineno - 1] + [new_stmt] + lines[end_lineno:]

    elif kind == "set_visibility":
        target = op["target"]
        hidden = bool(op["hidden"])
        lineno = op.get("lineno")
        end_lineno = op.get("end_lineno")
        if lineno and end_lineno and op.get("in_place"):
            line_indent = _get_indent(lines, int(lineno))
            new_lines = lines[:int(lineno) - 1] + [f"{line_indent}{target}.hidden = {hidden}"] + lines[int(end_lineno):]
        elif continuous and t_req is not None and in_middle_of_blocking:
            new_lines = commit_insert([f"self.schedule({t_req}, lambda: setattr({target}, 'hidden', {hidden}))"])
        else:
            new_lines = commit_insert([f"{target}.hidden = {hidden}"])

    elif kind == "add_to_scene":
        target = op["target"]
        if continuous and t_req is not None and t_req > 0.01:
            new_lines = commit_insert([f"self.add({target}, at={t_req})"], ensure_end_time=t_req + 0.1)
        else:
            new_lines = commit_insert([f"self.add({target})"])

    elif kind == "remove_from_scene":
        target = op["target"]
        if continuous and t_req is not None and t_req > 0.01:
            new_lines = commit_insert([f"self.remove({target}, at={t_req})"], ensure_end_time=t_req + 0.1)
        else:
            new_lines = commit_insert([f"self.remove({target})"])

    elif kind == "destroy_object":
        target = op["target"]
        # Remove creation line + all associated VFX, animations, play_background/schedule tasks, updaters, bindings
        remove_refs = bool(op.get("remove_references", True))

        def _refs_any(node: ast.AST, names: set[str]) -> bool:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in names:
                    return True
            return False

        dead_vars: set[str] = {target}
        if remove_refs:
            # Propagate to task variables (e.g. `spin = self.play_background(Rotate(gear, ...))`)
            changed = True
            while changed:
                changed = False
                for st in construct_fn.body:
                    if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                        lhs = st.targets[0].id
                        if lhs not in dead_vars and isinstance(st.value, ast.Call):
                            fn = _call_name(st.value)
                            if fn in ("self.play_background", "self.schedule") and _refs_any(st.value, dead_vars):
                                dead_vars.add(lhs)
                                changed = True

        ranges_to_delete: list[tuple[int, int]] = []
        line_replacements: dict[tuple[int, int], str] = {}
        for st in construct_fn.body:
            lo, hi = st.lineno, st.end_lineno or st.lineno
            if isinstance(st, ast.Assign) and len(st.targets) == 1:
                t0 = st.targets[0]
                if isinstance(t0, ast.Name) and t0.id in dead_vars:
                    ranges_to_delete.append((lo, hi))
                    continue
                if remove_refs and isinstance(t0, ast.Attribute) and isinstance(t0.value, ast.Name) and t0.value.id in dead_vars:
                    ranges_to_delete.append((lo, hi))
                    continue
            if not remove_refs:
                continue
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                c = st.value
                fn = _call_name(c)
                if fn in ("self.play", "self.play_async", "self.play_background", "self.add", "self.remove"):
                    kept_args = [a for a in c.args if not _refs_any(a, dead_vars)]
                    if len(kept_args) < len(c.args):
                        if not kept_args:
                            ranges_to_delete.append((lo, hi))
                        else:
                            c.args = kept_args
                            li = _get_indent(lines, lo)
                            line_replacements[(lo, hi)] = li + ast.unparse(c)
                    continue
                if _refs_any(c, dead_vars):
                    ranges_to_delete.append((lo, hi))
                    continue

        if not ranges_to_delete and not line_replacements:
            return {"ok": False, "error": f"Object '{target}' not found in construct()."}

        # Apply replacements and deletions from bottom to top so indices stay aligned
        edits_list: list[tuple[int, int, list[str]]] = []
        for lo, hi in ranges_to_delete:
            edits_list.append((lo, hi, []))
        for (lo, hi), repl in line_replacements.items():
            edits_list.append((lo, hi, [repl]))
        edits_list.sort(key=lambda item: item[0], reverse=True)

        remaining = list(lines)
        for lo, hi, repl_lines in edits_list:
            remaining = remaining[:lo - 1] + repl_lines + remaining[hi:]

        # Ensure construct() doesn't become syntactically empty
        if len(ranges_to_delete) >= len(construct_fn.body) and not line_replacements:
            remaining.insert(construct_fn.lineno, indent + "pass")
        new_lines = remaining

    elif kind == "object_method":
        target = op["target"]
        method = op["method"]
        pos_args = list(op.get("args") or [])
        kw_args = dict(op.get("kwargs") or {})
        new_lines = commit_insert([f"{target}.{_format_call(method, pos_args, kw_args)}"])

    elif kind == "add_animation":
        anim_name = op["animation"]
        target = op.get("target", "")
        # Guard against applying restricted animations (built-in OR custom) to incompatible targets
        anim_requires = op.get("requires_type")
        if anim_requires is None and anim_name in _VMOBJECT_ONLY_ANIMS:
            anim_requires = "VMobject"
        if anim_requires is None and target:
            # Also check if anim_name is a custom class defined right in this file
            local_custom = discover_custom_classes({"main.py": source}, active_path="main.py")
            local_anim = next((a for a in local_custom.get("animations", []) if a["name"] == anim_name), None)
            if local_anim:
                anim_requires = local_anim.get("requires_type")

        if anim_requires and target:
            parsed_check = parsed_now or parse_scene_visual_model(source, scene_name)
            t_obj = next((o for o in (parsed_check.get("objects") or []) if o["var"] == target), None)
            if t_obj:
                t_cls = t_obj["class_name"]
                t_is_vmob = op.get("target_is_vmobject")
                if t_is_vmob is None:
                    if t_cls in _NON_VMOBJECT_NAMES or t_cls in _LIGHT_NAMES:
                        t_is_vmob = False
                    elif t_cls in _MOBJECT_NAMES:
                        t_is_vmob = True
                    else:
                        local_custom = discover_custom_classes({"main.py": source}, active_path="main.py")
                        local_mob = next((m for m in local_custom.get("mobjects", []) if m["name"] == t_cls), None)
                        if local_mob is not None:
                            t_is_vmob = local_mob.get("is_vmobject")

                if anim_requires == "VMobject" and t_is_vmob is False:
                    return {
                        "ok": False,
                        "error": f"{anim_name} requires a VMobject and cannot animate {target} ({t_cls}). Use FadeIn or Transform instead.",
                    }
                if anim_requires not in ("Mobject", "VMobject"):
                    # Specific type requirement (e.g. Mesh3D, Surface, Text, Tex)
                    t_bases = set(op.get("target_bases") or []) | {t_cls}
                    if anim_requires not in t_bases and t_cls in (set(_MOBJECT_NAMES) | _NON_VMOBJECT_NAMES | _LIGHT_NAMES):
                        return {
                            "ok": False,
                            "error": f"{anim_name} requires {anim_requires} and cannot animate {target} ({t_cls}).",
                        }
        extra_args = list(op.get("args") or [])
        anim_kwargs = dict(op.get("anim_kwargs") or {})
        play_kwargs = dict(op.get("play_kwargs") or {})
        if anim_name.startswith("animate."):
            method = anim_name.split(".", 1)[1]
            anim_expr = f"{target}.animate.{_format_call(method, extra_args, anim_kwargs)}"
        elif anim_name == "animate_to":
            anim_expr = f"{target}.{_format_call('animate_to', extra_args, anim_kwargs)}"
        else:
            all_pos = ([target] if target else []) + extra_args
            anim_expr = _format_call(anim_name, all_pos, anim_kwargs)
        use_bg = bool(op.get("background") or (continuous and t_req is not None))
        if use_bg:
            if t_req is not None and t_req > 0.01:
                play_kwargs["at"] = str(t_req)
            play_call = _format_call("self.play_background", [anim_expr], play_kwargs)
            try:
                rt_num = float(play_kwargs.get("run_time", 1.0))
            except (TypeError, ValueError):
                rt_num = 1.0
            ensure_t = (t_req or 0.0) + rt_num
            new_lines = commit_insert([play_call], ensure_end_time=ensure_t)
        else:
            play_call = _format_call("self.play", [anim_expr], play_kwargs)
            new_lines = commit_insert([play_call])

    elif kind == "add_wait":
        dur = str(op.get("duration", "1.0"))
        kw = {}
        if op.get("name"):
            kw["name"] = json.dumps(str(op["name"]))
        new_lines = commit_insert([_format_call("self.wait", [dur], kw)])

    elif kind == "add_transform":
        anim_name = op.get("animation") or "Transform"
        src_mob = op["source"]
        dst_mob = op["target_mob"]
        t_kw: dict[str, str] = {}
        path_arc = op.get("path_arc")
        if path_arc is not None and str(path_arc).strip() not in ("", "0", "0.0"):
            t_kw["path_arc"] = str(path_arc).strip()
        path_func = op.get("path_func")
        if path_func and str(path_func).strip() not in ("", "straight_path"):
            t_kw["path_func"] = str(path_func).strip()
        key_map = op.get("key_map")
        if isinstance(key_map, dict) and key_map:
            km_pairs = ", ".join(f"{json.dumps(str(k))}: {json.dumps(str(v))}" for k, v in key_map.items())
            t_kw["key_map"] = "{" + km_pairs + "}"
        play_kw: dict[str, str] = {}
        if op.get("run_time"):
            play_kw["run_time"] = str(op["run_time"])
        if op.get("rate_func") and str(op["rate_func"]) != "smooth":
            play_kw["rate_func"] = str(op["rate_func"])
        anim_expr = _format_call(anim_name, [src_mob, dst_mob], t_kw)
        use_bg = bool(op.get("background") or (continuous and t_req is not None))
        if use_bg:
            if t_req is not None and t_req > 0.01:
                play_kw["at"] = str(t_req)
            try:
                rt_num = float(play_kw.get("run_time", 1.0))
            except (TypeError, ValueError):
                rt_num = 1.0
            new_lines = commit_insert([_format_call("self.play_background", [anim_expr], play_kw)], ensure_end_time=(t_req or 0.0) + rt_num)
        else:
            new_lines = commit_insert([_format_call("self.play", [anim_expr], play_kw)])

    elif kind == "add_typst_morph":
        src_var = op["source_var"]
        dst_var = op["target_var"]
        mode = op.get("mode", "manual")  # "manual" | "matching_strings" | "matching_shapes"
        from_copy = bool(op.get("from_copy"))
        global_arc = str(op.get("path_arc") or "").strip()
        global_pfunc = str(op.get("path_func") or "").strip()
        play_kw = {}
        if op.get("run_time"):
            play_kw["run_time"] = str(op["run_time"])
        if op.get("rate_func") and str(op["rate_func"]) != "smooth":
            play_kw["rate_func"] = str(op["rate_func"])
        anim_exprs: list[str] = []
        src_arg = f"{src_var}.copy()" if from_copy else src_var
        if mode == "matching_strings":
            t_kw = {}
            km = op.get("key_map") or {}
            if km:
                t_kw["key_map"] = "{" + ", ".join(f"{json.dumps(str(k))}: {json.dumps(str(v))}" for k, v in km.items()) + "}"
            if global_arc and global_arc not in ("0", "0.0"):
                t_kw["path_arc"] = global_arc
            if global_pfunc and global_pfunc != "straight_path":
                t_kw["path_func"] = global_pfunc
            anim_exprs.append(_format_call("TransformMatchingStrings", [src_arg, dst_var], t_kw))
        elif mode == "matching_shapes":
            t_kw = {}
            if global_arc and global_arc not in ("0", "0.0"):
                t_kw["path_arc"] = global_arc
            if global_pfunc and global_pfunc != "straight_path":
                t_kw["path_func"] = global_pfunc
            anim_exprs.append(_format_call("TransformMatchingShapes", [src_arg, dst_var], t_kw))
        else:
            pairs = op.get("pairs") or []
            used_src: set[int] = set()
            used_dst: set[int] = set()
            for p in pairs:
                si = int(p["src_idx"])
                di = int(p["dst_idx"])
                used_src.add(si)
                used_dst.add(di)
                tr_name = "TransformFromCopy" if from_copy else (p.get("transform") or "ReplacementTransform")
                p_kw = {}
                pa = p.get("path_arc")
                pa_s = str(pa).strip() if pa is not None else global_arc
                if pa_s and pa_s not in ("0", "0.0"):
                    p_kw["path_arc"] = pa_s
                pf = p.get("path_func")
                pf_s = str(pf).strip() if pf is not None else global_pfunc
                if pf_s and pf_s != "straight_path":
                    p_kw["path_func"] = pf_s
                anim_exprs.append(_format_call(tr_name, [f"{src_var}[{si}]", f"{dst_var}[{di}]"], p_kw))
            if op.get("fade_unmatched"):
                src_count = int(op.get("src_count") or 0)
                dst_count = int(op.get("dst_count") or 0)
                if not from_copy:
                    for i in range(src_count):
                        if i not in used_src:
                            anim_exprs.append(f"FadeOut({src_var}[{i}])")
                for j in range(dst_count):
                    if j not in used_dst:
                        anim_exprs.append(f"FadeIn({dst_var}[{j}])")
        if not anim_exprs:
            return {"ok": False, "error": "Add at least one part mapping pair or choose Matching mode."}
        use_bg = bool(op.get("background") or (continuous and t_req is not None))
        if use_bg:
            if t_req is not None and t_req > 0.01:
                play_kw["at"] = str(t_req)
            try:
                rt_num = float(play_kw.get("run_time", 1.0))
            except (TypeError, ValueError):
                rt_num = 1.0
            new_lines = commit_insert([_format_call("self.play_background", anim_exprs, play_kw)], ensure_end_time=(t_req or 0.0) + rt_num)
        else:
            new_lines = commit_insert([_format_call("self.play", anim_exprs, play_kw)])

    elif kind == "configure_axis_numbers":
        target = op["target"]
        cls_name = str(op.get("class_name") or "Axes")
        x_vals = str(op.get("x_values") or "").strip()
        y_vals = str(op.get("y_values") or "").strip()
        excl = str(op.get("excluding") or "").strip()
        fsize = str(op.get("font_size") or "").strip()
        dec = str(op.get("num_decimal_places") or "").strip()
        kw: dict[str, str] = {}
        if cls_name == "NumberLine":
            method = "add_numbers"
            if x_vals:
                kw["x_values"] = x_vals
            if excl:
                kw["excluding"] = excl
            if fsize and fsize != "24":
                kw["font_size"] = fsize
            if dec and dec != "0":
                kw["num_decimal_places"] = dec
        elif cls_name == "ComplexPlane":
            method = "add_coordinate_labels"
            if x_vals:
                kw["numbers"] = x_vals
            if fsize and fsize != "36":
                kw["font_size"] = fsize
        else:
            method = "add_coordinate_labels"
            if x_vals:
                kw["x_values"] = x_vals
            if y_vals:
                kw["y_values"] = y_vals
            if excl and excl != "[0]":
                kw["excluding"] = excl
            if fsize and fsize != "24":
                kw["font_size"] = fsize
            if dec and dec != "0":
                kw["num_decimal_places"] = dec
        call_line = _format_call(f"{target}.{method}", [], kw)
        # Replace an existing call to `target.add_numbers(...)` / `target.add_coordinate_labels(...)` in place if present
        replaced_idx = None
        if construct_fn is not None:
            for st in construct_fn.body:
                if (
                    isinstance(st, ast.Expr)
                    and isinstance(st.value, ast.Call)
                    and _call_name(st.value) == f"{target}.{method}"
                ):
                    replaced_idx = (st.lineno, st.end_lineno or st.lineno)
        if replaced_idx is not None:
            li = _get_indent(lines, replaced_idx[0])
            new_lines = lines[:replaced_idx[0] - 1] + [f"{li}{call_line}"] + lines[replaced_idx[1]:]
        else:
            new_lines = commit_insert([call_line])

    elif kind == "add_axis_custom_numbers":
        target = op["target"]
        axis_kind = str(op.get("axis_kind") or "x_axis")  # "number_line" | "x_axis" | "y_axis" | "point"
        label_cls = str(op.get("label_cls") or "Text")
        if label_cls not in ("Text", "Typst", "Tex"):
            label_cls = "Text"
        fsize = str(op.get("font_size") or "28").strip() or "28"
        direction = str(op.get("direction") or ("LEFT" if axis_kind == "y_axis" else "DOWN")).strip()
        if direction not in ("DOWN", "UP", "LEFT", "RIGHT", "UR", "UL", "DR", "DL"):
            direction = "DOWN"
        entries = op.get("entries") or []
        valid_pairs: list[tuple[str, str]] = []
        for ent in entries:
            pos_s = str(ent.get("pos") or "").strip()
            lbl_s = str(ent.get("label") or "").strip()
            if pos_s and lbl_s:
                valid_pairs.append((pos_s, lbl_s))
        if not valid_pairs:
            return {"ok": False, "error": "Provide at least one (position, label) pair."}
        grp_var = _unique_var_name(f"{target}_labels", existing_vars)
        items_code: list[str] = []
        for pos_s, lbl_s in valid_pairs:
            if axis_kind == "number_line":
                pt_expr = f"{target}.n2p({pos_s})"
            elif axis_kind == "x_axis":
                pt_expr = f"{target}.x_axis.n2p({pos_s})"
            elif axis_kind == "y_axis":
                pt_expr = f"{target}.y_axis.n2p({pos_s})"
            else:
                pt_expr = f"{target}.c2p({pos_s})"
            lbl_lit = json.dumps(lbl_s)
            if label_cls == "Text":
                lbl_ctor = f"Text({lbl_lit}, font_size={fsize})"
            elif label_cls == "Typst":
                lbl_ctor = f"Typst({lbl_lit}, font_size={fsize})"
            else:
                lbl_ctor = f"Tex(r{lbl_lit}, font_size={fsize})"
            items_code.append(f"{lbl_ctor}.next_to({pt_expr}, {direction}, buff=0.2)")
        grp_line = f"{grp_var} = VGroup(" + ", ".join(items_code) + ")"
        if continuous and t_req is not None and t_req > 0.01:
            add_line = f"self.add({grp_var}, at={t_req})"
            new_lines = commit_insert([grp_line, add_line], ensure_end_time=t_req + 0.1)
        else:
            new_lines = commit_insert([grp_line, f"self.add({grp_var})"])

    elif kind == "add_keyframe":
        target = op["target"]
        props = dict(op.get("props") or {})
        dur = round(max(0.05, float(op.get("duration", 1.0))), 2)
        chain = f"{target}.animate"
        added_any = False
        if props.get("position") is not None:
            pos = props["position"]
            px, py = round(float(pos[0]), 2), round(float(pos[1]), 2)
            pz = round(float(pos[2]), 2) if len(pos) > 2 else 0.0
            chain += f".move_to([{px}, {py}, {pz}])"
            added_any = True
        if props.get("scale") is not None and abs(float(props["scale"]) - 1.0) > 1e-3:
            chain += f".scale({round(float(props['scale']), 3)})"
            added_any = True
        if props.get("rotate_deg") is not None and abs(float(props["rotate_deg"])) > 0.05:
            deg = round(float(props["rotate_deg"]), 1)
            ax = str(props.get("rotate_axis", "Z")).upper()
            ax_str = {"X": ", axis=RIGHT", "Y": ", axis=UP"}.get(ax, "")
            chain += f".rotate({deg} * DEGREES{ax_str})"
            added_any = True
        if props.get("color"):
            chain += f".set_color({props['color']})"
            added_any = True
        if props.get("opacity") is not None:
            chain += f".set_opacity({round(float(props['opacity']), 2)})"
            added_any = True
        if not added_any:
            return {"ok": False, "error": "Set at least one property for the keyframe."}
        play_kw = {"run_time": str(dur)}
        if op.get("rate_func") and str(op["rate_func"]) != "smooth":
            play_kw["rate_func"] = str(op["rate_func"])
        start_t = round(max(0.0, float(op.get("start_time", t_req or 0.0))), 2)
        if continuous:
            if start_t > 0.01:
                play_kw["at"] = str(start_t)
            new_lines = commit_insert([_format_call("self.play_background", [chain], play_kw)], ensure_end_time=start_t + dur)
        else:
            new_lines = commit_insert([_format_call("self.play", [chain], play_kw)])

    elif kind == "add_custom_rate_func":
        fn_name = re.sub(r"[^a-zA-Z0-9_]", "_", str(op.get("name") or "custom_ease")).strip("_") or "custom_ease"
        if fn_name[0].isdigit():
            fn_name = "rf_" + fn_name
        x1 = round(max(0.0, min(1.0, float(op.get("x1", 0.25)))), 3)
        y1 = round(max(-1.0, min(2.0, float(op.get("y1", 0.1)))), 3)
        x2 = round(max(0.0, min(1.0, float(op.get("x2", 0.25)))), 3)
        y2 = round(max(-1.0, min(2.0, float(op.get("y2", 1.0)))), 3)
        fn_lines = [
            f"def {fn_name}(t):",
            f"    x1, y1, x2, y2 = {x1}, {y1}, {x2}, {y2}",
            f"    u = t",
            f"    for _ in range(6):",
            f"        xu = 3 * (1 - u) ** 2 * u * x1 + 3 * (1 - u) * u ** 2 * x2 + u ** 3",
            f"        dx = 3 * (1 - u) ** 2 * x1 + 6 * (1 - u) * u * (x2 - x1) + 3 * u ** 2 * (1 - x2)",
            f"        u = max(0.0, min(1.0, u - (xu - t) / (dx if abs(dx) > 1e-6 else 1e-6)))",
            f"    return 3 * (1 - u) ** 2 * u * y1 + 3 * (1 - u) * u ** 2 * y2 + u ** 3",
        ]
        # Replace existing def fn_name in construct() if already present, else insert at top of construct()
        replaced_def = False
        for st in construct_fn.body:
            if isinstance(st, ast.FunctionDef) and st.name == fn_name:
                li = _get_indent(lines, st.lineno)
                new_lines = lines[:st.lineno - 1] + _indent_block("\n".join(fn_lines), li) + lines[(st.end_lineno or st.lineno):]
                replaced_def = True
                break
        if not replaced_def:
            top_idx = construct_fn.lineno
            new_lines = lines[:top_idx] + _indent_block("\n".join(fn_lines), indent) + lines[top_idx:]

    elif kind == "add_vfx":
        target = op.get("target") or "self.frame"
        preset = op["preset"]
        kw_args = dict(op.get("kwargs") or {})
        pos_args = list(op.get("args") or [])
        vfx_expr = _format_call(preset, pos_args, kw_args)
        if continuous and t_req is not None and in_middle_of_blocking:
            new_lines = commit_insert([f"self.schedule({t_req}, lambda: {target}.add_vfx({vfx_expr}))"])
        else:
            new_lines = commit_insert([f"{target}.add_vfx({vfx_expr})"])

    elif kind == "update_vfx":
        lineno = int(op["lineno"])
        end_lineno = int(op["end_lineno"])
        target = op.get("target") or "self.frame"
        preset = op["preset"]
        pos_args = list(op.get("args") or [])
        kw_args = dict(op.get("kwargs") or {})
        line_indent = _get_indent(lines, lineno)
        vfx_expr = _format_call(preset, pos_args, kw_args)
        if op.get("var"):
            stmt_str = f"{line_indent}{op['var']} = {vfx_expr}"
        else:
            stmt_str = f"{line_indent}{target}.add_vfx({vfx_expr})"
        new_lines = lines[:lineno - 1] + [stmt_str] + lines[end_lineno:]

    elif kind == "remove_vfx_at_step":
        target = op.get("target") or "self.frame"
        preset = op.get("preset")
        call_str = f"{target}.remove_vfx({json.dumps(preset)})" if preset else f"{target}.clear_vfx()"
        if continuous and t_req is not None and in_middle_of_blocking:
            new_lines = commit_insert([f"self.schedule({t_req}, lambda: {call_str})"])
        else:
            new_lines = commit_insert([call_str])

    elif kind == "destroy_vfx":
        lineno = int(op["lineno"])
        end_lineno = int(op["end_lineno"])
        new_lines = lines[:lineno - 1] + lines[end_lineno:]
        if construct_fn is not None and len(construct_fn.body) == 1:
            new_lines.insert(construct_fn.lineno, indent + "pass")

    elif kind == "set_material":
        target = op["target"]
        kw_args = dict(op.get("kwargs") or {})
        mat_expr = _format_call("PBRMaterial", [], kw_args)
        new_lines = commit_insert([f"{target}.set_material({mat_expr})"])

    elif kind == "add_modifier":
        target = op["target"]
        mod_name = op["modifier"]
        kw_args = dict(op.get("kwargs") or {})
        pos_args = list(op.get("args") or [])
        new_lines = commit_insert([f"{target}.add_modifier({_format_call(mod_name, pos_args, kw_args)})"])

    elif kind == "add_updater":
        code = op["code"].strip()
        new_lines = commit_insert([code])

    elif kind == "clear_updaters":
        target = op["target"]
        action = op.get("action", "clear")  # clear | suspend | resume
        method = {"clear": "clear_updaters", "suspend": "suspend_updating", "resume": "resume_updating"}.get(action, "clear_updaters")
        new_lines = commit_insert([f"{target}.{method}()"])

    elif kind == "add_reactive_state":
        cls_name = op.get("class_name", "State")
        var = op.get("var") or _unique_var_name("state", existing_vars)
        initial = op.get("initial", "0.0")
        new_lines = commit_insert([f"{var} = {cls_name}({initial})"])

    elif kind == "add_reactive_bind":
        target = op["target"]
        prop = op["prop"]
        expr = op["expr"]
        new_lines = commit_insert([f"bind({target}, {prop}={expr})"])

    elif kind == "camera_action":
        code = op["code"].strip()
        new_lines = commit_insert([code])

    elif kind == "add_audio":
        method = op.get("method", "self.add_sound")
        pos_args = list(op.get("args") or [])
        kw_args = dict(op.get("kwargs") or {})
        new_lines = commit_insert([_format_call(method, pos_args, kw_args)])

    elif kind == "insert_custom_code":
        code = op.get("code", "").rstrip()
        if not code:
            return {"ok": False, "error": "Empty code block."}
        new_lines = commit_insert(code.splitlines())

    elif kind == "edit_step_code":
        lineno = int(op["lineno"])
        end_lineno = int(op["end_lineno"])
        code = op.get("code", "").rstrip()
        if not code:
            return {"ok": False, "error": "Step code cannot be empty."}
        line_indent = _get_indent(lines, lineno)
        # Preserve indentation if user typed unindented code
        raw_lines = code.splitlines()
        if raw_lines and not raw_lines[0].startswith((" ", "\t")):
            replacement = _indent_block(code, line_indent)
        else:
            replacement = raw_lines
        new_lines = lines[:lineno - 1] + replacement + lines[end_lineno:]

    elif kind == "delete_step":
        lineno = int(op["lineno"])
        end_lineno = int(op["end_lineno"])
        new_lines = lines[:lineno - 1] + lines[end_lineno:]
        if construct_fn is not None and len(construct_fn.body) == 1:
            new_lines.insert(construct_fn.lineno, indent + "pass")

    elif kind == "move_step":
        step_index = int(op["step_index"])
        direction = int(op["direction"])  # -1 (up) or +1 (down)
        stmts = construct_fn.body
        target_index = step_index + direction
        if not (0 <= step_index < len(stmts) and 0 <= target_index < len(stmts)):
            return {"ok": False, "error": "Step index out of range."}
        a_idx, b_idx = sorted((step_index, target_index))
        st_a, st_b = stmts[a_idx], stmts[b_idx]
        a_lo, a_hi = st_a.lineno - 1, st_a.end_lineno or st_a.lineno
        b_lo, b_hi = st_b.lineno - 1, st_b.end_lineno or st_b.lineno
        block_a = lines[a_lo:a_hi]
        between = lines[a_hi:b_lo]
        block_b = lines[b_lo:b_hi]
        new_lines = lines[:a_lo] + block_b + between + block_a + lines[b_hi:]

    else:
        return {"ok": False, "error": f"Unknown visual operation: {kind!r}"}

    new_source = "\n".join(new_lines) + ("\n" if had_trailing_nl else "")

    # Safety gate: never return syntactically invalid Python
    try:
        ast.parse(new_source)
    except SyntaxError as exc:
        return {
            "ok": False,
            "error": f"Generated edit caused SyntaxError (line {exc.lineno}): {exc.msg}",
        }

    model = parse_scene_visual_model(new_source, scene_name)
    return {"ok": True, "source": new_source, "model": model}


def inspect_live_scene_layout(scene: Any, detailed: bool = True) -> dict[str, Any]:
    """Project live top-level scene mobjects into normalized [0..1] canvas bounds.

    Uses the exact same view + perspective projection as `project_point.wgsl`, so
    bounding boxes stay pixel-accurate even when the camera frame is rotated in 3D,
    zoomed, panned, tilted, or when mobjects are fixed in frame.

    Not `detailed`, while the scene moves, only the top-level mobjects are given, from the
    corners of their cached bounding boxes: a walk through every family's points on every
    frame takes the time the frames need, the same thread drawing them
    """
    if scene is None or not hasattr(scene, "frame"):
        return {"objects": [], "frame_width": 14.222, "frame_height": 8.0}
    import numpy as np

    frame = scene.frame
    fw = max(float(frame.get_width()), 1e-6)
    fh = max(float(frame.get_height()), 1e-6)
    frame_scale = max(float(frame.get_scale()), 1e-8)
    unit_w = max(fw / frame_scale, 1e-6)
    unit_h = max(fh / frame_scale, 1e-6)
    focal = max(float(frame.get_focal_distance()), 1e-6)
    view = np.asarray(frame.get_view_matrix(), dtype=float)
    rescale = np.array([2.0 / unit_w, 2.0 / unit_h, frame_scale / focal], dtype=float)

    ignore = set()
    for attr in ("selection", "selection_highlight", "selection_rectangle", "crosshair", "information_label", "color_palette"):
        mob = getattr(scene, attr, None)
        if mob is not None:
            ignore.add(id(mob))
    ignore.add(id(frame))

    def _project_points_to_uv(pts: np.ndarray, fixed_in_frame: bool) -> tuple[float, float, float, float] | None:
        if pts is None or len(pts) == 0:
            return None
        pts = np.asarray(pts, dtype=float)
        if pts.ndim != 2 or pts.shape[1] < 3:
            return None
        if len(pts) > 256:
            step = max(1, len(pts) // 256)
            pts = pts[::step]
        if fixed_in_frame:
            vpts = pts[:, :3]
        else:
            ones = np.ones((len(pts), 1), dtype=float)
            vpts = (np.hstack([pts[:, :3], ones]) @ view.T)[:, :3]
        scaled = vpts * rescale
        w = 1.0 - scaled[:, 2]
        valid = w > 1e-3
        if not np.any(valid):
            return None
        ndc_x = scaled[valid, 0] / w[valid]
        ndc_y = scaled[valid, 1] / w[valid]
        us = (ndc_x + 1.0) * 0.5
        vs = (1.0 - ndc_y) * 0.5
        return float(np.min(us)), float(np.min(vs)), float(np.max(us)), float(np.max(vs))

    def _collect_mob_entry(m: Any, sub_path: list[int], depth: int, budget: list[int]) -> list[dict[str, Any]]:
        out_subs: list[dict[str, Any]] = []
        subs = getattr(m, "submobjects", None) or []
        if not subs or depth > 6 or budget[0] <= 0:
            return out_subs
        for s_i, sm in enumerate(subs):
            if budget[0] <= 0:
                break
            try:
                s_pts = sm.get_all_points()
                if s_pts is None or len(s_pts) == 0:
                    s_bb = sm.get_bounding_box()
                    s_pts = np.array([
                        [x, y, z]
                        for x in (s_bb[0][0], s_bb[2][0])
                        for y in (s_bb[0][1], s_bb[2][1])
                        for z in (s_bb[0][2], s_bb[2][2])
                    ], dtype=float)
                s_fixed = bool(sm.is_fixed_in_frame()) if hasattr(sm, "is_fixed_in_frame") else False
                s_uv = _project_points_to_uv(s_pts, s_fixed)
                if s_uv is None:
                    continue
                s_center = sm.get_center()
                cur_path = sub_path + [s_i]
                budget[0] -= 1
                out_subs.append({
                    "sub_path": cur_path,
                    "depth": depth,
                    "type": type(sm).__name__,
                    "hidden": bool(getattr(sm, "hidden", False)),
                    "center": [round(float(s_center[0]), 3), round(float(s_center[1]), 3), round(float(s_center[2]), 3)],
                    "uv": [round(s_uv[0], 4), round(s_uv[1], 4), round(s_uv[2], 4), round(s_uv[3], 4)],
                })
                if depth < 6 and budget[0] > 0:
                    out_subs.extend(_collect_mob_entry(sm, cur_path, depth + 1, budget))
            except Exception:
                continue
        return out_subs

    items = []
    for idx, mob in enumerate(getattr(scene, "mobjects", [])):
        if id(mob) in ignore:
            continue
        try:
            pts = mob.get_all_points() if detailed else None
            if pts is None or len(pts) == 0:
                bb = mob.get_bounding_box()
                xs = [bb[0][0], bb[2][0]]
                ys = [bb[0][1], bb[2][1]]
                zs = [bb[0][2], bb[2][2]]
                pts = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=float)
            fixed = bool(mob.is_fixed_in_frame()) if hasattr(mob, "is_fixed_in_frame") else False
            uv = _project_points_to_uv(pts, fixed)
            if uv is None:
                continue
            center = mob.get_center()
            sub_items = _collect_mob_entry(mob, [], 1, [256]) if detailed else []
            items.append({
                "index": idx,
                "type": type(mob).__name__,
                "hidden": bool(getattr(mob, "hidden", False)),
                "center": [round(float(center[0]), 3), round(float(center[1]), 3), round(float(center[2]), 3)],
                "uv": [round(uv[0], 4), round(uv[1], 4), round(uv[2], 4), round(uv[3], 4)],
                "submobjects": sub_items,
            })
        except Exception:
            continue
    return {
        "objects": items,
        "frame_width": round(fw, 4),
        "frame_height": round(fh, 4),
        "detailed": bool(detailed),
    }


def live_scene_is_moving(scene: Any, timeline: Any = None) -> bool:
    """Whether the live scene changes from frame to frame by itself: a play or wait under
    way, the past being played back, or, now, updaters or background tasks running and the
    scene not paused"""
    if scene is None:
        return False
    if timeline is not None:
        if getattr(timeline, "playing", False) or getattr(timeline, "advancing", False):
            return True
        if getattr(timeline, "browsing", False):
            return False
    if getattr(scene, "paused", False):
        return False
    try:
        if scene.should_update_mobjects():
            return True
    except Exception:
        pass
    return any(not getattr(task, "done", False) for task in getattr(scene, "tasks", None) or [])


def _live_layout_signature(scene: Any) -> str:
    """What a detailed layout depends on, besides edits: the moment shown, the mobjects and
    the camera"""
    try:
        import numpy as np
        frame = scene.frame
        view = np.asarray(frame.get_view_matrix(), dtype=float)
        parts = (
            round(float(scene.time), 4),
            tuple(id(m) for m in scene.mobjects),
            round(float(frame.get_width()), 5),
            round(float(frame.get_height()), 5),
            tuple(np.round(view.ravel(), 5).tolist()),
        )
        return str(hash(parts))
    except Exception:
        return ""


def live_editor_tick(
    want_layout: bool = True,
    previous_signature: str = "",
    force_detailed: bool = False,
) -> str:
    """
    What the browser visual editor follows the live scene by, as JSON, called many times a
    second from the page, on the thread that draws the scene, so it is kept cheap:

    - the timeline's time, whether the past is playing, whether the scene moves by itself
      and whether it is paused, always;
    - while the scene moves, and `want_layout`, a light layout, see inspect_live_scene_layout;
    - while it is still, a detailed layout only when `force_detailed` or something it
      depends on changed since `previous_signature`, which the result gives back.
    """
    import json
    from manimlib.scene.timeline import active_timeline

    timeline = active_timeline()
    scene = timeline.scene if timeline is not None else None
    moving = live_scene_is_moving(scene, timeline)
    result: dict[str, Any] = {
        "timeline_time": round(float(timeline.time), 3) if timeline is not None else None,
        "timeline_playing": bool(getattr(timeline, "playing", False)) if timeline is not None else False,
        "timeline_browsing": bool(getattr(timeline, "browsing", False)) if timeline is not None else False,
        "live_moving": bool(moving),
        "scene_paused": bool(getattr(scene, "paused", False)) if scene is not None else False,
    }
    if scene is None:
        return json.dumps(result)
    if moving:
        if want_layout:
            result["layout"] = inspect_live_scene_layout(scene, detailed=False)
        result["signature"] = ""
    else:
        signature = _live_layout_signature(scene)
        if force_detailed or not signature or signature != previous_signature:
            result["layout"] = inspect_live_scene_layout(scene, detailed=True)
        result["signature"] = signature
    return json.dumps(result)


def toggle_live_playback() -> str:
    """
    The visual editor's play/pause button: pauses whatever moves, the past playing back or
    the live scene running on after construct (its updaters, background animations and
    scheduled calls), and plays again what was paused. A still scene is played back from
    its start, or from the moment shown in the past. 'need_run' when there is nothing to
    play, else 'playing' or 'paused'.
    """
    from manimlib.scene.timeline import active_timeline

    timeline = active_timeline()
    if timeline is None or not timeline.snapshots:
        return "need_run"
    scene = timeline.scene
    if timeline.playing:
        timeline.pause()
        return "paused"
    if not timeline.browsing:
        if scene.paused:
            scene.resume()
            return "playing"
        if live_scene_is_moving(scene, timeline):
            scene.pause()
            return "paused"
    # A paused scene played back from the past must run on once the playback reaches now
    if scene.paused:
        scene.resume()
    if timeline.time >= timeline.duration - 0.05:
        timeline.seek(0.0)
    elif not timeline.browsing:
        timeline.seek(timeline.time)
    timeline.play()
    return "playing"


def _resolve_live_mob(scene: Any, mob_ref: int | list[int]) -> Any:
    """Resolve a live mobject from either a top-level index or a `[top_idx, s0, s1, ...]` path."""
    if scene is None:
        return None
    mobs = getattr(scene, "mobjects", None)
    if not mobs:
        return None
    if isinstance(mob_ref, (list, tuple)):
        if not mob_ref:
            return None
        top = int(mob_ref[0])
        if top < 0 or top >= len(mobs):
            return None
        cur = mobs[top]
        for sub_i in mob_ref[1:]:
            subs = getattr(cur, "submobjects", None) or []
            si = int(sub_i)
            if si < 0 or si >= len(subs):
                return None
            cur = subs[si]
        return cur
    idx = int(mob_ref)
    if idx < 0 or idx >= len(mobs):
        return None
    return mobs[idx]


def preview_live_object_move(scene: Any, mob_ref: int | list[int], position: list[float]) -> bool:
    """Move a live scene mobject (or nested submobject) immediately on the WebGPU canvas."""
    mob = _resolve_live_mob(scene, mob_ref)
    if mob is None:
        return False
    import numpy as np
    px = float(position[0])
    py = float(position[1])
    pz = float(position[2]) if len(position) > 2 else float(mob.get_center()[2])
    mob.move_to(np.array([px, py, pz], dtype=float))
    if hasattr(scene, "update_frame"):
        scene.update_frame(force_draw=True)
    return True


def preview_live_object_scale(scene: Any, mob_ref: int | list[int], factor: float) -> bool:
    """Scale a live scene mobject (or nested submobject) immediately on the WebGPU canvas."""
    mob = _resolve_live_mob(scene, mob_ref)
    if mob is None:
        return False
    f = max(0.05, float(factor))
    mob.scale(f)
    if hasattr(scene, "update_frame"):
        scene.update_frame(force_draw=True)
    return True


def preview_live_object_rotate(scene: Any, mob_ref: int | list[int], delta_rad: float, axis: str = "Z") -> bool:
    """Rotate a live scene mobject (or nested submobject) immediately on the WebGPU canvas around X, Y, or Z."""
    mob = _resolve_live_mob(scene, mob_ref)
    if mob is None:
        return False
    import numpy as np
    ax = str(axis or "Z").upper()
    axis_vec = {
        "X": np.array([1.0, 0.0, 0.0], dtype=float),
        "Y": np.array([0.0, 1.0, 0.0], dtype=float),
        "Z": np.array([0.0, 0.0, 1.0], dtype=float),
    }.get(ax, np.array([0.0, 0.0, 1.0], dtype=float))
    mob.rotate(float(delta_rad), axis=axis_vec)
    if hasattr(scene, "update_frame"):
        scene.update_frame(force_draw=True)
    return True


_TEXT_MOBJECT_CLASSES = {
    "Text", "MarkupText", "Code", "Title", "BulletedList",
    "Typst", "TypstText", "Tex", "TexText",
}


async def validate_text_mobject_async(
    class_name: str,
    text_value: str,
    kwargs: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compile-check a text/markup/Typst/Tex/Code mobject before applying edits in Visual Mode.

    Returns `{"ok": True}` when Pango/Typst/Tex compiles cleanly, or
    `{"ok": False, "error": "..."}` on markup/syntax/font errors.
    """
    if class_name not in _TEXT_MOBJECT_CLASSES:
        return {"ok": False, "error": f"Unsupported text class: {class_name}"}
    try:
        import inspect
        import sys
        import manimlib

        cls = getattr(manimlib, class_name, None)
        if cls is None:
            return {"ok": False, "error": f"Class {class_name} is not available."}

        # Evaluate safe literal kwargs (font, font_size, language, etc.)
        eval_kw: dict[str, Any] = {}
        for k, v in (kwargs or {}).items():
            if k in ("text", "code", "tex_string", "content"):
                continue
            try:
                eval_kw[k] = ast.literal_eval(str(v))
            except Exception:
                # Try resolving Manim constants (e.g. WHITE, BLUE)
                if hasattr(manimlib, str(v)):
                    eval_kw[k] = getattr(manimlib, str(v))

        pos_args: list[Any]
        if class_name == "BulletedList":
            lines_list = [ln for ln in str(text_value).splitlines() if ln.strip()] or [""]
            pos_args = lines_list
        else:
            pos_args = [str(text_value)]

        # Strict XML well-formedness check for Pango MarkupText (catches unclosed/mismatched tags)
        if class_name == "MarkupText":
            import xml.etree.ElementTree as ET
            ET.fromstring(f"<markup>{text_value}</markup>")

        if sys.platform == "emscripten" and hasattr(cls, "create"):
            res = cls.create(*pos_args, **eval_kw)
            if inspect.isawaitable(res):
                await res
        else:
            cls(*pos_args, **eval_kw)
        return {"ok": True}
    except Exception as exc:
        msg = str(exc).strip() or type(exc).__name__
        # Keep the error concise and readable in the inspector
        if len(msg) > 260:
            msg = msg[:257] + "..."
        return {"ok": False, "error": msg}


# ---------------------------------------------------------------------------
# Custom User Class Discovery across all project modules
# ---------------------------------------------------------------------------

_BUILTIN_MOBJECT_BASES = (
    set(_MOBJECT_NAMES)
    | set(_LIGHT_NAMES)
    | {
        "Mobject", "VMobject", "PMobject", "Group", "VGroup", "Surface",
        "Text", "Tex", "Typst", "SVGMobject", "ImageMobject", "DotCloud",
        "Polygon", "Polyhedron", "TipableVMobject", "CoordinateSystem",
        "LayoutContainer", "Mesh3D", "Light",
    }
)
_BUILTIN_ANIMATION_BASES = (
    {item["name"] for item in ANIMATION_CATALOG}
    | {
        "Animation", "AnimationGroup", "LaggedStart", "LaggedStartMap",
        "Succession", "Transform", "ReplacementTransform", "ShowPartial",
        "Homotopy", "UpdateFromFunc", "UpdateFromAlphaFunc",
    }
)
_BUILTIN_VFX_BASES = set(_VFX_NAMES) | {"VFXPreset", "PostProcessEffect", "CustomVFX"}
_BUILTIN_TASK_BASES = {"SceneTask", "BackgroundAnimation", "ScheduledCall"}
_BUILTIN_MODIFIER_BASES = {"MeshModifier", "BevelModifier", "SubdivisionModifier", "DisplaceModifier", "TwistModifier", "BendModifier", "TaperModifier", "WaveModifier"}
_BUILTIN_MATERIAL_BASES = {"PBRMaterial", "Material"}


def _path_to_module(path: str) -> str:
    clean = str(path or "").replace("\\", "/").lstrip("/")
    if clean.endswith(".py"):
        clean = clean[:-3]
    if clean.endswith("/__init__"):
        clean = clean[:-9]
    return clean.replace("/", ".")


def _extract_init_params(cls_node: ast.ClassDef) -> tuple[list[str], dict[str, str], list[dict[str, Any]]]:
    """Extract positional args, default kwargs, and VFX-style param specs from __init__."""
    init_fn = next(
        (n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"),
        None,
    )
    if init_fn is None:
        return [], {}, []
    args = init_fn.args
    all_pos = list(args.args)
    if all_pos and all_pos[0].arg == "self":
        all_pos = all_pos[1:]
    num_pos = len(all_pos)
    num_def = len(args.defaults)
    req_count = max(0, num_pos - num_def)

    defaults_map: dict[str, str] = {}
    params_list: list[dict[str, Any]] = []

    for i, a in enumerate(all_pos):
        if i >= req_count:
            def_node = args.defaults[i - req_count]
            def_src = _unparse(def_node)
            defaults_map[a.arg] = def_src
            params_list.append({"name": a.arg, "type": "code", "default": def_src})
        else:
            params_list.append({"name": a.arg, "type": "code", "default": None})

    for kw_arg, kw_def in zip(args.kwonlyargs, args.kw_defaults):
        def_src = _unparse(kw_def) if kw_def is not None else None
        if def_src is not None:
            defaults_map[kw_arg.arg] = def_src
        params_list.append({"name": kw_arg.arg, "type": "code", "default": def_src})

    return [], defaults_map, params_list


def _extract_first_param_annotation(cls_node: ast.ClassDef) -> str | None:
    """Return the type annotation name of the first non-self __init__ parameter, if any."""
    init_fn = next(
        (n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"),
        None,
    )
    if init_fn is None:
        return None
    all_pos = [a for a in init_fn.args.args if a.arg != "self"]
    if not all_pos or all_pos[0].annotation is None:
        return None
    ann = all_pos[0].annotation
    if isinstance(ann, ast.Name):
        return ann.id
    if isinstance(ann, ast.Attribute):
        return ann.attr
    return None


def discover_custom_classes(
    sources_by_path: dict[str, str],
    active_path: str = "main.py",
) -> dict[str, list[dict[str, Any]]]:
    """Scan all project Python modules and return custom ManimGL classes for the Visual Gallery.

    Resolves inheritance transitively across modules without executing user code.
    """
    active_mod = _path_to_module(active_path)
    # First pass: collect every class definition with its base names and __init__ signature
    raw_classes: list[dict[str, Any]] = []
    for path, src in (sources_by_path or {}).items():
        if not str(path).endswith(".py") or not isinstance(src, str):
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        mod_name = _path_to_module(path)
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            bases = []
            for b in node.bases:
                if isinstance(b, ast.Name):
                    bases.append(b.id)
                elif isinstance(b, ast.Attribute):
                    bases.append(b.attr)
            pos_args, defaults, params = _extract_init_params(node)
            raw_classes.append({
                "name": node.name,
                "bases": bases,
                "first_param_type": _extract_first_param_annotation(node),
                "path": path,
                "module": mod_name,
                "import_from": None if mod_name == active_mod else mod_name,
                "positional": pos_args,
                "defaults": defaults,
                "params": params,
            })

    # Transitive classification & ancestry across all discovered classes
    kind_by_name: dict[str, str] = {}
    ancestors_by_name: dict[str, set[str]] = {c["name"]: set(c["bases"]) for c in raw_classes}
    for _ in range(len(raw_classes) + 1):
        changed = False
        for c in raw_classes:
            name = c["name"]
            for b in list(ancestors_by_name[name]):
                if b in ancestors_by_name:
                    before = len(ancestors_by_name[name])
                    ancestors_by_name[name].update(ancestors_by_name[b])
                    if len(ancestors_by_name[name]) > before:
                        changed = True
            if name in kind_by_name:
                continue
            for b in c["bases"]:
                if b in ("Scene", "InteractiveScene", "ThreeDScene", "PresentationScene"):
                    kind_by_name[name] = "scene"
                    changed = True
                    break
                if b in _BUILTIN_MOBJECT_BASES or kind_by_name.get(b) == "mobject":
                    kind_by_name[name] = "mobject"
                    changed = True
                    break
                if b in _BUILTIN_ANIMATION_BASES or kind_by_name.get(b) == "animation":
                    kind_by_name[name] = "animation"
                    changed = True
                    break
                if b in _BUILTIN_VFX_BASES or kind_by_name.get(b) == "vfx":
                    kind_by_name[name] = "vfx"
                    changed = True
                    break
                if b in _BUILTIN_TASK_BASES or kind_by_name.get(b) == "task":
                    kind_by_name[name] = "task"
                    changed = True
                    break
                if b in _BUILTIN_MODIFIER_BASES or kind_by_name.get(b) == "modifier":
                    kind_by_name[name] = "modifier"
                    changed = True
                    break
                if b in _BUILTIN_MATERIAL_BASES or kind_by_name.get(b) == "material":
                    kind_by_name[name] = "material"
                    changed = True
                    break
        if not changed:
            break

    result: dict[str, list[dict[str, Any]]] = {
        "mobjects": [],
        "animations": [],
        "vfx": [],
        "tasks": [],
        "modifiers": [],
        "materials": [],
    }
    seen: set[tuple[str, str]] = set()
    for c in raw_classes:
        k = kind_by_name.get(c["name"])
        if not k or k == "scene":
            continue
        key = (k, c["name"])
        if key in seen:
            continue
        seen.add(key)
        anc = ancestors_by_name.get(c["name"], set())
        base_entry = {
            "name": c["name"],
            "category": f"Custom ({c['module']})" if c["import_from"] else "Custom",
            "module": c["module"],
            "import_from": c["import_from"],
            "is_custom": True,
            "bases": sorted(anc),
        }
        if k == "mobject":
            is_vmob = not bool(anc & (_NON_VMOBJECT_NAMES | _LIGHT_NAMES))
            result["mobjects"].append({
                **base_entry,
                "positional": c["positional"],
                "defaults": c["defaults"],
                "is_vmobject": is_vmob,
            })
        elif k == "animation":
            req_type = c.get("first_param_type")
            if req_type is None and (anc & (_VMOBJECT_ONLY_ANIMS | {"ShowPartial"})):
                req_type = "VMobject"
            result["animations"].append({
                **base_entry,
                "defaults": c["defaults"],
                "requires_type": req_type,
            })
        elif k == "vfx":
            result["vfx"].append({
                **base_entry,
                "params": c["params"],
            })
        elif k == "task":
            result["tasks"].append({
                **base_entry,
                "defaults": c["defaults"],
            })
        elif k == "modifier":
            result["modifiers"].append({
                **base_entry,
                "defaults": c["defaults"],
            })
        elif k == "material":
            result["materials"].append({
                **base_entry,
                "defaults": c["defaults"],
            })
    return result


