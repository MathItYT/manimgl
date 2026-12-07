// Dedicated file-system projects for every documentation example.
// Every example has a unique reserved ID ("example:...") so it can be added
// as a project in the editor without duplication (prompting before overwrite).
// All Python code is 100% pure native DataCut.

const SAMPLE_PNG_B64 =
  "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAAnUlEQVR42u3UsQmAMABE0dNkGGdy/zVMLKwUFWvz0qQQgjw+Ny1r7yVbSrbUtNNd0lIv9/H97dvTG+/v3r/x5d3r/f3falpq5gx9AAAYHqAoAAAAG6AAAAAAGEEFAABgAxQAAAAAI6gAAABsgAIAAABgBBUAAIANUAAAAACMoAIAALABCgAAAIARVAAAADZAAQAAADCCCgAAwAb84exaOENB0SUspwAAAABJRU5ErkJggg==";

const SAMPLE_SVG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">
  <circle cx="100" cy="100" r="82" fill="#3b82f6" fill-opacity="0.25" stroke="#60a5fa" stroke-width="8"/>
  <polygon points="100,32 162,146 38,146" fill="#f59e0b" fill-opacity="0.85" stroke="#fde68a" stroke-width="5"/>
  <circle cx="100" cy="112" r="20" fill="#10b981"/>
</svg>
`;

const SAMPLE_OBJ = `# Z-up square pyramid with crisp outward flat face normals
v -1.0 -1.0 0.0
v  1.0 -1.0 0.0
v  1.0  1.0 0.0
v -1.0  1.0 0.0
v  0.0  0.0 1.6
vn  0.0  0.0 -1.0
vn  0.0 -0.8480 0.5299
vn  0.8480 0.0  0.5299
vn  0.0  0.8480 0.5299
vn -0.8480 0.0  0.5299
f 1//1 4//1 3//1
f 1//1 3//1 2//1
f 1//2 2//2 5//2
f 2//3 3//3 5//3
f 3//4 4//4 5//4
f 4//5 1//5 5//5
`;

export const DOCS_EXAMPLES = {
  "example:intro-hello-manim": {
    id: "example:intro-hello-manim",
    title: "Example: Hello DataCut",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class HelloDataCut(Scene):
    def construct(self):
        title = Typst("f(x) = integral_0^x e^(-t^2) dif t")
        title.scale(1.2).to_edge(UP)

        circle_mob = Circle(radius=1.5, color=BLUE)
        circle_mob.set_fill(BLUE, opacity=0.35)

        self.play(Write(title), ShowCreation(circle_mob), name="Intro")
        self.play(circle_mob.animate.scale(1.25).set_color(TEAL), name="Scale")
        self.wait(1)
`,
      },
    ],
  },

  "example:intro-qualified-imports": {
    id: "example:intro-qualified-imports",
    title: "Example: Qualified imports",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `import datacut as ml

class QualifiedImportsScene(ml.Scene):
    def construct(self):
        formula = ml.Typst("a^2 + b^2 = c^2").scale(1.4)
        subtitle = ml.Text("Using import datacut as ml", font_size=28)
        subtitle.next_to(formula, ml.DOWN, buff=0.5)

        self.play(ml.Write(formula))
        self.play(ml.FadeIn(subtitle, shift=ml.UP * 0.2))
        self.wait(1)
`,
      },
    ],
  },

  "example:multifile-modules": {
    id: "example:multifile-modules",
    title: "Example: Multi-file project",
    activeFile: "main.py",
    files: [
      { path: "utils", kind: "dir" },
      {
        path: "utils/cards.py",
        content: `from datacut import *

def make_card(title: str, formula: str, color=BLUE) -> VGroup:
    backdrop = RoundedRectangle(width=4.6, height=2.2, corner_radius=0.2)
    backdrop.set_fill(color, opacity=0.18)
    backdrop.set_stroke(color, width=2.5)

    label = Text(title, font_size=28, color=WHITE)
    label.next_to(backdrop.get_top(), DOWN, buff=0.25)

    equation = Typst(formula).scale(1.1)
    equation.next_to(label, DOWN, buff=0.35)

    return VGroup(backdrop, label, equation)
`,
      },
      {
        path: "main.py",
        content: `from datacut import *
from utils.cards import make_card

class ModularProject(Scene):
    def construct(self):
        t1 = make_card("Euler", "e^(i pi) + 1 = 0", BLUE)
        t2 = make_card("Gauss", "integral_(-oo)^oo e^(-x^2) dif x = sqrt(pi)", TEAL)

        group = VGroup(t1, t2).arrange(RIGHT, buff=0.7)
        self.play(LaggedStartMap(FadeIn, group, shift=UP * 0.3, lag_ratio=0.3))
        self.wait(1)
`,
      },
    ],
  },

  "example:scenes-multiple": {
    id: "example:scenes-multiple",
    title: "Example: Multiple scenes",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class CircleScene(Scene):
    def construct(self):
        c = Circle(radius=1.8, color=BLUE).set_fill(BLUE, 0.3)
        self.play(ShowCreation(c), name="Circle")
        self.wait(1)

class StarScene(Scene):
    def construct(self):
        angles = np.linspace(0, TAU, 11)[:-1]
        radii = [2.0 if i % 2 == 0 else 0.85 for i in range(10)]
        pts = [r * np.array([np.cos(a), np.sin(a), 0]) for a, r in zip(angles, radii)]
        star = Polygon(*pts, color=YELLOW).set_fill(YELLOW, 0.35)
        self.play(ShowCreation(star), name="Star")
        self.play(Rotate(star, PI / 2), run_time=1.5)
        self.wait(1)
`,
      },
    ],
  },

  "example:mobjects-layout-geometry": {
    id: "example:mobjects-layout-geometry",
    title: "Example: Geometry and Layout",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class GeometryAndLayout(Scene):
    def construct(self):
        shapes = VGroup(
            Circle(radius=0.6),
            Square(side_length=1.1),
            RegularPolygon(n=6, radius=0.65),
            RoundedRectangle(width=1.3, height=0.9, corner_radius=0.2),
        )
        shapes.set_color_by_gradient(BLUE, TEAL, GREEN, YELLOW)
        for f in shapes:
            f.set_fill(f.get_color(), opacity=0.35)
        shapes.arrange(RIGHT, buff=0.6)

        brace = Brace(shapes, DOWN, buff=0.35)
        brace_text = brace.get_text("VGroup laid out with arrange()")
        frame_box = SurroundingRectangle(shapes, color=WHITE, buff=0.25)

        self.play(LaggedStartMap(GrowFromCenter, shapes, lag_ratio=0.18))
        self.play(GrowFromCenter(brace), Write(brace_text), ShowCreation(frame_box))
        self.wait(1)
`,
      },
    ],
  },

  "example:mobjects-boolean-ops": {
    id: "example:mobjects-boolean-ops",
    title: "Example: Boolean Operations",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class BooleanOperations(Scene):
    def construct(self):
        a = Circle(radius=1.1, color=BLUE).shift(LEFT * 0.6)
        b = Circle(radius=1.1, color=RED).shift(RIGHT * 0.6)

        union = Union(a, b, color=GREEN, fill_opacity=0.45).scale(0.6).to_corner(UL, buff=0.9)
        inter = Intersection(a, b, color=YELLOW, fill_opacity=0.6).scale(0.6).to_corner(UR, buff=0.9)
        diff = Difference(a, b, color=PURPLE, fill_opacity=0.5).scale(0.6).to_corner(DL, buff=0.9)
        excl = Exclusion(a, b, color=ORANGE, fill_opacity=0.5).scale(0.6).to_corner(DR, buff=0.9)

        labels = VGroup(
            Text("Union", font_size=24).next_to(union, DOWN),
            Text("Intersection", font_size=24).next_to(inter, DOWN),
            Text("Difference", font_size=24).next_to(diff, UP),
            Text("Exclusion", font_size=24).next_to(excl, UP),
        )

        self.play(
            ShowCreation(VGroup(union, inter, diff, excl)),
            FadeIn(labels),
            run_time=2,
        )
        self.wait(1)
`,
      },
    ],
  },

  "example:text-typst-latex": {
    id: "example:text-typst-latex",
    title: "Example: Text, MarkupText and Typst",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class ModernTypography(Scene):
    def construct(self):
        title = Text(
            "DataCut supports Text, MarkupText and Typst",
            font_size=34,
            t2c={"Text": BLUE, "MarkupText": GREEN, "Typst": YELLOW},
        ).to_edge(UP)

        markup = MarkupText(
            "Text with <b>bold</b>, <i>italics</i> and <span color='#38bdf8'>custom color</span>",
            font_size=28,
        ).next_to(title, DOWN, buff=0.5)

        eq1 = Typst("sum_(k=1)^n k = (n(n + 1)) / 2").scale(1.25)
        eq2 = Typst("sum_(k=1)^n k^2 = (n(n + 1)(2n + 1)) / 6").scale(1.25)
        eq1.shift(DOWN * 0.4)
        eq2.shift(DOWN * 0.4)

        self.play(Write(title))
        self.play(FadeIn(markup, shift=UP * 0.2))
        self.play(Write(eq1))
        self.wait(0.8)
        self.play(TransformMatchingShapes(eq1, eq2), run_time=1.4)
        self.wait(1)
`,
      },
    ],
  },

  "example:matrices-and-numbers": {
    id: "example:matrices-and-numbers",
    title: "Example: Matrices and Numbers",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class MatricesAndNumbers(Scene):
    def construct(self):
        mat = IntegerMatrix([[1, 2, 0], [0, 3, -1], [4, 1, 2]])
        mat.to_edge(LEFT, buff=1.2)

        label = Text("Determinant:", font_size=30).next_to(mat, RIGHT, buff=0.9)
        value = DecimalNumber(0.0, num_decimal_places=2, color=YELLOW)
        value.next_to(label, RIGHT, buff=0.3)

        self.play(Write(mat), FadeIn(label), FadeIn(value))
        self.play(ChangeDecimalToValue(value, 14.0), run_time=1.8)
        self.wait(1)
`,
      },
    ],
  },

  "example:coords-axes-graphs": {
    id: "example:coords-axes-graphs",
    title: "Example: Axes, Graphs and Riemann",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class GraphWithArea(Scene):
    def construct(self):
        axes = Axes(
            x_range=(-3, 3, 1),
            y_range=(-1.5, 2.5, 0.5),
            width=10,
            height=5.5,
        )
        axes.add_coordinate_labels()

        f = lambda x: 0.3 * x**2 + 0.6 * np.sin(2 * x) + 0.5
        curve = axes.get_graph(f, color=YELLOW)
        rects = axes.get_riemann_rectangles(
            curve, x_range=[-2, 2], dx=0.25, stroke_width=1, fill_opacity=0.55
        )
        formula = Typst("f(x) = 0.3 x^2 + 0.6 sin(2x) + 0.5").to_corner(UR)

        self.play(ShowCreation(axes), Write(formula))
        self.play(ShowCreation(curve), run_time=1.5)
        self.play(ShowCreation(rects), run_time=1.5)
        self.wait(1)
`,
      },
    ],
  },

  "example:coords-vector-field": {
    id: "example:coords-vector-field",
    title: "Example: VectorField and StreamLines",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class VectorFieldDemo(Scene):
    def construct(self):
        plane = NumberPlane()

        def func(coords):
            coords = np.asarray(coords)
            x, y = coords[..., 0], coords[..., 1]
            return np.stack([np.sin(y), np.cos(x)], axis=-1)

        field = VectorField(func, plane, density=1.0)
        lines = AnimatedStreamLines(
            StreamLines(func, plane, density=0.8, n_repeats=1, solution_time=2.5)
        )

        self.add(plane, field, lines)
        self.wait(4)
`,
      },
    ],
  },

  "example:animations-composition": {
    id: "example:animations-composition",
    title: "Example: Animations and Rate Functions",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class AnimationComposition(Scene):
    def construct(self):
        balls = VGroup(*[Dot(radius=0.22) for _ in range(5)])
        balls.set_color_by_gradient(BLUE, PURPLE, PINK)
        balls.arrange(DOWN, buff=0.6).to_edge(LEFT, buff=1.5)

        curves = [
            ("linear", linear),
            ("smooth", smooth),
            ("rush_into", rush_into),
            ("rush_from", rush_from),
            ("there_and_back", there_and_back),
        ]
        labels = VGroup(*[
            Text(curve_name, font_size=22).next_to(b, LEFT, buff=0.35)
            for b, (curve_name, _) in zip(balls, curves)
        ])

        self.add(balls, labels)
        self.play(*[
            b.animate.shift(RIGHT * 8).set_anim_args(rate_func=rf, run_time=2.5)
            for b, (_, rf) in zip(balls, curves)
        ])
        self.wait(1)
`,
      },
    ],
  },

  "example:updaters-reactive": {
    id: "example:updaters-reactive",
    title: "Example: Updaters, ValueTracker and TracedPath",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class ReactiveEpicycle(Scene):
    def construct(self):
        theta = ValueTracker(0.0)
        c1 = Circle(radius=2.0, color=BLUE_E)

        arm1 = always_redraw(lambda: Line(
            ORIGIN,
            2.0 * np.array([np.cos(theta.get_value()), np.sin(theta.get_value()), 0]),
            color=BLUE,
        ))
        arm2 = always_redraw(lambda: Line(
            arm1.get_end(),
            arm1.get_end() + 0.8 * np.array([
                np.cos(3 * theta.get_value()),
                np.sin(3 * theta.get_value()),
                0,
            ]),
            color=YELLOW,
        ))
        tip = always_redraw(lambda: Dot(arm2.get_end(), color=RED))
        trail = TracedPath(tip.get_center, stroke_color=YELLOW, stroke_width=3)

        self.add(c1, arm1, arm2, tip, trail)
        self.play(theta.animate.set_value(TAU), run_time=4, rate_func=linear)
        self.wait(1)
`,
      },
    ],
  },

  "example:media-image-svg": {
    id: "example:media-image-svg",
    title: "Example: ImageMobject and SVGMobject",
    activeFile: "main.py",
    files: [
      { path: "assets", kind: "dir" },
      { path: "assets/logo.svg", content: SAMPLE_SVG },
      { path: "assets/gradient.png", base64: SAMPLE_PNG_B64 },
      {
        path: "main.py",
        content: `from datacut import *

class ImageAndSVG(Scene):
    def construct(self):
        svg = SVGMobject("assets/logo.svg").set_height(3.0).shift(LEFT * 2.5)
        img = ImageMobject("assets/gradient.png").set_height(3.0).shift(RIGHT * 2.5)

        t_svg = Text("SVGMobject", font_size=26).next_to(svg, DOWN, buff=0.35)
        t_img = Text("ImageMobject", font_size=26).next_to(img, DOWN, buff=0.35)

        self.play(ShowCreation(svg), FadeIn(img, scale=0.8), Write(t_svg), Write(t_img))
        self.play(svg.animate.rotate(PI / 6), img.animate.scale(1.15))
        self.wait(1)
`,
      },
    ],
  },

  "example:media-video-from-scene": {
    id: "example:media-video-from-scene",
    title: "Example: VideoMobject.from_scene",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class InnerScene(Scene):
    def construct(self):
        sq = Square(color=TEAL).set_fill(TEAL, 0.45)
        self.play(ShowCreation(sq))
        self.play(Rotate(sq, PI), sq.animate.set_color(YELLOW), run_time=2)

class ContainerScene(Scene):
    def construct(self):
        title = Text("Scene embedded as a VideoMobject", font_size=34).to_edge(UP)
        screen = VideoMobject.from_scene(InnerScene).set_height(4.2)
        frame_box = SurroundingRectangle(screen, color=BLUE_C, buff=0.08)

        self.play(Write(title), FadeIn(screen), ShowCreation(frame_box))
        self.wait(3)
`,
      },
    ],
  },

  "example:media-from-several-scenes": {
    id: "example:media-from-several-scenes",
    title: "Example: Several scenes playing in one",
    activeFile: "main.py",
    description: "Two scenes of the same file embedded side by side with VideoMobject.from_scene; the left one loops. Scrub the timeline in Visual Mode: both follow the playhead.",
    files: [
      {
        path: "main.py",
        content: `from datacut import *


class Orbit(Scene):
    def construct(self):
        sun = Dot(radius=0.3, color=YELLOW)
        planet = Dot(radius=0.15, color=BLUE).shift(RIGHT * 2)
        self.add(sun, planet)
        self.play(Rotate(planet, TAU, about_point=ORIGIN), run_time=2, rate_func=linear)


class Growth(Scene):
    def construct(self):
        bars = VGroup(*(Rectangle(width=0.5, height=h, fill_opacity=0.8) for h in (1, 2, 3, 2.5)))
        bars.arrange(RIGHT, aligned_edge=DOWN).set_color_by_gradient(TEAL, GREEN)
        self.play(LaggedStartMap(GrowFromEdge, bars, edge=DOWN), run_time=2)
        self.wait()


class Dashboard(Scene):
    def construct(self):
        left = VideoMobject.from_scene(Orbit, height=3, loop=True).to_edge(LEFT)
        right = VideoMobject.from_scene(Growth, height=3).to_edge(RIGHT)
        frames = VGroup(*(SurroundingRectangle(v, color=GREY_B, buff=0.05) for v in (left, right)))
        self.add(left, right, frames)
        self.wait(4)
`,
      },
    ],
  },

  "example:vfx-presets": {
    id: "example:vfx-presets",
    title: "Example: VFX and GPU Post-processing",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class VFXEffects(Scene):
    def construct(self):
        equation = Typst("i planck (partial psi) / (partial t) = hat(H) psi")
        equation.scale(1.7).set_color(BLUE_B)
        equation.set_glow(radius=32, intensity=1.6, color=BLUE)

        ring = Circle(radius=2.6, color=PURPLE_B, stroke_width=6)
        ring.set_drop_shadow(offset=(8, -8), radius=14, opacity=0.7)

        self.camera.set_vignette(radius=0.55, intensity=0.55)
        self.camera.set_grain(intensity=0.04)

        self.play(ShowCreation(ring), Write(equation), run_time=2)
        self.play(ring.animate.scale(1.15).set_color(TEAL))
        self.wait(1)
`,
      },
    ],
  },

  "example:vfx-mask-and-custom": {
    id: "example:vfx-mask-and-custom",
    title: "Example: Masks and CustomVFX (WGSL)",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class MaskAndCustomVFX(Scene):
    def construct(self):
        backdrop = NumberPlane()
        lens = Circle(radius=1.8, color=YELLOW).set_fill(WHITE, 1.0)
        backdrop.set_mask(lens, mode="intersect")

        border = Circle(radius=1.8, color=YELLOW, stroke_width=4)
        border.add_updater(lambda m: m.move_to(lens))

        self.add(backdrop, border)
        self.play(lens.animate.shift(RIGHT * 2.5), run_time=1.8)
        self.play(lens.animate.shift(LEFT * 5.0), run_time=2.2)
        self.play(lens.animate.move_to(ORIGIN), run_time=1.2)
        self.wait(0.5)
`,
      },
    ],
  },

  "example:3d-mesh-pbr-obj": {
    id: "example:3d-mesh-pbr-obj",
    title: "Example: 3D Model (.obj) and PBR",
    activeFile: "main.py",
    files: [
      { path: "assets", kind: "dir" },
      { path: "assets/pyramid.obj", content: SAMPLE_OBJ },
      {
        path: "main.py",
        content: `from datacut import *

class PBRModel3D(Scene):
    def construct(self):
        axes = ThreeDAxes()
        ambient = AmbientLight(intensity=0.25)
        key_light = PointLight(position=[4, -3, 5], intensity=3.5, color=WHITE)
        fill_light = PointLight(position=[-4, 4, 3], intensity=1.6, color=BLUE_B)

        pyramid_mob = load_model("assets/pyramid.obj")
        gold_material = PBRMaterial(color=GOLD, metallic=0.65, roughness=0.28)
        for mesh in pyramid_mob.submobjects:
            mesh.set_material(gold_material)
        pyramid_mob.scale(1.4)

        self.add(axes, ambient, key_light, fill_light, pyramid_mob)
        self.play(self.frame.animate.reorient(35, 65, 0), run_time=1.8)
        self.play(self.frame.animate.increment_theta(TAU / 2), run_time=3)
        self.wait(1)
`,
      },
    ],
  },

  "example:3d-surfaces": {
    id: "example:3d-surfaces",
    title: "Example: Parametric 3D Surfaces",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class Surface3D(Scene):
    def construct(self):
        axes = ThreeDAxes()
        wave = ParametricSurface(
            lambda u, v: np.array([u, v, 0.55 * np.sin(u) * np.cos(v)]),
            u_range=(-PI, PI),
            v_range=(-PI, PI),
            color=BLUE_C,
        )
        mesh = SurfaceMesh(wave, resolution=(21, 21), stroke_width=1, stroke_color=WHITE)

        self.frame.reorient(40, 62, 0)
        self.add(axes)
        self.play(ShowCreation(wave), ShowCreation(mesh), run_time=2)
        self.play(self.frame.animate.increment_theta(PI / 2), run_time=2.5)
        self.wait(1)
`,
      },
    ],
  },

  "example:cinematography-camera": {
    id: "example:cinematography-camera",
    title: "Example: Cinematography (Haze and CameraFrame)",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class CinematographyDemo(Scene):
    def construct(self):
        pillars = Group()
        for i in range(-3, 4):
            for j in range(-2, 3):
                cube = Cube(side_length=0.5, color=BLUE_C)
                cube.move_to([i * 1.4, j * 1.4, 0])
                pillars.add(cube)

        target = Sphere(radius=0.35, color=YELLOW).move_to([-3, -2, 1.0])
        hud = Text("follow + KeyframePath + look_at + CameraPath", font_size=24, color=YELLOW)
        hud.to_corner(UL).fix_in_frame()

        self.add(pillars, target, hud)
        self.frame.reorient(25, 68, 0)
        self.frame.follow(target, lag=0.25)

        self.play(KeyframePath(target, [
            (0.0, (-3, -2, 1.0)),
            (1.5, (0, 2, 1.4)),
            (3.0, (3, -1, 1.0)),
        ]))
        self.frame.stop_following()

        self.play(self.frame.animate.look_at(ORIGIN), run_time=1.0)
        self.play(CameraPath(self.frame, [
            (0.0, self.frame.get_center(), (25, 68, 0), 8.0),
            (1.5, (0, 0, 0), (-35, 58, 0), 6.5),
            (3.0, (0, 0, 0), (15, 65, 0), 8.0),
        ]))
        self.wait(0.8)
`,
      },
    ],
  },

  "example:audio-sfx": {
    id: "example:audio-sfx",
    title: "Example: Procedural audio (SFX)",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class AudioProcedural(Scene):
    def construct(self):
        # Register reusable procedural effects with Sound + register_sfx
        pop = Sound.tone((300, 680), duration=0.14, waveform="sine", volume=-10).envelope(
            attack=0.008, release=0.09
        )
        whoosh = Sound.noise(duration=0.55, color="pink", volume=-14).bandpass(
            300, 1800
        ).fade_in(0.12).fade_out(0.3)
        register_sfx("pop", pop)
        register_sfx("whoosh", whoosh)

        circle_mob = Circle(radius=1.3, color=TEAL).set_fill(TEAL, 0.35)
        note = Text("Procedural audio with Sound + register_sfx", font_size=30).to_edge(UP)

        self.play(Write(note))
        self.add_sfx("pop")
        self.play(GrowFromCenter(circle_mob))
        self.add_sfx("whoosh")
        self.play(circle_mob.animate.shift(RIGHT * 2).set_color(YELLOW), run_time=0.6)
        self.wait(1)
`,
      },
    ],
  },

  "example:narration-subtitles": {
    id: "example:narration-subtitles",
    title: "Example: Narration with subtitles, word sync, chapters and a caption",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *


class NarratedIntro(Scene):
    def construct(self):
        # A voice-over and what it says: here a silent stand-in with its transcript beside it.
        # Record your own with the Record button, and Whisper writes NAME.transcript.json
        voice = self.add_sound(Sound.silence(5.0), voice=True, transcript="voice.transcript.json")
        self.add_subtitles(highlight_color=YELLOW, upcoming_opacity=0.35)

        title = Text("Probability", font="Inter", weight=BOLD, font_size=72)
        circle = Circle(radius=1.4, color=TEAL).set_fill(TEAL, 0.3).shift(DOWN * 0.4)

        self.mark_chapter("Intro")
        self.wait_until(voice.at("probability"))
        self.play(Write(title.to_edge(UP)))
        self.wait_until(voice.at("sample space"))
        self.play(GrowFromCenter(circle), name="Sample space")
        self.caption("Ω: every possible outcome", duration=2.0, edge=UP, buff=1.6,
                     background_opacity=0.55)
        self.wait(2.5)
`,
      },
      {
        path: "voice.transcript.json",
        content: `{"language": "en", "duration": 5.0,
 "words": [
  [" Today", 0.2, 0.5, 1.0],
  [" we", 0.5, 0.65, 1.0],
  [" talk", 0.65, 0.9, 1.0],
  [" about", 0.9, 1.15, 1.0],
  [" probability.", 1.15, 1.9, 1.0],
  [" It", 2.3, 2.45, 1.0],
  [" starts", 2.45, 2.8, 1.0],
  [" with", 2.8, 2.95, 1.0],
  [" the", 2.95, 3.05, 1.0],
  [" sample", 3.05, 3.4, 1.0],
  [" space.", 3.4, 4.0, 1.0]
 ]}
`,
      },
    ],
  },

  "example:captions": {
    id: "example:captions",
    title: "Example: Captions (self.caption and Caption)",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *


class Captions(Scene):
    def construct(self):
        board = VGroup(*[
            Square(1.2).set_fill(color, 1).set_stroke(width=0)
            for color in [BLUE, WHITE, YELLOW, RED, GREEN, GREY]
        ]).arrange(RIGHT, buff=0).set_width(FRAME_WIDTH).to_edge(DOWN, buff=0)
        self.add(board)

        # Bold Inter with a soft outline: legible on any background, no box
        self.caption("Captions read on anything", duration=2.5)
        self.wait(0.6)
        # A box with rounded ends, at the top, in a color of your own
        self.caption("¡Con caja redondeada!", duration=2.0, edge=UP, background_opacity=0.6,
                     color=YELLOW)
        self.wait(2.5)

        # Caption is a mobject too, fixed in the frame
        note = Caption("No outline, a blue box", outline_width=0, background_opacity=0.8,
                       background_color=BLUE_E, edge=UP)
        self.play(FadeIn(note, shift=DOWN * 0.2))
        self.wait()
`,
      },
    ],
  },

  "example:interactivity-mouse-scroll": {
    id: "example:interactivity-mouse-scroll",
    title: "Example: Interactivity (Mouse, Scroll and Keyboard)",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class InteractiveDemo(Scene):
    def construct(self):
        self.disk = Circle(radius=1.0, color=BLUE).set_fill(BLUE, 0.4)
        self.help_text = Text(
            "Click to move · Scroll to scale · Press C to change color",
            font_size=22,
        ).to_edge(UP).fix_in_frame()
        self.palette = [BLUE, TEAL, YELLOW, ORANGE, PINK]
        self.color_idx = 0
        self.add(self.disk, self.help_text)

    def on_mouse_press(self, point, button, mods):
        self.disk.move_to(point)

    def on_mouse_scroll(self, point, offset, x_pixel_offset, y_pixel_offset):
        factor = 1.08 if y_pixel_offset < 0 else 0.92
        self.disk.scale(factor)

    def on_key_press(self, symbol, mods):
        if symbol == ord("c"):
            self.color_idx = (self.color_idx + 1) % len(self.palette)
            c = self.palette[self.color_idx]
            self.disk.set_color(c).set_fill(c, 0.4)
`,
      },
    ],
  },

  "example:timeline-chapters": {
    id: "example:timeline-chapters",
    title: "Example: Timeline and Named Chapters",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class TimelineChapters(Scene):
    def construct(self):
        title = Text("Press 'p' to navigate the timeline", font_size=30).to_edge(UP)
        shape = Square(side_length=2, color=BLUE).set_fill(BLUE, 0.35)

        self.play(Write(title), name="Title")
        self.play(ShowCreation(shape), name="Create square")
        self.play(shape.animate.become(Circle(radius=1.3, color=GREEN).set_fill(GREEN, 0.35)), name="To circle")
        self.play(shape.animate.scale(1.4).set_color(YELLOW), name="Highlight")
        self.wait(1, name="Final pause")
`,
      },
    ],
  },

  "example:scene-task-background": {
    id: "example:scene-task-background",
    title: "Example: SceneTask (play_background and schedule)",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class BackgroundTasks(Scene):
    def construct(self):
        gear = RegularPolygon(8, radius=1.3, color=BLUE_C).set_fill(BLUE_C, 0.25)
        gear.to_edge(LEFT, buff=1.3)
        star = RegularPolygon(5, radius=0.55, color=YELLOW).set_fill(YELLOW, 0.7)
        star.move_to(RIGHT * 2.5 + DOWN * 0.6)
        title = Text("SceneTask: play_background + schedule", font_size=30).to_edge(UP)

        self.add(gear)

        # BackgroundAnimation (SceneTask): rotates in parallel for 5 seconds
        spin = self.play_background(Rotate(gear, TAU * 2, run_time=5.0))

        # ScheduledCall (SceneTask): adds the star at exactly t = 1.2s
        t_event = self.get_time() + 1.2
        self.schedule(t_event, lambda: self.add(star))
        # Fire a background flash at that same instant
        self.play_background(Flash(star, color=YELLOW, flash_radius=0.9), at=t_event)

        # Meanwhile, the main flow continues normally
        self.play(Write(title), run_time=1.8)
        self.play(star.animate.scale(1.35).set_color(ORANGE), run_time=1.0)

        # Wait until the background task finishes
        spin.wait()
        self.wait(0.5)
`,
      },
    ],
  },

  "example:scene-task-custom": {
    id: "example:scene-task-custom",
    title: "Example: Custom SceneTask subclass",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

class ScheduledPulse(SceneTask):
    """Custom task that pulses a mobject at fixed clock intervals."""

    def __init__(self, scene, mobject, start, duration, period=0.75):
        super().__init__(scene, start)
        self.mobject = mobject
        self.duration = float(duration)
        self.period = float(period)
        self.base_height = mobject.get_height()

    @property
    def end(self) -> float:
        return self.start + self.duration

    def advance(self, time: float) -> None:
        elapsed = time - self.start
        if elapsed >= self.duration:
            self.mobject.set_height(self.base_height)
            self.done = True
            return
        factor = 1.0 + 0.22 * abs(np.sin(PI * elapsed / self.period))
        self.mobject.set_height(self.base_height * factor)


class CustomTask(Scene):
    def construct(self):
        orb = Circle(radius=1.1, color=TEAL).set_fill(TEAL, 0.35)
        label = Text("Custom SceneTask subclass", font_size=30).to_edge(UP)
        note = Text("Advances with scene.time without blocking construct()", font_size=22, color=GREY_B)
        note.next_to(label, DOWN, buff=0.25)

        self.add(orb)
        pulse = ScheduledPulse(self, orb, start=self.get_time(), duration=4.5, period=0.7)
        self.tasks.append(pulse)

        self.play(Write(label), run_time=1.2)
        self.play(FadeIn(note, shift=UP * 0.15), run_time=0.8)
        self.play(orb.animate.set_color(PURPLE), run_time=1.2)
        pulse.wait()
        self.wait(0.5)
`,
      },
    ],
  },
  "example:physics-springs": {
    id: "example:physics-springs",
    title: "Spring Physics & Camera Shake",
    activeFile: "main.py",
    description: "Real damped spring rate functions, SpringChain followers, and procedural CameraShake.",
    files: [
      {
        path: "main.py",
        content: `from datacut import *


class SpringPhysicsDemo(Scene):
    def construct(self):
        title = Text("Spring Physics & CameraShake", font_size=34).to_edge(UP)
        self.play(FadeIn(title, shift=DOWN * 0.2), run_time=0.6)

        dots = VGroup(*[
            Dot(radius=0.22, color=col).shift(LEFT * 3.5)
            for col in (BLUE, TEAL, GREEN, YELLOW, RED)
        ])
        self.add(dots)
        SpringChain(dots, stiffness=180, damping=13, offset=RIGHT * 0.65)

        self.play(
            dots[0].animate.shift(RIGHT * 5.0),
            rate_func=bouncy_spring,
            run_time=1.4,
            name="Spring chain motion",
        )
        self.play(CameraShake(self.frame, intensity=0.22, roll_degrees=1.8, run_time=0.5), name="Impact shake")
        self.play(
            dots[0].animate.shift(LEFT * 3.0 + UP * 1.2),
            rate_func=snappy_spring,
            run_time=1.0,
        )
        self.wait(0.8)
`,
      },
    ],
  },
  "example:ui-css-transitions": {
    id: "example:ui-css-transitions",
    title: "UI: CSS transitions, theme variables and FLIP",
    activeFile: "main.py",
    description: "Cards lift on .active with per-property transitions, the theme accent animates through a CSS variable, and a reorder blends with LayoutTransition.",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

CSS = """
:root { --accent: #6366f1; --card: #1e293b; }
.app { background: #0f172a; padding: 40px; gap: 24px; border-radius: 28px;
       box-shadow: 0 24px 60px rgba(0, 0, 0, .55); }
.row { gap: 20px; }
.card { background: linear-gradient(160deg, #273449, var(--card)); padding: 22px; gap: 8px;
        border-radius: 18px; border: 2px solid rgba(255, 255, 255, .08);
        transition: transform .35s ease-out-back, box-shadow .35s ease, border-color .3s; }
.card.active { transform: translateY(-14px) scale(1.06); border-color: var(--accent);
               box-shadow: 0 18px 40px rgba(99, 102, 241, .55); }
Text { color: #f8fafc; }
"""


class CSSTransitions(Scene):
    def construct(self):
        cards = [
            VStack(Text(title, font_size=30), Text(value, font_size=22), css_class="card")
            for title, value in [("Revenue", "$48.2k"), ("Users", "12,480"), ("Churn", "1.8%")]
        ]
        row = HStack(*cards, css_class="row")
        app = VStack(row, css_class="app")
        apply_css(app, CSS)
        self.add(app)

        self.play(ui_animate(row, "fade-up", stagger=0.12))
        self.play(transition_class(cards[1], add="active"))
        self.play(transition_vars(app, {"--accent": "#f43f5e"}, duration=0.8))
        self.play(LayoutTransition(row, lambda: row.move_child(cards[0], 2), duration=0.8))
        self.play(transition_class(cards[1], remove="active"), transition_class(cards[0], add="active"))
        self.wait()
`,
      },
    ],
  },
  "example:ui-keyframes-presets": {
    id: "example:ui-keyframes-presets",
    title: "UI: @keyframes, presets and stagger",
    activeFile: "main.py",
    description: "A custom @keyframes with per-stop easing, built-in presets played with stagger, and attention presets.",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

CSS = """
@keyframes rise {
  0%   { opacity: 0; transform: translateY(40px) scale(.9); animation-timing-function: ease-out-back; }
  60%  { opacity: 1; }
  100% { transform: translateY(0) scale(1); }
}
.tile { background: #1e293b; border-radius: 16px; padding: 18px; width: 120px; height: 90px;
        border: 2px solid rgba(255, 255, 255, .08); }
.tile:nth-child(3n) { background: #312e81; }
.badge { background: #f43f5e; padding: 6px 14px; border-radius: 999px; }
"""


class KeyframesAndPresets(Scene):
    def construct(self):
        tiles = [Box(Text(str(i + 1), font_size=34), css_class="tile") for i in range(6)]
        grid = Grid(*tiles, columns=3, gap=0.25)
        badge = HStack(Text("3 new", font_size=22), css_class="badge")
        apply_css(grid, CSS)
        apply_css(badge, CSS)
        # Position after styling: the stylesheet sizes the boxes
        badge.next_to(grid, UP, buff=0.4)
        self.add(grid, badge)

        # Your own @keyframes, one tile after another
        self.play(ui_animate(grid, "rise", stagger=0.08, duration=0.7))
        # Built-in presets
        self.play(ui_animate(badge, "pop-in"))
        self.play(ui_animate(badge, "heartbeat"))
        self.play(ui_animate(tiles[4], "shake"))
        self.play(ui_animate(grid, "fade-out-down", lag_ratio=0.15, reverse_order=True))
`,
      },
    ],
  },
  "example:ui-text-animator": {
    id: "example:ui-text-animator",
    title: "UI: text animators (char / word / line, lag, curves)",
    activeFile: "main.py",
    description: "Per-character, per-word and per-line animations with lag_ratio, order and custom easing curves, on Text, Tex and Typst alike.",
    files: [
      {
        path: "main.py",
        content: `from datacut import *


class TextAnimators(Scene):
    def construct(self):
        title = Text("Motion that feels alive", font_size=60)
        sub = Text("per character, word and line\\nwith lag ratio and custom curves", font_size=32)
        eq = Tex(r"e^{i\\pi} + 1 = 0", font_size=72)
        VGroup(title, sub, eq).arrange(DOWN, buff=0.6)
        self.add(title, sub, eq)

        # Each letter rises with an overshooting curve, 12% of the duration apart
        self.play(text_animate(title, "fade-up", by="char", lag_ratio=0.12,
                               easing="cubic-bezier(.2, 1.4, .4, 1)"))
        # Words focus in from the middle out
        self.play(text_animate(sub, "blur-in", by="word", order="center", lag_ratio=0.3))
        # Any StringMobject: a Tex glyph by glyph, on a spring
        self.play(ui_animate(eq, "pop-in", by="char", lag_ratio=0.1, easing="spring(1, 180, 12)"))
        self.wait(0.5)
        # Lines leave last-first, letters in random order
        self.play(text_animate(sub, "fade-out-down", by="line", order="reverse", lag_ratio=0.5))
        self.play(text_animate(title, "blur-out", by="char", order="random", lag_ratio=0.08))
`,
      },
    ],
  },
  "example:ui-components": {
    id: "example:ui-components",
    title: "UI: components (Button, Toggle, ProgressBar, Toast, Avatar)",
    activeFile: "main.py",
    description: "Ready-made UI components with UI_CSS hover/press states: a toggle that slides, a progress bar driven by State, a toast that slides in.",
    files: [
      {
        path: "main.py",
        content: `from datacut import *


class Components(Scene):
    def construct(self):
        save = Button("Save")
        buttons = HStack(save, Button("Cancel", variant="secondary"),
                         Button("Delete", variant="danger", size="sm"), gap=0.3)
        toggle = Toggle()
        bar = ProgressBar(0.2, width=3.5)
        controls = HStack(Badge("Beta"), toggle, bar, gap=0.4)
        people = HStack(Avatar("Ada Lovelace", status="#22c55e"), Avatar("Alan Turing"),
                        Avatar("Grace Hopper"), gap=0.2)
        toast = Toast("Your changes were saved", title="Saved", kind="success")
        app = VStack(buttons, controls, people, toast, gap=0.5)
        apply_css(app, UI_CSS)
        self.add(app)

        self.play(ui_animate(app, "fade-up", stagger=0.1))
        self.play(toggle.toggle(), bar.value.animate_to(0.85))
        self.play(transition_state(save, "hover"))
        self.play(save.press())
        self.play(toast.show())
        self.wait()
`,
      },
    ],
  },
  "example:reactive-layouts-css": {
    id: "example:reactive-layouts-css",
    title: "Reactive Layouts & DataCut CSS",
    activeFile: "main.py",
    description: "Declarative HStack/VStack/Card layouts driven by reactive State signals and styled with W3C DataCut CSS.",
    files: [
      {
        path: "main.py",
        content: `from datacut import *


CSS = """
:root {
  --accent: #58C4DD;
  --accent-2: #9A72AC;
  --surface: linear-gradient(135deg, #1b2234 0%, #111624 100%);
}
.dashboard {
  padding: 0.45u;
  border-radius: 0.25u;
  border: 2px solid rgba(255, 255, 255, 0.35);
  background: var(--surface);
}
.pill {
  padding: 0.18u 0.35u;
  border-radius: 0.15u;
  background: linear-gradient(90deg, var(--accent), var(--accent-2));
}
"""


class ReactiveCSSLayoutDemo(Scene):
    def construct(self):
        gap = State(0.25)
        pills = [
            Box(Text(label, font_size=24, color=WHITE), css_class="pill")
            for label in ("Reactive", "Flexbox", "DataCut CSS")
        ]
        row = HStack(*pills, gap=gap)
        header = Text("Declarative Reactive Layout", font_size=34, color=WHITE)
        root = VStack(header, row, gap=0.45, css_class="dashboard", stylesheet=CSS)

        self.play(FadeIn(root), run_time=0.8, name="Mount layout")
        self.play(gap.animate_to(0.85, rate_func=bouncy_spring, run_time=1.4), name="Animate reactive gap")
        self.play(gap.animate_to(0.25, rate_func=snappy_spring, run_time=1.0))
        self.wait(0.6)
`,
      },
    ],
  },
  "example:vfx-cinematic-shader-fill": {
    id: "example:vfx-cinematic-shader-fill",
    title: "Cinematic VFX & GPU Gradient Interpolation",
    activeFile: "main.py",
    description: "GPU WGSL ShaderFill gradients interpolated smoothly during Transform, with ColorGrading and Letterbox.",
    files: [
      {
        path: "main.py",
        content: `from datacut import *


class CinematicShaderFillDemo(Scene):
    def construct(self):
        self.camera.add_vfx(ColorGrading.cinematic(intensity=0.85))
        self.camera.add_vfx(Letterbox(aspect=2.39, amount=1.0))

        shape_a = Circle(radius=1.8).set_fill(WHITE, 1.0).set_stroke(width=0)
        shape_a.set_gradient_fill("linear-gradient(45deg, #ff512f 0%, #dd2476 50%, #4776e6 100%)")

        shape_b = RoundedRectangle(width=4.6, height=2.8, corner_radius=0.5).set_fill(WHITE, 1.0).set_stroke(width=0)
        shape_b.set_gradient_fill("conic-gradient(from 45deg, #00f260, #0575e6, #8e2de2, #00f260)")

        self.play(FadeIn(shape_a), run_time=0.8)
        self.play(Transform(shape_a, shape_b), rate_func=spring, run_time=1.8, name="GPU gradient morph")
        self.wait(0.8)
`,
      },
    ],
  },
  "example:visual-mode-editor-aware": {
    id: "example:visual-mode-editor-aware",
    title: "Example: An editor-aware project class",
    activeFile: "main.py",
    description: "A Badge whose parameters, method and thumbnail Visual Mode shows like DataCut's own: open it in Visual Mode and select a badge.",
    files: [
      {
        path: "main.py",
        content: `from datacut import *
from datacut.typing import Annotated, Bounds, Example, Label, ManimColor, OneOf, PlainText, Range
from datacut.typing import editor_method


class Badge(VGroup):
    """A rounded label, listed on Visual Mode's shelf with its own thumbnail"""

    def __init__(
        self,
        text: Annotated[PlainText, Example('"New"')] = "New",
        color: ManimColor = TEAL,
        corner_radius: Annotated[float, Range(0, 0.5, 0.05), Bounds(lower=0)] = 0.2,
        width: Annotated[float | None, OneOf("size"), Label("Fixed width")] = None,
        padding: Annotated[float, Range(0, 1, 0.05), OneOf("size")] = 0.3,
        **kwargs,
    ):
        label = Text(text, font_size=32, color=color)
        box_width = width if width is not None else label.get_width() + 2 * padding
        box = RoundedRectangle(
            width=box_width, height=label.get_height() + 2 * 0.2,
            corner_radius=corner_radius, color=color,
        ).set_fill(color, 0.15)
        super().__init__(box, label, **kwargs)

    @editor_method(category="Badge")
    def pulse(self, factor: Annotated[float, Range(1, 2, 0.05)] = 1.2):
        """Grows it, as an emphasis: in the editor, Apply or Animate"""
        return self.scale(factor)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="2" y="7" width="20" height="10" rx="3" fill="#5CD0B3" fill-opacity="0.2" stroke="#5CD0B3" stroke-width="1.5"/>'
        '<path d="M7 12h10" stroke="#5CD0B3" stroke-width="1.5" stroke-linecap="round"/>'
        '</svg>'
    )


class BadgeScene(Scene):
    def construct(self):
        badge = Badge("New", color=TEAL)
        wide = Badge("Fixed width", color=YELLOW, width=4).next_to(badge, DOWN, buff=0.5)
        self.play(FadeIn(badge, shift=UP * 0.3), FadeIn(wide))
        self.play(badge.animate.pulse(1.3))
        self.wait()
`,
      },
    ],
  },

  "example:visual-mode-workflow": {
    id: "example:visual-mode-workflow",
    title: "Visual Mode Workflow: Axes, Timed Add/Remove & Custom Spline",
    activeFile: "main.py",
    description: "Axis-bound graphs, custom positioned axis labels, non-blocking self.add(..., at=t) / self.remove(..., at=t), and a custom cubic-Bezier rate_func.",
    files: [
      {
        path: "main.py",
        content: `from datacut import *


def snappy_ease(t):
    u = 1.0 - t
    return 3 * u * u * t * 1.15 + 3 * u * t * t * 1.0 + t * t * t


class VisualModeDemo(InteractiveScene):
    def construct(self):
        ax = Axes(x_range=(-PI, PI, PI / 2), y_range=(-1.5, 1.5, 0.5), width=8.5, height=4.2)
        ax.add_coordinate_labels(x_values=[], y_values=[-1, 1], font_size=22)
        ax_labels = VGroup(
            Typst("-pi", font_size=26).next_to(ax.x_axis.n2p(-PI), DOWN, buff=0.2),
            Typst("pi/2", font_size=26).next_to(ax.x_axis.n2p(PI / 2), DOWN, buff=0.2),
            Typst("pi", font_size=26).next_to(ax.x_axis.n2p(PI), DOWN, buff=0.2),
        )

        wave = ax.get_graph(lambda x: np.sin(x), color=BLUE)
        badge = Typst("y = sin(x)", font_size=36, color=YELLOW).to_edge(UP)

        self.add(ax, ax_labels)
        self.play_background(ShowCreation(wave), run_time=1.8, rate_func=snappy_ease, at=0.2)
        self.add(badge, at=0.8)
        self.play_background(badge.animate.scale(1.15).set_color(TEAL), run_time=0.8, at=2.2)
        self.remove(badge, at=3.4)
        self.wait(3.8)
`,
      },
    ],
  },
  "example:youtube-chapters-brand": {
    id: "example:youtube-chapters-brand",
    title: "Example: Chapters and a Brand Intro",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

# In a desktop project this lives in brand.yml and is found on its own
BRAND = Brand({
    "name": "Probability, Simply",
    "colors": {"primary": "#58C4DD", "secondary": "#FC6255", "text": "#FFFFFF"},
    "intro": {"title": "Probability, Simply", "subtitle": "Episode 1", "hold": 1.0},
    "outro": {"title": "Thanks for watching", "subtitle": "See you next time"},
})


class ChaptersAndBrand(Scene):
    def construct(self):
        self.play(BrandIntro(brand=BRAND), name="Intro")

        question = Text("What is a random experiment?", font_size=48)
        self.play(Write(question), name="The question")
        self.wait()
        self.play(FadeOut(question))

        die = Square(side_length=2, color=BRAND.color("primary"))
        dots = VGroup(*(Dot() for _ in range(3))).arrange(DR, buff=0.4).move_to(die)
        self.play(ShowCreation(die), FadeIn(dots), name="An example")
        self.wait()
        self.play(FadeOut(die), FadeOut(dots))

        self.mark_chapter("Wrap-up")
        self.play(BrandOutro(brand=BRAND))

        # Paste these into the YouTube description
        print(self.get_chapter_timestamps())
`,
      },
    ],
  },
  "example:charts-from-csv": {
    id: "example:charts-from-csv",
    title: "Example: Charts from a CSV file",
    activeFile: "main.py",
    files: [
      { path: "assets", kind: "dir" },
      {
        path: "assets/sales.csv",
        content: `month,sales,costs
Jan,120,80
Feb,95,70
Mar,150,90
Apr,170,120
May,160,110
`,
      },
      {
        path: "main.py",
        content: `from datacut import *

class SalesCharts(Scene):
    def construct(self):
        bars = BarChart.from_csv(
            "assets/sales.csv", x="month", y=["sales", "costs"],
            title="Sales and costs", number_format="currency",
            width=5, height=3,
        ).to_edge(LEFT)
        table = Table.from_csv("assets/sales.csv", number_format="currency").to_edge(RIGHT)

        self.play(DrawChart(bars), name="Bars")
        self.play(DrawChart(table), name="Table")

        line = LineChart.from_csv(
            "assets/sales.csv", x="month", y=["sales", "costs"],
            title="Sales and costs", width=5, height=3,
        ).move_to(bars)
        self.play(FadeOut(bars), DrawChart(line), name="Lines")
        self.play(line.animate.update_data(None, y="sales", title="Sales only"), name="One series")
        self.wait(1)
`,
      },
    ],
  },

  "example:charts-bar-race": {
    id: "example:charts-bar-race",
    title: "Example: A bar chart race and a donut",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

POPULATION = {
    2000: {"Chile": 15, "Peru": 26, "Argentina": 37, "Uruguay": 3, "Bolivia": 8},
    2010: {"Chile": 17, "Peru": 29, "Argentina": 41, "Uruguay": 3.3, "Bolivia": 10},
    2020: {"Chile": 19, "Peru": 33, "Argentina": 45, "Uruguay": 3.5, "Bolivia": 12},
    2030: {"Chile": 20, "Peru": 47, "Argentina": 44, "Uruguay": 3.6, "Bolivia": 25},
}

class BarRace(Scene):
    def construct(self):
        race = BarChart(
            POPULATION[2000], orientation="horizontal", sort=True, max_bars=4,
            show_values=True, title="Population 2000 (M)", width=7, height=4.5,
        )
        self.play(DrawChart(race), name="Race")
        for year in (2010, 2020, 2030):
            self.play(race.animate.update_data(POPULATION[year], title=f"Population {year} (M)"))

        donut = DonutChart(POPULATION[2030], radius=1.6, center_text="2030").to_edge(RIGHT)
        self.play(race.animate.scale(0.6).to_edge(LEFT), DrawChart(donut), name="Shares")
        self.play(donut.animate.update_data(POPULATION[2000], center_text="2000"))
        self.wait(1)
`,
      },
    ],
  },

  "example:charts-over-time": {
    id: "example:charts-over-time",
    title: "Example: Charts over time (BarChartRace, GrowLineChart, follow)",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

# Long data: one row per year and country (a CSV with these columns works the same)
GDP = {
    "Chile":     [75, 99, 123, 172, 218, 243, 278, 251, 282, 301],
    "Peru":      [51, 61, 88, 121, 169, 201, 189, 204, 226, 268],
    "Colombia":  [100, 98, 146, 206, 287, 380, 293, 311, 323, 344],
    "Argentina": [284, 98, 199, 332, 424, 552, 594, 520, 385, 631],
    "Uruguay":   [23, 12, 17, 30, 40, 57, 53, 64, 62, 71],
    "Ecuador":   [18, 28, 41, 52, 69, 95, 99, 104, 99, 118],
    "Bolivia":   [8, 8, 9, 13, 19, 30, 34, 38, 37, 45],
}
YEARS = [2000 + 2 * i for i in range(10)]
ROWS = [
    {"year": y, "country": c, "gdp": values[i]}
    for c, values in GDP.items() for i, y in enumerate(YEARS)
]

class ChartsOverTime(Scene):
    def construct(self):
        # A bar chart race: bars re-rank, values count, the year counts in the corner
        race = BarChartRace.from_data(
            ROWS, time="year", category="country", value="gdp",
            max_bars=5, title="GDP (US$ billions)", width=7, height=4.2,
        )
        self.play(DrawChart(race), name="Race")
        self.play(race.race(time_per_period=0.6))
        self.wait(0.5)
        self.play(FadeOut(race))

        # A line drawn as time goes by, its value written at the tip
        chile = LineChart.from_data(
            [r for r in ROWS if r["country"] == "Chile"], x="year", y="gdp",
            title="Chile", width=6, height=3.6,
        )
        self.play(GrowLineChart(chile, run_time=4), name="Line")
        self.wait(0.5)
        self.play(FadeOut(chile))

        # Any chart following a tracker: the data blended between the years given
        year = ValueTracker(2000)
        bars = BarChart({"Chile": 75}, title="Following a ValueTracker")
        bars.follow(year, {
            y: {c: GDP[c][i] for c in ("Chile", "Peru", "Uruguay")}
            for i, y in enumerate(YEARS)
        })
        label = Integer(2000, group_with_commas=False, font_size=36).to_corner(UR)
        label.add_updater(lambda m: m.set_value(year.get_value()))
        self.add(bars, label)
        self.play(year.animate.set_value(2018), run_time=5, rate_func=linear, name="Follow")
        self.wait(1)
`,
      },
    ],
  },
  "example:code-diff": {
    id: "example:code-diff",
    title: "Example: Animating a code change",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

BEFORE = '''def total(prices):
    result = 0
    for p in prices:
        result += p
    return result
'''

AFTER = '''def total(prices, tax=0.19):
    result = 0
    for p in prices:
        result += p
    return result * (1 + tax)
'''

SHORTER = '''def total(prices, tax=0.19):
    return sum(prices) * (1 + tax)
'''


class CodeDiff(Scene):
    def construct(self):
        before = Code(BEFORE, font_size=28)
        self.play(Write(before), name="Original")
        self.wait()

        after = Code(AFTER, font_size=28)
        self.play(TransformCode(before, after), name="Add tax")
        self.play(Indicate(after.get_line(4)))
        self.wait()

        shorter = Code(SHORTER, font_size=28)
        self.play(TransformCode(after, shorter, run_time=2.5), name="Simplify")
        self.wait()
`,
      },
    ],
  },
  "example:code-steps": {
    id: "example:code-steps",
    title: "Example: Writing code step by step",
    activeFile: "main.py",
    files: [
      {
        path: "main.py",
        content: `from datacut import *

STEPS = [
    '''def fib(n):
    pass
''',
    '''def fib(n):
    if n < 2:
        return n
''',
    '''def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)
''',
    '''from functools import cache

@cache
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)
''',
]


class CodeTutorial(Scene):
    def construct(self):
        versions = [Code(src, font_size=30, line_numbers=True) for src in STEPS]
        self.play(FadeIn(versions[0]), name="Start")

        # Every version in one call, with the changes flashed and the rest dimmed
        self.play(CodeSteps(*versions, highlight=True, focus=True, step_time=2, pause=0.6), name="Write fib")
        self.wait()

        # Bring the dimmed lines back
        self.play(versions[-1].animate.unfocus())
        self.wait()
`,
      },
    ],
  },
};
